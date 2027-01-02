use std::collections::{HashMap, HashSet};

use nalgebra::{SMatrix, SVector};
use tmesh::{
    Error, Result, Tag, Vertex,
    mesh::{GenericMesh, Mesh, Simplex, SubMesh},
    spatialindex::PointIndex,
};

use crate::{
    Dim, TopoTag,
    geometry::Geometry,
    mesh::{MeshTopology, Topology},
    metric::Metric,
    remesher::{Remesher, RemesherParams},
};

#[derive(Debug, Clone, Copy)]
/// Rigid transform used to map the `from` periodic side to the `to` side.
///
/// The map is defined as:
/// x' = R (x - c) + c + t
/// where:
/// - `R` is a rotation matrix,
/// - `c` is the rotation center,
/// - `t` is an optional translation.
pub struct Transformation<const D: usize> {
    pub translation: SVector<f64, D>,
    pub rotation: SMatrix<f64, D, D>,
    pub center: SVector<f64, D>,
}

impl<const D: usize> Transformation<D> {
    /// Apply the full periodic transform to a point.
    pub fn apply(&self, point: &SVector<f64, D>) -> SVector<f64, D> {
        self.rotation * (point - self.center) + self.center + self.translation
    }

    /// Apply only the rotational part to a vector (for normals and directions).
    #[must_use]
    pub const fn rotation(&self) -> &SMatrix<f64, D, D> {
        &self.rotation
    }

    /// Apply the inverse transform.
    pub fn apply_inverse(&self, point: &SVector<f64, D>) -> SVector<f64, D> {
        self.rotation.transpose() * (point - self.translation - self.center) + self.center
    }
}

#[derive(Debug, Clone, Copy)]
/// Periodic boundary relation between two boundary tags.
///
/// Faces tagged `from` are expected to match faces tagged `to` after applying
/// `transform`.
pub struct Periodicity<const D: usize> {
    pub from: Tag,
    pub to: Tag,
    pub transform: Transformation<D>,
}

impl<const D: usize> Periodicity<D> {
    /// Build a pure-translation periodic relation.
    pub fn translation(from: Tag, to: Tag, translation: impl Into<Vertex<D>>) -> Self {
        Self {
            from,
            to,
            transform: Transformation {
                translation: translation.into(),
                rotation: SMatrix::identity(),
                center: SVector::zeros(),
            },
        }
    }

    /// Compute vertex correspondences between periodic boundaries and verify
    /// face-level consistency.
    ///
    /// Returned pairs are `(i_from, i_to)` with:
    /// - `i_from`: vertex index on faces tagged `from`,
    /// - `i_to`: matching vertex index on faces tagged `to`.
    pub fn compute<M: Mesh<D>>(&self, msh: &M, tol: f64) -> Result<Vec<(usize, usize)>> {
        // 1) Collect periodic boundary vertices for `from` and `to`.
        // 2) Allow shared intersection vertices only when they are fixed points.
        // 3) Match each `to`-only vertex to the closest transformed `from`-only
        //    vertex, with a tolerance check.
        // 4) Rebuild every `from` face through the vertex map and verify that
        //    the mapped face exists on the `to` side.
        let mut on_from = vec![false; msh.n_verts()];
        let mut on_to = vec![false; msh.n_verts()];
        for (f, t) in msh.faces().zip(msh.ftags()) {
            if t == self.from {
                for i in f {
                    on_from[i] = true;
                }
            } else if t == self.to {
                for i in f {
                    on_to[i] = true;
                }
            }
        }

        let mut from_only = Vec::new();
        let mut to_only = Vec::new();
        let mut both = Vec::new();
        for (i, (&is_from, &is_to)) in on_from.iter().zip(on_to.iter()).enumerate() {
            match (is_from, is_to) {
                (true, true) => both.push(i),
                (true, false) => from_only.push(i),
                (false, true) => to_only.push(i),
                (false, false) => {}
            }
        }

        if from_only.len() != to_only.len() {
            return Err(Error::from(&format!(
                "Mismatched number of vertices: from = {}, to = {}",
                from_only.len() + both.len(),
                to_only.len() + both.len()
            )));
        }
        if from_only.is_empty() && both.is_empty() {
            return Err(Error::from(&format!(
                "No vertex in periodic boundaries {} / {}",
                self.from, self.to
            )));
        }

        let tol2 = tol * tol;
        let mut res = Vec::with_capacity(from_only.len() + both.len());
        for &i in &both {
            let p = msh.vert(i);
            let d2 = (self.transform.apply(&p) - p).norm_squared();
            if d2 > tol2 {
                return Err(Error::from(&format!(
                    "Intersecting periodic vertex {i} is not a fixed point: distance = {}",
                    d2.sqrt()
                )));
            }
            res.push((i, i));
        }

        let mut verts_from = Vec::with_capacity(from_only.len());
        for &i in &from_only {
            verts_from.push(self.transform.apply(&msh.vert(i)));
        }

        let index = PointIndex::new(verts_from.iter().copied());
        let mut used = vec![false; from_only.len()];
        for &i in &to_only {
            let (j, d) = index.nearest_vert(&msh.vert(i));
            if d > tol2 {
                return Err(Error::from(&format!(
                    "Vertex mismatch: distance = {}",
                    d.sqrt()
                )));
            }
            if used[j] {
                return Err(Error::from(&format!(
                    "Duplicate periodic vertex match for from vertex {}",
                    from_only[j]
                )));
            }
            used[j] = true;
            res.push((from_only[j], i));
        }
        res.sort_unstable_by_key(|p| p.0);

        let mut faces_to = msh
            .faces()
            .zip(msh.ftags())
            .filter(|(_, t)| *t == self.to)
            .map(|(f, _)| f.sorted())
            .collect::<Vec<_>>();
        faces_to.sort_unstable();
        let mut mapped = Vec::with_capacity(<M::C as Simplex>::FACE::N_VERTS);
        for (f, t) in msh.faces().zip(msh.ftags()) {
            if t == self.from {
                mapped.clear();
                for i in f {
                    let j = res.binary_search_by_key(&i, |p| p.0).map_err(|_| {
                        Error::from(&format!("missing periodic map for vertex {i}"))
                    })?;
                    mapped.push(res[j].1);
                }
                let tmp = <M::C as Simplex>::FACE::from_iter(mapped.iter().copied()).sorted();
                if faces_to.binary_search(&tmp).is_err() {
                    return Err(Error::from(&format!("Face mismatch: {tmp:?}")));
                }
            }
        }

        Ok(res)
    }
}

impl Periodicity<2> {
    /// Build a 2D periodic relation using a rotation around `center`.
    pub fn rotation(from: Tag, to: Tag, center: impl Into<Vertex<2>>, angle: f64) -> Self {
        Self {
            from,
            to,
            transform: Transformation {
                translation: SVector::zeros(),
                rotation: SMatrix::<f64, 2, 2>::new(
                    angle.cos(),
                    -angle.sin(),
                    angle.sin(),
                    angle.cos(),
                ),
                center: center.into(),
            },
        }
    }
}

impl Periodicity<3> {
    /// Build a 3D periodic relation using a rotation of `angle` around the
    /// axis `(center, axis)`.
    pub fn rotation(
        from: Tag,
        to: Tag,
        center: impl Into<Vertex<3>>,
        axis: impl Into<Vertex<3>>,
        angle: f64,
    ) -> Result<Self> {
        let axis = axis.into();
        let n = axis.norm();
        if n <= f64::EPSILON {
            return Err(Error::from("rotation axis must be non-zero"));
        }
        let a = axis / n;
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        let rotation = SMatrix::<f64, 3, 3>::new(
            t * a[0] * a[0] + c,
            t * a[0] * a[1] - s * a[2],
            t * a[0] * a[2] + s * a[1],
            t * a[0] * a[1] + s * a[2],
            t * a[1] * a[1] + c,
            t * a[1] * a[2] - s * a[0],
            t * a[0] * a[2] - s * a[1],
            t * a[1] * a[2] + s * a[0],
            t * a[2] * a[2] + c,
        );
        Ok(Self {
            from,
            to,
            transform: Transformation {
                translation: SVector::zeros(),
                rotation,
                center: center.into(),
            },
        })
    }
}

/// Geometry wrapper that transparently redirects geometric queries from one
/// periodic side to the other.
///
/// If a topological tag is in `tag_map`, operations are evaluated on the mapped
/// tag after applying the periodic transform, then brought back to the original
/// side when needed.
pub struct PeriodicGeometry<'a, const D: usize, G: Geometry<D>> {
    geom: &'a G,
    periodicity: Periodicity<D>,
    tag_map: HashMap<TopoTag, (TopoTag, bool)>,
}

impl<'a, const D: usize, G: Geometry<D>> PeriodicGeometry<'a, D, G> {
    /// Create a periodic geometry wrapper.
    pub fn new(geom: &'a G, periodicity: Periodicity<D>) -> Self {
        Self {
            geom,
            periodicity,
            tag_map: HashMap::new(),
        }
    }

    /// Set topological tag remapping.
    ///
    /// The boolean indicates whether periodic transform/inverse-transform must
    /// be applied around the geometry query.
    pub fn set_tag_map(&mut self, tag_map: HashMap<TopoTag, (TopoTag, bool)>) {
        self.tag_map = tag_map;
    }
}

impl<const D: usize, G: Geometry<D>> Geometry<D> for PeriodicGeometry<'_, D, G> {
    fn check(&self, _topo: &Topology) -> crate::Result<()> {
        Ok(())
    }

    fn project(&self, pt: &mut Vertex<D>, tag: &TopoTag) -> f64 {
        if let Some((tag2, do_transform)) = self.tag_map.get(tag) {
            if *do_transform {
                // Mapped interface entities are evaluated by first pulling points
                // back to the source side.
                let mut pt2 = self.periodicity.transform.apply_inverse(pt);
                let d = self.geom.project(&mut pt2, tag2);
                *pt = self.periodicity.transform.apply(&pt2);
                return d;
            }
            return self.geom.project(pt, tag2);
        }
        self.geom.project(pt, tag)
    }

    fn cos_angle(&self, pt: &Vertex<D>, n: &Vertex<D>, tag: &TopoTag) -> f64 {
        if let Some((tag2, do_transform)) = self.tag_map.get(tag) {
            if *do_transform {
                let pt2 = self.periodicity.transform.apply_inverse(pt);
                let n2 = self.periodicity.transform.rotation().transpose() * n;
                return self.geom.cos_angle(&pt2, &n2, tag2);
            }
            return self.geom.cos_angle(pt, n, tag2);
        }
        self.geom.cos_angle(pt, n, tag)
    }
}

pub struct PeriodicRemesher<const D: usize> {
    periodicity: Periodicity<D>,
    n_layers: usize,
    tol: f64,
}

type PeriodicSubMeshes<const D: usize, M, T> = (
    M,
    M,
    Vec<T>,
    HashMap<TopoTag, (TopoTag, bool)>,
    MeshTopology,
    HashSet<Tag>,
    MeshTopology,
);

impl<const D: usize> PeriodicRemesher<D> {
    /// Initialize the remesher
    #[must_use]
    pub const fn new(periodicity: Periodicity<D>, n_layers: usize, tol: f64) -> Self {
        Self {
            periodicity,
            n_layers,
            tol,
        }
    }

    /// Identify edge-tag correspondences between the interface mesh and the
    /// original mesh.
    ///
    /// In 3D, edge tags are inferred from their parent face tags by
    /// `MeshTopology`. Renaming the faces of the transformed band and splitting
    /// the mesh into interface bands changes those tags, so they no longer
    /// match the tags understood by the geometry. Recover the original tags by
    /// mapping the parent face tags back through the face-tag map. Edges from
    /// the transformed band additionally need a periodic image evaluation;
    /// edges from the unchanged band only need a tag alias.
    fn get_edge_tag_maps(
        orig_topo: &MeshTopology,
        ifc_topo: &MeshTopology,
        face_tag_map: &HashMap<TopoTag, (TopoTag, bool)>,
        from: Tag,
        to: Tag,
        skip_face_tags: &HashSet<Tag>,
        strict: bool,
    ) -> Result<HashMap<TopoTag, (TopoTag, bool)>> {
        let mut edge_tag_map = HashMap::new();
        if D != 3 {
            return Ok(edge_tag_map);
        }

        for tag in ifc_topo.topo().tags(1) {
            let node = ifc_topo.topo().get((1, tag)).unwrap();
            if tag < 0
                || node.parents.is_empty()
                || node.parents.iter().any(|t| *t < 0)
                || node.parents.iter().any(|t| skip_face_tags.contains(t))
            {
                continue;
            }

            let transformed = node
                .parents
                .iter()
                .any(|t| face_tag_map.contains_key(&(2, *t)));
            let mut parents = node
                .parents
                .iter()
                .map(|&t| {
                    if transformed && t == to {
                        from
                    } else if let Some(((_, old), _)) = face_tag_map.get(&(2, t)) {
                        *old
                    } else {
                        t
                    }
                })
                .collect::<Vec<_>>();
            parents.sort_unstable();
            parents.dedup();

            let matches = orig_topo
                .topo()
                .get_from_parents(1, parents.iter().copied());
            if matches.len() == 1 {
                let old_tag = matches[0].tag;
                if old_tag.1 != tag {
                    edge_tag_map.insert((1, tag), (old_tag, transformed));
                }
            } else if transformed {
                // Intersecting periodic boundaries can create merged interface edges
                // whose parent set has no unique original counterpart. Skip remap;
                // projection falls back to untransformed geometry for this edge.
            } else if strict {
                return Err(Error::from(&format!(
                    "Expected one original edge tag for edge {tag} with parents {parents:?}, found {}",
                    matches.len()
                )));
            }
        }
        Ok(edge_tag_map)
    }

    /// Tag elements and vertices according to their distance from the periodic
    /// boundaries: 1 for the `from` band, 2 for the `to` band, and 3 for the core.
    fn tag_bands<M: Mesh<D>>(&self, mesh: &mut M, n_layers: usize) -> Result<()> {
        // Vertex flags:
        // 0: core / unassigned
        // 1: from-only
        // 2: to-only
        // 3: shared by both periodic boundaries (intersection/fixed point)
        let mut flag = vec![0; mesh.n_verts()];
        for (f, t) in mesh.faces().zip(mesh.ftags()) {
            if t == self.periodicity.from {
                for i in f {
                    flag[i] |= 1;
                }
            } else if t == self.periodicity.to {
                for i in f {
                    flag[i] |= 2;
                }
            }
        }
        let mut new_etag = vec![3; mesh.n_elems()];
        for i in 0..n_layers {
            for (e, t) in mesh.elems().zip(new_etag.iter_mut()) {
                let has_from = e.into_iter().any(|i_vert| flag[i_vert] == 1);
                let has_to = e.into_iter().any(|i_vert| flag[i_vert] == 2);
                let has_core = e.into_iter().any(|i_vert| flag[i_vert] == 0);
                if has_from && has_to {
                    return Err(Error::from(&format!(
                        "Element {e:?} is within {} layers from both periodic boundaries",
                        i + 1
                    )));
                } else if has_from && (has_core || *t == 3) {
                    *t = 1;
                } else if has_to && (has_core || *t == 3) {
                    *t = 2;
                }
            }
            for (e, t) in mesh.elems().zip(new_etag.iter()) {
                if *t == 1 || *t == 2 {
                    for i in e {
                        if flag[i] == 0 {
                            flag[i] = *t;
                        }
                    }
                }
            }
        }

        mesh.etags_mut()
            .zip(new_etag.iter())
            .for_each(|(t, &new_t)| *t = new_t);
        Ok(())
    }

    fn get_submeshes<M: Mesh<D>, T: Metric<D>>(
        &self,
        mut mesh: M,
        n_layers: usize,
        m: &[T],
    ) -> Result<PeriodicSubMeshes<D, M, T>> {
        // Validate that current boundary tags already satisfy periodic matching.
        self.periodicity.compute(&mesh, self.tol)?;

        let orig_topo = MeshTopology::new(&mesh);
        self.tag_bands(&mut mesh, n_layers)?;

        // Vertices shared by both periodic boundaries lie on their
        // intersection (e.g. the rotation axis). Faces incident to them are
        // part of the intersection and must remain remeshable in pass 2.
        let mut coverage = vec![0u8; mesh.n_verts()];
        for (f, t) in mesh.faces().zip(mesh.ftags()) {
            let bit = if t == self.periodicity.from {
                1
            } else if t == self.periodicity.to {
                2
            } else {
                0
            };
            if bit != 0 {
                for i in f {
                    coverage[i] |= bit;
                }
            }
        }
        let shared = coverage.iter().map(|&c| c == 3).collect::<Vec<_>>();

        let all_faces = mesh.all_faces();
        let ifc_tags = mesh.tag_internal_faces(&all_faces);

        // Internal faces incident to the intersection are part of the
        // intersection itself, not the ifc/core interface: leave them
        // unfrozen so the axis can be remeshed in pass 2.
        let mut axis_ifc_tags = HashSet::new();
        for (f, t) in mesh.faces().zip(mesh.ftags()) {
            if f.into_iter().any(|i| shared[i]) {
                axis_ifc_tags.insert(t);
            }
        }

        mesh.ftags_mut().for_each(|t| {
            if ifc_tags.contains_key(t) && !axis_ifc_tags.contains(t) {
                *t = -(*t);
            }
        });

        let max_tag = mesh.ftags().map(Tag::abs).max().unwrap_or(0) + 1;

        let sub_msh_1 = SubMesh::new(&mesh, |t| t == 1);
        let sub_msh_2 = SubMesh::new(&mesh, |t| t == 2);
        let sub_msh_3 = SubMesh::new(&mesh, |t| t == 3);

        let m_1 = sub_msh_1
            .parent_vert_ids
            .iter()
            .map(|i| m[*i])
            .collect::<Vec<_>>();
        let mut m_2 = sub_msh_2
            .parent_vert_ids
            .iter()
            .map(|i| m[*i])
            .collect::<Vec<_>>();

        let mut msh_1 = sub_msh_1.mesh;
        // Move the `from` side onto the `to` side before stitching both
        // interface bands together.
        msh_1
            .verts_mut()
            .for_each(|x| *x = self.periodicity.transform.apply(x));
        let mut tag_map = HashMap::new();
        let face_dim = D as Dim - 1;
        for t in msh_1.ftags_mut() {
            if *t != self.periodicity.from {
                let new_tag = (face_dim, t.signum() * (t.abs() + max_tag));
                tag_map.entry(new_tag).or_insert(((face_dim, *t), true));
                *t = new_tag.1;
            }
        }
        let mut msh_2 = sub_msh_2.mesh;
        // Merge transformed `from`-band into `to`-band to build a single
        // periodic interface remeshing domain.
        let (added_verts, _, _) = msh_2.add(
            &msh_1,
            |_| true,
            |t| t != self.periodicity.from,
            Some(self.tol),
        );

        // Rotate the metrics of the added vertices according to the periodic transformation.
        m_2.extend(
            added_verts
                .iter()
                .map(|i| m_1[*i].rotate(self.periodicity.transform.rotation())),
        );

        let ifc_topo = MeshTopology::new(&msh_2);

        // Edges on the intersection get their tags from the unfrozen internal
        // faces. Those tags have no counterpart in the original geometry, so
        // leave them unmapped.
        let mut skip_face_tags = axis_ifc_tags.clone();
        skip_face_tags.extend(axis_ifc_tags.iter().map(|&t| t + max_tag));

        // (3D only) get the mapping between the edge in the current topo to the geometry edges
        let edge_tag_map = Self::get_edge_tag_maps(
            &orig_topo,
            &ifc_topo,
            &tag_map,
            self.periodicity.from,
            self.periodicity.to,
            &skip_face_tags,
            true,
        )?;
        tag_map.extend(edge_tag_map);

        Ok((
            sub_msh_3.mesh,
            msh_2,
            m_2,
            tag_map,
            ifc_topo,
            ifc_tags
                .keys()
                .copied()
                .chain(ifc_tags.keys().map(|&t| t + max_tag))
                .collect(),
            orig_topo,
        ))
    }

    pub fn remesh<M: Mesh<D>, G: Geometry<D>, T: Metric<D>>(
        &self,
        mesh: &mut M,
        m: &[T],
        geom: &G,
        params: &RemesherParams,
    ) -> Result<GenericMesh<D, M::C>> {
        if self.n_layers == 0 {
            return Err(Error::from("n_layers must be at least 1"));
        }
        let etag = mesh.etag(0);
        if mesh.etags().any(|t| t != etag) {
            return Err(Error::from("Multiple element tags not handled"));
        }

        // First pass: remesh while keeping periodic boundaries fixed.
        mesh.ftags_mut().for_each(|t| {
            if *t == self.periodicity.from || *t == self.periodicity.to {
                *t = -*t;
            }
        });
        let topo = MeshTopology::new(mesh);
        let mut remesher = Remesher::new(mesh, &topo, m, geom)?;
        remesher.remesh(params, geom)?;

        let mut mesh_1 = remesher.to_mesh(false);
        let m_1 = remesher.metrics();

        // reset the input mesh ftags
        mesh.ftags_mut().for_each(|t| {
            if *t == -self.periodicity.from || *t == -self.periodicity.to {
                *t = -*t;
            }
        });
        mesh_1.ftags_mut().for_each(|t| {
            if *t == -self.periodicity.from || *t == -self.periodicity.to {
                *t = -*t;
            }
        });

        let (mut core, ifc, ifc_m, mut tag_map, topo, internal_tags, orig_topo) =
            self.get_submeshes(mesh_1, self.n_layers, &m_1)?;

        let mut geom = PeriodicGeometry::new(geom, self.periodicity);
        geom.set_tag_map(tag_map.clone());

        // Refine the stitched interface before freezing its internal faces.
        // This splits edges on an intersecting periodic boundary (e.g. the
        // rotation axis) without letting later remeshing steps move them.
        let split_params = RemesherParams {
            steps: vec![crate::remesher::RemeshingStep::Split(
                crate::remesher::SplitParams::default(),
            )],
            debug: false,
        };
        let mut split_remesher = Remesher::new(&ifc, &topo, &ifc_m, &geom)?;
        split_remesher.remesh(&split_params, &geom)?;
        let mut ifc = split_remesher.to_mesh(false);
        let ifc_m = split_remesher.metrics();
        ifc.ftags_mut().for_each(|t| {
            if *t > 0 && internal_tags.contains(t) {
                *t = -*t;
            }
        });
        let topo = MeshTopology::new(&ifc);
        let edge_tag_map = Self::get_edge_tag_maps(
            &orig_topo,
            &topo,
            &tag_map,
            self.periodicity.from,
            self.periodicity.to,
            &HashSet::new(),
            false,
        )?;
        tag_map.extend(edge_tag_map);
        geom.set_tag_map(tag_map.clone());

        // Second pass: remesh only the stitched interface domain with periodic
        // geometric redirections.
        let mut remesher = Remesher::new(&ifc, &topo, &ifc_m, &geom)?;
        remesher.remesh(params, &geom)?;
        let mut mesh_2 = remesher.to_mesh(false);

        // Reassemble final mesh by adding the two interface sides back to core.
        core.add(&mesh_2, |t| t == 2, |_| true, Some(self.tol));

        mesh_2
            .verts_mut()
            .for_each(|x| *x = self.periodicity.transform.apply_inverse(x));
        mesh_2.ftags_mut().for_each(|t| {
            if *t == self.periodicity.to {
                *t = self.periodicity.from;
            }
        });

        core.add(&mesh_2, |t| t == 1, |_| true, Some(self.tol));

        core.etags_mut().for_each(|t| *t = etag);
        let face_dim = D as Dim - 1;
        core.ftags_mut().for_each(|t| {
            if let Some((tag, _)) = tag_map.get(&(face_dim, *t)) {
                *t = tag.1;
            }
        });
        // Faces created for the internal band interfaces are not part of the
        // final boundary, whether they were frozen or remeshed around the
        // periodic intersection.
        core.remove_faces(|t| t < 0 || internal_tags.contains(&t));
        // Reassembling merges vertices from the two interface bands, so stored
        // face orientation may no longer match the element orientation.
        let all_faces = core.all_faces();
        core.fix_faces_orientation(&all_faces);
        Ok(core)
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, f64::consts::PI};

    use tmesh::{
        Vert2d, Vert3d, assert_delta,
        mesh::{BoundaryMesh3d, Mesh, Mesh2d, Mesh3d, box_mesh, rectangle_mesh},
    };

    use crate::{
        Result,
        geometry::{Geometry, MeshedGeometry, NoGeometry},
        mesh::{
            MeshTopology,
            test_meshes::{
                AnnularSectorGeometry2d, test_mesh_2d_rot_sector, test_mesh_3d_rot_sector,
            },
        },
        metric::{AnisoMetric2d, AnisoMetric3d, IsoMetric},
        remesher::{PeriodicGeometry, PeriodicRemesher, Periodicity, RemesherParams},
    };

    #[test]
    fn test_periodicity_translation_2d() {
        let msh: Mesh2d = rectangle_mesh(2.0, 5, 1.0, 6);
        let from = 2;
        let to = 4;
        let periodic = Periodicity::translation(from, to, [-2.0, 0.0]);
        let map = periodic.compute(&msh, 1e-12).unwrap();
        assert_eq!(map.len(), 6);
    }

    #[test]
    #[should_panic]
    fn test_periodicity_translation_2d_panic() {
        let msh: Mesh2d = rectangle_mesh(2.0, 5, 1.0, 6);
        let from = 2;
        let to = 4;
        let periodic = Periodicity::translation(from, to, [2.0, 0.0]);
        let map = periodic.compute(&msh, 1e-12).unwrap();
        assert_eq!(map.len(), 6);
    }

    #[test]
    #[should_panic]
    fn test_periodicity_translation_2d_panic_2() {
        let msh: Mesh2d = rectangle_mesh(2.0, 5, 1.0, 6);
        let from = 1;
        let to = 4;
        let periodic = Periodicity::translation(from, to, [2.0, 0.0]);
        let map = periodic.compute(&msh, 1e-12).unwrap();
        assert_eq!(map.len(), 6);
    }

    #[test]
    fn test_periodicity_translation_3d() {
        let msh: Mesh3d = box_mesh(2.0, 5, 1.0, 6, 1.0, 4);
        let from = 5;
        let to = 6;
        let periodic = Periodicity::translation(from, to, [2.0, 0.0, 0.0]);
        let map = periodic.compute(&msh, 1e-12).unwrap();
        assert_eq!(map.len(), 24);
    }

    #[test]
    fn test_remesh_iso_2d() -> Result<()> {
        let mut msh: Mesh2d = rectangle_mesh(2.0, 10, 1.0, 10);
        let from = 2;
        let to = 4;
        let periodicity = Periodicity::translation(from, to, [-2.0, 0.0]);
        let m = msh
            .verts()
            .map(|x| IsoMetric::from(0.5 * (1.2 - (PI * x[0]).cos()) * (0.1 + x[1] * (1.0 - x[1]))))
            .collect::<Vec<_>>();

        let n_layers = 2;
        let tol = 1e-12;
        let remesher = PeriodicRemesher::new(periodicity, n_layers, tol);
        let geom = NoGeometry::<2>();
        let params = RemesherParams::default();
        let remeshed = remesher.remesh(&mut msh, &m, &geom, &params)?;

        periodicity.compute(&remeshed, 1e-12)?;
        Ok(())
    }

    #[test]
    fn test_periodic_geometry_2d() -> Result<()> {
        let msh = test_mesh_2d_rot_sector(10, 10);
        let m = msh
            .verts()
            .map(|v| {
                let r = v.norm();
                let theta = v[1].atan2(v[0]);
                IsoMetric::from(0.6 * (1.2 + (4.0 * theta).cos()) * (0.1 + (r - 1.0) * (2.0 - r)))
            })
            .collect::<Vec<_>>();

        let geom = AnnularSectorGeometry2d;
        let max_dist_ref = geom.max_distance(&msh);
        let max_angle_ref = geom.max_normal_angle_cos(&msh).acos().to_degrees();

        let periodicity = Periodicity::<2>::rotation(2, 4, [0.0, 0.0], 0.5 * PI);
        let remesher = PeriodicRemesher::new(periodicity, 2, 1e-12);

        let (_core, mut ifc, _ifc_m, tag_map, _ifc_topo, _, _) =
            remesher.get_submeshes(msh, 2, &m)?;

        // In 2D all mapped entries should require periodic transform.
        assert!(tag_map.values().all(|(_, do_transform)| *do_transform));

        // Tag map values must point back to original 2D boundary tags.
        let mapped_values = tag_map
            .values()
            .map(|(mapped, _)| *mapped)
            .collect::<HashSet<_>>();
        assert!(mapped_values.contains(&(1, 1)));
        assert!(mapped_values.contains(&(1, 3)));
        assert!(mapped_values.iter().any(|(_, t)| *t < 0));
        assert!(tag_map.keys().all(|(d, _)| *d == 1));

        let mut geom = PeriodicGeometry::new(&geom, periodicity);
        geom.set_tag_map(tag_map);

        ifc.remove_faces(|t| t < 0);
        let max_dist = geom.max_distance(&ifc);
        assert_delta!(max_dist, 0.0, max_dist_ref + 1e-12);
        let max_angle = geom.max_normal_angle_cos(&ifc).acos().to_degrees();
        assert_delta!(max_angle, 0.0, max_angle_ref + 1e-12);

        Ok(())
    }

    #[test]
    fn test_periodic_geometry_3d() -> Result<()> {
        let msh: Mesh3d = box_mesh(2.0, 5, 1.0, 6, 1.0, 3);
        let m = msh
            .verts()
            .map(|x| IsoMetric::from(2.0 * (1.2 - (PI * x[0]).cos()) * (0.1 + x[1] * (1.0 - x[1]))))
            .collect::<Vec<_>>();

        let (mut bdy, _) = msh.boundary::<BoundaryMesh3d>();
        bdy.fix()?;
        let mut geom = MeshedGeometry::new(&bdy)?;
        geom.set_topo_map(MeshTopology::new(&msh).topo());

        let max_dist_ref = geom.max_distance(&msh);
        let max_angle_ref = geom.max_normal_angle_cos(&msh).acos().to_degrees();
        assert_delta!(max_dist_ref, 0.0, 1e-12_f64);
        assert_delta!(max_angle_ref, 0.0, 1e-12_f64);

        let periodicity = Periodicity::translation(5, 6, [2.0, 0.0, 0.0]);
        let remesher = PeriodicRemesher::new(periodicity, 2, 1e-12);

        let (_core, mut ifc, _ifc_m, tag_map, ifc_topo, _, _) =
            remesher.get_submeshes(msh, 2, &m)?;

        // In 3D we expect face mappings and at least some edge-level aliasing.
        assert!(tag_map.keys().any(|(d, _)| *d == 2));
        assert!(tag_map.keys().any(|(d, _)| *d == 1));
        assert!(tag_map.values().any(|(_, do_transform)| !*do_transform));

        let mut periodic_geom = PeriodicGeometry::new(&geom, periodicity);
        periodic_geom.set_tag_map(tag_map);

        ifc.remove_faces(|t| t < 0);
        let max_dist = periodic_geom.max_distance(&ifc);
        assert_delta!(max_dist, 0.0, 1e-12_f64.max(max_dist_ref));
        let max_angle = periodic_geom.max_normal_angle_cos(&ifc).acos().to_degrees();
        assert_delta!(max_angle, 0.0, 1e-12_f64.max(max_angle_ref));

        // Get the edges and check projection
        let (bdy, _indices) = ifc.boundary::<BoundaryMesh3d>();
        let all_edges = bdy.all_faces();
        let mut count_2 = 0;
        let mut count_3 = 0;
        let topo = ifc_topo.topo();
        for (&edg, (_, ids)) in &all_edges {
            let mut tagged_edge = false;
            if ids.len() == 2 {
                let tag_0 = bdy.etag(ids[0]);
                let tag_1 = bdy.etag(ids[1]);
                if tag_0 != tag_1 {
                    count_2 += 1;
                    tagged_edge = true;
                }
            } else if ids.len() == 3 {
                count_3 += 1;
                tagged_edge = true;
            } else {
                assert_eq!(ids.len(), 1);
            }
            if tagged_edge {
                let node = topo.get_from_parents(1, ids.iter().map(|&i| bdy.etag(i)));
                println!(
                    "Node from parents: {:?}, {:?}",
                    node,
                    ids.iter().map(|&i| bdy.etag(i)).collect::<Vec<_>>()
                );
                assert_eq!(node.len(), 1);
                let etag = node[0].tag;
                let [i0, i1] = edg.into();
                let mut pt = 0.5 * (bdy.vert(i0) + bdy.vert(i1));
                let d = periodic_geom.project(&mut pt, &etag);
                assert_delta!(d, 0.0, 1e-12);
            }
        }
        assert_eq!(count_2, 2 * 2 * 4); // 2 on each side x 4 corners on a periodic face
        assert_eq!(count_3, 2 * (5 + 2)); // 2x sides of the periodic face

        println!("Number of edges with different tags: {count_2}");
        Ok(())
    }

    #[test]
    fn test_remesh_iso_2d_rot() -> Result<()> {
        let mut msh = test_mesh_2d_rot_sector(10, 10);
        let m = msh
            .verts()
            .map(|v| {
                let r = v.norm();
                let theta = v[1].atan2(v[0]);
                IsoMetric::from(0.6 * (1.2 + (4.0 * theta).cos()) * (0.1 + (r - 1.0) * (2.0 - r)))
            })
            .collect::<Vec<_>>();

        let geom = AnnularSectorGeometry2d;
        let max_dist = geom.max_distance(&msh);
        assert_delta!(max_dist, 0.0, 0.01);
        let max_angle = geom.max_normal_angle_cos(&msh).acos().to_degrees();
        assert_delta!(max_angle, 0.0, 1e-6);

        let from = 2;
        let to = 4;
        let periodicity = Periodicity::<2>::rotation(from, to, [0.0, 0.0], 0.5 * PI);

        let n_layers = 2;
        let tol = 1e-12;
        let remesher = PeriodicRemesher::new(periodicity, n_layers, tol);
        let params = RemesherParams::default();
        let remeshed = remesher.remesh(&mut msh, &m, &geom, &params)?;

        periodicity.compute(&remeshed, 1e-12)?;
        Ok(())
    }

    #[test]
    fn test_remesh_iso_2d_rot_aniso() -> Result<()> {
        let mut msh = test_mesh_2d_rot_sector(10, 10);
        let m = msh
            .verts()
            .map(|v| {
                let theta = v[1].atan2(v[0]);
                let er = Vert2d::new(theta.cos(), theta.sin());
                let etheta = Vert2d::new(-theta.sin(), theta.cos());
                AnisoMetric2d::from_sizes(0.02 * er, 0.2 * etheta)
            })
            .collect::<Vec<_>>();

        let geom = AnnularSectorGeometry2d;
        let max_dist = geom.max_distance(&msh);
        assert_delta!(max_dist, 0.0, 0.01);
        let max_angle = geom.max_normal_angle_cos(&msh).acos().to_degrees();
        assert_delta!(max_angle, 0.0, 1e-6);

        let from = 2;
        let to = 4;
        let periodicity = Periodicity::<2>::rotation(from, to, [0.0, 0.0], 0.5 * PI);

        let n_layers = 2;
        let tol = 1e-12;
        let remesher = PeriodicRemesher::new(periodicity, n_layers, tol);
        let params = RemesherParams::default();
        let remeshed = remesher.remesh(&mut msh, &m, &geom, &params)?;

        periodicity.compute(&remeshed, 1e-12)?;
        Ok(())
    }

    #[test]
    fn test_periodicity_invalid_3d_rotation_axis() {
        let err = Periodicity::<3>::rotation(5, 6, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.5 * PI)
            .unwrap_err();
        assert!(err.to_string().contains("rotation axis must be non-zero"));
    }

    #[test]
    fn test_periodic_remesher_invalid_n_layers() {
        let mut msh: Mesh3d = box_mesh(1.0, 4, 1.0, 4, 1.0, 4);
        let periodicity = Periodicity::translation(5, 6, [1.0, 0.0, 0.0]);
        let m = msh
            .verts()
            .map(|_| IsoMetric::from(0.2))
            .collect::<Vec<_>>();
        let remesher = PeriodicRemesher::new(periodicity, 0, 1e-12);
        let geom = NoGeometry::<3>();
        let params = RemesherParams::default();
        let err = remesher.remesh(&mut msh, &m, &geom, &params).err().unwrap();
        assert!(err.to_string().contains("n_layers must be at least 1"));
    }

    #[test]
    fn test_remesh_aniso_3d_rot() -> Result<()> {
        // Extrude a 2D annular sector (theta in [pi/4, 3pi/4]) along z.
        let mut msh = test_mesh_3d_rot_sector(10, 10, 4);
        let from = 5; // x = 0 -> theta = 3pi/4
        let to = 6; // x = 2 -> theta = pi/4

        let m = msh
            .verts()
            .map(|v| {
                let theta = v[1].atan2(v[0]);
                let er = Vert3d::new(theta.cos(), theta.sin(), 0.0);
                let etheta = Vert3d::new(-theta.sin(), theta.cos(), 0.0);
                let ez = Vert3d::new(0.0, 0.0, 1.0);
                AnisoMetric3d::from_sizes(0.12 * er, 0.18 * etheta, 0.24 * ez)
            })
            .collect::<Vec<_>>();

        // Map theta = 3pi/4 onto theta = pi/4: -pi/2 rotation around z.
        let periodicity =
            Periodicity::<3>::rotation(from, to, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], -0.5 * PI)?;

        let remesher = PeriodicRemesher::new(periodicity, 2, 1e-12);
        let tmp = test_mesh_3d_rot_sector(2, 50, 2);
        let (mut bdy, _) = tmp.boundary::<BoundaryMesh3d>();
        bdy.fix()?;
        let mut geom = MeshedGeometry::new(&bdy)?;
        geom.set_topo_map(MeshTopology::new(&msh).topo());

        let params = RemesherParams::default();
        let remeshed = remesher.remesh(&mut msh, &m, &geom, &params)?;

        let map = periodicity.compute(&remeshed, 1e-10)?;
        assert_ne!(map.len(), 0);
        remeshed.check(&remeshed.all_faces())?;
        // The domain is an annular sector with r in [1, 2], theta in
        // [pi/4, 3pi/4] and z in [0, 1], whose exact volume is 3pi/4.
        assert_delta!(remeshed.vol(), 0.75 * PI, 1e-2);
        assert!(remeshed.n_verts() > 0);
        assert!(remeshed.etags().all(|t| t == 1));
        Ok(())
    }

    #[test]
    fn test_remesh_2d_rot_intersecting_boundaries() -> Result<()> {
        // Triangle (0,0), (1,0), (sqrt(2)/2, sqrt(2)/2) with 3 boundary tags.
        // The boundaries meeting at (0,0) are periodic by a 45-degree rotation.
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let verts = [[0.0, 0.0], [1.0, 0.0], [s2, s2]];
        let elems = [[0_u32, 1, 2]];
        let faces = [[0_u32, 1], [1, 2], [2, 0]];
        let ftags = [1_i16, 2, 3];
        let mut msh: Mesh2d = Mesh2d::from_slices(&verts, &elems, &[1_i16], &faces, &ftags);
        msh = msh.split().split().split();

        let periodicity = Periodicity::<2>::rotation(1, 3, [0.0, 0.0], 0.25 * PI);
        // Metric differs on the two periodic sides so remeshing must modify edges
        // across the periodic interface, including near the fixed intersection point.
        let m = msh
            .verts()
            .map(|v| IsoMetric::<2>::from(0.03 + 0.08 * v[0] + 0.02 * v[1]))
            .collect::<Vec<_>>();
        let map = periodicity.compute(&msh, 1e-12)?;
        assert!(map.iter().any(|&(i_from, i_to)| {
            i_from != i_to && (m[i_from].h() - m[i_to].h()).abs() > 1e-6
        }));

        let remesher = PeriodicRemesher::new(periodicity, 1, 1e-12);
        let geom = NoGeometry::<2>();
        let params = RemesherParams::default();

        let remeshed = remesher.remesh(&mut msh, &m, &geom, &params)?;
        periodicity.compute(&remeshed, 1e-10)?;
        assert_delta!(remeshed.vol(), 0.25 * 2.0_f64.sqrt(), 1e-6);
        Ok(())
    }

    #[test]
    fn test_remesh_3d_rot_intersecting_boundaries() -> Result<()> {
        let mut msh: Mesh3d = box_mesh(1.0, 4, 1.0, 4, 1.0, 4);
        // x = 0 and y = 0 share the edge (0, 0, z). The intersection is fixed by
        // this rotation, so periodic matching/remeshing is allowed.
        let periodicity =
            Periodicity::<3>::rotation(5, 3, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], -0.5 * PI).unwrap();
        let map = periodicity.compute(&msh, 1e-12)?;
        assert_ne!(map.len(), 0);

        let m = msh
            .verts()
            .map(|v| {
                let _z = v[2];
                AnisoMetric3d::from_sizes([0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.1])
            })
            .collect::<Vec<_>>();
        let remesher = PeriodicRemesher::new(periodicity, 1, 1e-12);
        let geom = NoGeometry::<3>();
        let params = RemesherParams::default();
        let remeshed = remesher.remesh(&mut msh, &m, &geom, &params)?;
        periodicity.compute(&remeshed, 1e-10)?;
        assert_delta!(remeshed.vol(), 1.0, 1e-6);

        let axis_verts = remeshed
            .verts()
            .filter(|v| v[0].abs() < 1e-10 && v[1].abs() < 1e-10)
            .count();
        assert!(
            axis_verts > 5,
            "axis vertices were not refined: {axis_verts}"
        );
        Ok(())
    }
}
