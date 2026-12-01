use std::cmp::Ordering;

use super::Remesher;
use crate::{
    Result, TopoTag,
    geometry::Geometry,
    metric::Metric,
    remesher::{
        cavity::{Cavity, CavityCheckStatus, FilledCavity, FilledCavityType},
        stats::{CollapseStats, StepStats},
    },
};
use log::{debug, info, trace};
use tmesh::{
    mesh::{Edge, Simplex},
    trace_if,
};

#[derive(Clone, Debug)]
pub struct CollapseParams {
    // Length below which collapse is applied
    pub l: f64,
    /// Max. number of loops through the mesh edges during the collapse step
    pub max_iter: u32,
    /// Constraint the length of the newly created edges to be < collapse_max_l_rel * max(l) during collapse
    pub max_l_rel: f64,
    /// Constraint the length of the newly created edges to be < collapse_max_l_abs during collapse
    pub max_l_abs: f64,
    /// Constraint the quality of the newly created elements to be > collapse_min_q_rel * min(q) during collapse
    pub min_q_rel: f64,
    /// Constraint the quality of the newly created elements to be > collapse_min_q_abs during collapse
    pub min_q_abs: f64,
    /// Min. cosine of the angle between the normals of the new faces and the geometry
    pub max_angle_cos: f64,
}

impl Default for CollapseParams {
    fn default() -> Self {
        Self {
            l: 0.5_f64.sqrt(),
            max_iter: 1,
            max_l_rel: 1.0,
            max_l_abs: 1.5 * f64::sqrt(2.0),
            min_q_rel: 1.0,
            min_q_abs: 0.5,
            max_angle_cos: libm::cos(25.0_f64.to_radians()),
        }
    }
}

impl<const D: usize, C: Simplex, M: Metric<D>> Remesher<D, C, M> {
    fn sort_edges_collapse(&self) -> Vec<(Edge<usize>, TopoTag, f64)> {
        let func = |e: Edge<usize>| {
            let p0 = self.verts.get(&e.get(0)).unwrap();
            let p1 = self.verts.get(&e.get(1)).unwrap();
            (
                e,
                self.edge_tag(&e),
                M::edge_length(&p0.vx, &p0.m, &p1.vx, &p1.m),
            )
        };
        let mut edges: Vec<_> = self.edges.keys().copied().map(func).collect();

        edges.sort_by(|(_, t0, l0), (_, t1, l1)| match t0.0.cmp(&t1.0) {
            Ordering::Less => Ordering::Less,
            Ordering::Equal => l0.partial_cmp(l1).unwrap(),
            Ordering::Greater => Ordering::Greater,
        });
        edges
    }

    fn perform_collapse(
        &mut self,
        cavity: &Cavity<D, C, M>,
        filled_cavity: &FilledCavity<D, C, M>,
        i0: usize,
        i1: usize,
    ) -> Result<()> {
        for i in &cavity.global_elem_ids {
            self.remove_elem(*i)?;
        }

        self.remove_vertex(i0)?;

        for (f, t) in filled_cavity.faces() {
            let f = cavity.global_elem(&f);
            assert!(!f.contains(i1));
            self.insert_elem(C::from_vertex_and_face(i1, &f), t)?;
        }
        for (f, _) in cavity.global_tagged_faces() {
            self.remove_tagged_face(f)?;
        }
        for (b, t) in filled_cavity.tagged_faces_boundary_global() {
            assert!(!b.contains(i1));
            self.add_tagged_face(C::FACE::from_vertex_and_face(i1, &b), t)?;
        }
        Ok(())
    }
    /// Loop over the edges and collapse them if
    /// - their length is smaller that `params.l`
    /// - no edge larger than
    ///   max(params.max_l_abs, params.max_l_rel * max(l))
    ///   is created
    /// - no new boundary face is created if the cosine between its normal and the
    ///   geometry normal at the face center is < `params.max_angle_cos`
    /// - no element with a quality lower than
    ///   min(params.min_q_abs, params.min_q_rel * min(q))
    ///   is created
    ///
    /// where max(l) and min(q) are the max edge length and min quality in the
    /// cavity of the collapsed edge
    pub fn collapse<G: Geometry<D>>(
        &mut self,
        params: &CollapseParams,
        geom: &G,
        debug: bool,
    ) -> Result<u32> {
        debug!("Collapse elements");

        let l_max = params.max_l_abs;
        debug!("max. allowed length: {l_max:.2e}");
        let q_min = params.min_q_abs;
        debug!("min. allowed quality: {q_min:.2e}");

        let mut n_iter = 0;
        let mut cavity = Cavity::default();
        let max_angle_cos = params.max_angle_cos;
        loop {
            n_iter += 1;

            let edges = self.sort_edges_collapse();

            let mut n_collapses = 0;
            let mut n_fails = 0;
            for (edg, _, length) in edges {
                let dbg = self.debug_edge(edg);

                let mut i0 = edg.get(0);
                let mut i1 = edg.get(1);
                if !self.verts.contains_key(&i0) {
                    trace_if!(dbg, "Cannot collapse: vertex deleted");
                    continue;
                }
                if !self.verts.contains_key(&i1) {
                    trace_if!(dbg, "Cannot collapse: vertex deleted");
                    continue;
                }
                // recompute the tag as it may have changed
                let tag = self.edge_tag(&edg);
                // assert_eq!(tag, tag2);
                if length < params.l && tag.1 >= 0 {
                    trace_if!(dbg, "Try to collapse edgs {edg:?}, tag = {tag:?}");

                    let mut topo_0 = self.verts.get(&i0).unwrap().tag;
                    let mut topo_1 = self.verts.get(&i1).unwrap().tag;
                    trace_if!(dbg, "topo_0 = {topo_0:?}, topo_1 = {topo_1:?}");
                    // Cannot collapse vertices with entity dim 0
                    if topo_0.0 == 0 && topo_1.0 == 0 {
                        continue;
                    }

                    if topo_0.0 != tag.0 || topo_0.1 != tag.1 {
                        if topo_1.0 == tag.0 && topo_1.1 == tag.1 {
                            trace_if!(dbg, "Swap vertices");
                            std::mem::swap(&mut i1, &mut i0);
                            std::mem::swap(&mut topo_1, &mut topo_0);
                        } else {
                            trace_if!(dbg, "Cannot collapse, incompatible geometry");
                            continue;
                        }
                    }
                    cavity.init_from_vertex(i0, self);
                    let local_i1 = cavity.get_local_index(i1).unwrap();

                    // too difficult otherwise!
                    if !cavity.tagged_faces.is_empty()
                        && !cavity.tagged_faces().any(|(f, _)| f.contains(local_i1))
                    {
                        continue;
                    }

                    let ftype = FilledCavityType::ExistingVertex(local_i1);
                    let filled_cavity = FilledCavity::new(&cavity, ftype);

                    if !filled_cavity.check_topo(self) {
                        trace_if!(dbg, "Cannot collapse, would create an invalid topo");
                        continue;
                    }

                    if !filled_cavity.check_normals(&self.topo, geom, max_angle_cos) {
                        trace_if!(
                            dbg,
                            "Cannot collapse, would create a non smooth surface on tag {tag:?}"
                        );
                        continue;
                    }

                    // proposition 1?
                    // lower the min quality threshold if the min quality in the cavity increases
                    let q_min = q_min.min(params.min_q_rel * cavity.q_min);
                    let l_max = if params.max_l_rel > 0. {
                        l_max.max(params.max_l_rel * cavity.min_max_edge_len().1)
                    } else {
                        l_max
                    };
                    let status = filled_cavity.check(0.0, l_max, q_min);
                    if let CavityCheckStatus::Ok(_) = status {
                        trace_if!(dbg, "Collapse edge");
                        self.perform_collapse(&cavity, &filled_cavity, i0, i1)?;
                        n_collapses += 1;
                    } else {
                        trace_if!(dbg, "Cannot collapse, status = {status:?}");
                        n_fails += 1;
                    }
                }
            }

            debug!("Iteration {n_iter}: {n_collapses} edges collapsed, {n_fails} fails");
            self.stats.push(StepStats::Collapse(CollapseStats::new(
                n_collapses,
                n_fails,
                self,
            )));
            if n_collapses == 0 || n_iter == params.max_iter {
                if debug {
                    self.check().unwrap();
                }
                return Ok(n_iter);
            }
        }
    }
}
