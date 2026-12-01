use super::Remesher;
use crate::{
    Result,
    geometry::Geometry,
    metric::Metric,
    remesher::{
        cavity::{Cavity, CavityCheckStatus, FilledCavity, FilledCavityType, Seed},
        stats::{StepStats, SwapStats},
    },
};
use log::{debug, info, trace};
use tmesh::{
    mesh::{Edge, GSimplex, Simplex},
    trace_if,
};

enum TrySwapResult {
    QualitySufficient,
    FixedEdge,
    CouldNotSwap,
    CouldSwap(usize, f64),
    BoundaryElement,
}

#[derive(Clone, Debug)]
pub struct SwapParams {
    /// Quality below which swap is applied
    pub q: f64,
    /// Max. number of loops through the mesh edges during the swap step
    pub max_iter: u32,
    /// Constraint the length of the newly created edges to be < swap_max_l_rel * max(l) during swap
    pub max_l_rel: f64,
    /// Constraint the length of the newly created edges to be < swap_max_l_abs during swap
    pub max_l_abs: f64,
    /// Constraint the length of the newly created edges to be > swap_min_l_rel * min(l) during swap
    pub min_l_rel: f64,
    /// Constraint the length of the newly created edges to be > swap_min_l_abs during swap
    pub min_l_abs: f64,
    /// Max angle between the normals of the new faces and the geometry (in degrees)
    pub max_angle: f64,
    /// Use an alternative algorithm where edges are ordered
    ///
    /// In this case `q` and `max_iter` are ignored
    pub ordered: bool,
    /// Stops the `ordered` algorithm once this improvement factor is reached.
    pub min_improvement_factor: f64,
}

impl Default for SwapParams {
    fn default() -> Self {
        Self {
            q: 0.8,
            max_iter: 2,
            max_l_rel: 1.5,
            max_l_abs: 1.5 * f64::sqrt(2.0),
            min_l_rel: 0.75,
            min_l_abs: 0.75 / f64::sqrt(2.0),
            max_angle: 25.0,
            ordered: false,
            min_improvement_factor: 1.05, // Default to 5%
        }
    }
}

struct SwapContext<'a, const D: usize, C: Simplex, M: Metric<D>, G: Geometry<D>> {
    remesher: &'a Remesher<D, C, M>,
    cavity: &'a Cavity<D, C, M>,
    geom: &'a G,
    l_min: f64,
    l_max: f64,
    min_cosine: f64,
    edge_tag: crate::TopoTag,
    dbg: bool,
}

impl<const D: usize, C: Simplex, M: Metric<D>, G: Geometry<D>> SwapContext<'_, D, C, M, G> {
    fn evaluate_vertex(&self, n: usize, q_ref: f64) -> Option<f64> {
        let dbg = self.dbg;
        // Check topological compatibility with the target edge
        if self
            .remesher
            .topo
            .parent(self.edge_tag, self.cavity.tags[n])
            != Some(self.edge_tag)
        {
            trace_if!(dbg, "Cannot swap, incompatible geometry");
            return None;
        }

        // too difficult otherwise!
        if !self.cavity.tagged_faces.is_empty() {
            assert_eq!(self.cavity.tagged_faces.len(), 2);
            if !self.cavity.tagged_faces().any(|(f, _)| f.contains(n)) {
                return None;
            }
        }

        let filled_cavity = FilledCavity::new(self.cavity, FilledCavityType::ExistingVertex(n));
        if filled_cavity.is_same() {
            return None;
        }

        if !filled_cavity.check_topo(self.remesher) {
            trace_if!(dbg, "Cannot swap, would create an invalid topo");
            return None;
        }

        if !filled_cavity.check_normals(&self.remesher.topo, self.geom, self.min_cosine) {
            trace_if!(dbg, "Cannot swap, would create a non smooth surface");
            return None;
        }

        let (l_min, l_max) = (self.l_min, self.l_max);
        let status = filled_cavity.check(l_min, l_max, q_ref);
        trace_if!(
            dbg,
            "status = {status:?}, l_min = {l_min:.2e}, l_max = {l_max:.2e}, q_min = {q_ref:.2e}"
        );
        // TODO: concider also the LowQuality case because it may improve valencve
        if let CavityCheckStatus::Ok(min_quality) = status {
            trace_if!(self.dbg, "Can swap from {n}: {min_quality} > {q_ref}");
            Some(min_quality)
        } else {
            None
        }
    }
}

impl<const D: usize, C: Simplex, M: Metric<D>> Remesher<D, C, M> {
    fn perform_swap(
        &mut self,
        cavity: &Cavity<D, C, M>,
        vx: usize,
        edg: &Edge<usize>,
    ) -> Result<()> {
        let ftype = FilledCavityType::ExistingVertex(vx);
        let filled_cavity = FilledCavity::new(cavity, ftype);
        for e in &cavity.global_elem_ids {
            self.remove_elem(*e)?;
        }
        let global_vx = cavity.local2global[vx];
        for (f, t) in filled_cavity.faces() {
            let f = cavity.global_elem(&f);
            assert!(!f.contains(global_vx));
            assert!(!f.contains_edge(edg));
            let e = C::from_vertex_and_face(global_vx, &f);
            self.insert_elem(e, t)?;
        }
        for (f, _) in cavity.global_tagged_faces() {
            self.remove_tagged_face(f)?;
        }
        for (b, t) in filled_cavity.tagged_faces_boundary_global() {
            self.add_tagged_face(C::FACE::from_vertex_and_face(global_vx, &b), t)?;
        }
        Ok(())
    }

    /// Identifies the optimal vertex to use for an edge swap operation.
    ///
    /// A vertex is selected if swapping to it improves element quality and satisfies
    /// geometric constraints. Specifically:
    /// * The current cavity quality must be below `params.q` (unless `params.ordered`).
    /// * The new edge length must be within [`l_min`, `l_max`].
    /// * Topology and boundary constraints must be respected.
    fn find_swap_vertex<G: Geometry<D>>(
        &self,
        edg: Edge<usize>,
        params: &SwapParams,
        cavity: &Cavity<D, C, M>,
        geom: &G,
    ) -> TrySwapResult {
        let min_cosine = libm::cos(params.max_angle.to_radians());
        let dbg = self.debug_edge(edg);

        trace_if!(dbg, "Try to swap edge {edg:?}");
        if C::DIM == 2 {
            assert!(
                cavity.n_elems() <= 2,
                "Cavity for edge {edg:?} has {} elements",
                cavity.n_elems()
            );
        }

        if cavity.global_elem_ids.len() == 1 {
            trace_if!(dbg, "Cannot swap, only one adjacent cell");
            return TrySwapResult::BoundaryElement;
        }

        if !params.ordered && cavity.q_min > params.q {
            trace_if!(
                dbg,
                "No need to swap, quality sufficient ({:.2})",
                cavity.q_min
            );
            return TrySwapResult::QualitySufficient;
        }

        let (l_min, l_max) = if params.min_l_rel < f64::INFINITY || params.max_l_rel > 0. {
            let (mn, mx) = cavity.min_max_edge_len();
            trace_if!(dbg, "min. / max. cavity edge length = {mn:.2}, {mx:.2}");
            (
                params.min_l_abs.min(params.min_l_rel * mn),
                params.max_l_abs.max(params.max_l_rel * mx),
            )
        } else {
            (params.min_l_abs, params.max_l_abs)
        };

        trace_if!(
            dbg,
            "min. / max. allowed edge length = {l_min:.2}, {l_max:.2}"
        );

        let Seed::Edge(local_edg) = cavity.seed else {
            unreachable!()
        };
        let local_i0 = local_edg.get(0);
        let local_i1 = local_edg.get(1);
        let mut q_ref = cavity.q_min;

        let mut vx = None;

        let edge_tag = match (C::DIM, &cavity.etags[..]) {
            // For triangle meshes, an edge with two identical tags is never
            // a boundary edge whatever his vertices tags are if the two
            // adjacent faces have the same tag.
            (2, [t1, t2]) if t1 == t2 => (2, *t1),
            _ => self.edge_tag(&edg),
        };
        trace_if!(dbg, "Edge tag: {edge_tag:?}");

        // tag < 0 on fixed boundaries
        if edge_tag.1 < 0 {
            trace_if!(dbg, "Cannot swap: fixed edge");
            return TrySwapResult::FixedEdge;
        }

        if edge_tag.0 == 1 {
            trace_if!(dbg, "Cannot swap: tag");
            return TrySwapResult::CouldNotSwap;
        }
        let ctx = SwapContext {
            remesher: self,
            cavity,
            geom,
            l_min,
            l_max,
            min_cosine,
            edge_tag,
            dbg,
        };
        for n in 0..cavity.n_verts() {
            if n == local_i0 || n == local_i1 {
                continue;
            }

            if let Some(min_quality) = ctx.evaluate_vertex(n, q_ref) {
                q_ref = min_quality;
                vx = Some(n);
            }
        }
        vx.map_or(TrySwapResult::CouldNotSwap, |vx| {
            TrySwapResult::CouldSwap(vx, q_ref)
        })
    }

    // In 3D, remove tetrahedra with two tagged faces on the same boundary tag if
    // the other two represent the geometry better
    pub(super) fn remove_boundary_element<G: Geometry<D>>(
        &mut self,
        cavity: &Cavity<D, C, M>,
        geom: &G,
    ) -> Result<bool> {
        if C::DIM == 3
            && cavity.tagged_faces.len() == 2
            && cavity.tagged_faces[0].1 == cavity.tagged_faces[1].1
            && cavity.tagged_faces[0].1 > 0
        {
            let f0 = &cavity.tagged_faces[0].0;
            let f1 = &cavity.tagged_faces[1].0;
            assert_eq!(cavity.faces.len(), 2);
            let mut f2 = cavity.faces[0].0;
            f2.invert();
            let mut f3 = cavity.faces[1].0;
            f3.invert();

            let tag = cavity.tagged_faces[0].1;

            let [a0, a1, a2, a3] = [f0, f1, &f2, &f3].map(|f| {
                let gf = cavity.gface(f);
                let c = gf.center();
                let n = gf.normal(None).normalize();
                geom.cos_angle(&c, &n, &(2, tag))
            });

            if a0.min(a1) < a2.min(a3) {
                let [f0, f1, f2, f3] = [f0, f1, &f2, &f3].map(|f| cavity.global_elem(f).sorted());
                // Check if f2 or f3 are already tagged, in which case we cannot remove the element
                if self.face_tag(&f2.sorted()).is_some() || self.face_tag(&f3.sorted()).is_some() {
                    return Ok(false);
                }
                self.remove_tagged_face(f0)?;
                self.remove_tagged_face(f1)?;
                self.add_tagged_face(f2, tag)?;
                self.add_tagged_face(f3, tag)?;
                self.remove_elem(cavity.global_elem_ids[0])?;
                return Ok(true);
            }
            return Ok(false);
        }

        Ok(false)
    }

    /// Loop over the edges and perform edge swaps if
    /// - the quality of an adjacent element is < `q_target`
    /// - no edge smaller than
    ///   min(1/sqrt(2), max(params.swap_min_l_abs, params.cswap_min_l_rel * min(l)))
    /// - no edge larger than
    ///   max(sqrt(2), min(params.swap_max_l_abs, params.swap_max_l_rel * max(l)))
    /// - no new boundary face is created if its normal forms an angle > than
    ///   params.max_angle with the normal of the geometry at the face center
    /// - the edge swap increases the minimum quality of the adjacent elements
    ///
    /// where min(l) and max(l) as the min/max edge length over the entire mesh
    pub fn swap<G: Geometry<D>>(
        &mut self,
        params: &SwapParams,
        geom: &G,
        debug: bool,
    ) -> Result<u32> {
        if params.ordered {
            ordered::Swapper::default().swap(self, params, geom)?;
            if debug {
                self.check().unwrap();
            }
            return Ok(1);
        }
        debug!("Swap edges: target quality = {}", params.q);

        let mut n_iter = 0;
        let mut cavity = Cavity::default();
        loop {
            n_iter += 1;
            let mut edges = Vec::with_capacity(self.edges.len());
            edges.extend(self.edges.keys().copied());

            let mut n_swaps = 0;
            let mut n_fails = 0;
            let mut n_ok = 0;
            let mut n_removed = 0;
            for edg in edges {
                cavity.init_from_edge(edg, self);
                match self.find_swap_vertex(edg, params, &cavity, geom) {
                    TrySwapResult::CouldNotSwap => n_fails += 1,
                    TrySwapResult::CouldSwap(vx, _) => {
                        trace_if!(self.debug_edge(edg), "Swap from {vx}");
                        self.perform_swap(&cavity, vx, &edg)?;
                        n_swaps += 1;
                    }
                    TrySwapResult::BoundaryElement => {
                        if self.remove_boundary_element(&cavity, geom)? {
                            n_removed += 1;
                        } else {
                            n_ok += 1;
                        }
                    }
                    _ => n_ok += 1,
                }
            }

            debug!(
                "Iteration {n_iter}: {n_swaps} edges swapped ({n_fails} failed, {n_ok} OK, {n_removed} boundary elements removed)"
            );
            self.stats
                .push(StepStats::Swap(SwapStats::new(n_swaps, n_fails, self)));
            if n_swaps == 0 || n_iter == params.max_iter {
                if debug {
                    self.check().unwrap();
                }
                return Ok(n_iter);
            }
        }
    }
}

mod ordered {
    use crate::{
        geometry::Geometry,
        metric::Metric,
        remesher::{
            Remesher, SwapParams,
            cavity::Cavity,
            orderedhashmap,
            stats::{StepStats, SwapStats},
            swap::TrySwapResult,
        },
    };
    use tmesh::mesh::{Edge, Idx, Simplex};

    #[expect(dead_code)]
    trait IdealValence {
        /// The ideal number of incident edges around a vertex
        fn ideal_valence() -> f64;
    }

    impl<T: Idx> IdealValence for tmesh::mesh::Tetrahedron<T> {
        fn ideal_valence() -> f64 {
            let solid_angle = (23. / 27_f64).acos();
            (4. * std::f64::consts::PI) / solid_angle / 2. + 2.
        }
    }

    impl<T: Idx> IdealValence for tmesh::mesh::Triangle<T> {
        fn ideal_valence() -> f64 {
            6.
        }
    }

    #[derive(Default)]
    pub struct Swapper<const D: usize, C: Simplex, M: Metric<D>> {
        /// An OrderedHashMap where the ordered keys are the improvement factor of the quality
        /// when swapping, the hash keys are edges, and the values are the vertices to swap to.
        map: orderedhashmap::OrderedHashMap<orderedhashmap::OrdF64, Edge<usize>, usize>,
        cavity: Cavity<D, C, M>,
        cavity_edges: Vec<Edge<usize>>,
        num_swaps: usize,
        num_fails: usize,
    }

    impl<const D: usize, C: Simplex, M: Metric<D>> Swapper<D, C, M> {
        /// Collect the cavity edges (excluding the seed edge)
        fn collect_cavity_edges(&mut self) {
            self.cavity_edges.clear();
            for f in &self.cavity.faces {
                for edge in f.0.edges() {
                    self.cavity_edges.push(edge.sorted());
                }
            }
            self.cavity_edges.sort_unstable();
            self.cavity_edges.dedup();
            for e in &mut self.cavity_edges {
                *e = self.cavity.global_elem(e);
            }
        }

        /// Returns the target vertex and quality improvement ratio if the edge can be swapped.
        fn new_proposal<G: Geometry<D>>(
            &mut self,
            edge: Edge<usize>,
            remesher: &Remesher<D, C, M>,
            params: &SwapParams,
            geom: &G,
        ) -> Option<(f64, usize)> {
            self.cavity.init_from_edge(edge, remesher);
            let quality_before = self.cavity.q_min;
            // TODO: add valence check. -1 for edge.get(0) and 1
            // +1 for all other vertice so of the cavity
            // alpha * q_after / q_before + beta * sum(abs(vi_after-vopt)) / sum(abs(vi_before-vopt))
            match remesher.find_swap_vertex(edge, params, &self.cavity, geom) {
                TrySwapResult::CouldNotSwap => {
                    self.num_fails += 1;
                    None
                }
                TrySwapResult::CouldSwap(vertex, quality_after) => {
                    Some((quality_after / quality_before, vertex))
                }
                _ => None,
            }
        }

        pub fn swap<G: Geometry<D>>(
            mut self,
            remesher: &mut Remesher<D, C, M>,
            params: &SwapParams,
            geom: &G,
        ) -> crate::Result<()> {
            for &edge in remesher.edges.keys() {
                if let Some((improvement_factor, vertex)) =
                    self.new_proposal(edge, remesher, params, geom)
                {
                    self.map.insert(edge.sorted(), improvement_factor, vertex);
                }
            }
            while let Some((edge, vertex, improvement_factor)) = self.map.pop_last::<f64>() {
                if improvement_factor < params.min_improvement_factor {
                    break;
                }
                self.cavity.init_from_edge(edge, remesher);
                remesher.perform_swap(&self.cavity, vertex, &edge)?;
                self.num_swaps += 1;
                self.collect_cavity_edges();
                let cavity_edges = std::mem::take(&mut self.cavity_edges);
                for &edge in &cavity_edges {
                    let sw = self.new_proposal(edge, remesher, params, geom);
                    self.map.update(edge.sorted(), sw);
                }
                self.cavity_edges = cavity_edges;
            }
            remesher.stats.push(StepStats::Swap(SwapStats::new(
                self.num_swaps,
                self.num_fails,
                remesher,
            )));
            Ok(())
        }
    }
}
