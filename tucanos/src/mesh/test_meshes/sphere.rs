use tmesh::{
    Vert2d, Vert3d,
    mesh::{
        BoundaryMesh3d, GenericMesh, Mesh, Mesh2d, Mesh3d, Prism, Simplex, Triangle, pri2tets,
        sphere_mesh,
    },
};

use crate::{Result, TopoTag};
use crate::{geometry::Geometry, mesh::Topology};
use std::iter::{once, repeat_n};

pub struct SphereGeometry;

impl Geometry<3> for SphereGeometry {
    fn check(&self, _topo: &Topology) -> Result<()> {
        Ok(())
    }

    fn project(&self, pt: &mut Vert3d, _tag: &TopoTag) -> f64 {
        let nrm = pt.norm();
        *pt /= nrm;
        nrm - 1.0
    }

    fn cos_angle(&self, pt: &Vert3d, n: &Vert3d, _tag: &TopoTag) -> f64 {
        n.dot(&pt.normalize()).clamp(-1.0, 1.0)
    }
}

pub struct ConcentricCircles;

impl Geometry<2> for ConcentricCircles {
    fn check(&self, _topo: &Topology) -> Result<()> {
        Ok(())
    }

    fn project(&self, pt: &mut Vert2d, tag: &TopoTag) -> f64 {
        assert_eq!(tag.0, 1);
        let nrm = pt.norm();
        *pt *= 1.0 / nrm;
        match tag.1 {
            1 => {
                *pt *= 0.5;
                (nrm - 0.5).abs()
            }
            2 => (nrm - 1.0).abs(),
            _ => unreachable!(),
        }
    }

    fn cos_angle(&self, pt: &Vert2d, n: &Vert2d, tag: &TopoTag) -> f64 {
        assert_eq!(tag.0, 1);
        let mut n_ref = pt.normalize();
        match tag.1 {
            1 => {
                n_ref *= -1.0;
            }
            2 => {}
            _ => unreachable!(),
        }
        n.dot(&n_ref).clamp(-1.0, 1.0)
    }
}

#[must_use]
pub fn concentric_circles_mesh(nr: usize) -> Mesh2d {
    assert!(nr >= 2);
    let dr = 0.5 / (nr as f64 - 1.0);
    let mut verts = Vec::new();
    for i in 0..nr {
        let r = 0.5 + (i as f64) * dr;
        verts.push([r, 0.0]);
        verts.push([0.0, r]);
        verts.push([-r, 0.0]);
        verts.push([0.0, -r]);
    }

    let idx = |i: usize, j: usize| (4 * i + j) as u32;
    let mut elems = Vec::new();
    let mut etags = Vec::new();
    for i in 0..nr - 1 {
        for (j0, j1) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
            elems.push([idx(i, j0), idx(i + 1, j0), idx(i, j1)]);
            etags.push(1);
            elems.push([idx(i, j1), idx(i + 1, j0), idx(i + 1, j1)]);
            etags.push(1);
        }
    }

    let mut faces = Vec::new();
    let mut ftags = Vec::new();
    for (j0, j1) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
        faces.push([idx(0, j0), idx(0, j1)]);
        ftags.push(1);
        faces.push([idx(nr - 1, j0), idx(nr - 1, j1)]);
        ftags.push(2);
    }

    GenericMesh::from_slices(&verts, &elems, &etags, &faces, &ftags)
}

pub struct ConcentricSpheres;

impl Geometry<3> for ConcentricSpheres {
    fn check(&self, _topo: &Topology) -> Result<()> {
        Ok(())
    }

    fn project(&self, pt: &mut Vert3d, tag: &TopoTag) -> f64 {
        assert_eq!(tag.0, 2);
        let nrm = pt.norm();
        *pt *= 1.0 / nrm;
        match tag.1 {
            1 => {
                *pt *= 0.5;
                (nrm - 0.5).abs()
            }
            2 => (nrm - 1.0).abs(),
            _ => unreachable!(),
        }
    }

    fn cos_angle(&self, pt: &Vert3d, n: &Vert3d, tag: &TopoTag) -> f64 {
        assert_eq!(tag.0, 2);
        let mut n_ref = pt.normalize();
        match tag.1 {
            1 => {
                n_ref *= -1.0;
            }
            2 => {}
            _ => unreachable!(),
        }
        n.dot(&n_ref).clamp(-1.0, 1.0)
    }
}

#[must_use]
pub fn concentric_spheres_mesh(n: usize) -> BoundaryMesh3d {
    let surf: BoundaryMesh3d = sphere_mesh(1.0, n);
    let n_verts = surf.n_verts();

    let mut res = BoundaryMesh3d::empty();

    // Inner sphere (tag 1): normals must point toward the center.
    for v in surf.verts() {
        res.add_verts(once(0.5 * v));
    }
    for mut f in surf.elems() {
        f.invert();
        res.add_elems_and_tags(once((f, 1)));
    }

    // Outer sphere (tag 2): keep outward orientation.
    for v in surf.verts() {
        res.add_verts(once(v));
    }
    for f in surf.elems() {
        res.add_elems_and_tags(once((
            Triangle::new(f.get(0) + n_verts, f.get(1) + n_verts, f.get(2) + n_verts),
            2,
        )));
    }

    res.fix().unwrap();
    res
}

#[must_use]
pub fn concentric_spheres_volume_mesh(nr: usize, n: usize) -> Mesh3d {
    assert!(nr >= 2);
    let dr = 0.5 / (nr as f64 - 1.0);

    let surf: BoundaryMesh3d = sphere_mesh(1.0, n);
    let n_verts = surf.n_verts();

    let mut res = GenericMesh::empty();

    for v in surf.verts() {
        let nrm = v.norm();
        res.add_verts(once(0.5 / nrm * v));
    }

    for i in 0..nr - 1 {
        let offset = i * n_verts;
        for v in surf.verts() {
            let nrm = v.norm();
            res.add_verts(once((0.5 + (i as f64 + 1.0) * dr / nrm) * v));
        }
        for f in surf.elems() {
            let pri = Prism::new(
                f.get(0) + offset,
                f.get(1) + offset,
                f.get(2) + offset,
                f.get(0) + offset + n_verts,
                f.get(1) + offset + n_verts,
                f.get(2) + offset + n_verts,
            );
            let tets = pri2tets(&pri);
            res.add_elems(tets.iter().copied(), repeat_n(1, 3));
        }
    }

    for mut f in surf.elems() {
        f.invert();
        res.add_faces(once(Triangle::new(f.get(0), f.get(1), f.get(2))), once(1));
        f.invert();
        let offset = (nr - 1) * n_verts;
        res.add_faces(
            once(Triangle::new(
                f.get(0) + offset,
                f.get(1) + offset,
                f.get(2) + offset,
            )),
            once(2),
        );
    }

    res
}
