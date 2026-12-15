use tmesh::{
    Vert2d, Vert3d,
    mesh::{GenericMesh, Mesh2d, Mesh3d},
};

use crate::{Dim, Error, Result, TopoTag};
use crate::{geometry::Geometry, mesh::Topology};

/// Build a 2d mesh of a square with 2 triangles tagged differently
/// WARNING: the mesh tags are not valid as the diagonal (0, 2) is between
/// two different element tags not is not tagged
#[must_use]
pub fn test_mesh_2d() -> Mesh2d {
    let coords = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let elems = [[0, 1, 2], [0, 2, 3]];
    let etags = [1, 2];
    let faces = [[0, 1], [1, 2], [2, 3], [3, 0]];
    let ftags = [1, 2, 3, 4];

    GenericMesh::from_slices(&coords, &elems, &etags, &faces, &ftags)
}

/// Build a 2d mesh of a square with 2 triangles tagged differently
/// Boundaries are not defined
#[must_use]
pub fn test_mesh_2d_nobdy() -> Mesh2d {
    let coords = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let elems = [[0, 1, 2], [0, 2, 3]];
    let etags = [1, 2];
    let faces: [[u32; 2]; 0] = [];
    let ftags: [crate::Tag; 0] = [];

    GenericMesh::from_slices(&coords, &elems, &etags, &faces, &ftags)
}

/// Build a 2d mesh with 2 flat triangles with the same tag
#[must_use]
pub fn test_mesh_2d_two_tris() -> Mesh2d {
    let coords = [[0.0, 0.0], [1.0, 0.5], [0.0, 1.0], [-1.0, 0.5]];
    let elems = [[0, 1, 3], [3, 1, 2]];
    let etags = [1, 1];
    let faces = [[0, 1], [1, 2], [2, 3], [3, 0]];
    let ftags = [1, 1, 2, 2];

    GenericMesh::from_slices(&coords, &elems, &etags, &faces, &ftags)
}

/// Gaussian size field in 2d
#[must_use]
pub fn h_2d(p: &Vert2d) -> f64 {
    let x = p[0];
    let y = p[1];
    let hmin = 0.001;
    let hmax = 0.3;
    let sigma: f64 = 0.25;
    hmin + (hmax - hmin)
        * (1.0 - libm::exp(-((x - 0.5).powi(2) + (y - 0.35).powi(2)) / sigma.powi(2)))
}

/// Build a 2d mesh with 2 triangles corresponding to the geometry `GeomHalfCircle2d`
#[must_use]
pub fn test_mesh_moon_2d() -> Mesh2d {
    let coords = [[-1.0, 0.0], [0.0, 0.5], [1.0, 0.0], [0.0, 1.0]];
    let elems = [[0, 1, 3], [1, 2, 3]];
    let etags = [1, 1];
    let faces = [[0, 1], [1, 2], [2, 3], [3, 0]];
    let ftags = [1, 1, 2, 2];

    GenericMesh::from_slices(&coords, &elems, &etags, &faces, &ftags)
}

/// Analytical geometry of a 2d domain bounded by two circle arcs
pub struct GeomHalfCircle2d();

impl Geometry<2> for GeomHalfCircle2d {
    fn check(&self, topo: &Topology) -> Result<()> {
        let ntags = [1, 2, 1];
        let tags: [TopoTag; 4] = [(2, 1), (1, 1), (1, 2), (0, 1)];

        for (dim, n) in ntags.iter().enumerate() {
            if *n != topo.ntags(dim as Dim) {
                return Err(Error::from(&format!("Invalid # of tags for dim {dim}")));
            }
        }
        for tag in tags {
            if topo.get(tag).is_none() {
                return Err(Error::from(&format!("Tag {tag:?} not found in topo")));
            }
        }
        Ok(())
    }

    fn project(&self, pt: &mut Vert2d, tag: &TopoTag) -> f64 {
        assert!(tag.0 < 2);
        let p: Vert2d = *pt;
        match *tag {
            (1, 1) => {
                let p = Vert2d::new(0.0, -0.75);
                let r = (*pt - p).norm();
                (*pt) = p + 1.25 * (*pt - p) / r;
            }
            (1, 2) => {
                let r = pt.norm();
                (*pt) *= 1. / r;
            }
            (0, 1) => {
                pt[0] = if pt[0] < 0. { -1. } else { 1. };
                pt[1] = 0.;
            }
            _ => unreachable!(),
        }
        (*pt - p).norm()
    }

    fn cos_angle(&self, _pt: &Vert2d, _n: &Vert2d, _tag: &TopoTag) -> f64 {
        1.
    }
}

/// Build a 3d mesh with 1 single tetrahedron
#[must_use]
pub fn test_mesh_3d_single_tet() -> Mesh3d {
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let elems = [[0u32, 1, 2, 3]];
    let etags = [1];
    let faces = [[0u32, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let ftags = [1, 2, 3, 4];

    GenericMesh::from_slices(&coords, &elems, &etags, &faces, &ftags)
}

/// Build a 3d mesh with two flat tetrahedra
#[must_use]
pub fn test_mesh_3d_two_tets() -> Mesh3d {
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.1, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, -0.1, 0.0],
    ];
    let elems = [[0, 1, 2, 3], [0, 4, 1, 3]];
    let etags = [1, 1];
    let faces = [
        [0, 1, 2],
        [1, 2, 3],
        [2, 0, 3],
        [0, 4, 1],
        [4, 1, 3],
        [0, 4, 3],
    ];
    let ftags = [1, 2, 3, 1, 2, 3];

    GenericMesh::from_slices(&coords, &elems, &etags, &faces, &ftags)
}

/// Build a 3d mesh of a cube with 5 tetrahedra
#[must_use]
pub fn test_mesh_3d() -> Mesh3d {
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let elems = [
        [0, 1, 2, 5],
        [0, 2, 7, 5],
        [0, 2, 3, 7],
        [0, 5, 7, 4],
        [2, 7, 5, 6],
    ];
    let etags = [1, 1, 1, 1, 1];
    let faces = [
        [0, 2, 1],
        [0, 3, 2],
        [5, 6, 7],
        [5, 7, 4],
        [0, 1, 5],
        [0, 5, 4],
        [2, 7, 6],
        [2, 3, 7],
        [1, 2, 5],
        [2, 6, 5],
        [0, 7, 3],
        [0, 4, 7],
    ];
    let ftags = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6];

    GenericMesh::from_slices(&coords, &elems, &etags, &faces, &ftags)
}

/// Gaussian size field in 3d
#[must_use]
pub fn h_3d(p: &Vert3d) -> f64 {
    let x = p[0];
    let y = p[1];
    let z = p[2];
    let hmin = 0.03;
    let hmax = 0.3;
    let sigma: f64 = 0.25;
    let var = -((x - 0.5).powi(2) + (y - 0.35).powi(2) + (z - 0.35).powi(2)) / sigma.powi(2);
    hmin + (hmax - hmin) * (1.0 - libm::exp(var))
}
