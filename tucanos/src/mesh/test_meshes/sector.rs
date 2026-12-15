use tmesh::{
    Vert2d,
    mesh::{Mesh, Mesh2d, Mesh3d, box_mesh, rectangle_mesh},
};

use crate::{Result, TopoTag};
use crate::{geometry::Geometry, mesh::Topology};
use std::f64::consts::{PI, SQRT_2};

pub struct AnnularSectorGeometry2d;

impl Geometry<2> for AnnularSectorGeometry2d {
    fn check(&self, _topo: &Topology) -> Result<()> {
        Ok(())
    }

    fn project(&self, pt: &mut Vert2d, tag: &TopoTag) -> f64 {
        let mut r = pt.norm();
        let mut theta = pt[1].atan2(pt[0]);
        if tag.0 == 1 {
            match tag.1 {
                1 => {
                    r = 1.0;
                    theta = theta.clamp(0.25 * PI, 0.75 * PI);
                }
                2 => {
                    r = r.clamp(1.0, 2.0);
                    theta = 0.25 * PI;
                }
                3 => {
                    r = 2.0;
                    theta = theta.clamp(0.25 * PI, 0.75 * PI);
                }
                4 => {
                    r = r.clamp(1.0, 2.0);
                    theta = 0.75 * PI;
                }
                _ => unreachable!(),
            }
        }
        let pt_new = Vert2d::new(r * theta.cos(), r * theta.sin());
        let d = (pt_new - *pt).norm();
        *pt = pt_new;
        d
    }

    fn cos_angle(&self, pt: &tmesh::Vertex<2>, n: &tmesh::Vertex<2>, tag: &TopoTag) -> f64 {
        if tag.0 == 1 {
            let theta = pt[1].atan2(pt[0]);
            let n_geom = match tag.1 {
                1 => -Vert2d::new(theta.cos(), theta.sin()),
                2 => Vert2d::new(0.5 * SQRT_2, -0.5 * SQRT_2),
                3 => Vert2d::new(theta.cos(), theta.sin()),
                4 => Vert2d::new(-0.5 * SQRT_2, -0.5 * SQRT_2),
                _ => unreachable!(),
            };
            return n.dot(&n_geom);
        }
        unreachable!()
    }
}

/// Build the 2D annular-sector mesh used by periodic rotation remesher tests.
#[must_use]
pub fn test_mesh_2d_rot_sector(nr: usize, ntheta: usize) -> Mesh2d {
    let mut msh: Mesh2d = rectangle_mesh(2.0, ntheta, 1.0, nr);
    msh.verts_mut().for_each(|v| {
        let theta = 0.75 * PI - 0.25 * v[0] * PI;
        let r = v[1] + 1.0;
        v[0] = r * theta.cos();
        v[1] = r * theta.sin();
    });
    msh
}

/// Build the 3D extruded annular-sector mesh used by periodic rotation remesher tests.
#[must_use]
pub fn test_mesh_3d_rot_sector(nr: usize, ntheta: usize, nz: usize) -> Mesh3d {
    let mut msh: Mesh3d = box_mesh(2.0, ntheta, 1.0, nr, 1.0, nz);
    msh.verts_mut().for_each(|v| {
        let theta = 0.75 * PI - 0.25 * v[0] * PI;
        let r = 1.0 + v[1];
        v[0] = r * theta.cos();
        v[1] = r * theta.sin();
    });
    msh
}
