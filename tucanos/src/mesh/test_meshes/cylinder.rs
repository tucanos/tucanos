use tmesh::{
    Vert3d,
    mesh::{BoundaryMesh3d, Mesh, Quadrangle, Triangle},
};

use crate::{Result, TopoTag};
use crate::{geometry::Geometry, mesh::Topology};
use std::{
    f64::consts::PI,
    iter::{once, repeat_n},
};

pub struct CylinderGeometry(pub f64);

impl Geometry<3> for CylinderGeometry {
    fn check(&self, _topo: &Topology) -> Result<()> {
        Ok(())
    }

    fn project(&self, pt: &mut Vert3d, tag: &TopoTag) -> f64 {
        let r_xy = libm::hypot(pt[0], pt[1]);
        let z = pt[2];
        match tag.0 {
            2 => match tag.1 {
                1 => {
                    pt[2] = 0.0;
                    if r_xy > self.0 {
                        pt[0] *= self.0 / r_xy;
                        pt[1] *= self.0 / r_xy;
                        return libm::hypot(r_xy - self.0, z);
                    }
                    z.abs()
                }
                2 => {
                    pt[2] = 1.0;
                    if r_xy > self.0 {
                        pt[0] *= self.0 / r_xy;
                        pt[1] *= self.0 / r_xy;
                        return libm::hypot(r_xy - self.0, z - 1.0);
                    }
                    (z - 1.0).abs()
                }
                3 => {
                    pt[0] *= self.0 / r_xy;
                    pt[1] *= self.0 / r_xy;
                    if z < 0.0 {
                        pt[2] = 0.0;
                        return libm::hypot(r_xy - self.0, z);
                    }
                    if z > 1.0 {
                        pt[2] = 1.0;
                        return libm::hypot(r_xy - self.0, z - 1.0);
                    }
                    (r_xy - self.0).abs()
                }
                _ => panic!("Unknown tag {tag:?}"),
            },
            // Edge tags are assigned in `all_faces` iteration order, which is an
            // implementation detail, so pick the cap based on the position
            // instead of the tag number.
            1 => {
                if z < 0.5 {
                    pt[2] = 0.0;
                    pt[0] *= self.0 / r_xy;
                    pt[1] *= self.0 / r_xy;
                    libm::hypot(r_xy - self.0, z)
                } else {
                    pt[2] = 1.0;
                    pt[0] *= self.0 / r_xy;
                    pt[1] *= self.0 / r_xy;
                    libm::hypot(r_xy - self.0, z - 1.0)
                }
            }
            _ => panic!("Unknown tag {tag:?}"),
        }
    }

    fn cos_angle(&self, pt: &Vert3d, n: &Vert3d, tag: &TopoTag) -> f64 {
        let n_ref = match tag.0 {
            2 => match tag.1 {
                1 => Vert3d::new(0.0, 0.0, -1.0),
                2 => Vert3d::new(0.0, 0.0, 1.0),
                3 => {
                    let mut pt = *pt;
                    pt[2] = 0.0;
                    pt.normalize_mut();
                    pt
                }
                _ => unreachable!(),
            },
            _ => unreachable!(),
        };
        n.dot(&n_ref).clamp(-1.0, 1.0)
    }
}

#[must_use]
pub fn cylinder(r: f64, n: usize) -> BoundaryMesh3d {
    let dtheta = 2.0 * PI / n as f64;
    let mut res = BoundaryMesh3d::empty();
    res.add_verts(once(Vert3d::new(0.0, 0.0, 0.0)));
    res.add_verts((0..n).map(|i| {
        let theta = i as f64 * dtheta;
        Vert3d::new(r * libm::cos(theta), r * libm::sin(theta), 0.0)
    }));

    res.add_verts(once(Vert3d::new(0.0, 0.0, 1.0)));
    res.add_verts((0..n).map(|i| {
        let theta = i as f64 * dtheta;
        Vert3d::new(r * libm::cos(theta), r * libm::sin(theta), 1.0)
    }));

    let i_theta = |i| i % n;

    let offset_bottom = 1;
    res.add_elems_and_tags((0..n).map(|i| {
        (
            Triangle::new(
                0,
                offset_bottom + i_theta(i + 1),
                offset_bottom + i_theta(i),
            ),
            1,
        )
    }));
    let offset_top = n + 2;
    res.add_elems_and_tags((0..n).map(|i| {
        (
            Triangle::new(n + 1, offset_top + i_theta(i), offset_top + i_theta(i + 1)),
            2,
        )
    }));
    res.add_quadrangles(
        (0..n).map(|i| {
            Quadrangle::new(
                offset_bottom + i_theta(i),
                offset_bottom + i_theta(i + 1),
                offset_top + i_theta(i + 1),
                offset_top + i_theta(i),
            )
        }),
        repeat_n(3, n),
    );
    res.fix().unwrap();

    res
}
