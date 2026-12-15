#![allow(clippy::needless_pass_by_value)]
#![allow(clippy::wrong_self_convention)]

use crate::{
    geometry::{LinearGeometry2d, LinearGeometry3d, QuadraticGeometry2d, QuadraticGeometry3d},
    mesh::{PyMesh2d, PyMesh3d},
    remesher::PyRemesherParams,
    to_numpy_2d,
};
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{
    Bound, PyResult, Python,
    exceptions::{PyRuntimeError, PyValueError},
    pyclass, pymethods,
    types::PyType,
};
use tmesh::{Tag, mesh::Mesh};
use tucanos::{
    metric::{AnisoMetric2d, AnisoMetric3d, IsoMetric, Metric},
    remesher::{PeriodicRemesher, Periodicity},
};

#[pyclass(name = "Periodicity2d")]
#[derive(Clone, Copy)]
pub struct PyPeriodicity2d {
    pub(super) periodicity: Periodicity<2>,
}

#[pymethods]
impl PyPeriodicity2d {
    #[classmethod]
    pub fn translation(
        _cls: &Bound<'_, PyType>,
        from: Tag,
        to: Tag,
        translation: PyReadonlyArray1<f64>,
    ) -> PyResult<Self> {
        if translation.shape()[0] != 2 {
            return Err(PyValueError::new_err("Invalid dimension 0"));
        }
        let translation = crate::as_c_slice(&translation)?;
        Ok(Self {
            periodicity: Periodicity::translation(from, to, [translation[0], translation[1]]),
        })
    }

    #[classmethod]
    pub fn rotation(
        _cls: &Bound<'_, PyType>,
        from: Tag,
        to: Tag,
        center: PyReadonlyArray1<f64>,
        angle: f64,
    ) -> PyResult<Self> {
        if center.shape()[0] != 2 {
            return Err(PyValueError::new_err("Invalid dimension 0"));
        }
        let center = crate::as_c_slice(&center)?;
        Ok(Self {
            periodicity: Periodicity::<2>::rotation(from, to, [center[0], center[1]], angle),
        })
    }

    pub const fn from_tag(&self) -> Tag {
        self.periodicity.from
    }

    pub const fn to_tag(&self) -> Tag {
        self.periodicity.to
    }

    pub fn compute<'py>(
        &self,
        py: Python<'py>,
        mesh: &PyMesh2d,
        tol: f64,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let map = self
            .periodicity
            .compute(&mesh.0, tol)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let flat = map.into_iter().flat_map(<[usize; 2]>::from).collect();
        Ok(to_numpy_2d(py, flat, 2))
    }
}

#[pyclass(name = "Periodicity3d")]
#[derive(Clone, Copy)]
pub struct PyPeriodicity3d {
    pub(super) periodicity: Periodicity<3>,
}

#[pymethods]
impl PyPeriodicity3d {
    #[classmethod]
    pub fn translation(
        _cls: &Bound<'_, PyType>,
        from: Tag,
        to: Tag,
        translation: PyReadonlyArray1<f64>,
    ) -> PyResult<Self> {
        if translation.shape()[0] != 3 {
            return Err(PyValueError::new_err("Invalid dimension 0"));
        }
        let translation = crate::as_c_slice(&translation)?;
        Ok(Self {
            periodicity: Periodicity::translation(
                from,
                to,
                [translation[0], translation[1], translation[2]],
            ),
        })
    }

    #[classmethod]
    pub fn rotation(
        _cls: &Bound<'_, PyType>,
        from: Tag,
        to: Tag,
        center: PyReadonlyArray1<f64>,
        axis: PyReadonlyArray1<f64>,
        angle: f64,
    ) -> PyResult<Self> {
        if center.shape()[0] != 3 {
            return Err(PyValueError::new_err("Invalid dimension 0"));
        }
        if axis.shape()[0] != 3 {
            return Err(PyValueError::new_err("Invalid dimension 0"));
        }
        let center = crate::as_c_slice(&center)?;
        let axis = crate::as_c_slice(&axis)?;
        let periodicity = Periodicity::<3>::rotation(
            from,
            to,
            [center[0], center[1], center[2]],
            [axis[0], axis[1], axis[2]],
            angle,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { periodicity })
    }

    pub const fn from_tag(&self) -> Tag {
        self.periodicity.from
    }

    pub const fn to_tag(&self) -> Tag {
        self.periodicity.to
    }

    pub fn compute<'py>(
        &self,
        py: Python<'py>,
        mesh: &PyMesh3d,
        tol: f64,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let map = self
            .periodicity
            .compute(&mesh.0, tol)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let flat = map.into_iter().flat_map(<[usize; 2]>::from).collect();
        Ok(to_numpy_2d(py, flat, 2))
    }
}

macro_rules! create_periodic_remesher {
    ($name: ident, $dim: expr, $metric: ident, $mesh: ident, $geom: ident, $periodicity: ident) => {
        #[doc = concat!("Periodic remesher in ", stringify!($dim), "D using ", stringify!($metric))]
        #[pyclass]
        pub struct $name {
            remesher: PeriodicRemesher<$dim>,
        }

        #[pymethods]
        impl $name {
            #[new]
            pub const fn new(periodicity: &$periodicity, n_layers: usize, tol: f64) -> Self {
                Self {
                    remesher: PeriodicRemesher::new(periodicity.periodicity, n_layers, tol),
                }
            }

            pub fn remesh(
                &self,
                mesh: &mut $mesh,
                m: PyReadonlyArray2<f64>,
                geometry: &$geom,
                params: &PyRemesherParams,
            ) -> PyResult<$mesh> {
                if m.shape()[0] != mesh.0.n_verts() {
                    return Err(PyValueError::new_err("Invalid dimension 0"));
                }
                if m.shape()[1] != <$metric as Metric<$dim>>::N {
                    return Err(PyValueError::new_err("Invalid dimension 1"));
                }

                let m = crate::as_c_slice(&m)?;
                let m: Vec<_> = m
                    .chunks($metric::N)
                    .map(|x| $metric::from_slice(x))
                    .collect();

                let remeshed = self
                    .remesher
                    .remesh(&mut mesh.0, &m, &geometry.geom, &params.to())
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok($mesh(remeshed))
            }
        }
    };
}

type IsoMetric2d = IsoMetric<2>;
type IsoMetric3d = IsoMetric<3>;

create_periodic_remesher!(
    PeriodicRemesher2dIso,
    2,
    IsoMetric2d,
    PyMesh2d,
    LinearGeometry2d,
    PyPeriodicity2d
);
create_periodic_remesher!(
    PeriodicRemesher2dAniso,
    2,
    AnisoMetric2d,
    PyMesh2d,
    LinearGeometry2d,
    PyPeriodicity2d
);
create_periodic_remesher!(
    PeriodicRemesher3dIso,
    3,
    IsoMetric3d,
    PyMesh3d,
    LinearGeometry3d,
    PyPeriodicity3d
);
create_periodic_remesher!(
    PeriodicRemesher3dAniso,
    3,
    AnisoMetric3d,
    PyMesh3d,
    LinearGeometry3d,
    PyPeriodicity3d
);
create_periodic_remesher!(
    PeriodicRemesher2dIsoQuadratic,
    2,
    IsoMetric2d,
    PyMesh2d,
    QuadraticGeometry2d,
    PyPeriodicity2d
);
create_periodic_remesher!(
    PeriodicRemesher2dAnisoQuadratic,
    2,
    AnisoMetric2d,
    PyMesh2d,
    QuadraticGeometry2d,
    PyPeriodicity2d
);
create_periodic_remesher!(
    PeriodicRemesher3dIsoQuadratic,
    3,
    IsoMetric3d,
    PyMesh3d,
    QuadraticGeometry3d,
    PyPeriodicity3d
);
create_periodic_remesher!(
    PeriodicRemesher3dAnisoQuadratic,
    3,
    AnisoMetric3d,
    PyMesh3d,
    QuadraticGeometry3d,
    PyPeriodicity3d
);
