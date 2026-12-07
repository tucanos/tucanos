use criterion::{Criterion, criterion_group, criterion_main};
use tmesh::mesh::{Mesh, QuadraticBoundaryMesh3d, to_quadratic::to_quadratic_triangle_mesh};
use tucanos::{
    geometry::MeshedGeometry,
    mesh::{
        MeshTopology,
        test_meshes::{ConcentricSpheres, concentric_spheres_mesh, concentric_spheres_volume_mesh},
    },
    metric::AnisoMetric3d,
    remesher::{Remesher, RemesherParams},
};

const DEBUG: bool = false;

fn mesh_and_metric() -> (tmesh::mesh::Mesh3d, Vec<AnisoMetric3d>) {
    let mesh = concentric_spheres_volume_mesh(10, 2);
    let metric = mesh
        .verts()
        .map(|v| {
            let r = v.norm();
            let hr = 0.01 + 0.09 * 4.0 * (r - 0.5) * (1.0 - r);
            let er = v.normalize();
            let h = 0.2;
            let theta = if r > 0.0 { (v[2] / r).acos() } else { 0.0 };
            let phi = v[1].atan2(v[0]);
            let etheta = nalgebra::Vector3::new(
                theta.cos() * phi.cos(),
                theta.cos() * phi.sin(),
                -theta.sin(),
            );
            let ephi = nalgebra::Vector3::new(-phi.sin(), phi.cos(), 0.0);
            AnisoMetric3d::from_sizes(hr * er, h * etheta, h * ephi)
        })
        .collect::<Vec<_>>();
    (mesh, metric)
}

fn bench_exact(c: &mut Criterion) {
    let mut group = c.benchmark_group("3d_remesh_exact");
    group.sample_size(10);

    let (mesh, metric) = mesh_and_metric();
    let params = RemesherParams::default();
    let topo = MeshTopology::new(&mesh);
    let geom = ConcentricSpheres;

    if DEBUG {
        mesh.write_meshb("3d_exact.meshb").unwrap();
        let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
        remesher.remesh(&params, &geom).unwrap();
        remesher
            .to_mesh(false)
            .write_meshb("3d_exact_remeshed.meshb")
            .unwrap();
    }

    group.bench_function("remesh_exact_geom", |b| {
        b.iter(|| {
            let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
            remesher.remesh(&params, &geom).unwrap();
            remesher.n_verts()
        });
    });
}

fn bench_linear(c: &mut Criterion) {
    let mut group = c.benchmark_group("3d_remesh_linear");
    group.sample_size(10);

    let (mesh, metric) = mesh_and_metric();
    let params = RemesherParams::default();
    let topo = MeshTopology::new(&mesh);

    let surf = concentric_spheres_mesh(4);
    let mut geom = MeshedGeometry::new(&surf).unwrap();
    geom.set_topo_map(topo.topo());

    if DEBUG {
        mesh.write_meshb("3d_linear.meshb").unwrap();
        surf.write_meshb("3d_linear_surf.meshb").unwrap();
        let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
        remesher.remesh(&params, &geom).unwrap();
        remesher
            .to_mesh(false)
            .write_meshb("3d_linear_remeshed.meshb")
            .unwrap();
    }

    group.bench_function("remesh_linear_geom", |b| {
        b.iter(|| {
            let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
            remesher.remesh(&params, &geom).unwrap();
            remesher.n_verts()
        });
    });
}

fn bench_quadratic(c: &mut Criterion) {
    let mut group = c.benchmark_group("3d_remesh_quadratic");
    group.sample_size(10);

    let (mesh, metric) = mesh_and_metric();
    let params = RemesherParams::default();
    let topo = MeshTopology::new(&mesh);

    let surf = concentric_spheres_mesh(4);
    let mut surf: QuadraticBoundaryMesh3d = to_quadratic_triangle_mesh(&surf);
    for v in surf.verts_mut() {
        let r = v.norm();
        if r < 0.75 {
            *v = 0.5 * v.normalize();
        } else {
            *v = v.normalize();
        }
    }

    let mut geom = MeshedGeometry::new(&surf).unwrap();
    geom.set_topo_map(topo.topo());

    if DEBUG {
        mesh.write_meshb("3d_quadratic.meshb").unwrap();
        surf.write_meshb("3d_quadratic_surf.meshb").unwrap();
        let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
        remesher.remesh(&params, &geom).unwrap();
        remesher
            .to_mesh(false)
            .write_meshb("3d_quadratic_remeshed.meshb")
            .unwrap();
    }

    group.bench_function("remesh_quadratic_geom", |b| {
        b.iter(|| {
            let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
            remesher.remesh(&params, &geom).unwrap();
            remesher.n_verts()
        });
    });

    group.finish();
}

criterion_group!(benches, bench_exact, bench_linear, bench_quadratic);

criterion_main!(benches);
