use criterion::{Criterion, criterion_group, criterion_main};
use tmesh::mesh::{
    BoundaryMesh3d, Mesh, QuadraticBoundaryMesh3d, quadratic_sphere_mesh, sphere_mesh,
};
use tucanos::{
    geometry::MeshedGeometry,
    mesh::{MeshTopology, test_meshes::SphereGeometry},
    metric::IsoMetric,
    remesher::{Remesher, RemesherParams},
};

const DEBUG: bool = false;

fn mesh_and_metric() -> (BoundaryMesh3d, Vec<IsoMetric<3>>) {
    let mesh: BoundaryMesh3d = sphere_mesh(1.0, 2);
    let metric = vec![IsoMetric::<3>::from(0.1); mesh.n_verts()];
    (mesh, metric)
}

fn bench_exact(c: &mut Criterion) {
    let mut group = c.benchmark_group("3d_remesh_surf_exact");
    group.sample_size(10);

    let (mesh, metric) = mesh_and_metric();
    let params = RemesherParams::default();
    let topo = MeshTopology::new(&mesh);
    let geom = SphereGeometry;

    if DEBUG {
        mesh.write_meshb("3d_surf_exact.meshb").unwrap();
        let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
        remesher.remesh(&params, &geom).unwrap();
        remesher
            .to_mesh(false)
            .write_meshb("3d_surf_exact_remeshed.meshb")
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
    let mut group = c.benchmark_group("3d_remesh_surf_linear");
    group.sample_size(10);

    let (mesh, metric) = mesh_and_metric();
    let params = RemesherParams::default();
    let topo = MeshTopology::new(&mesh);

    let surf: BoundaryMesh3d = sphere_mesh(1.0, 4);
    let mut geom = MeshedGeometry::new(&surf).unwrap();
    geom.set_topo_map(topo.topo());

    if DEBUG {
        mesh.write_meshb("3d_surf_linear.meshb").unwrap();
        surf.write_meshb("3d_surf_linear_surf.meshb").unwrap();
        let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
        remesher.remesh(&params, &geom).unwrap();
        remesher
            .to_mesh(false)
            .write_meshb("3d_surf_linear_remeshed.meshb")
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
    let mut group = c.benchmark_group("3d_remesh_surf_quadratic");
    group.sample_size(10);

    let (mesh, metric) = mesh_and_metric();
    let params = RemesherParams::default();
    let topo = MeshTopology::new(&mesh);

    let surf: QuadraticBoundaryMesh3d = quadratic_sphere_mesh(1.0, 4);

    let mut geom = MeshedGeometry::new(&surf).unwrap();
    geom.set_topo_map(topo.topo());

    if DEBUG {
        mesh.write_meshb("3d_surf_quadratic.meshb").unwrap();
        surf.write_meshb("3d_surf_quadratic_surf.meshb").unwrap();
        let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom).unwrap();
        remesher.remesh(&params, &geom).unwrap();
        remesher
            .to_mesh(false)
            .write_meshb("3d_surf_quadratic_remeshed.meshb")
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
