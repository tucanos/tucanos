use clap::Parser;
use log::info;
use rustc_hash::FxHashSet;
use std::fs;
#[cfg(not(feature = "metis"))]
use tmesh::mesh::partition::HilbertPartitioner;
#[cfg(feature = "metis")]
use tmesh::mesh::partition::{MetisPartitioner, MetisRecursive};
use tmesh::{
    Vert3d, init_log,
    mesh::{BoundaryMesh3d, GSimplex, Mesh, Mesh3d, SolutionLocation, SubMesh},
};
use tucanos::{
    Result, Tag,
    geometry::{Geometry, MeshedGeometry},
    mesh::MeshTopology,
    metric::{AnisoMetric, AnisoMetric3d, Metric, MetricField},
    remesher::{ParallelRemesher, ParallelRemesherParams, Remesher, RemesherParams},
};

#[derive(Debug, Parser)]
#[command(name = "debug")]
struct Args {
    #[arg(long)]
    mesh: String,
    #[arg(long)]
    metric: String,
    #[arg(long)]
    geometry: String,
    #[arg(long, num_args = 3, value_names = ["X", "Y", "Z"])]
    pt: Option<Vec<f64>>,
    #[arg(long)]
    radius: Option<f64>,
    #[arg(long, default_value_t = 1)]
    n_threads: usize,
}

/// Extract a ball of radius `radius` around `pt`
fn extract_ball(
    mut mesh: Mesh3d,
    metric: &[AnisoMetric3d],
    pt: &Vert3d,
    radius: f64,
) -> Result<(Mesh3d, Vec<AnisoMetric3d>)> {
    let etags = mesh
        .gelems()
        .map(|ge| {
            let c = ge.center();
            if (c - pt).norm() < radius { 2 } else { 1 }
        })
        .collect::<Vec<_>>();
    mesh.etags_mut()
        .zip(etags.iter())
        .for_each(|(t, new_t)| *t = *new_t);

    let submesh = SubMesh::new(&mesh, |t| t == 2);

    let parent_ids = submesh.parent_vert_ids;

    mesh = submesh.mesh;
    let metric = parent_ids.iter().map(|&i| metric[i]).collect::<Vec<_>>();

    // Get the submesh & save it
    let (bfaces, _) = mesh.fix()?;
    assert_eq!(bfaces.len(), 1);
    let tag = bfaces.get(&2).unwrap();
    let new_tag = -mesh.ftags().map(Tag::abs).max().unwrap_or(1) - 1;
    mesh.ftags_mut()
        .filter(|t| *t == tag)
        .for_each(|t| *t = new_tag);

    Ok((mesh, metric))
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<()> {
    init_log("info");

    let args = Args::parse();
    let extract = args.pt.is_some() && args.radius.is_some();

    let n_threads = args.n_threads;
    let mesh_file = args.mesh;
    let metric_file = args.metric;
    let geometry_file = args.geometry;

    // Load the mesh
    let mut mesh = Mesh3d::from_meshb(&mesh_file)?;
    let (bfaces, ifaces) = mesh.fix()?;
    assert!(bfaces.is_empty());
    assert!(ifaces.is_empty());

    // Load the metric and extract the relevant vertices
    let (metric, m) = Mesh3d::read_solb(&metric_file)?;
    assert_eq!(m, 6);

    let mut metric = metric
        .chunks(6)
        .map(AnisoMetric3d::from_slice)
        .collect::<Vec<_>>();

    if extract {
        // Extract a submesh close to the issue
        let pt = args.pt.unwrap();
        let pt = Vert3d::new(pt[0], pt[1], pt[2]);
        let radius = args.radius.unwrap();
        (mesh, metric) = extract_ball(mesh, &metric, &pt, radius)?;
    }

    let topo = MeshTopology::new(&mesh);

    // Check the mesh
    mesh.check(&mesh.all_faces())?;

    // Linear geometry
    let mut bdy = BoundaryMesh3d::from_meshb(&geometry_file)?;
    bdy.fix()?;

    // Extract only the relevant part
    if extract {
        let face_tags = mesh.ftags().collect::<FxHashSet<_>>();
        bdy = SubMesh::new(&bdy, |t| face_tags.contains(&t)).mesh;
    }

    // orient_geometry(&mesh, &mut bdy);
    let mut geom = MeshedGeometry::new(&bdy)?;
    geom.set_topo_map(topo.topo());

    let max_angle = geom.max_normal_angle_cos(&mesh).acos().to_degrees();
    info!("max_angle (mesh): {max_angle}");
    let max_angle = 25.0;
    info!("max_angle (for remeshing): {max_angle}");

    mesh.write_meshb("input.meshb")?;
    let tmp = metric.iter().copied().flatten().collect::<Vec<_>>();
    mesh.write_solb(&tmp, "input_m.solb", SolutionLocation::Vertices)?;
    let angles = geom.normal_angle(&mesh);
    mesh.write_solb(&angles, "input_angles.solb", SolutionLocation::Faces)?;

    let input_json = r#"{
    "vertex_fields": {
        "m": "input_m.solb"
    },
    "face_fields": {
        "angle": "input_angles.solb"
    }
}
"#;
    fs::write("input.json", input_json)?;

    for m in &mut metric {
        let mat = m.as_mat();
        let mut eig = mat.symmetric_eigen();
        eig.eigenvalues.iter_mut().for_each(|x| *x = 1. / (*x * *x));
        let mat = eig.recompose();
        *m = AnisoMetric3d::from_mat(mat);
    }

    // mesh.write_solb(arr, file_name, loc)

    // remeshing params
    let params = RemesherParams::new(max_angle, 4);

    let (h_min, h_max, aniso_max, complexity) = MetricField::new(&mesh, metric.clone()).info();
    info!("h_min = {h_min:.2e}");
    info!("h_max = {h_max:.2e}");
    info!("max. aniso = {aniso_max:.2e}");
    info!("complexity = {complexity:.2e}");

    let new_mesh = if n_threads == 1 {
        info!("Sequential remeshing");
        let mut remesher = Remesher::new(&mesh, &topo, &metric, &geom)?;
        remesher.remesh(&params, &geom)?;
        remesher.check()?;
        remesher.to_mesh(true)
    } else {
        #[cfg(feature = "metis")]
        info!("Parallel remeshing (metis)");
        #[cfg(not(feature = "metis"))]
        info!("Parallel remeshing (hilbert)");

        #[cfg(feature = "metis")]
        let mut dd =
            ParallelRemesher::<_, _, MetisPartitioner<MetisRecursive>>::new(mesh, topo, n_threads)?;
        #[cfg(not(feature = "metis"))]
        let mut dd = ParallelRemesher::<_, _, HilbertPartitioner>::new(mesh, topo, n_threads)?;
        dd.set_debug(false);
        let dd_params = ParallelRemesherParams::new(2, 2, 10000);
        let (mesh, stats, _) = dd.remesh(&metric, &geom, params, &dd_params)?;
        stats.print_summary();
        mesh
    };

    new_mesh.write_meshb("adapted.meshb")?;

    new_mesh.check(&new_mesh.all_faces())?;

    info!("Remeshing OK");
    let max_angle = geom.max_normal_angle_cos(&new_mesh).acos().to_degrees();
    info!("max_angle: {max_angle}");

    Ok(())
}
