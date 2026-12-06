use criterion::{Criterion, criterion_group, criterion_main};
use tmesh::mesh::{GradientMethod, Mesh, Mesh3d, box_mesh};

fn bench_mesh_32(c: &mut Criterion) {
    let n = 32_usize;

    let mesh: Mesh3d = box_mesh(1.0, n, 1.0, n, 1.0, n);
    let field = mesh
        .verts()
        .map(|v| v[0] + 2.0 * v[1] + 3.0 * v[2] + v[0] * v[1] - v[2] * v[2])
        .collect::<Vec<_>>();

    {
        let mut mesh_ops = c.benchmark_group("mesh_ops_32");
        mesh_ops.bench_function("all_faces", |b| {
            b.iter(|| {
                let _ = mesh.all_faces().len();
            });
        });
        mesh_ops.bench_function("edges", |b| {
            b.iter(|| {
                let _ = mesh.edges().len();
            });
        });
        mesh_ops.bench_function("fix", |b| {
            b.iter(|| {
                let mut run = mesh.clone();
                run.fix().expect("mesh fix failed");
            });
        });
        mesh_ops.finish();
    }

    {
        let mut deriv_ops = c.benchmark_group("derivatives_32");
        deriv_ops.bench_function("gradient_l2proj", |b| {
            b.iter(|| mesh.gradient(GradientMethod::L2Projection, &field));
        });
        deriv_ops.bench_function("gradient_ls_linear", |b| {
            b.iter(|| mesh.gradient(GradientMethod::LinearLeastSquares(1), &field));
        });
        deriv_ops.bench_function("gradient_ls_quadratic", |b| {
            b.iter(|| mesh.gradient(GradientMethod::QuadraticLeastSquares(1), &field));
        });
        deriv_ops.bench_function("hessian_l2proj", |b| {
            b.iter(|| mesh.hessian(GradientMethod::L2Projection, &field));
        });
        deriv_ops.bench_function("hessian_ls_quadratic", |b| {
            b.iter(|| mesh.hessian(GradientMethod::QuadraticLeastSquares(1), &field));
        });
        deriv_ops.finish();
    }
}

criterion_group!(benches, bench_mesh_32);
criterion_main!(benches);
