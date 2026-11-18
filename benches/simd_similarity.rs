//! `oxidems_lib::simd` (pulp) against the sequential `f32` loops of the
//! `similarity` crate it replaced.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// The `similarity` 0.2 cosine: one sequential `f32` accumulator per sum.
fn sequential_cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() {
        return None;
    }
    let (mut dot, mut aa, mut bb) = (0.0f32, 0.0f32, 0.0f32);
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    let norm_product = f64::from(aa).sqrt() * f64::from(bb).sqrt();
    (norm_product != 0.0).then(|| f64::from(dot) / norm_product)
}

/// The `similarity` 0.2 Euclidean distance.
fn sequential_euclidean(a: &[f32], b: &[f32]) -> Option<f32> {
    (a.len() == b.len()).then(|| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt()
    })
}

fn vectors(len: usize) -> (Vec<f32>, Vec<f32>) {
    let a = (0..len).map(|i| ((i * 37 % 101) as f32) / 101.0).collect();
    let b = (0..len).map(|i| ((i * 53 % 89) as f32) / 89.0).collect();
    (a, b)
}

fn bench(c: &mut Criterion) {
    let sizes = [128, 512, 2048, 8192, 32768];
    let mut cosine = c.benchmark_group("cosine");
    for len in sizes {
        let (a, b) = vectors(len);
        cosine.bench_with_input(BenchmarkId::new("sequential", len), &len, |bench, _| {
            bench.iter(|| sequential_cosine(black_box(&a), black_box(&b)))
        });
        cosine.bench_with_input(BenchmarkId::new("pulp", len), &len, |bench, _| {
            bench.iter(|| oxidems_lib::simd::cosine_similarity(black_box(&a), black_box(&b)))
        });
    }
    cosine.finish();

    let mut euclidean = c.benchmark_group("euclidean");
    for len in sizes {
        let (a, b) = vectors(len);
        euclidean.bench_with_input(BenchmarkId::new("sequential", len), &len, |bench, _| {
            bench.iter(|| sequential_euclidean(black_box(&a), black_box(&b)))
        });
        euclidean.bench_with_input(BenchmarkId::new("pulp", len), &len, |bench, _| {
            bench.iter(|| oxidems_lib::simd::euclidean_distance(black_box(&a), black_box(&b)))
        });
    }
    euclidean.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
