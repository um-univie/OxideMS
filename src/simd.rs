//! SIMD kernels for dense spectrum vectors, dispatched at runtime to the
//! widest instruction set the CPU supports (AVX-512, AVX2+FMA, NEON, or
//! scalar) through `pulp`.
//!
//! Multiply-adds are fused only where the CPU has FMA (`mul_add_e`); a fused
//! multiply-add emulated in software would be ~10x slower than the plain loop.
//! The vector lanes are summed in a different order than a plain sequential
//! loop, so results can differ from it in the last few bits of an `f32`.

use pulp::{Arch, Simd, WithSimd};

/// Dot product of `a` and `b` and their squared norms, over the common prefix.
struct DotNorms<'a> {
    a: &'a [f32],
    b: &'a [f32],
}

impl WithSimd for DotNorms<'_> {
    type Output = (f32, f32, f32);

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (a_head, a_tail) = S::as_simd_f32s(self.a);
        let (b_head, b_tail) = S::as_simd_f32s(self.b);

        // Two independent accumulators per sum hide the FMA latency.
        let zero = simd.splat_f32s(0.0);
        let (mut dot0, mut dot1) = (zero, zero);
        let (mut aa0, mut aa1) = (zero, zero);
        let (mut bb0, mut bb1) = (zero, zero);
        let (a_pairs, a_rest) = pulp::as_arrays::<2, _>(a_head);
        let (b_pairs, b_rest) = pulp::as_arrays::<2, _>(b_head);
        for (&[x0, x1], &[y0, y1]) in a_pairs.iter().zip(b_pairs) {
            dot0 = simd.mul_add_e_f32s(x0, y0, dot0);
            dot1 = simd.mul_add_e_f32s(x1, y1, dot1);
            aa0 = simd.mul_add_e_f32s(x0, x0, aa0);
            aa1 = simd.mul_add_e_f32s(x1, x1, aa1);
            bb0 = simd.mul_add_e_f32s(y0, y0, bb0);
            bb1 = simd.mul_add_e_f32s(y1, y1, bb1);
        }
        for (&x, &y) in a_rest.iter().zip(b_rest) {
            dot0 = simd.mul_add_e_f32s(x, y, dot0);
            aa0 = simd.mul_add_e_f32s(x, x, aa0);
            bb0 = simd.mul_add_e_f32s(y, y, bb0);
        }

        let mut dot = simd.reduce_sum_f32s(simd.add_f32s(dot0, dot1));
        let mut aa = simd.reduce_sum_f32s(simd.add_f32s(aa0, aa1));
        let mut bb = simd.reduce_sum_f32s(simd.add_f32s(bb0, bb1));
        for (&x, &y) in a_tail.iter().zip(b_tail) {
            dot += x * y;
            aa += x * x;
            bb += y * y;
        }
        (dot, aa, bb)
    }
}

/// Squared Euclidean distance of `a` and `b`, over the common prefix.
struct SquaredDistance<'a> {
    a: &'a [f32],
    b: &'a [f32],
}

impl WithSimd for SquaredDistance<'_> {
    type Output = f32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (a_head, a_tail) = S::as_simd_f32s(self.a);
        let (b_head, b_tail) = S::as_simd_f32s(self.b);

        let zero = simd.splat_f32s(0.0);
        let (mut acc0, mut acc1) = (zero, zero);
        let (a_pairs, a_rest) = pulp::as_arrays::<2, _>(a_head);
        let (b_pairs, b_rest) = pulp::as_arrays::<2, _>(b_head);
        for (&[x0, x1], &[y0, y1]) in a_pairs.iter().zip(b_pairs) {
            let d0 = simd.sub_f32s(x0, y0);
            let d1 = simd.sub_f32s(x1, y1);
            acc0 = simd.mul_add_e_f32s(d0, d0, acc0);
            acc1 = simd.mul_add_e_f32s(d1, d1, acc1);
        }
        for (&x, &y) in a_rest.iter().zip(b_rest) {
            let d = simd.sub_f32s(x, y);
            acc0 = simd.mul_add_e_f32s(d, d, acc0);
        }

        let mut sum = simd.reduce_sum_f32s(simd.add_f32s(acc0, acc1));
        for (&x, &y) in a_tail.iter().zip(b_tail) {
            sum += (x - y) * (x - y);
        }
        sum
    }
}

/// Whether `pulp` has a vector path with FMA here. Without one (x86 before
/// AVX2, such as Sandy/Ivy Bridge Xeons) its scalar fallback of [`DotNorms`]
/// measured 1.3-1.6x slower than the plain loop, while [`SquaredDistance`]'s
/// stayed 2x faster, so only the cosine checks this.
fn has_vector_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *DETECTED
            .get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        true
    }
}

fn sequential_dot_norms(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    let (mut dot, mut aa, mut bb) = (0.0f32, 0.0f32, 0.0f32);
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    (dot, aa, bb)
}

/// Cosine similarity of two equal-length vectors. `None` when the lengths
/// differ or either vector is all zeros.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() {
        return None;
    }
    let (dot, aa, bb) = if has_vector_fma() {
        Arch::new().dispatch(DotNorms { a, b })
    } else {
        sequential_dot_norms(a, b)
    };
    let norm_product = f64::from(aa).sqrt() * f64::from(bb).sqrt();
    (norm_product != 0.0).then(|| f64::from(dot) / norm_product)
}

/// Euclidean distance of two equal-length vectors; `None` when the lengths
/// differ.
pub fn euclidean_distance(a: &[f32], b: &[f32]) -> Option<f32> {
    (a.len() == b.len()).then(|| Arch::new().dispatch(SquaredDistance { a, b }).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let aa: f64 = a.iter().map(|&x| f64::from(x).powi(2)).sum();
        let bb: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
        dot / (aa.sqrt() * bb.sqrt())
    }

    fn vectors(len: usize) -> (Vec<f32>, Vec<f32>) {
        // Deterministic, sign-mixed values with a long non-SIMD tail for odd lengths.
        let a = (0..len)
            .map(|i| ((i * 37 % 101) as f32 - 40.0) / 17.0)
            .collect();
        let b = (0..len)
            .map(|i| ((i * 53 % 89) as f32 - 30.0) / 11.0)
            .collect();
        (a, b)
    }

    #[test]
    fn matches_a_double_precision_reference_at_every_length() {
        for len in [1, 3, 7, 8, 15, 16, 17, 31, 33, 64, 100, 1023, 4097] {
            let (a, b) = vectors(len);
            let got = cosine_similarity(&a, &b).unwrap();
            assert!((got - scalar_cosine(&a, &b)).abs() < 1e-5, "len {len}");

            let reference: f64 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum::<f64>()
                .sqrt();
            let distance = f64::from(euclidean_distance(&a, &b).unwrap());
            assert!(
                (distance - reference).abs() <= 1e-5 * reference.max(1.0),
                "len {len}"
            );
        }
    }

    #[test]
    fn vector_and_sequential_dot_norms_agree() {
        for len in [5, 64, 1000] {
            let (a, b) = vectors(len);
            let (d1, a1, b1) = Arch::new().dispatch(DotNorms { a: &a, b: &b });
            let (d2, a2, b2) = sequential_dot_norms(&a, &b);
            for (x, y) in [(d1, d2), (a1, a2), (b1, b2)] {
                assert!(
                    (x - y).abs() <= 1e-4 * y.abs().max(1.0),
                    "len {len}: {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn identical_vectors_have_cosine_one_and_distance_zero() {
        let (a, _) = vectors(257);
        assert!((cosine_similarity(&a, &a).unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(euclidean_distance(&a, &a), Some(0.0));
    }

    #[test]
    fn zero_vectors_and_length_mismatches_have_no_cosine() {
        assert_eq!(cosine_similarity(&[0.0; 40], &[1.0; 40]), None);
        assert_eq!(cosine_similarity(&[1.0; 4], &[1.0; 5]), None);
        assert_eq!(euclidean_distance(&[1.0; 4], &[1.0; 5]), None);
        assert_eq!(cosine_similarity(&[], &[]), None);
    }
}
