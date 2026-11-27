//! Shared m/z + charge boundary-scan logic.
//!
//! [`ClusterEngine::split_on_mz_and_charge`](super::engine::ClusterEngine::split_on_mz_and_charge)
//! and the low-memory streaming ingest path (`io::mgf::MgfParser::parse_file_low_mem`
//! plus [`crate::clustering::cluster::experiment::SpectralExperiment::finalize_low_mem_partitions`])
//! both need to decide "does this spectrum belong in the same m/z/charge group
//! as its sorted neighbor", and both must agree exactly, or a spectrum could
//! end up on the wrong side of a partition boundary. This module is the one
//! place that rule lives.

use crate::workflow::MassTolerance;

/// Given a slice already sorted by `(charge, precursor_mz)`, returns the
/// boundary indices of the m/z/charge groups: consecutive elements are in
/// the same group iff they share a charge and their neutral-mass gap is
/// within `tolerance` (evaluated at the later element's neutral mass, same
/// as the historical behavior of `split_on_mz_and_charge`).
///
/// The returned `Vec` always starts with `0` and ends with `sorted.len()`,
/// so consecutive pairs `boundaries[i]..boundaries[i + 1]` are the groups.
pub(crate) fn mz_charge_boundaries<T>(
    sorted: &[T],
    charge_of: impl Fn(&T) -> i8,
    neutral_mass_of: impl Fn(&T) -> f64,
    tolerance: MassTolerance,
) -> Vec<usize> {
    let n = sorted.len();
    let mut boundaries: Vec<usize> = vec![0];
    for i in 1..n {
        let a = &sorted[i - 1];
        let b = &sorted[i];
        let same_group = if charge_of(a) != charge_of(b) {
            false
        } else {
            let m_a = neutral_mass_of(a);
            let m_b = neutral_mass_of(b);
            let gap = (m_b - m_a).abs();
            match tolerance {
                MassTolerance::Da(tol) => gap <= tol,
                MassTolerance::Ppm(tol) => gap <= m_b * (tol / 1_000_000.0),
            }
        };
        if !same_group {
            boundaries.push(i);
        }
    }
    if n > 0 {
        boundaries.push(n);
    }
    boundaries
}

/// Whether two neutral masses, `lighter <= heavier`, are within `tolerance`.
///
/// The gap is evaluated at the heavier mass: the same rule as
/// [`mz_charge_boundaries`] and
/// [`crate::clustering::k_cluster_ivf::windowed_mass_edges`], so the
/// partitioner, the dense path and the windowed path agree on which pairs
/// may be linked.
#[inline]
pub(crate) fn within_tolerance(lighter: f64, heavier: f64, tolerance: MassTolerance) -> bool {
    let gap = heavier - lighter;
    match tolerance {
        MassTolerance::Da(tol) => gap <= tol,
        MassTolerance::Ppm(tol) => gap <= heavier * (tol / 1_000_000.0),
    }
}

/// For masses sorted ascending, returns for each element `i` the exclusive
/// end of its forward tolerance window: `i`'s admissible partners are exactly
/// `i + 1..ends[i]`.
///
/// Runs in O(n). The window end only moves forward, because as `i` advances
/// the gap to a fixed later element shrinks while the tolerance evaluated at
/// that element is unchanged. For the same reason the window is contiguous:
/// if `(i, j)` is within tolerance, so is every `(i, k)` with `i < k < j`.
pub(crate) fn mass_window_ends(masses: &[f64], tolerance: MassTolerance) -> Vec<usize> {
    let n = masses.len();
    let mut ends = vec![0usize; n];
    let mut end = 0usize;
    for i in 0..n {
        if end < i + 1 {
            end = i + 1;
        }
        while end < n && within_tolerance(masses[i], masses[end], tolerance) {
            end += 1;
        }
        ends[i] = end;
    }
    ends
}

#[cfg(test)]
mod window_tests {
    use super::*;

    #[test]
    fn window_ends_match_brute_force_and_partition_rule() {
        let masses = [500.0, 500.005, 500.009, 500.02, 1000.0, 1000.019, 1000.021, 1000.04];
        for tol in [MassTolerance::Ppm(20.0), MassTolerance::Da(0.01)] {
            let ends = mass_window_ends(&masses, tol);
            for i in 0..masses.len() {
                let brute = (i + 1..masses.len())
                    .take_while(|&j| within_tolerance(masses[i], masses[j], tol))
                    .last()
                    .map_or(i + 1, |j| j + 1);
                assert_eq!(ends[i], brute, "i={i} tol={tol:?}");
                // Contiguity: nothing after the window is within tolerance.
                assert!((ends[i]..masses.len()).all(|j| !within_tolerance(masses[i], masses[j], tol)));
            }
            // Every admissible pair lies inside one partition.
            let b = mz_charge_boundaries(&masses, |_| 2, |m| *m, tol);
            for i in 0..masses.len() {
                let part = b.windows(2).find(|w| w[0] <= i && i < w[1]).unwrap();
                assert!(ends[i] <= part[1]);
            }
        }
    }
}
