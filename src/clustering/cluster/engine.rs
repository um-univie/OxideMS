use super::dbscan::{
    ClusterLabel, dbscan_bitmatrix, dbscan_upper_triangular, dbscan_upper_triangular_packed,
};
use super::flat_clusters::FlatClusters;
use super::mz_partition::{mass_window_ends, mz_charge_boundaries};
use crate::{
    MSNSpectrum, SpectrumHasher,
    clustering::{
        bitset::{BitSetOpsMSB0, WORDSIZE},
        k_cluster_ivf::{
            Edge, IvfTraining, WINDOWED_EDGES_BLOCK_SIZE, graph_dbscan, windowed_mass_edges,
            windowed_mass_edges_with,
        },
    },
    workflow::MassTolerance,
};
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::sparse::linalg::matmul::sparse_sparse_matmul;
use faer::sparse::{SparseRowMat, Triplet};
use faer::{MatMut, MatRef};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const MIN_NEIGHBORS: usize = 2;
/// Empirical tail of the cosine similarity between *unrelated* spectra:
/// 3M pairs drawn from different precursor-mass windows of PXD023047 under
/// the proteomics preset. Pairs from different windows can never legitimately
/// cluster, so they are a true null.
///
/// A same-mass, different-identity null was measured too (2M annotated pairs
/// from PXD000561) and is ~40x heavier above 0.9 similarity. It is the more
/// literal null, but calibrating on it produced *worse* clustering at matched
/// completeness (0.392% vs 0.368% error at completeness 0.50, depth 8.7).
/// The reason is that it mixes two populations a threshold cannot treat
/// alike: avoidable false positives, and isobaric sequence variants whose
/// spectra are genuinely near-identical (median cosine 0.952). No threshold
/// separates the latter from true replicates, so including them tells the
/// model to tighten for a problem tightening cannot fix, distorting how tau
/// scales with candidate count. The cross-window null is "too easy" in
/// absolute terms but captures that scaling better.
///
/// Stored as a table, interpolated in log space, so no functional form is
/// assumed.
const NULL_TAIL: [(f32, f32); 9] = [
    (0.500, -3.4522),
    (0.600, -3.7799),
    (0.700, -4.0571),
    (0.800, -4.4089),
    (0.850, -4.6446),
    (0.900, -4.9458),
    (0.925, -5.2730),
    (0.950, -5.6321),
    (0.970, -6.1761),
];

/// Inverts [`NULL_TAIL`]: the similarity at which the null's survival
/// probability falls to `10^target_log10_p`, by linear interpolation in
/// (log10 p, tau). Beyond the sampled range the last segment's slope is
/// extrapolated, which is why callers clamp the result.
fn null_threshold_for(table: &[(f32, f32)], target_log10_p: f32) -> f32 {
    let n = table.len();
    if target_log10_p >= table[0].1 {
        return table[0].0;
    }
    for w in table.windows(2) {
        let ((t0, p0), (t1, p1)) = (w[0], w[1]);
        if target_log10_p <= p0 && target_log10_p >= p1 {
            let f = (p0 - target_log10_p) / (p0 - p1);
            return t0 + f * (t1 - t0);
        }
    }
    // Past the measured tail: continue the final segment.
    let ((t0, p0), (t1, p1)) = (table[n - 2], table[n - 1]);
    let slope = (t1 - t0) / (p1 - p0);
    t1 + (target_log10_p - p1) * slope
}
const LARGE_BATCH_THRESHOLD: usize = 30_000;
const FAST_BATCH_NUMBER: usize = 10000;
/// Below this many spectra the dense path always uses the triangular
/// matmul: per-partition setup dominates when a partition holds a handful of
/// spectra (the median on PXD021518 is 9).
const WINDOWED_DENSE_MIN_SPECTRA: usize = 256;
/// A partition must span at least this many precursor tolerance widths
/// before block-windowed edges beat the triangular matmul. The triangle
/// computes `n^2 / 2` products; the block scheme computes whole
/// `block x window` rectangles, so it only wins once the mass span is wide
/// enough to cut blocks well below `n / 2`. Astral's largest partitions span
/// 0.12 tolerance widths -- every pair is admissible and there is nothing to
/// skip -- while PXD000561 and PXD021518 partitions span 8 to 13.
const DENSE_SPAN_TOLERANCES: f64 = 4.0;
/// Materialising the `n * n` f32 similarity matrix is capped here; past it
/// the windowed path is used whatever the span, because the allocation
/// itself is the problem (27,832 spectra would need 3.1 GB).
const DENSE_MATRIX_BYTE_BUDGET: usize = 2 << 30;

/// Whether the dense path should build its adjacency from
/// [`windowed_mass_edges`] rather than a full similarity matrix. Both admit
/// exactly the same pairs -- this is purely a cost decision.
fn should_use_windowed_dense(spectra: &[MSNSpectrum], mz_tolerance: MassTolerance) -> bool {
    let n = spectra.len();
    if n < WINDOWED_DENSE_MIN_SPECTRA {
        return false;
    }
    if n.saturating_mul(n).saturating_mul(4) > DENSE_MATRIX_BYTE_BUDGET {
        return true;
    }
    // `spectra` is mass-sorted here, so the span is first to last.
    let lo = spectra[0].get_neutral_mass();
    let hi = spectra[n - 1].get_neutral_mass();
    let tol = mz_tolerance.tolerance_at(hi);
    tol > 0.0 && (hi - lo) / tol >= DENSE_SPAN_TOLERANCES
}

#[cfg(target_vendor = "apple")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_ssyrk(
        layout: i32,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// Groups DBSCAN labels by cluster id, refines each group by precursor m/z, and
/// returns a flat assignment list together with the number of refined clusters produced.
/// Counters for the connectivity re-check in [`collect_and_refine`]:
/// (mass intervals examined, intervals that were not internally connected,
/// spectra dropped because they ended up alone in their component).
static REFINE_INTERVALS: AtomicUsize = AtomicUsize::new(0);
static REFINE_INTERVALS_SPLIT: AtomicUsize = AtomicUsize::new(0);
static REFINE_SPECTRA_DROPPED: AtomicUsize = AtomicUsize::new(0);
/// Diagnostics for *why* a spectrum ends up alone: whether it still has a
/// neighbour elsewhere in its original DBSCAN cluster, and whether any
/// component holding such a neighbour could absorb it without breaking the
/// precursor-mass diameter rule.
static ORPHANS_WITH_NEIGHBOR: AtomicUsize = AtomicUsize::new(0);
static ORPHANS_PLACEABLE: AtomicUsize = AtomicUsize::new(0);
static ORPHANS_ALL_NEIGHBORS_OUT_OF_TOLERANCE: AtomicUsize = AtomicUsize::new(0);

/// Reads and resets the connectivity re-check counters. Diagnostic only --
/// tells you how often the precursor-mass split was leaving intervals whose
/// members are not actually linked to each other.
pub fn take_connectivity_stats() -> (usize, usize, usize) {
    (
        REFINE_INTERVALS.swap(0, Ordering::Relaxed),
        REFINE_INTERVALS_SPLIT.swap(0, Ordering::Relaxed),
        REFINE_SPECTRA_DROPPED.swap(0, Ordering::Relaxed),
    )
}

/// Reads and resets the orphan diagnostics: (orphans that still have a
/// neighbour in their original cluster, orphans some other component could
/// absorb within the mass diameter, orphans whose every neighbour is further
/// away in mass than the tolerance allows).
pub fn take_orphan_stats() -> (usize, usize, usize) {
    (
        ORPHANS_WITH_NEIGHBOR.swap(0, Ordering::Relaxed),
        ORPHANS_PLACEABLE.swap(0, Ordering::Relaxed),
        ORPHANS_ALL_NEIGHBORS_OUT_OF_TOLERANCE.swap(0, Ordering::Relaxed),
    )
}

/// A batch's pairwise links, as they exist at the moment DBSCAN's labels are
/// turned into clusters.
///
/// [`collect_and_refine`] splits each cluster by precursor mass alone, which
/// can leave an interval whose members are not linked to one another -- they
/// shared a DBSCAN cluster only through a spectrum the split moved into a
/// different interval. Checking that requires the adjacency the clustering
/// path already computed, so each path hands over its own representation
/// rather than rebuilding one.
pub(crate) enum BatchLinks<'a> {
    /// Row-major `n * n` similarity matrix with only the upper triangle
    /// populated, as produced by [`compute_similarity_matrix`].
    UpperTriangular {
        similarity: &'a [f32],
        n: usize,
        min_similarity: f32,
    },
    /// Bit matrix; row `p` occupies `[p * words_per_vertex..]` and bit `q` is
    /// set iff `p` and `q` cleared the similarity threshold.
    Bits {
        bits: &'a [usize],
        words_per_vertex: usize,
    },
    /// Sorted, deduplicated adjacency lists built from an edge list.
    Adjacency(Vec<Vec<usize>>),
    /// The path cannot hand over an adjacency in a form this understands
    /// (the GPU packed layout); the connectivity re-check is skipped and
    /// behaviour matches the mass-only split.
    Unavailable,
}

impl BatchLinks<'_> {
    pub(crate) fn from_edges(n: usize, edges: &[Edge]) -> Self {
        let mut degree = vec![0usize; n];
        for edge in edges {
            degree[edge.source_id] += 1;
            degree[edge.target_id] += 1;
        }
        let mut adj: Vec<Vec<usize>> = degree.into_iter().map(Vec::with_capacity).collect();
        for edge in edges {
            adj[edge.source_id].push(edge.target_id);
            adj[edge.target_id].push(edge.source_id);
        }
        adj.par_iter_mut().with_min_len(256).for_each(|list| {
            list.sort_unstable();
            list.dedup();
        });
        BatchLinks::Adjacency(adj)
    }

    fn linked(&self, i: usize, j: usize) -> bool {
        match self {
            Self::UpperTriangular {
                similarity,
                n,
                min_similarity,
            } => {
                let (r, c) = if i <= j { (i, j) } else { (j, i) };
                similarity[r * n + c] >= *min_similarity
            }
            Self::Bits {
                bits,
                words_per_vertex,
            } => bits[i * words_per_vertex..(i + 1) * words_per_vertex].is_bit_set(j),
            Self::Adjacency(adj) => adj[i].binary_search(&j).is_ok(),
            Self::Unavailable => false,
        }
    }
}

/// Minimum number of shared fragment peaks a candidate edge needs, on top
/// of passing the cosine threshold ([`ClusterEngine::min_shared_peaks`]).
///
/// A high cosine that rests on two or three matched peaks says little: any
/// pair of sparse spectra sharing their base peak scores well. The check
/// counts peaks matched one-to-one within the fragment tolerance on the
/// preprocessed peaks, so it is exact rather than a count of shared hash
/// buckets, and it only runs on pairs that already passed the cosine.
pub(crate) struct SharedPeaks<'a> {
    spectra: &'a [MSNSpectrum],
    tolerance: MassTolerance,
    min: usize,
}

impl<'a> SharedPeaks<'a> {
    /// `None` when the check is off (`min == 0`).
    pub(crate) fn new(
        spectra: &'a [MSNSpectrum],
        tolerance: MassTolerance,
        min: usize,
    ) -> Option<Self> {
        (min > 0).then_some(Self {
            spectra,
            tolerance,
            min,
        })
    }

    pub(crate) fn ok(&self, i: usize, j: usize) -> bool {
        matched_peaks(
            &self.spectra[i].spectrum.peaks,
            &self.spectra[j].spectrum.peaks,
            self.tolerance,
        ) >= self.min
    }
}

/// Peaks of two m/z-sorted lists matched one-to-one within `tolerance`.
pub(crate) fn matched_peaks(
    a: &[crate::Peak],
    b: &[crate::Peak],
    tolerance: MassTolerance,
) -> usize {
    let (mut i, mut j, mut matched) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i].mz, b[j].mz);
        if (x - y).abs() <= tolerance.tolerance_at(x.max(y)) {
            matched += 1;
            i += 1;
            j += 1;
        } else if x < y {
            i += 1;
        } else {
            j += 1;
        }
    }
    matched
}

/// Clears the bits of pairs failing `shared` in a symmetric bit matrix
/// (diagonal untouched).
fn prune_bits(bits: &mut [usize], n: usize, words_per_vertex: usize, shared: &SharedPeaks) {
    for i in 0..n {
        let mut j = i + 1;
        while let Some(next) =
            bits[i * words_per_vertex..(i + 1) * words_per_vertex].next_set_bit(j)
        {
            if next >= n {
                break;
            }
            if !shared.ok(i, next) {
                bits[i * words_per_vertex..(i + 1) * words_per_vertex].unset_bit(next);
                bits[next * words_per_vertex..(next + 1) * words_per_vertex].unset_bit(i);
            }
            j = next + 1;
        }
    }
}

/// Zeroes the entries of pairs at or above `min_similarity` that fail
/// `shared`, in a row-major `n * n` matrix with the upper triangle populated.
fn prune_upper_triangular(
    similarity: &mut [f32],
    n: usize,
    min_similarity: f32,
    shared: &SharedPeaks,
) {
    for i in 0..n {
        for j in (i + 1)..n {
            if similarity[i * n + j] >= min_similarity && !shared.ok(i, j) {
                similarity[i * n + j] = 0.0;
            }
        }
    }
}

#[cfg(feature = "gpu")]
fn prune_packed(similarity: &mut [f32], n: usize, min_similarity: f32, shared: &SharedPeaks) {
    for i in 0..n {
        for j in (i + 1)..n {
            let idx = super::dbscan::packed_upper_idx(i, j, n);
            if similarity[idx] >= min_similarity && !shared.ok(i, j) {
                similarity[idx] = 0.0;
            }
        }
    }
}

/// A clustered spectrum: `(cluster, spectrum id, cosine to its cluster's
/// representative)`. The cosine is NaN unless
/// [`ClusterEngine::representative_floor`] is set.
pub(crate) type Assignment = (usize, u64, f32);

/// What happens to a batch's clusters after DBSCAN and the mass split
/// ([`finish_clusters`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterPost {
    /// Split clusters by complete linkage at this similarity, so every pair
    /// within a cluster reaches it ([`ClusterEngine::complete_linkage`]).
    pub complete_linkage: Option<f32>,
    /// See [`ClusterEngine::representative_floor`].
    pub representative_floor: Option<f32>,
    /// Fragment tolerance for the exact cosine.
    pub tolerance: MassTolerance,
    /// Pairs sharing fewer peaks count as unlinked; see [`SharedPeaks`].
    pub min_shared_peaks: usize,
    /// Which similarities the steps work on; see [`LinkageSimilarity`].
    pub similarity: LinkageSimilarity,
}

/// Which similarities complete linkage and the representative floor use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinkageSimilarity {
    /// Recompute the exact cosine between all members of each cluster, on
    /// the preprocessed peaks at the fragment tolerance.
    #[default]
    Exact,
    /// Reuse the similarities the neighbour search already computed for the
    /// DBSCAN graph; pairs that are not edges count as 0. Complete linkage
    /// cut at the threshold only needs the pairs at or above it (any pair
    /// below it blocks a merge whatever its value), so with the same
    /// similarity this gives the same clusters as running complete linkage
    /// on the whole precursor window, without a second pass. Falls back to
    /// [`LinkageSimilarity::Exact`] where a path hands over no scores (the
    /// GPU packed layout).
    Graph,
}

/// Every spectrum's edges as `(neighbour, score)`, sorted by neighbour and
/// without repeats, in one flat array: spectrum `i` owns
/// `entries[start[i]..start[i] + len[i]]`.
pub(crate) struct EdgeLists {
    start: Vec<usize>,
    len: Vec<u32>,
    entries: Vec<(u32, f32)>,
}

impl EdgeLists {
    /// Builds the lists in parallel. Each chunk of `edges` writes to
    /// positions fixed by per-chunk degree counts, so every list receives its
    /// entries in exactly the order a sequential pass over `edges` would push
    /// them, and the per-list sort then gives the same result as one.
    pub(crate) fn from_edges(n: usize, edges: &[Edge]) -> Self {
        assert!(n <= u32::MAX as usize, "batch too large for u32 edge lists");
        const CHUNK: usize = 1 << 20;
        let chunks: Vec<&[Edge]> = edges.chunks(CHUNK).collect();
        let counts: Vec<Vec<u32>> = chunks
            .par_iter()
            .map(|chunk| {
                let mut c = vec![0u32; n];
                for e in *chunk {
                    c[e.source_id] += 1;
                    c[e.target_id] += 1;
                }
                c
            })
            .collect();
        let mut start = vec![0usize; n + 1];
        for i in 0..n {
            start[i + 1] = start[i] + counts.iter().map(|c| c[i] as usize).sum::<usize>();
        }
        // Where each chunk starts writing in each list.
        let mut cursors: Vec<Vec<usize>> = Vec::with_capacity(chunks.len());
        let mut running = start[..n].to_vec();
        for c in &counts {
            cursors.push(running.clone());
            for i in 0..n {
                running[i] += c[i] as usize;
            }
        }
        drop(counts);
        let total = start[n];
        let mut entries: Vec<(u32, f32)> = Vec::with_capacity(total);
        struct Out(*mut (u32, f32));
        unsafe impl Sync for Out {}
        let out = Out(entries.as_mut_ptr());
        chunks
            .par_iter()
            .zip(cursors.into_par_iter())
            .for_each(|(chunk, mut cur)| {
                let out = &out;
                for e in *chunk {
                    // SAFETY: the cursors of different chunks cover disjoint
                    // ranges of each list, all within `total`, and every slot is
                    // written exactly once before `set_len` below.
                    unsafe {
                        out.0
                            .add(cur[e.source_id])
                            .write((e.target_id as u32, e.score));
                        out.0
                            .add(cur[e.target_id])
                            .write((e.source_id as u32, e.score));
                    }
                    cur[e.source_id] += 1;
                    cur[e.target_id] += 1;
                }
            });
        // SAFETY: all `total` slots were initialised above.
        unsafe { entries.set_len(total) };
        let mut lists: Vec<&mut [(u32, f32)]> = Vec::with_capacity(n);
        let mut rest = entries.as_mut_slice();
        for i in 0..n {
            let (head, tail) = rest.split_at_mut(start[i + 1] - start[i]);
            lists.push(head);
            rest = tail;
        }
        let len: Vec<u32> = lists
            .into_par_iter()
            .with_min_len(256)
            .map(|list| {
                list.sort_unstable_by_key(|&(j, _)| j);
                let mut kept = 0usize;
                for r in 0..list.len() {
                    if kept == 0 || list[kept - 1].0 != list[r].0 {
                        list[kept] = list[r];
                        kept += 1;
                    }
                }
                kept as u32
            })
            .collect();
        start.truncate(n);
        Self {
            start,
            len,
            entries,
        }
    }

    pub(crate) fn list(&self, i: usize) -> &[(u32, f32)] {
        &self.entries[self.start[i]..self.start[i] + self.len[i] as usize]
    }
}

/// The similarities the DBSCAN step computed for one batch, for
/// [`LinkageSimilarity::Graph`]. Indices are positions in the batch.
pub(crate) enum LinkScores<'a> {
    /// Row-major `n * n` matrix with the upper triangle populated; a pair
    /// only counts if the batch's [`BatchLinks`] links it, so the mass window
    /// and `min_shared_peaks` apply exactly as they did for DBSCAN.
    Matrix { similarity: &'a [f32], n: usize },
    /// Per spectrum, its edges as `(neighbour, score)` sorted by neighbour.
    Lists(EdgeLists),
    /// No scores available; the exact cosine is used instead.
    Unavailable,
}

impl LinkScores<'_> {
    /// From an edge list that already passed every edge filter.
    pub(crate) fn from_edges(n: usize, edges: &[Edge]) -> Self {
        LinkScores::Lists(EdgeLists::from_edges(n, edges))
    }

    fn available(&self, links: &BatchLinks) -> bool {
        match self {
            Self::Unavailable => false,
            Self::Matrix { .. } => !matches!(links, BatchLinks::Unavailable),
            Self::Lists(_) => true,
        }
    }

    fn score(&self, links: &BatchLinks, i: usize, j: usize) -> f32 {
        match self {
            Self::Matrix { similarity, n } => {
                if links.linked(i, j) {
                    let (r, c) = if i <= j { (i, j) } else { (j, i) };
                    similarity[r * n + c]
                } else {
                    0.0
                }
            }
            Self::Lists(lists) => {
                let list = lists.list(i);
                list.binary_search_by_key(&(j as u32), |&(k, _)| k)
                    .map_or(0.0, |p| list[p].1)
            }
            Self::Unavailable => 0.0,
        }
    }
}

/// Groups at least this large fill their graph similarities in parallel.
const PAR_GRAPH_SIM_MIN: usize = 2048;

/// Rows of the lower triangle one parallel task mirrors; short rows near the
/// top would otherwise each be a task of their own.
const MIRROR_ROWS_PER_TASK: usize = 64;

/// [`PAR_GRAPH_SIM_MIN`], lowered by a test to reach the parallel path.
static GRAPH_SIM_PAR_MIN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(PAR_GRAPH_SIM_MIN);

/// Row-major `k * k` graph similarities between `members` (indices into the
/// batch); see [`LinkageSimilarity::Graph`].
fn graph_similarities(members: &[usize], links: &BatchLinks, scores: &LinkScores) -> Vec<f32> {
    let k = members.len();
    let mut sim = vec![0.0f32; k * k];
    // With edge lists, walk each member's list once instead of k^2 binary
    // searches; the same (first) score per pair either way.
    if let (LinkScores::Lists(lists), true) = (scores, k > 32) {
        let local: rustc_hash::FxHashMap<usize, usize> =
            members.iter().enumerate().map(|(i, &m)| (m, i)).collect();
        // Upper triangle row by row (each row from its own list), then the
        // lower triangle mirrored from it, both in parallel for large k.
        let fill_row = |a: usize, row: &mut [f32]| {
            row[a] = 1.0;
            // Pair (a, b), a < b, takes the score from a's list, as `score`
            // does below.
            for &(j, s) in lists.list(members[a]) {
                if let Some(&b) = local.get(&(j as usize)) {
                    if a < b {
                        row[b] = s;
                    }
                }
            }
        };
        if k >= GRAPH_SIM_PAR_MIN.load(std::sync::atomic::Ordering::Relaxed) {
            sim.par_chunks_mut(k)
                .enumerate()
                .for_each(|(a, row)| fill_row(a, row));
            struct Shared(*mut f32);
            unsafe impl Sync for Shared {}
            let base = Shared(sim.as_mut_ptr());
            (1..k)
                .into_par_iter()
                .with_min_len(MIRROR_ROWS_PER_TASK)
                .for_each(|b| {
                    let base = &base;
                    for a in 0..b {
                        // SAFETY: row b's lower part (a < b) is written only
                        // here, by this task; the upper-triangle entries read
                        // (row a, column b > a) are never written in this pass.
                        unsafe { *base.0.add(b * k + a) = *base.0.add(a * k + b) };
                    }
                });
        } else {
            for (a, row) in sim.chunks_mut(k).enumerate() {
                fill_row(a, row);
            }
            for b in 1..k {
                for a in 0..b {
                    sim[b * k + a] = sim[a * k + b];
                }
            }
        }
        return sim;
    }
    for a in 0..k {
        sim[a * k + a] = 1.0;
        for b in (a + 1)..k {
            let s = scores.score(links, members[a], members[b]);
            sim[a * k + b] = s;
            sim[b * k + a] = s;
        }
    }
    sim
}

/// Applies [`ClusterPost`] to one batch's clusters.
///
/// Both steps work on the exact cosine between members, computed on the
/// preprocessed peaks at the fragment tolerance (not the hashed vectors the
/// clustering itself used), with pairs failing `min_shared_peaks` treated as
/// unlinked -- or, with [`LinkageSimilarity::Graph`], on the similarities in
/// `graph` that the neighbour search already computed:
///
/// 1. With `complete_linkage`, each cluster is split by complete-linkage
///    agglomerative clustering cut at that similarity: every pair in a
///    resulting cluster reaches it, and a spectrum that could join several
///    such groups goes wherever the agglomeration puts it.
/// 2. With `representative_floor`, each cluster gets its medoid as
///    representative, listed first, and members below the floor to it are
///    split off and treated the same way.
///
/// A spectrum left on its own is unclustered. Without either step,
/// assignments pass through with a NaN representative cosine.
fn finish_clusters(
    (assignments, n_clusters): (Vec<(usize, u64)>, usize),
    spectra: &[MSNSpectrum],
    post: Option<ClusterPost>,
    graph: (&BatchLinks, &LinkScores),
) -> (Vec<Assignment>, usize) {
    let Some(post) = post else {
        return (
            assignments
                .into_iter()
                .map(|(c, id)| (c, id, f32::NAN))
                .collect(),
            n_clusters,
        );
    };
    let position: std::collections::HashMap<u64, usize> =
        spectra.iter().enumerate().map(|(i, s)| (s.id, i)).collect();
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n_clusters];
    for (cluster, id) in assignments {
        groups[cluster].push(position[&id]);
    }
    let (links, scores) = graph;
    // Clusters are independent, so split them in parallel (a large batch
    // otherwise runs this on one thread), then number them in order.
    let split = |group: &Vec<usize>| -> Vec<(Vec<usize>, Vec<f32>)> {
        let k = group.len();
        let sim = if post.similarity == LinkageSimilarity::Graph && scores.available(links) {
            graph_similarities(group, links, scores)
        } else {
            exact_similarities(group, spectra, post)
        };
        match (post.complete_linkage, post.representative_floor) {
            // Nothing needs the matrix afterwards: let the chain consume it.
            (Some(threshold), None) => complete_linkage_clusters_owned(sim, k, threshold)
                .into_iter()
                .filter(|p| p.len() >= 2)
                .map(|p| {
                    let n = p.len();
                    (p, vec![f32::NAN; n])
                })
                .collect(),
            (linkage, floor) => {
                let parts = match linkage {
                    Some(threshold) => complete_linkage_clusters(&sim, k, threshold),
                    None => vec![(0..k).collect()],
                };
                parts
                    .into_iter()
                    .filter(|p| p.len() >= 2)
                    .flat_map(|part| match floor {
                        Some(floor) => split_by_representative(&part, &sim, k, floor),
                        None => {
                            let n = part.len();
                            vec![(part, vec![f32::NAN; n])]
                        }
                    })
                    .collect()
            }
        }
    };
    let groups: Vec<&Vec<usize>> = groups.iter().filter(|g| g.len() >= 2).collect();
    let emitted: Vec<Vec<(Vec<usize>, Vec<f32>)>> = groups.par_iter().map(|g| split(g)).collect();
    let mut out = Vec::new();
    let mut next_cluster = 0;
    for (group, parts) in groups.iter().zip(emitted) {
        for (members, cosines) in parts {
            for (&local, cosine) in members.iter().zip(cosines) {
                out.push((next_cluster, spectra[group[local]].id, cosine));
            }
            next_cluster += 1;
        }
    }
    (out, next_cluster)
}

/// Row-major `k * k` exact cosines between `members` (indices into
/// `spectra`); pairs failing `post.min_shared_peaks` are set to 0.
fn exact_similarities(members: &[usize], spectra: &[MSNSpectrum], post: ClusterPost) -> Vec<f32> {
    let k = members.len();
    let soas: Vec<_> = members
        .iter()
        .map(|&m| {
            let mut soa = spectra[m].spectrum.to_soa(post.tolerance);
            soa.l2_normalize();
            soa
        })
        .collect();
    let mut sim = vec![0.0f32; k * k];
    for a in 0..k {
        sim[a * k + a] = 1.0;
        for b in (a + 1)..k {
            let shared_ok = post.min_shared_peaks == 0
                || matched_peaks(
                    &spectra[members[a]].spectrum.peaks,
                    &spectra[members[b]].spectrum.peaks,
                    post.tolerance,
                ) >= post.min_shared_peaks;
            let cosine = if shared_ok {
                crate::clustering::similarities::branching_cosine_sim(
                    &soas[a].mz_bins,
                    &soas[a].intensities,
                    &soas[b].mz_bins,
                    &soas[b].intensities,
                )
            } else {
                0.0
            };
            sim[a * k + b] = cosine;
            sim[b * k + a] = cosine;
        }
    }
    sim
}

/// Complete-linkage agglomerative clustering of `k` items with row-major
/// similarities `sim`, cut at `threshold`: returns groups in which every
/// pair has similarity >= `threshold`.
///
/// Uses the nearest-neighbour chain algorithm, which gives the same
/// hierarchy as naive agglomeration for complete linkage (it is reducible)
/// in O(k^2) time instead of O(k^3). It finds merges in no global order, so
/// the full hierarchy is built and then cut: complete linkage is monotone
/// (a merge is never more similar than the merges below it), so the groups
/// at `threshold` are exactly those joined by merges reaching it.
fn complete_linkage_clusters(sim: &[f32], k: usize, threshold: f32) -> Vec<Vec<usize>> {
    complete_linkage_clusters_owned(sim.to_vec(), k, threshold)
}

/// [`complete_linkage_clusters`], working in place on `sim`.
fn complete_linkage_clusters_owned(sim: Vec<f32>, k: usize, threshold: f32) -> Vec<Vec<usize>> {
    // Cluster-to-cluster similarity: the minimum over member pairs. Row `i`
    // stands for the cluster that item `i` was the surviving index of.
    let mut s = sim;
    let mut active = vec![true; k];
    let mut remaining = k;
    let mut chain: Vec<usize> = Vec::new();
    let mut groups = UnionFind::new(k);

    while remaining > 1 {
        if chain.is_empty() {
            chain.push(active.iter().position(|&a| a).expect("remaining > 1"));
        }
        let a = *chain.last().expect("chain is non-empty");
        let previous = chain.len().checked_sub(2).map(|i| chain[i]);
        // Nearest (most similar) active neighbour of `a`; ties go to the
        // previous chain element so the chain cannot cycle.
        let mut best = previous;
        let mut best_sim = previous.map_or(f32::NEG_INFINITY, |p| s[a * k + p]);
        for c in (0..k).filter(|&c| active[c] && c != a) {
            if s[a * k + c] > best_sim {
                best = Some(c);
                best_sim = s[a * k + c];
            }
        }
        let b = best.expect("another active cluster exists");
        if Some(b) != previous {
            chain.push(b);
            continue;
        }
        // `a` and `b` are reciprocal nearest neighbours: merge them.
        chain.pop();
        chain.pop();
        if best_sim >= threshold {
            groups.union(a, b);
        }
        let (keep, gone) = if a < b { (a, b) } else { (b, a) };
        for c in (0..k).filter(|&c| active[c] && c != keep && c != gone) {
            let merged = s[keep * k + c].min(s[gone * k + c]);
            s[keep * k + c] = merged;
            s[c * k + keep] = merged;
        }
        active[gone] = false;
        remaining -= 1;
    }

    let mut by_root: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in 0..k {
        by_root.entry(groups.find(i)).or_default().push(i);
    }
    by_root.into_values().collect()
}

/// See [`finish_clusters`]. `part` holds local indices into the `k * k`
/// matrix `sim`; returns `(members, cosine to the first)` per resulting
/// cluster of two or more.
fn split_by_representative(
    part: &[usize],
    sim: &[f32],
    k: usize,
    floor: f32,
) -> Vec<(Vec<usize>, Vec<f32>)> {
    let mut out = Vec::new();
    let mut todo = vec![part.to_vec()];
    while let Some(group) = todo.pop() {
        if group.len() < 2 {
            continue;
        }
        let summed = |a: usize| group.iter().map(|&x| sim[a * k + x]).sum::<f32>();
        let mut medoid = group[0];
        for &candidate in &group[1..] {
            if summed(candidate) > summed(medoid) {
                medoid = candidate;
            }
        }
        let (keep, rest): (Vec<usize>, Vec<usize>) = group
            .iter()
            .partition(|&&x| x == medoid || sim[medoid * k + x] >= floor);
        if keep.len() >= 2 {
            let ordered: Vec<usize> = std::iter::once(medoid)
                .chain(keep.into_iter().filter(|&x| x != medoid))
                .collect();
            let cosines = ordered.iter().map(|&x| sim[medoid * k + x]).collect();
            out.push((ordered, cosines));
        }
        if !rest.is_empty() {
            todo.push(rest);
        }
    }
    out
}

/// Disjoint-set over `0..n`, used to find the connected components of one
/// mass interval.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent[ra] = rb;
        }
    }
}

/// True when `spectra` is in ascending neutral-mass order, which
/// [`windowed_mass_edges`] requires. Batches normally arrive that way from
/// `split_on_mz_and_charge`, but when `rt_tolerance` is set that function
/// re-sorts each m/z group by retention time before splitting it, so the
/// property has to be checked rather than assumed.
fn is_mass_sorted(spectra: &[MSNSpectrum]) -> bool {
    spectra
        .windows(2)
        .all(|w| w[0].get_neutral_mass() <= w[1].get_neutral_mass())
}

/// Dense DBSCAN restricted to pairs whose precursor masses are within
/// tolerance of each other.
///
/// The unrestricted dense path materialises the whole `n * n` similarity
/// matrix and thresholds on cosine similarity alone, so it produces edges
/// between spectra whose precursor masses already disqualify them from
/// sharing a cluster. Those edges are not merely wasted work: at
/// `MIN_NEIGHBORS = 2` a single one is enough to make a core point, letting
/// a cluster expand through a spectrum it should never have reached, and the
/// mass split afterwards can only cut the result up by mass -- it cannot
/// undo the expansion. Measured on PXD021518, 78% of the spectra that ended
/// up unlinked inside their own cluster got there through such an edge.
///
/// [`windowed_mass_edges`] with no dense-window fallback is exactly the same
/// computation restricted to the admissible pairs -- an exact range join,
/// not an approximation -- so this both removes those edges and skips the
/// matmul work they came from. It also never allocates the `n * n` f32
/// matrix; a 27,832-spectrum partition needed 3.1 GB for that alone.
///
/// How many largest-item costs [`run_within_budget`] lets run at once.
/// Measured on the full PXD000561 selection (low-mem, 80 threads, proteomics
/// preset): 1 -> 143 s / 13.2 GB, 2 -> 114 s / 15.4 GB, 4 -> 95 s / 19.3 GB,
/// 8 -> 99 s / 23.3 GB.
const BUDGET_LARGEST_MULTIPLE: u128 = 4;

/// Runs `f` on every item and returns the results in input order, several
/// items at a time while the summed cost of the running items stays within
/// [`BUDGET_LARGEST_MULTIPLE`] times the largest item's, the cost of an item
/// being `size(item)^2` (its dense matrices and, at large epsilon, its edge
/// lists). A single large item leaves most threads idle in its serial stages
/// (edge-list assembly, refinement, its largest cluster's linkage), so
/// several have to share the machine; the cap keeps peak memory to a few
/// times one item's instead of all of them at once.
pub(crate) fn run_within_budget<I: Sync, T: Send>(
    items: &[I],
    size: impl Fn(&I) -> usize + Sync,
    f: impl Fn(&I) -> T + Sync,
) -> Vec<T> {
    use std::sync::{Condvar, Mutex};
    let cost = |n: usize| (n as u128) * (n as u128);
    let costs: Vec<u128> = items.iter().map(|it| cost(size(it))).collect();
    let budget = costs.iter().copied().max().unwrap_or(0) * BUDGET_LARGEST_MULTIPLE;
    // Largest first, so it runs alone at the start instead of waiting for a
    // gap at the end.
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(costs[i]));
    let slots: Vec<Mutex<Option<T>>> = items.iter().map(|_| Mutex::new(None)).collect();
    let state = Mutex::new((0usize, 0u128)); // (next position in `order`, cost running)
    let freed = Condvar::new();
    let workers = rayon::current_num_threads()
        .clamp(1, 16)
        .min(items.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let (i, c) = {
                        let mut st = state.lock().expect("budget lock");
                        loop {
                            if st.0 >= order.len() {
                                return;
                            }
                            let i = order[st.0];
                            let c = costs[i];
                            if st.1 == 0 || st.1 + c <= budget {
                                st.0 += 1;
                                st.1 += c;
                                break (i, c);
                            }
                            st = freed.wait(st).expect("budget lock");
                        }
                    };
                    let result = f(&items[i]);
                    *slots[i].lock().expect("slot lock") = Some(result);
                    state.lock().expect("budget lock").1 -= c;
                    freed.notify_all();
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().expect("slot lock").expect("every item ran"))
        .collect()
}

/// Returns the labels, the bit matrix's `words_per_vertex` and the edges
/// (for [`LinkageSimilarity::Graph`]), leaving the adjacency in `bit_matrix`
/// so the caller can hand it to [`collect_and_refine`].
fn windowed_dense_labels(
    spectral_buffer: &[f32],
    hash_size: usize,
    spectra: &[MSNSpectrum],
    mz_tolerance: MassTolerance,
    epsilon: f32,
    bit_matrix: &mut Vec<usize>,
    shared: Option<&SharedPeaks>,
) -> (Vec<ClusterLabel>, usize, Vec<Edge>) {
    let n_spectra = spectra.len();
    let words_per_vertex = n_spectra.div_ceil(WORDSIZE);
    bit_matrix.clear();
    bit_matrix.resize(n_spectra * words_per_vertex, 0);

    let neutral_masses: Vec<f64> = spectra.iter().map(|s| s.get_neutral_mass()).collect();
    let mut edges = windowed_mass_edges(
        spectral_buffer,
        hash_size,
        &neutral_masses,
        mz_tolerance,
        epsilon,
        WINDOWED_EDGES_BLOCK_SIZE,
        // No IVF fallback: this path must stay exact.
        usize::MAX,
    );
    if let Some(s) = shared {
        edges.retain(|e| s.ok(e.source_id, e.target_id));
    }

    for edge in &edges {
        bit_matrix[edge.source_id * words_per_vertex..(edge.source_id + 1) * words_per_vertex]
            .set_bit(edge.target_id);
        bit_matrix[edge.target_id * words_per_vertex..(edge.target_id + 1) * words_per_vertex]
            .set_bit(edge.source_id);
    }
    // The full-matrix path sets the diagonal too (a normalized vector's
    // self-similarity is 1.0), and `dbscan_bitmatrix` counts it towards
    // `min_pts`, so set it here for the same neighbour counts.
    for i in 0..n_spectra {
        bit_matrix[i * words_per_vertex..(i + 1) * words_per_vertex].set_bit(i);
    }

    (
        dbscan_bitmatrix(bit_matrix, n_spectra, MIN_NEIGHBORS, words_per_vertex),
        words_per_vertex,
        edges,
    )
}

/// Builds the DBSCAN adjacency from a full similarity matrix, admitting only
/// pairs within the precursor-mass window.
///
/// The mass filter is what [`windowed_dense_labels`] achieves by not
/// computing the inadmissible pairs at all; for a partition small enough
/// that the triangular matmul is the cheaper way to get the similarities,
/// this applies the identical rule to its output instead. Restricting the
/// scan to `i + 1..window_ends[i]` also makes the bit-setting pass
/// proportional to local density rather than to `n^2`.
fn dense_labels_mass_filtered(
    similarity_matrix: &[f32],
    n_spectra: usize,
    min_similarity: f32,
    window_ends: &[usize],
    bit_matrix: &mut Vec<usize>,
    shared: Option<&SharedPeaks>,
) -> (Vec<ClusterLabel>, usize) {
    let words_per_vertex = n_spectra.div_ceil(WORDSIZE);
    bit_matrix.clear();
    bit_matrix.resize(n_spectra * words_per_vertex, 0);

    for i in 0..n_spectra {
        bit_matrix[i * words_per_vertex..(i + 1) * words_per_vertex].set_bit(i);
        for j in (i + 1)..window_ends[i] {
            if similarity_matrix[i * n_spectra + j] >= min_similarity
                && shared.is_none_or(|s| s.ok(i, j))
            {
                bit_matrix[i * words_per_vertex..(i + 1) * words_per_vertex].set_bit(j);
                bit_matrix[j * words_per_vertex..(j + 1) * words_per_vertex].set_bit(i);
            }
        }
    }

    (
        dbscan_bitmatrix(bit_matrix, n_spectra, MIN_NEIGHBORS, words_per_vertex),
        words_per_vertex,
    )
}

/// What the shared neighbours of two linked spectra are measured against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OverlapMeasure {
    /// Against the union of the two neighbourhoods (Jaccard index).
    #[default]
    Jaccard,
    /// Against the smaller neighbourhood. A spectrum on the rim of a group,
    /// with few links that all lead into the group, then overlaps fully
    /// with a spectrum at its centre, where the Jaccard index would be low.
    Smaller,
}

/// [`ClusterEngine::min_neighbor_overlap`] with its measure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OverlapRule {
    min_overlap: f32,
    measure: OverlapMeasure,
}

#[cfg(test)]
impl From<f32> for OverlapRule {
    fn from(min_overlap: f32) -> Self {
        Self {
            min_overlap,
            measure: OverlapMeasure::Jaccard,
        }
    }
}

/// Unions the linked pairs of one mass interval whose neighbourhoods overlap
/// enough ([`ClusterEngine::min_neighbor_overlap`]).
///
/// A spectrum's neighbourhood is itself plus the interval members it is
/// linked to; a link is kept when the overlap of its two ends'
/// neighbourhoods, measured as [`OverlapMeasure`] says, reaches the minimum. Two replicates of one analyte share
/// most of their neighbours, while a link bridging two otherwise separate
/// groups shares almost none, so this cuts chains without touching dense
/// groups or isolated pairs (whose index is 1).
fn union_overlapping_neighbors(
    uf: &mut UnionFind,
    members: &[usize],
    links: &BatchLinks,
    position_in_interval: &mut [u32],
    rule: OverlapRule,
) {
    let k = members.len();
    let mut neighbors: Vec<Vec<u32>> = (0..k).map(|p| vec![p as u32]).collect();
    match links {
        BatchLinks::Adjacency(adj) => {
            for (p, &member) in members.iter().enumerate() {
                position_in_interval[member] = p as u32;
            }
            for (p, &member) in members.iter().enumerate() {
                for &neighbor in &adj[member] {
                    let q = position_in_interval[neighbor];
                    if q != u32::MAX && q as usize != p {
                        neighbors[p].push(q);
                    }
                }
            }
            for &member in members {
                position_in_interval[member] = u32::MAX;
            }
        }
        _ => {
            for p in 0..k {
                for q in (p + 1)..k {
                    if links.linked(members[p], members[q]) {
                        neighbors[p].push(q as u32);
                        neighbors[q].push(p as u32);
                    }
                }
            }
        }
    }
    for list in neighbors.iter_mut() {
        list.sort_unstable();
        list.dedup();
    }
    for p in 0..k {
        for &q in &neighbors[p] {
            let q = q as usize;
            // Only connectivity matters, so a link between two spectra that
            // are already joined decides nothing. In a dense group almost
            // every link is skipped here, which is what keeps this from
            // costing links x neighbours.
            if q <= p || uf.find(p) == uf.find(q) {
                continue;
            }
            let (a, b) = (&neighbors[p], &neighbors[q]);
            let needed = rule.shared_needed(a.len(), b.len());
            if shares_at_least(a, b, needed) {
                uf.union(p, q);
            }
        }
    }
}

impl OverlapRule {
    fn holds(&self, shared: usize, a: usize, b: usize) -> bool {
        let against = match self.measure {
            OverlapMeasure::Jaccard => a + b - shared,
            OverlapMeasure::Smaller => a.min(b),
        };
        // In f64 with a margin, so that a pair sitting exactly on the
        // minimum passes whatever the neighbourhood size: 0.3 as an f32 is
        // slightly above 0.3, which would otherwise pass 3 of 10 and fail
        // 30 of 100.
        shared as f64 >= self.min_overlap as f64 * against as f64 * (1.0 - 1e-6)
    }

    /// Fewest shared neighbours with which two neighbourhoods of sizes `a`
    /// and `b` overlap enough; more than `min(a, b)` when no count does.
    /// [`Self::holds`] can only turn true as `shared` grows, so this is a
    /// binary search over it.
    fn shared_needed(&self, a: usize, b: usize) -> usize {
        let (mut low, mut high) = (0, a.min(b) + 1);
        while low < high {
            let middle = (low + high) / 2;
            if self.holds(middle, a, b) {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        low
    }
}

/// Whether two sorted, deduplicated lists share at least `needed` values,
/// stopping as soon as that is decided either way.
fn shares_at_least(a: &[u32], b: &[u32], needed: usize) -> bool {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if needed == 0 {
        return true;
    }
    if needed > small.len() {
        return false;
    }
    let mut shared = 0;
    if large.len() / 16 > small.len() {
        // Lists of very different length: look each value of the short one
        // up in what is left of the long one.
        let mut rest = large;
        for (done, value) in small.iter().enumerate() {
            let at = rest.partition_point(|x| x < value);
            rest = &rest[at..];
            if rest.first() == Some(value) {
                shared += 1;
                if shared >= needed {
                    return true;
                }
            } else if shared + (small.len() - done - 1) < needed {
                return false;
            }
        }
        return false;
    }
    let (mut x, mut y) = (0, 0);
    while x < small.len() && y < large.len() {
        match small[x].cmp(&large[y]) {
            std::cmp::Ordering::Less => {
                x += 1;
                // `small[x - 1]` is in no later position of `large`.
                if shared + (small.len() - x) < needed {
                    return false;
                }
            }
            std::cmp::Ordering::Greater => y += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                if shared >= needed {
                    return true;
                }
                x += 1;
                y += 1;
            }
        }
    }
    false
}

fn collect_and_refine(
    dbscan_labels: Vec<ClusterLabel>,
    spectra: &[MSNSpectrum],
    mz_tolerance: MassTolerance,
    links: &BatchLinks,
    overlap_rule: impl Into<OverlapRule>,
) -> (Vec<(usize, u64)>, usize) {
    let overlap_rule: OverlapRule = overlap_rule.into();
    let max_label = dbscan_labels
        .iter()
        .filter_map(|l| {
            if let ClusterLabel::Cluster(n) = l {
                Some(n + 1)
            } else {
                None
            }
        })
        .max()
        .unwrap_or(0);

    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); max_label];
    for (idx, label) in dbscan_labels.into_iter().enumerate() {
        if let ClusterLabel::Cluster(n) = label {
            groups[n].push(idx);
        }
    }

    let mut assignments: Vec<(usize, u64)> = Vec::new();
    let mut cluster_count = 0usize;
    let mut sub_data: Vec<usize> = Vec::new();
    let mut sub_offsets: Vec<usize> = Vec::new();
    let mut cluster_mzs: Vec<f64> = Vec::new();
    let mut component_of: Vec<usize> = Vec::new();
    let mut group_components: Vec<Vec<usize>> = Vec::new();
    // Batch index -> position within the interval currently being checked;
    // `u32::MAX` means "not in it". Only the entries an interval touches are
    // written and cleared, so this stays O(interval) per interval.
    let mut position_in_interval: Vec<u32> = vec![u32::MAX; spectra.len()];

    for group in groups {
        if group.len() <= 1 {
            continue;
        }
        sub_data.clear();
        sub_offsets.clear();
        sub_offsets.push(0);

        cluster_mzs.clear();
        cluster_mzs.extend(group.iter().map(|&i| spectra[i].precursor_mz));

        FlatClusters::refine_single_cluster(
            &group,
            &cluster_mzs,
            mz_tolerance,
            &mut sub_data,
            &mut sub_offsets,
        );

        for window in sub_offsets.windows(2) {
            let members = &sub_data[window[0]..window[1]];
            REFINE_INTERVALS.fetch_add(1, Ordering::Relaxed);

            if matches!(links, BatchLinks::Unavailable) {
                for &batch_idx in members {
                    assignments.push((cluster_count, spectra[batch_idx].id));
                }
                cluster_count += 1;
                continue;
            }

            // The mass split cut this cluster into intervals without looking
            // at similarity at all, so an interval can hold members that
            // were only ever connected through a spectrum now in a different
            // interval. Emit the interval's connected components instead of
            // the interval itself.
            let k = members.len();
            let mut uf = UnionFind::new(k);
            if overlap_rule.min_overlap > 0.0 {
                union_overlapping_neighbors(
                    &mut uf,
                    members,
                    links,
                    &mut position_in_interval,
                    overlap_rule,
                );
            } else {
                match links {
                    BatchLinks::Adjacency(adj) => {
                        for (p, &member) in members.iter().enumerate() {
                            position_in_interval[member] = p as u32;
                        }
                        for (p, &member) in members.iter().enumerate() {
                            for &neighbor in &adj[member] {
                                let q = position_in_interval[neighbor];
                                if q != u32::MAX {
                                    uf.union(p, q as usize);
                                }
                            }
                        }
                        for &member in members {
                            position_in_interval[member] = u32::MAX;
                        }
                    }
                    _ => {
                        for p in 0..k {
                            for q in (p + 1)..k {
                                if links.linked(members[p], members[q]) {
                                    uf.union(p, q);
                                }
                            }
                        }
                    }
                }
            }

            component_of.clear();
            component_of.resize(k, usize::MAX);
            let mut components: Vec<Vec<usize>> = Vec::new();
            for p in 0..k {
                let root = uf.find(p);
                let slot = &mut component_of[root];
                if *slot == usize::MAX {
                    *slot = components.len();
                    components.push(Vec::new());
                }
                components[*slot].push(members[p]);
            }

            if components.len() > 1 {
                REFINE_INTERVALS_SPLIT.fetch_add(1, Ordering::Relaxed);
            }
            group_components.append(&mut components);
        }

        // An orphan is a spectrum left alone once its interval was cut into
        // components. It was in this DBSCAN cluster because it had at least
        // one edge (MIN_NEIGHBORS = 2 makes one edge enough to be a core
        // point), so the interesting question is whether some other
        // component of the same cluster -- one holding a spectrum it is
        // actually linked to -- could take it without breaking the
        // precursor-mass diameter rule.
        // With the overlap rule on, most lone spectra were cut by the rule
        // rather than by the mass split, and there can be a great many of
        // them, so these diagnostics are skipped.
        for (ci, component) in group_components.iter().enumerate() {
            if component.len() != 1 || overlap_rule.min_overlap > 0.0 {
                continue;
            }
            let orphan = component[0];
            let orphan_mz = spectra[orphan].precursor_mz;
            let mut has_neighbor = false;
            let mut placeable = false;
            let mut any_neighbor_in_tolerance = false;

            for (cj, other) in group_components.iter().enumerate() {
                if cj == ci {
                    continue;
                }
                let linked_here = other.iter().any(|&m| links.linked(orphan, m));
                if !linked_here {
                    continue;
                }
                has_neighbor = true;
                if other.iter().any(|&m| {
                    let d = (spectra[m].precursor_mz - orphan_mz).abs();
                    d <= mz_tolerance.tolerance_at(spectra[m].precursor_mz.max(orphan_mz))
                }) {
                    any_neighbor_in_tolerance = true;
                }
                let lo = other
                    .iter()
                    .map(|&m| spectra[m].precursor_mz)
                    .fold(orphan_mz, f64::min);
                let hi = other
                    .iter()
                    .map(|&m| spectra[m].precursor_mz)
                    .fold(orphan_mz, f64::max);
                if hi - lo <= mz_tolerance.tolerance_at(hi) {
                    placeable = true;
                }
            }

            if has_neighbor {
                ORPHANS_WITH_NEIGHBOR.fetch_add(1, Ordering::Relaxed);
            }
            if placeable {
                ORPHANS_PLACEABLE.fetch_add(1, Ordering::Relaxed);
            }
            if has_neighbor && !any_neighbor_in_tolerance {
                ORPHANS_ALL_NEIGHBORS_OUT_OF_TOLERANCE.fetch_add(1, Ordering::Relaxed);
            }
        }

        for component in group_components.drain(..) {
            // A singleton is a spectrum the mass split had grouped with
            // spectra it has no link to; it is noise, not a cluster.
            if component.len() <= 1 {
                REFINE_SPECTRA_DROPPED.fetch_add(component.len(), Ordering::Relaxed);
                continue;
            }
            for batch_idx in component {
                assignments.push((cluster_count, spectra[batch_idx].id));
            }
            cluster_count += 1;
        }
    }

    (assignments, cluster_count)
}

/// Performs in-place L2 normalization on a flattened buffer of spectral vectors.
///
/// Each spectrum is assumed to have a fixed length defined by `stride`.
/// Normalization is computed as $v_i = \frac{v_i}{\|v\|_2}$. If the norm is
/// less than [`f32::EPSILON`], the vector is left unchanged to avoid
/// division by zero.
///
/// This is typically a prerequisite for computing cosine similarity via
/// dot product.
pub fn normalize_spectra_in_place(flat_data: &mut [f32], stride: usize) {
    for spectrum in flat_data.chunks_mut(stride) {
        let norm_sq: f32 = spectrum.iter().map(|&x| x * x).sum();
        let norm = norm_sq.sqrt();

        if norm > std::f32::EPSILON {
            for x in spectrum.iter_mut() {
                *x /= norm;
            }
        }
    }
}

/// Computes the dot product of two vectors using optimized linear algebra routines.
///
/// This function leverages the `faer` library to perform the calculation,
/// which may utilize SIMD instructions and other hardware-specific
/// optimizations.
///
/// # Panics
///
/// Panics if the lengths of `a` and `b` are not equal.
pub fn fast_dot_product(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    let a_mat = MatRef::from_column_major_slice(a, a.len(), 1);
    let b_mat = MatRef::from_column_major_slice(b, b.len(), 1);

    let c = a_mat.transpose() * b_mat;
    c[(0, 0)]
}

/// Computes the upper triangular similarity matrix for a set of spectra.
///
/// This calculates $C = A \times A^T$ where $A$ is the row-major `spectral_buffer`.
/// The computation is performed sequentially. Only the upper triangle of the
/// output matrix is populated to save computation time and memory.
///
/// The `spectral_buffer` should contain normalized vectors to ensure the
/// resulting matrix represents cosine similarities.
pub(crate) fn compute_similarity_matrix(
    similarity_matrix: &mut Vec<f32>,
    spectral_buffer: &[f32],
    hash_size: usize,
) {
    let k = hash_size;
    let m = spectral_buffer.len() / k;
    let n = m;

    if m < 2 {
        return;
    }

    similarity_matrix.clear();
    similarity_matrix.reserve(m * n);

    unsafe {
        similarity_matrix.set_len(m * n);
    }

    let a = MatRef::from_row_major_slice(spectral_buffer, m, k);
    let c = MatMut::from_row_major_slice_mut(similarity_matrix, m, n);

    triangular_matmul(
        c,
        BlockStructure::TriangularUpper,
        faer::Accum::Replace,
        a,
        BlockStructure::Rectangular,
        a.transpose(),
        BlockStructure::Rectangular,
        1.0,
        faer::Par::Seq,
    );
}

/// Computes the upper triangular similarity matrix for a set of spectra in parallel.
///
/// Similar to [`compute_similarity_matrix`], but utilizes Rayon-backed parallelism
/// within the `faer` library. This is optimized for large matrices where the
/// overhead of thread synchronization is outweighed by the throughput gains.
pub(crate) fn compute_similarity_matrix_parallel(
    similarity_matrix: &mut Vec<f32>,
    spectral_buffer: &[f32],
    hash_size: usize,
) {
    let k = hash_size;
    let m = spectral_buffer.len() / k;
    let n = m;

    if m < 2 {
        return;
    }

    similarity_matrix.clear();
    similarity_matrix.reserve(m * n);

    unsafe {
        similarity_matrix.set_len(m * n);
    }

    let a = MatRef::from_row_major_slice(spectral_buffer, m, k);
    let c = MatMut::from_row_major_slice_mut(similarity_matrix, m, n);

    triangular_matmul(
        c,
        BlockStructure::TriangularUpper,
        faer::Accum::Replace,
        a,
        BlockStructure::Rectangular,
        a.transpose(),
        BlockStructure::Rectangular,
        1.0,
        faer::Par::rayon(0),
    );
}

/// A container for a batch of mass spectra that are processed together.
///
/// Batches are typically created based on precursor properties to localize
/// similarity searches and improve cache locality.
pub struct MassSpectrumBatch {
    pub(super) batch: Vec<MSNSpectrum>,
}

/// Physical and experimental metadata associated with a mass spectrum.
pub struct SpectrumMetadata {
    /// The precursor mass-to-charge ratio.
    pub precursor_mz: f64,
    /// The time at which the spectrum was acquired.
    pub retention_time_in_seconds: f32,
    /// Index of the source file.
    pub file_index: usize,
    /// The scan number from the source file (MGF `SCANS`, mzML `scan=`), if
    /// it had a parseable one. Not guaranteed unique within a file.
    pub scan_number: Option<usize>,
    /// 0-based position of the spectrum in its source file, counted before
    /// any filtering. Unique within a file.
    pub index: usize,
    /// The spectrum's `TITLE`, or empty if it had none.
    pub title: compact_str::CompactString,
    /// The charge state of the precursor ion.
    pub charge: i8,
    /// Byte offset in the source file where this spectrum's block starts.
    /// Lets [`crate::clustering::cluster::experiment::SpectralExperiment::build_consensus_spectrum`]
    /// reparse just this spectrum's peaks on demand, without keeping every
    /// spectrum's peaks resident in RAM for the life of the run.
    pub source_byte_start: u64,
    /// Byte offset in the source file where this spectrum's block ends.
    pub source_byte_end: u64,
}

impl SpectrumMetadata {
    /// Metadata for `record`, the `index`-th spectrum of file `file_index`.
    pub fn from_record(
        record: &crate::spectrum::MassSpectralRecord,
        index: usize,
        file_index: usize,
    ) -> Self {
        let msn = record.to_msn();
        Self {
            precursor_mz: msn.precursor_mz,
            retention_time_in_seconds: msn.retention_time_in_seconds,
            file_index,
            scan_number: record
                .get_metadata("SCANS")
                .and_then(|v| v.parse::<usize>().ok()),
            index,
            title: record.get_metadata("TITLE").unwrap_or("").into(),
            charge: record.get_charge(),
            source_byte_start: record.source_byte_start,
            source_byte_end: record.source_byte_end,
        }
    }
}

/// The main engine for orchestrating large-scale spectral clustering.
///
/// `ClusterEngine` manages memory buffers and configurations for high-performance
/// clustering using DBSCAN. It supports different execution paths based on batch
/// size and hardware availability, including:
///
/// - Dense similarity matrices for medium batches.
/// - GPU acceleration via Metal/OpenCL (if enabled).
/// - Exact sparse similarity for high-resolution refinement.
/// - Approximate graph-based clustering for very large datasets ($> 30,000$ spectra).
pub struct ClusterEngine {
    /// Pre-allocated buffer for dense spectral vectors.
    pub spectral_buffer: Vec<f32>,
    /// Pre-allocated buffer for the similarity matrix.
    pub similarity_matrix_buffer: Vec<f32>,
    /// Tolerance for precursor m/z matching.
    pub mz_tolerance: MassTolerance,
    /// The DBSCAN epsilon parameter ($1 - \text{similarity threshold}$).
    pub rt_tolerance: Option<f32>,
    /// Scratch adjacency for the mass-windowed dense path, kept across
    /// batches so each one does not reallocate it.
    dense_bit_matrix: Vec<usize>,
    /// EXPERIMENTAL. When set, each batch derives its own similarity
    /// threshold instead of using `epsilon`, so that the expected number of
    /// spurious links *per spectrum* stays at this value however many
    /// candidates the batch offers.
    ///
    /// A fixed threshold does not survive growing data: with replication
    /// depth `d`, every identity in a precursor window is present in `d`
    /// copies, so a spectrum is compared against `O(d x identities)`
    /// candidates and the expected number of false links grows with the
    /// corpus while the threshold stays put. Measured on PXD000561, the
    /// disagreement rate rises from 0.28% to 0.51% as depth goes 3 -> 16
    /// while corpus growth at *constant* depth leaves it flat.
    ///
    /// The correction is the clustering analogue of a spectral E-value:
    /// holding `candidates * p0(tau) = alpha` gives
    /// `tau = (log10(alpha / candidates) - NULL_LOG10_INTERCEPT) /
    /// NULL_LOG10_SLOPE`.
    pub adaptive_alpha: Option<f32>,
    /// Null similarity tail to invert, as `(tau, log10 p0)` ascending in tau.
    /// Defaults to [`NULL_TAIL`], which was measured under a plain cosine on
    /// hashed intensities. Any change to the similarity -- a rank or binary
    /// intensity transform, a different fragment tolerance -- moves that
    /// distribution, so the table has to be re-measured alongside it or the
    /// derived threshold is meaningless.
    pub null_tail: Option<Vec<(f32, f32)>>,
    pub epsilon: f32,
    /// Maximum size of a batch to be considered "fast".
    pub batch_size_threshold: usize,
    /// Threshold for switching to approximate graph-based clustering.
    pub approximate_threshold: usize,
    /// How the IVF index is trained when a large batch has a neighbourhood
    /// too dense for the windowed matmul (see `windowed_mass_edges`).
    pub ivf_training: IvfTraining,
    /// Component used to vectorize sparse peaks.
    pub hasher: SpectrumHasher,
    /// Whether to use exact peak alignment instead of binning.
    pub exact: bool,
    /// Minimum neighbors for a DBSCAN core point.
    pub min_neighbors: usize,
    /// Minimum fragment peaks a pair must share to become an edge, on top of
    /// the cosine threshold; 0 turns the check off. See [`SharedPeaks`].
    pub min_shared_peaks: usize,
    /// Minimum overlap (0 to 1) between the neighbourhoods of two linked
    /// spectra for the link to hold a cluster together; 0 turns the check
    /// off. See [`union_overlapping_neighbors`]. Has no effect on batches
    /// clustered on the GPU, which hand over no links to check.
    pub min_neighbor_overlap: f32,
    /// What that overlap is measured against.
    pub overlap_measure: OverlapMeasure,
    /// When set, every cluster gets a representative (its medoid) and
    /// members whose exact cosine to it is below this value are split off.
    /// `Some(0.0)` picks representatives without splitting.
    pub representative_floor: Option<f32>,
    /// Split every cluster by complete linkage at the similarity threshold,
    /// so all pairs within a cluster reach it (not just a chain of pairs, as
    /// with DBSCAN alone). See [`finish_clusters`].
    pub complete_linkage: bool,
    /// Which similarities complete linkage and the representative floor use.
    pub linkage_similarity: LinkageSimilarity,
    /// Enable/disable GPU offloading.
    pub use_gpu: bool,
    /// Print timing and progress information to stdout.
    pub verbose: bool,
    pub(super) fast_batches: Vec<MassSpectrumBatch>,
    pub(super) slow_batches: Vec<MassSpectrumBatch>,
    #[cfg(feature = "gpu")]
    pub(super) gpu: Option<crate::clustering::gpu::GpuSimilarity>,
}

impl Default for ClusterEngine {
    fn default() -> Self {
        let hash_size = 800;
        let eps = 0.1;
        ClusterEngine {
            spectral_buffer: Vec::new(),
            similarity_matrix_buffer: Vec::new(),
            epsilon: eps,
            mz_tolerance: MassTolerance::Ppm(20.0),
            rt_tolerance: None,
            dense_bit_matrix: Vec::new(),
            adaptive_alpha: None,
            null_tail: None,
            batch_size_threshold: FAST_BATCH_NUMBER,
            approximate_threshold: LARGE_BATCH_THRESHOLD,
            ivf_training: IvfTraining::default(),
            hasher: SpectrumHasher::new(101.0, 1500.0, MassTolerance::Da(0.05), hash_size),
            exact: false,
            min_neighbors: MIN_NEIGHBORS,
            min_shared_peaks: 0,
            min_neighbor_overlap: 0.0,
            overlap_measure: OverlapMeasure::default(),
            representative_floor: None,
            complete_linkage: false,
            linkage_similarity: LinkageSimilarity::Exact,
            use_gpu: false,
            verbose: false,
            fast_batches: Vec::new(),
            slow_batches: Vec::new(),
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }
}

impl ClusterEngine {
    /// Configures the engine to use GPU acceleration if a compatible device is found.
    ///
    /// # Arguments
    ///
    /// * `max_batch` - The maximum batch size the GPU buffer should allocate for.
    ///   Passing `0` will use [`LARGE_BATCH_THRESHOLD`].
    #[cfg(feature = "gpu")]
    pub fn enable_gpu(&mut self, max_batch: usize) {
        let max_m = if max_batch == 0 {
            LARGE_BATCH_THRESHOLD
        } else {
            max_batch
        };
        if let Some(ctx) = crate::clustering::gpu::GpuSimilarity::try_new(max_m, self.hash_size()) {
            self.gpu = Some(ctx);
            self.use_gpu = true;
        }
    }

    /// Returns the length of the vectorized hash produced by the internal hasher.
    pub fn hash_size(&self) -> usize {
        self.hasher.hash_len
    }

    /// Updates the hash size and re-initializes the internal lookup tables.
    pub fn set_hash_size(&mut self, hash_len: usize) {
        self.hasher.hash_len = hash_len;
        self.hasher.recalculate_lookup_table();
    }

    fn overlap_rule(&self) -> OverlapRule {
        OverlapRule {
            min_overlap: self.min_neighbor_overlap,
            measure: self.overlap_measure,
        }
    }

    /// A new engine with the same settings and empty buffers, for clustering
    /// independent partitions in parallel (the low-mem path). Every field is
    /// listed, so a new setting cannot be left out silently. GPU offloading
    /// and progress output stay off: one GPU context cannot be shared across
    /// the parallel partitions, and per-partition progress would be noise.
    pub(crate) fn settings_copy(&self) -> ClusterEngine {
        ClusterEngine {
            spectral_buffer: Vec::new(),
            similarity_matrix_buffer: Vec::new(),
            mz_tolerance: self.mz_tolerance,
            rt_tolerance: self.rt_tolerance,
            dense_bit_matrix: Vec::new(),
            adaptive_alpha: self.adaptive_alpha,
            null_tail: self.null_tail.clone(),
            epsilon: self.epsilon,
            batch_size_threshold: self.batch_size_threshold,
            approximate_threshold: self.approximate_threshold,
            ivf_training: self.ivf_training,
            // Cloning the table avoids rebuilding it for each of the thousands
            // of partitions in a large run.
            hasher: self.hasher.clone(),
            exact: self.exact,
            min_neighbors: self.min_neighbors,
            min_shared_peaks: self.min_shared_peaks,
            min_neighbor_overlap: self.min_neighbor_overlap,
            overlap_measure: self.overlap_measure,
            representative_floor: self.representative_floor,
            complete_linkage: self.complete_linkage,
            linkage_similarity: self.linkage_similarity,
            use_gpu: false,
            verbose: false,
            fast_batches: Vec::new(),
            slow_batches: Vec::new(),
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Post-processing settings for one batch, `None` if there is nothing
    /// to do. Complete linkage cuts at the batch's own threshold, which
    /// differs from `1 - epsilon` under `adaptive_alpha`.
    fn cluster_post(&self, spectra: &[MSNSpectrum]) -> Option<ClusterPost> {
        (self.complete_linkage || self.representative_floor.is_some()).then(|| ClusterPost {
            complete_linkage: self.complete_linkage.then(|| self.batch_threshold(spectra)),
            representative_floor: self.representative_floor,
            tolerance: self.hasher.tolerance,
            min_shared_peaks: self.min_shared_peaks,
            similarity: self.linkage_similarity,
        })
    }

    /// Whether this batch's post-processing will read graph scores, so the
    /// paths only keep them when they are used.
    fn wants_graph_scores(&self) -> bool {
        self.linkage_similarity == LinkageSimilarity::Graph
            && (self.complete_linkage || self.representative_floor.is_some())
    }

    /// Updates the hasher m/z range and re-initializes the internal lookup tables.
    ///
    /// Should match the `FilterMZ` bounds in the workflow — peaks outside this
    /// range are ignored when hashing.
    pub fn set_mz_range(&mut self, min_mz: f64, max_mz: f64) {
        self.hasher.min_mz = min_mz;
        self.hasher.max_mz = max_mz;
        self.hasher.recalculate_lookup_table();
    }

    /// Updates the fragment tolerance (the hasher's bin width) and
    /// re-initializes the internal lookup tables. Assigning
    /// `hasher.tolerance` directly leaves the bins at the old width.
    pub fn set_fragment_tolerance(&mut self, tolerance: MassTolerance) {
        self.hasher.tolerance = tolerance;
        self.hasher.recalculate_lookup_table();
    }

    /// Partitions and refines a set of spectra into manageable batches for clustering.
    ///
    /// This method performs two main steps:
    /// 1. Coarse grouping by charge and precursor m/z within `mz_tolerance`.
    /// 2. Refinement of each group by complete linkage on precursor m/z, so the
    ///     m/z span of every resulting batch stays within tolerance.
    ///
    /// The resulting batches are sorted into `fast_batches` or `slow_batches`
    /// based on their size.
    pub fn split_and_refine_clusters(
        &mut self,
        spectra: &mut [MSNSpectrum],
    ) -> Result<(), std::io::Error> {
        spectra.par_sort_unstable_by(|a, b| {
            (a.charge(), a.precursor_mz)
                .partial_cmp(&(b.charge(), b.precursor_mz))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut fast_batches = Vec::new();
        let mut slow_batches = Vec::new();

        // Same grouping rule as `split_on_mz_and_charge` and the low-memory
        // ingest path, from the one place it is defined -- a second inline
        // copy here would silently drift from them.
        let boundaries = mz_charge_boundaries(
            spectra,
            |s: &MSNSpectrum| s.charge(),
            |s: &MSNSpectrum| s.get_neutral_mass(),
            self.mz_tolerance,
        );

        for window in boundaries.windows(2) {
            let coarse_group = &mut spectra[window[0]..window[1]];
            if coarse_group.len() <= 1 {
                continue;
            }

            let mzs: Vec<f64> = coarse_group.iter().map(|s| s.get_neutral_mass()).collect();
            let mut refined_data = Vec::with_capacity(coarse_group.len());
            let mut refined_offsets = vec![0];

            let local_ids: Vec<usize> = (0..coarse_group.len()).collect();

            FlatClusters::refine_single_cluster(
                &local_ids,
                &mzs,
                self.mz_tolerance,
                &mut refined_data,
                &mut refined_offsets,
            );

            for window in refined_offsets.windows(2) {
                let start = window[0];
                let end = window[1];
                let sub_cluster_indices = &refined_data[start..end];

                if sub_cluster_indices.len() > 1 {
                    let batch_spectra: Vec<MSNSpectrum> = sub_cluster_indices
                        .iter()
                        .map(|&idx| coarse_group[idx].clone())
                        .collect();

                    let batch = MassSpectrumBatch {
                        batch: batch_spectra,
                    };

                    if sub_cluster_indices.len() < self.batch_size_threshold {
                        fast_batches.push(batch);
                    } else {
                        slow_batches.push(batch);
                    }
                }
            }
        }

        self.fast_batches = fast_batches;
        self.slow_batches = slow_batches;
        Ok(())
    }

    /// Partitions spectra into batches based strictly on charge and precursor m/z tolerance.
    ///
    /// This is a simpler alternative to [`split_and_refine_clusters`] that does
    /// not perform transitive refinement.
    pub fn split_on_mz_and_charge(
        &mut self,
        mut spectra: Vec<MSNSpectrum>,
    ) -> Result<(), std::io::Error> {
        spectra.par_sort_unstable_by(|spectrum1, spectrum2| {
            (spectrum1.charge(), spectrum1.precursor_mz)
                .partial_cmp(&(spectrum2.charge(), spectrum2.precursor_mz))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut fast_batches = Vec::new();
        let mut slow_batches = Vec::new();

        // Read-only pass: record where each mz/charge group starts.
        let boundaries = mz_charge_boundaries(
            &spectra,
            |s: &MSNSpectrum| s.charge(),
            |s: &MSNSpectrum| s.get_neutral_mass(),
            self.mz_tolerance,
        );

        let rt_tolerance = self.rt_tolerance;
        let batch_size_threshold = self.batch_size_threshold;
        let mut rt_boundaries: Vec<usize> = Vec::new();

        // Drain mz-groups back-to-front so earlier indices remain valid.
        for window in boundaries.windows(2).rev() {
            let (start, end) = (window[0], window[1]);
            if end - start <= 1 {
                continue;
            }

            let mut mz_group: Vec<MSNSpectrum> = spectra.drain(start..end).collect();

            if let Some(rt_tol) = rt_tolerance {
                // Sub-split by RT: sort the mz-group by RT then do a second
                // consecutive-gap scan. Total extra work across all groups is
                // O(k log k) per group, O(n log n) overall.
                mz_group.sort_unstable_by(|a, b| {
                    a.retention_time_in_seconds
                        .partial_cmp(&b.retention_time_in_seconds)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });

                let m = mz_group.len();
                rt_boundaries.clear();
                rt_boundaries.push(0);
                for i in 1..m {
                    let gap = (mz_group[i].retention_time_in_seconds
                        - mz_group[i - 1].retention_time_in_seconds)
                        .abs();
                    if gap > rt_tol {
                        rt_boundaries.push(i);
                    }
                }
                rt_boundaries.push(m);

                for rt_window in rt_boundaries.windows(2).rev() {
                    let (rs, re) = (rt_window[0], rt_window[1]);
                    if re - rs > 1 {
                        let mut sub: Vec<MSNSpectrum> = mz_group.drain(rs..re).collect();
                        // The RT scan above left this sub-group in retention
                        // time order. A partition has to satisfy both
                        // constraints, and every consumer downstream -- the
                        // mass window in the dense and exact paths,
                        // `windowed_mass_edges` -- needs ascending neutral
                        // mass, so restore the batch's primary ordering.
                        sub.sort_unstable_by(|a, b| {
                            a.precursor_mz
                                .partial_cmp(&b.precursor_mz)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });
                        let len = sub.len();
                        let batch = MassSpectrumBatch { batch: sub };
                        if len < batch_size_threshold {
                            fast_batches.push(batch);
                        } else {
                            slow_batches.push(batch);
                        }
                    }
                }
            } else {
                let len = mz_group.len();
                let batch = MassSpectrumBatch { batch: mz_group };
                if len < batch_size_threshold {
                    fast_batches.push(batch);
                } else {
                    slow_batches.push(batch);
                }
            }
        }

        // Restore sorted order — we built lists back-to-front.
        fast_batches.reverse();
        slow_batches.reverse();

        self.fast_batches = fast_batches;
        self.slow_batches = slow_batches;
        Ok(())
    }

    /// Executes the full clustering workflow on the prepared batches.
    ///
    /// This method processes all queued `fast_batches` in parallel and then
    /// processes `slow_batches` sequentially, using the best available
    /// algorithm for each (Dense DBSCAN, Graph DBSCAN, or GPU-accelerated).
    ///
    /// # Errors
    ///
    /// Returns an [`std::io::Error`] if any internal processing fails.
    pub fn cluster(&mut self) -> Result<FlatClusters, std::io::Error> {
        let mut cluster_assignments: Vec<Assignment> = Vec::new();
        let mut cluster_offset = 0usize;

        let start = std::time::Instant::now();
        if self.verbose {
            println!("Starting fast batch");
        }

        // Fast and slow batches run at the same time: the slow ones (largest
        // first, within the memory of the largest) on their own scheduler,
        // the fast ones across the rest of the pool.
        let fast_batches = std::mem::take(&mut self.fast_batches);
        let slow_batches = std::mem::take(&mut self.slow_batches);
        let engine: &Self = self;
        let ((fast_assignments, fast_count), slow_results) = if slow_batches.is_empty() {
            // Most low-memory partitions: no scheduler thread to start.
            (engine.process_fast_batches(fast_batches), Vec::new())
        } else {
            std::thread::scope(|scope| {
                let slow = scope.spawn(|| {
                    run_within_budget(
                        &slow_batches,
                        |b| b.batch.len(),
                        |b| engine.settings_copy().cluster_slow_batch(&b.batch),
                    )
                });
                let fast = engine.process_fast_batches(fast_batches);
                (fast, slow.join().expect("slow-batch scheduler panicked"))
            })
        };
        for mut a in fast_assignments {
            a.0 += cluster_offset;
            cluster_assignments.push(a);
        }
        cluster_offset += fast_count;
        for (local_assignments, local_max) in slow_results {
            for mut a in local_assignments {
                a.0 += cluster_offset;
                cluster_assignments.push(a);
            }
            cluster_offset += local_max;
        }

        if self.verbose {
            println!(
                "Done with fast and slow batches after: {}",
                start.elapsed().as_secs_f32()
            );
        }
        Ok(Self::build_flat_clusters(cluster_assignments))
    }

    /// The similarity threshold this batch should use.
    ///
    /// With [`Self::adaptive_alpha`] unset this is just `1 - epsilon`.
    /// When set, the batch's candidate count -- the median number of
    /// spectra inside one precursor-mass window, which is what a spectrum
    /// is actually compared against -- sets the threshold so the expected
    /// spurious links per spectrum stay at `alpha`.
    fn batch_threshold(&self, spectra: &[MSNSpectrum]) -> f32 {
        let Some(alpha) = self.adaptive_alpha else {
            return 1.0 - self.epsilon;
        };
        if spectra.len() < 2 {
            return 1.0 - self.epsilon;
        }
        let ends = mass_window_ends(
            spectra,
            |s: &MSNSpectrum| s.get_neutral_mass(),
            self.mz_tolerance,
        );
        let mut widths: Vec<usize> = ends
            .iter()
            .enumerate()
            .map(|(i, &e)| e.saturating_sub(i))
            .collect();
        widths.sort_unstable();
        let candidates = widths[widths.len() / 2].max(2) as f32;
        let table = self.null_tail.as_deref().unwrap_or(&NULL_TAIL);
        let tau = null_threshold_for(table, (alpha / candidates).log10());
        // Below 0.5 the threshold stops discriminating at all; above 0.999
        // nothing but bit-identical spectra survive.
        tau.clamp(0.5, 0.999)
    }

    /// Processes all fast batches in parallel, returning aggregated assignments and cluster count.
    fn process_fast_batches(&self, batches: Vec<MassSpectrumBatch>) -> (Vec<Assignment>, usize) {
        if batches.is_empty() {
            return (Vec::new(), 0);
        }

        let hash_size = self.hash_size();
        let precursor_mz_tolerance = self.mz_tolerance;
        let min_neighbors = self.min_neighbors;
        let hasher = &self.hasher;

        let batch_results: Vec<_> = if self.exact {
            batches
                .par_iter()
                .map_init(
                    || {
                        (
                            Vec::<Triplet<usize, usize, f32>>::new(),
                            Vec::<usize>::new(),
                        )
                    },
                    |(triplets_buffer, bit_matrix_buffer), batch| {
                        let spectra = batch.batch.as_slice();
                        let n_spectra = spectra.len();
                        let threshold = self.batch_threshold(spectra);
                        let shared =
                            SharedPeaks::new(spectra, hasher.tolerance, self.min_shared_peaks);

                        if n_spectra == 2
                            && min_neighbors == 2
                            && self.cluster_post(spectra).is_none()
                        {
                            let mut s0 = spectra[0].spectrum.to_soa(hasher.tolerance);
                            s0.l2_normalize();
                            let mut s1 = spectra[1].spectrum.to_soa(hasher.tolerance);
                            s1.l2_normalize();
                            let sim = crate::clustering::similarities::branching_cosine_sim(
                                &s0.mz_bins,
                                &s0.intensities,
                                &s1.mz_bins,
                                &s1.intensities,
                            );
                            return if sim >= threshold && shared.as_ref().is_none_or(|s| s.ok(0, 1))
                            {
                                (
                                    vec![
                                        (0_usize, spectra[0].id, f32::NAN),
                                        (0_usize, spectra[1].id, f32::NAN),
                                    ],
                                    1,
                                )
                            } else {
                                (vec![], 0)
                            };
                        }

                        let words_per_vertex = (n_spectra + WORDSIZE - 1) / WORDSIZE;
                        triplets_buffer.clear();
                        triplets_buffer.reserve(n_spectra * 50);
                        bit_matrix_buffer.clear();
                        bit_matrix_buffer.resize(n_spectra * words_per_vertex, 0);

                        let mut max_mz = 0u32;
                        for (row_idx, spectrum) in spectra.iter().enumerate() {
                            let mut soa = spectrum.spectrum.to_soa(hasher.tolerance);
                            soa.l2_normalize();
                            if let Some(&last) = soa.mz_bins.last() {
                                max_mz = max_mz.max(last);
                            }
                            triplets_buffer.extend(
                                soa.mz_bins
                                    .iter()
                                    .zip(&soa.intensities)
                                    .filter(|(_, v)| v.abs() > 1e-6)
                                    .map(|(&col, &val)| Triplet::new(row_idx, col as usize, val)),
                            );
                        }

                        let a_mat = SparseRowMat::try_new_from_triplets(
                            n_spectra,
                            max_mz as usize + 1,
                            triplets_buffer.as_slice(),
                        )
                        .unwrap();
                        let a_col = a_mat.to_col_major().unwrap();
                        let sparse_sim = sparse_sparse_matmul(
                            a_col.as_ref(),
                            a_mat.transpose(),
                            1.0,
                            faer::Par::Seq,
                        )
                        .unwrap();
                        let symbolic = sparse_sim.symbolic();

                        // Same precursor-mass window the slow exact path and
                        // the approximate path apply: a pair whose masses are
                        // further apart than `mz_tolerance` is not a
                        // neighbour however similar its peaks are, so it must
                        // not become a DBSCAN edge and get chained through.
                        let window_ends = mass_window_ends(
                            spectra,
                            |s: &MSNSpectrum| s.get_neutral_mass(),
                            precursor_mz_tolerance,
                        );
                        let keep_scores = self.wants_graph_scores();
                        let mut scored: Vec<Edge> = Vec::new();
                        for col in 0..n_spectra {
                            for (idx, row) in symbolic.row_idx_of_col(col).enumerate() {
                                let (lo, hi) = if row < col { (row, col) } else { (col, row) };
                                if hi >= window_ends[lo] {
                                    continue;
                                }
                                if sparse_sim.val_of_col(col)[idx] >= threshold
                                    && shared.as_ref().is_none_or(|s| s.ok(row, col))
                                {
                                    bit_matrix_buffer
                                        [row * words_per_vertex..(row + 1) * words_per_vertex]
                                        .set_bit(col);
                                    bit_matrix_buffer
                                        [col * words_per_vertex..(col + 1) * words_per_vertex]
                                        .set_bit(row);
                                    if keep_scores && row < col {
                                        scored.push(Edge {
                                            source_id: row,
                                            target_id: col,
                                            score: sparse_sim.val_of_col(col)[idx],
                                        });
                                    }
                                }
                            }
                        }

                        let labels = dbscan_bitmatrix(
                            bit_matrix_buffer,
                            n_spectra,
                            MIN_NEIGHBORS,
                            words_per_vertex,
                        );
                        let links = BatchLinks::Bits {
                            bits: bit_matrix_buffer,
                            words_per_vertex,
                        };
                        let scores = if keep_scores {
                            LinkScores::from_edges(n_spectra, &scored)
                        } else {
                            LinkScores::Unavailable
                        };
                        finish_clusters(
                            collect_and_refine(
                                labels,
                                spectra,
                                precursor_mz_tolerance,
                                &links,
                                self.overlap_rule(),
                            ),
                            spectra,
                            self.cluster_post(spectra),
                            (&links, &scores),
                        )
                    },
                )
                .collect()
        } else {
            batches
                .par_iter()
                .map_init(
                    || (Vec::<f32>::new(), Vec::<f32>::new(), Vec::<usize>::new()),
                    |(spectral_buffer, similarity_matrix_buffer, bit_matrix_buffer), batch| {
                        let spectra = batch.batch.as_slice();
                        let n_spectra = spectra.len();
                        let threshold = self.batch_threshold(spectra);
                        let shared =
                            SharedPeaks::new(spectra, hasher.tolerance, self.min_shared_peaks);

                        spectral_buffer.resize(n_spectra * hash_size, 0.0);
                        spectral_buffer.fill(0.0);
                        spectral_buffer
                            .chunks_mut(hash_size)
                            .zip(spectra.iter())
                            .for_each(|(buf, spectrum)| {
                                hasher.into_vector_native(
                                    spectrum.spectrum.peaks.as_slice(),
                                    true,
                                    buf,
                                );
                            });

                        // Mass-windowed edges when the batch is in mass
                        // order (the normal case); otherwise the full
                        // matrix, which does not care about ordering.
                        if is_mass_sorted(spectra) {
                            let keep_scores = self.wants_graph_scores();
                            let (labels, words_per_vertex, scores) =
                                if should_use_windowed_dense(spectra, precursor_mz_tolerance) {
                                    let (labels, words_per_vertex, edges) = windowed_dense_labels(
                                        spectral_buffer,
                                        hash_size,
                                        spectra,
                                        precursor_mz_tolerance,
                                        1.0 - threshold,
                                        bit_matrix_buffer,
                                        shared.as_ref(),
                                    );
                                    let scores = if keep_scores {
                                        LinkScores::from_edges(n_spectra, &edges)
                                    } else {
                                        LinkScores::Unavailable
                                    };
                                    (labels, words_per_vertex, scores)
                                } else {
                                    compute_similarity_matrix(
                                        similarity_matrix_buffer,
                                        spectral_buffer,
                                        hash_size,
                                    );
                                    let window_ends = mass_window_ends(
                                        spectra,
                                        |s: &MSNSpectrum| s.get_neutral_mass(),
                                        precursor_mz_tolerance,
                                    );
                                    let (labels, words_per_vertex) = dense_labels_mass_filtered(
                                        similarity_matrix_buffer,
                                        n_spectra,
                                        threshold,
                                        &window_ends,
                                        bit_matrix_buffer,
                                        shared.as_ref(),
                                    );
                                    let scores = LinkScores::Matrix {
                                        similarity: similarity_matrix_buffer.as_slice(),
                                        n: n_spectra,
                                    };
                                    (labels, words_per_vertex, scores)
                                };
                            let links = BatchLinks::Bits {
                                bits: bit_matrix_buffer,
                                words_per_vertex,
                            };
                            return finish_clusters(
                                collect_and_refine(
                                    labels,
                                    spectra,
                                    precursor_mz_tolerance,
                                    &links,
                                    self.overlap_rule(),
                                ),
                                spectra,
                                self.cluster_post(spectra),
                                (&links, &scores),
                            );
                        }

                        #[cfg(target_vendor = "apple")]
                        let labels = {
                            unsafe {
                                similarity_matrix_buffer.resize(n_spectra * n_spectra, 0.0);
                                cblas_ssyrk(
                                    101,
                                    121,
                                    111,
                                    n_spectra as i32,
                                    hash_size as i32,
                                    1.0,
                                    spectral_buffer.as_ptr(),
                                    hash_size as i32,
                                    0.0,
                                    similarity_matrix_buffer.as_mut_ptr(),
                                    n_spectra as i32,
                                );
                            }
                            if let Some(shared) = &shared {
                                prune_upper_triangular(
                                    similarity_matrix_buffer,
                                    n_spectra,
                                    threshold,
                                    shared,
                                );
                            }
                            dbscan_upper_triangular(
                                similarity_matrix_buffer,
                                n_spectra,
                                threshold,
                                MIN_NEIGHBORS,
                            )
                        };

                        #[cfg(not(target_vendor = "apple"))]
                        let labels = {
                            compute_similarity_matrix(
                                similarity_matrix_buffer,
                                spectral_buffer,
                                hash_size,
                            );
                            if let Some(shared) = &shared {
                                prune_upper_triangular(
                                    similarity_matrix_buffer,
                                    n_spectra,
                                    threshold,
                                    shared,
                                );
                            }
                            dbscan_upper_triangular(
                                similarity_matrix_buffer,
                                n_spectra,
                                threshold,
                                MIN_NEIGHBORS,
                            )
                        };

                        let links = BatchLinks::UpperTriangular {
                            similarity: similarity_matrix_buffer,
                            n: n_spectra,
                            min_similarity: threshold,
                        };
                        let scores = LinkScores::Matrix {
                            similarity: similarity_matrix_buffer,
                            n: n_spectra,
                        };
                        finish_clusters(
                            collect_and_refine(
                                labels,
                                spectra,
                                precursor_mz_tolerance,
                                &links,
                                self.overlap_rule(),
                            ),
                            spectra,
                            self.cluster_post(spectra),
                            (&links, &scores),
                        )
                    },
                )
                .collect()
        };

        let mut all_assignments = Vec::new();
        let mut total_count = 0usize;
        for (local_assignments, local_max) in batch_results {
            for mut a in local_assignments {
                a.0 += total_count;
                all_assignments.push(a);
            }
            total_count += local_max;
        }
        (all_assignments, total_count)
    }

    /// Dispatches a single slow batch to the appropriate algorithm and returns
    /// cluster assignments with the number of clusters produced.
    fn cluster_slow_batch(&mut self, spectra: &[MSNSpectrum]) -> (Vec<Assignment>, usize) {
        let n_spectra = spectra.len();
        let hash_size = self.hash_size();
        let epsilon = 1.0 - self.batch_threshold(spectra);
        let precursor_mz_tolerance = self.mz_tolerance;
        let shared = SharedPeaks::new(spectra, self.hasher.tolerance, self.min_shared_peaks);

        // Paths that build their own edge list hand it over; the dense path
        // leaves its similarity matrix in `self.similarity_matrix_buffer`,
        // which is still valid here unless the GPU packed layout was used.
        let mut owned_links: Option<BatchLinks> = None;
        let mut owned_scores = LinkScores::Unavailable;
        let keep_scores = self.wants_graph_scores();
        let mut dense_matrix_valid = false;

        let dbscan_labels = if n_spectra > self.approximate_threshold {
            let (labels, links, edges) = self.cluster_approx_graph(spectra, hash_size, epsilon);
            owned_links = Some(links);
            if keep_scores {
                owned_scores = LinkScores::from_edges(n_spectra, &edges);
            }
            labels
        } else if self.exact {
            let (labels, links, edges) = self.cluster_exact_sparse(spectra);
            owned_links = Some(links);
            if keep_scores {
                owned_scores = LinkScores::from_edges(n_spectra, &edges);
            }
            labels
        } else {
            let hasher = &self.hasher;
            self.spectral_buffer.resize(n_spectra * hash_size, 0.0);
            self.spectral_buffer.fill(0.0);
            self.spectral_buffer
                .par_chunks_exact_mut(hash_size)
                .zip(spectra.par_iter())
                .for_each(|(buf, spectrum)| {
                    hasher.into_vector_native(spectrum.spectrum.peaks.as_slice(), true, buf);
                });
            if is_mass_sorted(spectra) {
                let mut bit_matrix = std::mem::take(&mut self.dense_bit_matrix);
                let windowed = should_use_windowed_dense(spectra, self.mz_tolerance);
                let mut window_edges = Vec::new();
                let (labels, words_per_vertex) = if windowed {
                    let (labels, words_per_vertex, edges) = windowed_dense_labels(
                        &self.spectral_buffer,
                        hash_size,
                        spectra,
                        self.mz_tolerance,
                        epsilon,
                        &mut bit_matrix,
                        shared.as_ref(),
                    );
                    window_edges = edges;
                    (labels, words_per_vertex)
                } else {
                    compute_similarity_matrix_parallel(
                        &mut self.similarity_matrix_buffer,
                        &self.spectral_buffer,
                        hash_size,
                    );
                    let window_ends = mass_window_ends(
                        spectra,
                        |s: &MSNSpectrum| s.get_neutral_mass(),
                        self.mz_tolerance,
                    );
                    dense_labels_mass_filtered(
                        &self.similarity_matrix_buffer,
                        n_spectra,
                        1.0 - epsilon,
                        &window_ends,
                        &mut bit_matrix,
                        shared.as_ref(),
                    )
                };
                let links = BatchLinks::Bits {
                    bits: &bit_matrix,
                    words_per_vertex,
                };
                let scores = match (keep_scores, windowed) {
                    (false, _) => LinkScores::Unavailable,
                    (true, true) => LinkScores::from_edges(n_spectra, &window_edges),
                    (true, false) => LinkScores::Matrix {
                        similarity: &self.similarity_matrix_buffer,
                        n: n_spectra,
                    },
                };
                let result = finish_clusters(
                    collect_and_refine(
                        labels,
                        spectra,
                        precursor_mz_tolerance,
                        &links,
                        self.overlap_rule(),
                    ),
                    spectra,
                    self.cluster_post(spectra),
                    (&links, &scores),
                );
                drop(scores);
                self.dense_bit_matrix = bit_matrix;
                return result;
            }
            let (labels, matrix_valid) =
                self.compute_dense_dbscan(n_spectra, hash_size, shared.as_ref());
            dense_matrix_valid = matrix_valid;
            labels
        };

        let links = match owned_links {
            Some(links) => links,
            None if dense_matrix_valid => BatchLinks::UpperTriangular {
                similarity: &self.similarity_matrix_buffer,
                n: n_spectra,
                min_similarity: 1.0 - epsilon,
            },
            None => BatchLinks::Unavailable,
        };
        let scores = match owned_scores {
            LinkScores::Unavailable if keep_scores && dense_matrix_valid => LinkScores::Matrix {
                similarity: &self.similarity_matrix_buffer,
                n: n_spectra,
            },
            other => other,
        };
        finish_clusters(
            collect_and_refine(
                dbscan_labels,
                spectra,
                precursor_mz_tolerance,
                &links,
                self.overlap_rule(),
            ),
            spectra,
            self.cluster_post(spectra),
            (&links, &scores),
        )
    }

    /// Clusters a large batch using windowed mass-bounded graph DBSCAN.
    ///
    /// `spectra` arrives already sorted by `(charge, precursor_mz)` — same
    /// charge throughout a batch (batches are split on charge first), and
    /// `precursor_mz` order matches `neutral_mass` order for a fixed charge —
    /// so [`windowed_mass_edges`] can exploit that sortedness directly
    /// instead of routing through an approximate ANN index. See that
    /// function's docs for why: this "large batch" path exists specifically
    /// because chaining in `split_on_mz_and_charge`'s partitioning can make
    /// a batch span a much wider mass range than `mz_tolerance` would ever
    /// actually link, and mass being an exact, pre-sorted range constraint
    /// (not a generic high-dimensional nearest-neighbor problem) means a
    /// sliding window over that sort order is both cheaper and exact, where
    /// IVF/k-means was neither.
    fn cluster_approx_graph(
        &mut self,
        spectra: &[MSNSpectrum],
        hash_size: usize,
        epsilon: f32,
    ) -> (Vec<ClusterLabel>, BatchLinks<'static>, Vec<Edge>) {
        let n_spectra = spectra.len();
        let hasher = &self.hasher;
        self.spectral_buffer.resize(n_spectra * hash_size, 0.0);
        self.spectral_buffer.fill(0.0);
        self.spectral_buffer
            .par_chunks_exact_mut(hash_size)
            .zip(spectra.par_iter())
            .for_each(|(buf, spectrum)| {
                hasher.into_vector_native(spectrum.spectrum.peaks.as_slice(), true, buf);
            });
        let neutral_masses: Vec<f64> = spectra.iter().map(|s| s.get_neutral_mass()).collect();
        let edges = windowed_mass_edges_with(
            &self.spectral_buffer,
            hash_size,
            &neutral_masses,
            self.mz_tolerance,
            epsilon,
            WINDOWED_EDGES_BLOCK_SIZE,
            // Reuses the same "how big before we need approximate search"
            // threshold that decides dense-vs-this-path in the first place:
            // a block whose candidate window is itself this large is a
            // genuinely dense local neighborhood (not chaining), which is
            // exactly the ANN problem IVF exists for.
            self.approximate_threshold,
            self.ivf_training,
        );
        let mut edges = edges;
        if let Some(shared) =
            SharedPeaks::new(spectra, self.hasher.tolerance, self.min_shared_peaks)
        {
            edges.retain(|e| shared.ok(e.source_id, e.target_id));
        }
        let links = BatchLinks::from_edges(n_spectra, &edges);
        (
            graph_dbscan(n_spectra, &edges, epsilon, MIN_NEIGHBORS),
            links,
            edges,
        )
    }

    /// Clusters a batch using exact sparse cosine similarity via an inverted
    /// index, bounded by the same precursor-mass window the approximate path
    /// uses.
    ///
    /// `spectra` arrives sorted by `(charge, precursor_mz)` with one charge
    /// per batch, so neutral masses are ascending and each row's admissible
    /// partners are a contiguous run starting just after it (see
    /// [`mass_window_ends`]). Without that bound this accumulated a score for
    /// every later row sharing any m/z bin across the whole batch -- work
    /// spent on pairs whose precursor masses already disqualify them, which
    /// `collect_and_refine` then had to split apart afterwards. Chaining in
    /// the partitioning rule means a batch can span far more mass than
    /// `mz_tolerance` ever links, so that was the bulk of the work on exactly
    /// the batches that were slowest.
    fn cluster_exact_sparse(
        &self,
        spectra: &[MSNSpectrum],
    ) -> (Vec<ClusterLabel>, BatchLinks<'static>, Vec<Edge>) {
        let n_spectra = spectra.len();
        let mz_tolerance = self.hasher.tolerance;
        // Same per-batch threshold the caller applies, so the exact path is
        // not left on the global epsilon when the adaptive rule is active.
        let threshold = self.batch_threshold(spectra);
        let epsilon = 1.0 - threshold;

        let window_ends = mass_window_ends(
            spectra,
            |s: &MSNSpectrum| s.get_neutral_mass(),
            self.mz_tolerance,
        );

        let rows_data: Vec<(usize, Vec<u32>, Vec<f32>)> = spectra
            .par_iter()
            .enumerate()
            .map(|(row_idx, spectrum)| {
                let mut soa = spectrum.spectrum.to_soa(mz_tolerance);
                soa.l2_normalize();
                (row_idx, soa.mz_bins, soa.intensities)
            })
            .collect();

        let max_mz = rows_data
            .iter()
            .flat_map(|(_, mz_bins, _)| mz_bins.iter().copied())
            .max()
            .unwrap_or(0) as usize;

        let mut inverted_index: Vec<Vec<(usize, f32)>> = vec![Vec::new(); max_mz + 1];
        for (row_idx, mz_bins, intensities) in &rows_data {
            for (&mz, &int) in mz_bins.iter().zip(intensities.iter()) {
                if int.abs() > 1e-6 {
                    inverted_index[mz as usize].push((*row_idx, int));
                }
            }
        }

        let edges: Vec<Edge> = rows_data
            .par_iter()
            .map_init(
                || (vec![0.0f32; n_spectra], Vec::with_capacity(1024)),
                |(scores, touched_indices), (row_i, mz_i, int_i)| {
                    let window_end = window_ends[*row_i];
                    for (&mz, &int) in mz_i.iter().zip(int_i.iter()) {
                        if int.abs() > 1e-6 {
                            if let Some(matches) = inverted_index.get(mz as usize) {
                                for &(row_j, int_j) in matches {
                                    if row_j > *row_i && row_j < window_end {
                                        if scores[row_j] == 0.0 {
                                            touched_indices.push(row_j);
                                        }
                                        scores[row_j] += int * int_j;
                                    }
                                }
                            }
                        }
                    }

                    let local_edges: Vec<Edge> = touched_indices
                        .iter()
                        .filter_map(|&row_j| {
                            let score = scores[row_j];
                            scores[row_j] = 0.0;
                            (score >= threshold).then_some(Edge {
                                source_id: *row_i,
                                target_id: row_j,
                                score,
                            })
                        })
                        .collect();
                    touched_indices.clear();
                    local_edges
                },
            )
            .flatten()
            .collect();
        let mut edges = edges;
        if let Some(shared) =
            SharedPeaks::new(spectra, self.hasher.tolerance, self.min_shared_peaks)
        {
            edges.retain(|e| shared.ok(e.source_id, e.target_id));
        }

        let links = BatchLinks::from_edges(n_spectra, &edges);
        (
            graph_dbscan(n_spectra, &edges, epsilon, MIN_NEIGHBORS),
            links,
            edges,
        )
    }

    /// Sorts cluster assignments and packs them into a [`FlatClusters`].
    fn build_flat_clusters(mut cluster_assignments: Vec<Assignment>) -> FlatClusters {
        // Stable, so a representative stays first within its cluster.
        cluster_assignments.par_sort_by_key(|p| p.0);
        let mut data = Vec::with_capacity(cluster_assignments.len());
        let mut offsets = Vec::with_capacity(cluster_assignments.len() / 5);
        let has_representatives = cluster_assignments.iter().any(|a| !a.2.is_nan());
        let mut rep_cosine = Vec::new();

        if !cluster_assignments.is_empty() {
            let mut current_cluster = cluster_assignments[0].0;
            offsets.push(0);
            for (cluster_id, spectrum_id, cosine) in cluster_assignments {
                if cluster_id != current_cluster {
                    offsets.push(data.len());
                    current_cluster = cluster_id;
                }
                data.push(spectrum_id as usize);
                if has_representatives {
                    rep_cosine.push(cosine);
                }
            }
            offsets.push(data.len());
        }

        FlatClusters {
            data,
            offsets,
            rep_cosine,
        }
    }

    /// Internal method to compute DBSCAN labels using a dense similarity matrix.
    ///
    /// This method abstracts over different hardware-accelerated backends
    /// (Apple BLAS, Generic Parallel BLAS, or GPU).
    /// Returns the labels and whether `self.similarity_matrix_buffer` holds
    /// the matrix they came from -- false on the GPU path, whose packed
    /// layout this buffer does not carry.
    fn compute_dense_dbscan(
        &mut self,
        n_spectra: usize,
        hash_size: usize,
        shared: Option<&SharedPeaks>,
    ) -> (Vec<ClusterLabel>, bool) {
        let min_sim = 1.0 - self.epsilon;

        #[cfg(feature = "gpu")]
        if self.use_gpu {
            if let Some(ref gpu_ctx) = self.gpu {
                if n_spectra <= gpu_ctx.max_m {
                    let mut packed =
                        gpu_ctx.compute(&self.spectral_buffer[..n_spectra * hash_size], n_spectra);
                    if let Some(shared) = shared {
                        prune_packed(&mut packed, n_spectra, min_sim, shared);
                    }
                    return (
                        dbscan_upper_triangular_packed(&packed, n_spectra, min_sim, MIN_NEIGHBORS),
                        false,
                    );
                }
            }
        }

        #[cfg(target_vendor = "apple")]
        {
            unsafe {
                self.similarity_matrix_buffer
                    .resize(n_spectra * n_spectra, 0.0);
                cblas_ssyrk(
                    101,
                    121,
                    111,
                    n_spectra as i32,
                    hash_size as i32,
                    1.0,
                    self.spectral_buffer.as_ptr(),
                    hash_size as i32,
                    0.0,
                    self.similarity_matrix_buffer.as_mut_ptr(),
                    n_spectra as i32,
                );
            }
            if let Some(shared) = shared {
                prune_upper_triangular(
                    &mut self.similarity_matrix_buffer,
                    n_spectra,
                    min_sim,
                    shared,
                );
            }
            return (
                dbscan_upper_triangular(
                    &self.similarity_matrix_buffer,
                    n_spectra,
                    min_sim,
                    MIN_NEIGHBORS,
                ),
                true,
            );
        }

        #[cfg(not(target_vendor = "apple"))]
        {
            compute_similarity_matrix_parallel(
                &mut self.similarity_matrix_buffer,
                &self.spectral_buffer,
                hash_size,
            );
            if let Some(shared) = shared {
                prune_upper_triangular(
                    &mut self.similarity_matrix_buffer,
                    n_spectra,
                    min_sim,
                    shared,
                );
            }

            (
                dbscan_upper_triangular(
                    &self.similarity_matrix_buffer,
                    n_spectra,
                    min_sim,
                    MIN_NEIGHBORS,
                ),
                true,
            )
        }
    }

    /// Computes the similarity matrix for the data currently in the internal `spectral_buffer`.
    fn compute_similarity_matrix_self(&mut self) {
        let hash_size = self.hash_size();
        compute_similarity_matrix(
            &mut self.similarity_matrix_buffer,
            &self.spectral_buffer,
            hash_size,
        );
    }

    /// Computes the similarity matrix for the data in the internal `spectral_buffer` in parallel.
    pub fn compute_similarity_matrix_parallel(&mut self) {
        let hash_size = self.hash_size();
        compute_similarity_matrix_parallel(
            &mut self.similarity_matrix_buffer,
            &self.spectral_buffer,
            hash_size,
        );
    }
}

#[cfg(test)]
mod connectivity_tests {
    use super::*;
    use crate::spectrum::MassSpectrum;

    /// The counters are process-global, so these tests must not interleave.
    static COUNTER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn spectrum(id: u64, precursor_mz: f64, charge: i8) -> MSNSpectrum {
        MSNSpectrum {
            precursor_mz,
            retention_time_in_seconds: 0.0,
            id,
            spectrum: MassSpectrum {
                peaks: Vec::new(),
                charge,
            },
        }
    }

    /// Four spectra in one DBSCAN cluster, linked only as a path
    /// `0 - 1 - 2 - 3` in mass order. The mass split cuts them into two
    /// intervals; both halves stay connected, so nothing extra happens.
    #[test]
    fn connected_intervals_are_emitted_unchanged() {
        let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let spectra = vec![
            spectrum(10, 1000.000, 1),
            spectrum(11, 1000.001, 1),
            spectrum(12, 1000.050, 1),
            spectrum(13, 1000.051, 1),
        ];
        let labels = vec![ClusterLabel::Cluster(0); 4];
        let links = BatchLinks::from_edges(
            4,
            &[
                Edge {
                    source_id: 0,
                    target_id: 1,
                    score: 1.0,
                },
                Edge {
                    source_id: 1,
                    target_id: 2,
                    score: 1.0,
                },
                Edge {
                    source_id: 2,
                    target_id: 3,
                    score: 1.0,
                },
            ],
        );
        let _ = take_connectivity_stats();
        let (assignments, n_clusters) =
            collect_and_refine(labels, &spectra, MassTolerance::Da(0.01), &links, 0.0);
        assert_eq!(n_clusters, 2, "the mass split should produce two intervals");
        assert_eq!(assignments.len(), 4, "every spectrum stays clustered");
        let (_, split, dropped) = take_connectivity_stats();
        assert_eq!((split, dropped), (0, 0));
    }

    /// Two groups of four, every pair inside a group linked, joined by a
    /// single link. Plain connectivity chains all eight together; requiring
    /// neighbourhood overlap drops the bridge (it shares 2 of 8 neighbours)
    /// and keeps both groups whole (their links share 4 of 5 or more).
    #[test]
    fn neighbor_overlap_cuts_a_bridge_between_two_groups() {
        let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let spectra: Vec<MSNSpectrum> = (0..8).map(|i| spectrum(i, 500.0, 2)).collect();
        let mut edges = Vec::new();
        for group in [0usize, 4] {
            for i in group..group + 4 {
                for j in (i + 1)..group + 4 {
                    edges.push(Edge {
                        source_id: i,
                        target_id: j,
                        score: 1.0,
                    });
                }
            }
        }
        edges.push(Edge {
            source_id: 3,
            target_id: 4,
            score: 1.0,
        });
        let links = BatchLinks::from_edges(8, &edges);
        let clusters = |min_overlap: f32| {
            let labels = vec![ClusterLabel::Cluster(0); 8];
            collect_and_refine(
                labels,
                &spectra,
                MassTolerance::Da(0.01),
                &links,
                min_overlap,
            )
            .1
        };
        assert_eq!(clusters(0.0), 1);
        assert_eq!(clusters(0.3), 2);
    }

    #[test]
    fn shares_at_least_agrees_with_counting() {
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for _ in 0..4000 {
            let range = 1 + next(300);
            let (len_a, len_b) = (next(400), next(12));
            let mut list = |len: u64| {
                let mut values: Vec<u32> = (0..len).map(|_| next(range) as u32).collect();
                values.sort_unstable();
                values.dedup();
                values
            };
            let (a, b) = (list(len_a), list(len_b));
            let shared = a.iter().filter(|v| b.binary_search(v).is_ok()).count();
            for needed in [
                0,
                1,
                shared.saturating_sub(1),
                shared,
                shared + 1,
                b.len(),
                b.len() + 1,
            ] {
                assert_eq!(
                    shares_at_least(&a, &b, needed),
                    shared >= needed,
                    "{a:?} {b:?} {needed}"
                );
                assert_eq!(shares_at_least(&b, &a, needed), shared >= needed);
            }
            for measure in [OverlapMeasure::Jaccard, OverlapMeasure::Smaller] {
                for min_overlap in [0.1, 0.5, 0.6, 1.0] {
                    let rule = OverlapRule {
                        min_overlap,
                        measure,
                    };
                    let needed = rule.shared_needed(a.len(), b.len());
                    assert_eq!(shared >= needed, rule.holds(shared, a.len(), b.len()));
                }
            }
        }
    }

    /// Two groups of four, a spectrum linked to two members of each, and a
    /// spectrum on the rim of the first group with a single link into it.
    #[test]
    fn overlap_against_the_smaller_neighbourhood_keeps_rim_spectra() {
        let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let spectra: Vec<MSNSpectrum> = (0..10).map(|i| spectrum(i, 500.0, 2)).collect();
        let mut edges = Vec::new();
        for group in [0usize, 4] {
            for i in group..group + 4 {
                for j in (i + 1)..group + 4 {
                    edges.push(Edge {
                        source_id: i,
                        target_id: j,
                        score: 1.0,
                    });
                }
            }
        }
        for target in [0usize, 1, 4, 5] {
            edges.push(Edge {
                source_id: 8,
                target_id: target,
                score: 1.0,
            });
        }
        edges.push(Edge {
            source_id: 9,
            target_id: 0,
            score: 1.0,
        });
        let links = BatchLinks::from_edges(10, &edges);
        let cluster_of = |measure: OverlapMeasure| {
            let labels = vec![ClusterLabel::Cluster(0); 10];
            let rule = OverlapRule {
                min_overlap: 0.7,
                measure,
            };
            let (assignments, _) =
                collect_and_refine(labels, &spectra, MassTolerance::Da(0.01), &links, rule);
            // Spectra left alone are not assigned; give each its own value.
            let mut cluster_of: Vec<usize> = (100..110).collect();
            for (cluster, id) in assignments {
                cluster_of[id as usize] = cluster;
            }
            cluster_of
        };
        let smaller = cluster_of(OverlapMeasure::Smaller);
        assert_eq!(
            smaller[9], smaller[0],
            "the rim spectrum stays with its group"
        );
        assert_ne!(smaller[0], smaller[4], "the two groups stay apart");
        assert!(
            smaller[8] != smaller[0] && smaller[8] != smaller[4],
            "the spectrum between them joins neither"
        );
        let jaccard = cluster_of(OverlapMeasure::Jaccard);
        assert_ne!(
            jaccard[9], jaccard[0],
            "the Jaccard index drops the rim spectrum"
        );
    }

    /// The failure the re-check exists for: spectra 0 and 2 are close in
    /// mass but have no link between them -- they shared a DBSCAN cluster
    /// only through spectrum 1, which the mass split puts in the other
    /// interval. Without the re-check they would be emitted as one cluster.
    #[test]
    fn mass_interval_that_is_not_connected_is_split() {
        let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let spectra = vec![
            spectrum(10, 1000.000, 1),
            spectrum(11, 1000.050, 1),
            spectrum(12, 1000.001, 1),
        ];
        // 0 - 1 - 2 as a path: 0 and 2 are never directly linked.
        let links = BatchLinks::from_edges(
            3,
            &[
                Edge {
                    source_id: 0,
                    target_id: 1,
                    score: 1.0,
                },
                Edge {
                    source_id: 1,
                    target_id: 2,
                    score: 1.0,
                },
            ],
        );
        let labels = vec![ClusterLabel::Cluster(0); 3];
        let _ = take_connectivity_stats();
        let (assignments, n_clusters) =
            collect_and_refine(labels, &spectra, MassTolerance::Da(0.01), &links, 0.0);
        let (_, split, dropped) = take_connectivity_stats();
        assert_eq!(split, 1, "the interval holding 0 and 2 is not connected");
        assert_eq!(
            dropped, 2,
            "0 and 2 each end up alone in their component, so neither is a cluster"
        );
        assert_eq!(n_clusters, 0, "nothing survives as a cluster here");
        assert!(assignments.is_empty());
    }

    /// A pair whose precursor masses are further apart than the tolerance
    /// must not become an edge, however identical their spectra are. The
    /// unrestricted dense path linked them and left the mass split to clean
    /// up afterwards, which it cannot fully do.
    #[test]
    fn windowed_dense_does_not_link_across_the_mass_tolerance() {
        let hash_size = 2;
        // Three identical unit vectors: similarity is 1.0 for every pair.
        let spectral_buffer = vec![1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let spectra = vec![
            spectrum(10, 1000.000, 1),
            spectrum(11, 1000.001, 1),
            spectrum(12, 1000.050, 1),
        ];
        let mut bits = Vec::new();
        let (labels, _, _) = windowed_dense_labels(
            &spectral_buffer,
            hash_size,
            &spectra,
            MassTolerance::Da(0.01),
            0.1,
            &mut bits,
            None,
        );
        assert_eq!(labels[0], labels[1], "the close pair still clusters");
        assert!(matches!(labels[0], ClusterLabel::Cluster(_)));
        assert_eq!(
            labels[2],
            ClusterLabel::Noise,
            "the distant spectrum has no admissible partner and is noise"
        );
    }

    /// When every pair is inside the tolerance the window removes nothing,
    /// so the result is the plain dense clustering.
    #[test]
    fn windowed_dense_keeps_everything_when_all_pairs_are_admissible() {
        let spectral_buffer = vec![1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let spectra = vec![
            spectrum(10, 1000.000, 1),
            spectrum(11, 1000.001, 1),
            spectrum(12, 1000.002, 1),
        ];
        let mut bits = Vec::new();
        let (labels, _, _) = windowed_dense_labels(
            &spectral_buffer,
            2,
            &spectra,
            MassTolerance::Da(0.01),
            0.1,
            &mut bits,
            None,
        );
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[1], labels[2]);
        assert!(matches!(labels[0], ClusterLabel::Cluster(_)));
    }

    /// A partition has to satisfy the retention-time constraint *and* stay
    /// in mass order, because every windowed path downstream assumes
    /// ascending neutral mass. The RT sub-split sorts by retention time to
    /// find its gaps, so each sub-group has to be put back in mass order
    /// before it is handed on.
    #[test]
    fn rt_split_batches_are_still_mass_sorted() {
        let mut engine = ClusterEngine::default();
        engine.rt_tolerance = Some(10.0);
        engine.mz_tolerance = MassTolerance::Da(0.05);

        // One m/z group (all within 0.05 Da), two RT clusters far apart.
        // Mass order and RT order deliberately disagree.
        let mut spectra = Vec::new();
        for (i, (mz, rt)) in [
            (1000.00, 100.0),
            (1000.01, 900.0),
            (1000.02, 105.0),
            (1000.03, 905.0),
            (1000.04, 102.0),
            (1000.05, 902.0),
        ]
        .iter()
        .enumerate()
        {
            let mut s = spectrum(i as u64, *mz, 1);
            s.retention_time_in_seconds = *rt;
            spectra.push(s);
        }
        engine.split_on_mz_and_charge(spectra).unwrap();

        let batches: Vec<&MassSpectrumBatch> = engine
            .fast_batches
            .iter()
            .chain(engine.slow_batches.iter())
            .collect();
        assert_eq!(batches.len(), 2, "the RT gap should split this in two");
        for batch in batches {
            assert!(
                is_mass_sorted(&batch.batch),
                "batch left in RT order: {:?}",
                batch
                    .batch
                    .iter()
                    .map(|s| s.precursor_mz)
                    .collect::<Vec<_>>()
            );
        }
    }

    /// Both dense strategies must admit exactly the same pairs -- only their
    /// cost differs -- so they must agree label for label.
    #[test]
    fn both_dense_strategies_agree() {
        let hash_size = 2;
        let n = 40;
        let mut spectral_buffer = vec![0.0f32; n * hash_size];
        let mut spectra = Vec::new();
        for i in 0..n {
            // Two alternating directions, so only every other pair is similar.
            let base = i % 2;
            spectral_buffer[i * hash_size + base] = 1.0;
            spectra.push(spectrum(i as u64, 1000.0 + i as f64 * 0.002, 1));
        }
        let tolerance = MassTolerance::Da(0.005);
        let epsilon = 0.1f32;

        let mut bits_a = Vec::new();
        let (windowed, _, _) = windowed_dense_labels(
            &spectral_buffer,
            hash_size,
            &spectra,
            tolerance,
            epsilon,
            &mut bits_a,
            None,
        );

        let mut similarity = Vec::new();
        compute_similarity_matrix(&mut similarity, &spectral_buffer, hash_size);
        let window_ends =
            mass_window_ends(&spectra, |s: &MSNSpectrum| s.get_neutral_mass(), tolerance);
        let mut bits_b = Vec::new();
        let (filtered, _) = dense_labels_mass_filtered(
            &similarity,
            n,
            1.0 - epsilon,
            &window_ends,
            &mut bits_b,
            None,
        );

        assert_eq!(
            bits_a, bits_b,
            "the two strategies built different adjacency"
        );
        assert_eq!(
            windowed, filtered,
            "the two strategies produced different labels"
        );
        assert!(
            windowed
                .iter()
                .any(|l| matches!(l, ClusterLabel::Cluster(_))),
            "sanity check: something should cluster"
        );
    }

    /// `windowed_mass_edges` needs ascending neutral mass; `rt_tolerance`
    /// makes `split_on_mz_and_charge` hand out RT-ordered batches instead,
    /// which is why the caller checks before using the windowed path.
    #[test]
    fn mass_sortedness_is_detected() {
        let ascending = vec![
            spectrum(1, 1000.0, 1),
            spectrum(2, 1000.5, 1),
            spectrum(3, 1001.0, 1),
        ];
        let shuffled = vec![
            spectrum(1, 1000.0, 1),
            spectrum(2, 1001.0, 1),
            spectrum(3, 1000.5, 1),
        ];
        assert!(is_mass_sorted(&ascending));
        assert!(!is_mass_sorted(&shuffled));
    }

    /// With no adjacency available the behaviour must be exactly the old
    /// mass-only split.
    #[test]
    fn unavailable_links_fall_back_to_the_mass_only_split() {
        let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let spectra = vec![
            spectrum(10, 1000.000, 1),
            spectrum(11, 1000.050, 1),
            spectrum(12, 1000.001, 1),
        ];
        let labels = vec![ClusterLabel::Cluster(0); 3];
        let _ = take_connectivity_stats();
        let (assignments, n_clusters) = collect_and_refine(
            labels,
            &spectra,
            MassTolerance::Da(0.01),
            &BatchLinks::Unavailable,
            0.0,
        );
        let (_, split, dropped) = take_connectivity_stats();
        assert_eq!((split, dropped), (0, 0), "no re-check runs without links");
        // `refine_single_cluster` drops intervals of one, so the lone
        // spectrum at 1000.050 is not emitted; 1000.000 and 1000.001 are,
        // even though nothing links them.
        assert_eq!(n_clusters, 1);
        assert_eq!(assignments.len(), 2);
    }
}

#[cfg(test)]
mod shared_peak_tests {
    use super::*;
    use crate::Peak;
    use crate::spectrum::MassSpectrum;

    fn spectrum(id: u64, peaks: &[(f64, f32)]) -> MSNSpectrum {
        MSNSpectrum {
            precursor_mz: 800.0,
            retention_time_in_seconds: 0.0,
            id,
            spectrum: MassSpectrum {
                peaks: peaks.iter().map(|&(mz, i)| Peak::new(mz, i)).collect(),
                charge: 1,
            },
        }
    }

    /// A and its copy share four peaks; B shares only A's two dominant peaks,
    /// so its cosine to A is high but rests on two matches.
    fn batch() -> Vec<MSNSpectrum> {
        let a = [(200.0, 1000.0), (300.0, 1000.0), (400.0, 5.0), (500.0, 5.0)];
        let b = [(200.0, 1000.0), (300.0, 1000.0), (450.0, 5.0), (550.0, 5.0)];
        vec![spectrum(0, &a), spectrum(1, &a), spectrum(2, &b)]
    }

    fn clustered_ids(mut engine: ClusterEngine) -> Vec<Vec<usize>> {
        engine.split_on_mz_and_charge(batch()).unwrap();
        let clusters = engine.cluster().unwrap();
        let mut groups: Vec<Vec<usize>> = clusters
            .iter()
            .filter(|c| c.len() > 1)
            .map(|c| {
                let mut ids = c.to_vec();
                ids.sort();
                ids
            })
            .collect();
        groups.sort();
        groups
    }

    #[test]
    fn matched_peaks_counts_one_to_one_within_tolerance() {
        let p = |v: &[f64]| v.iter().map(|&mz| Peak::new(mz, 1.0)).collect::<Vec<_>>();
        let tol = MassTolerance::Da(0.05);
        assert_eq!(
            matched_peaks(&p(&[100.0, 200.0, 300.0]), &p(&[100.02, 200.2, 300.0]), tol),
            2
        );
        assert_eq!(matched_peaks(&p(&[100.0, 100.03]), &p(&[100.01]), tol), 1);
        assert_eq!(matched_peaks(&p(&[]), &p(&[100.0]), tol), 0);
    }

    /// Every path that forms edges applies the check the same way.
    #[test]
    fn every_edge_path_applies_min_shared_peaks() {
        let paths: [(&str, fn(&mut ClusterEngine)); 5] = [
            ("fast hashed", |_| {}),
            ("fast exact", |e| e.exact = true),
            ("slow hashed", |e| e.batch_size_threshold = 0),
            ("slow exact", |e| {
                e.batch_size_threshold = 0;
                e.exact = true;
            }),
            ("approximate graph", |e| {
                e.batch_size_threshold = 0;
                e.approximate_threshold = 0;
            }),
        ];
        for (name, configure) in paths {
            for (min_shared, expected) in [
                (0, vec![vec![0, 1, 2]]),
                (2, vec![vec![0, 1, 2]]),
                (3, vec![vec![0, 1]]),
            ] {
                let mut engine = ClusterEngine::default();
                engine.epsilon = 0.1;
                engine.min_shared_peaks = min_shared;
                configure(&mut engine);
                assert_eq!(
                    clustered_ids(engine),
                    expected,
                    "{name}, min_shared_peaks = {min_shared}"
                );
            }
        }
    }
}

#[cfg(test)]
mod representative_tests {
    use super::*;
    use crate::Peak;
    use crate::spectrum::MassSpectrum;

    fn spectrum(id: u64, mzs: &[f64]) -> MSNSpectrum {
        MSNSpectrum {
            precursor_mz: 800.0,
            retention_time_in_seconds: 0.0,
            id,
            spectrum: MassSpectrum {
                peaks: mzs.iter().map(|&mz| Peak::new(mz, 1.0)).collect(),
                charge: 1,
            },
        }
    }

    /// cos(A, B) = 0.75, cos(A, C) = cos(B, C) = 4 / sqrt(20) ~ 0.894, so C
    /// is the medoid, and A - C - B is a chain rather than a clique at 0.8.
    fn spectra() -> Vec<MSNSpectrum> {
        vec![
            spectrum(10, &[200.0, 300.0, 400.0, 500.0]),
            spectrum(11, &[200.0, 300.0, 400.0, 600.0]),
            spectrum(12, &[200.0, 300.0, 400.0, 500.0, 600.0]),
        ]
    }

    fn post(complete_linkage: Option<f32>, representative_floor: Option<f32>) -> ClusterPost {
        ClusterPost {
            complete_linkage,
            representative_floor,
            tolerance: MassTolerance::Da(0.05),
            min_shared_peaks: 0,
            similarity: LinkageSimilarity::Exact,
        }
    }

    const NO_GRAPH: (&BatchLinks, &LinkScores) =
        (&BatchLinks::Unavailable, &LinkScores::Unavailable);

    fn clusters_of(post: ClusterPost) -> Vec<Vec<u64>> {
        clusters_with(post, NO_GRAPH)
    }

    fn clusters_with(post: ClusterPost, graph: (&BatchLinks, &LinkScores)) -> Vec<Vec<u64>> {
        let (assignments, n) = finish_clusters(
            (vec![(0, 10), (0, 11), (0, 12)], 1),
            &spectra(),
            Some(post),
            graph,
        );
        let mut groups = vec![Vec::new(); n];
        for (cluster, id, _) in assignments {
            groups[cluster].push(id);
        }
        groups
    }

    #[test]
    fn medoid_comes_first_and_members_above_the_floor_stay() {
        let sim = exact_similarities(&[0, 1, 2], &spectra(), post(None, Some(0.85)));
        let parts = split_by_representative(&[0, 1, 2], &sim, 3, 0.85);
        assert_eq!(parts.len(), 1);
        let (members, cosines) = &parts[0];
        assert_eq!(members, &vec![2, 0, 1]);
        assert!((cosines[0] - 1.0).abs() < 1e-6);
        for c in &cosines[1..] {
            assert!((c - 0.894).abs() < 1e-3, "{c}");
        }
    }

    #[test]
    fn members_below_the_floor_are_split_off_and_lone_spectra_unclustered() {
        // A and B fall below 0.9 to C and, at 0.75, below it to each other,
        // so nothing stays clustered.
        assert!(clusters_of(post(None, Some(0.9))).is_empty());
    }

    #[test]
    fn without_post_processing_assignments_pass_through() {
        let (assignments, n) =
            finish_clusters((vec![(0, 10), (0, 11)], 1), &spectra(), None, NO_GRAPH);
        assert_eq!(n, 1);
        assert_eq!(
            assignments.iter().map(|a| (a.0, a.1)).collect::<Vec<_>>(),
            vec![(0, 10), (0, 11)]
        );
        assert!(assignments.iter().all(|a| a.2.is_nan()));
    }

    #[test]
    fn complete_linkage_splits_a_chain_into_a_clique() {
        // Single linkage at 0.8 keeps A - C - B together; complete linkage
        // cannot, since cos(A, B) = 0.75. C joins one of them.
        let groups = clusters_of(post(Some(0.8), None));
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].len(), 2);
        assert!(groups[0].contains(&12));
        // At 0.7 all three pairs qualify.
        assert_eq!(
            clusters_of(post(Some(0.7), None))
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>(),
            vec![3]
        );
    }

    fn graph_post(complete_linkage: Option<f32>) -> ClusterPost {
        ClusterPost {
            similarity: LinkageSimilarity::Graph,
            ..post(complete_linkage, None)
        }
    }

    #[test]
    fn graph_linkage_uses_the_edge_scores() {
        // Edges A-C and B-C at 0.9, A-B absent: a chain, split as with the
        // exact cosine.
        let edges = [
            Edge {
                source_id: 0,
                target_id: 2,
                score: 0.9,
            },
            Edge {
                source_id: 1,
                target_id: 2,
                score: 0.9,
            },
        ];
        let links = BatchLinks::from_edges(3, &edges);
        let scores = LinkScores::from_edges(3, &edges);
        let groups = clusters_with(graph_post(Some(0.8)), (&links, &scores));
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].len(), 2);
        assert!(groups[0].contains(&12));
        // With A-B present every pair qualifies.
        let edges = [
            Edge {
                source_id: 0,
                target_id: 2,
                score: 0.9,
            },
            Edge {
                source_id: 1,
                target_id: 2,
                score: 0.9,
            },
            Edge {
                source_id: 0,
                target_id: 1,
                score: 0.85,
            },
        ];
        let links = BatchLinks::from_edges(3, &edges);
        let scores = LinkScores::from_edges(3, &edges);
        assert_eq!(
            clusters_with(graph_post(Some(0.8)), (&links, &scores))[0].len(),
            3
        );
    }

    #[test]
    fn graph_similarities_from_lists_match_pairwise_lookup() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for _ in 0..200 {
            let n = rng.random_range(33..200usize);
            let mut edges = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    if rng.random_bool(0.2) {
                        edges.push(Edge {
                            source_id: i,
                            target_id: j,
                            score: rng.random_range(0.5..1.0f32),
                        });
                    }
                }
            }
            let mut members: Vec<usize> = (0..n).filter(|_| rng.random_bool(0.7)).collect();
            for i in (1..members.len()).rev() {
                members.swap(i, rng.random_range(0..=i));
            }
            let links = BatchLinks::from_edges(n, &edges);
            let scores = LinkScores::from_edges(n, &edges);
            let k = members.len();
            let mut expected = vec![0.0f32; k * k];
            for a in 0..k {
                expected[a * k + a] = 1.0;
                for b in (a + 1)..k {
                    let s = scores.score(&links, members[a], members[b]);
                    expected[a * k + b] = s;
                    expected[b * k + a] = s;
                }
            }
            assert_eq!(graph_similarities(&members, &links, &scores), expected);
        }
    }

    #[test]
    fn parallel_graph_similarities_match_sequential() {
        use rand::{RngExt, SeedableRng};
        use std::sync::atomic::Ordering;
        let mut rng = rand::rngs::StdRng::seed_from_u64(23);
        let n = 600;
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if rng.random_bool(0.3) {
                    edges.push(Edge {
                        source_id: i,
                        target_id: j,
                        score: rng.random_range(0.5..1.0f32),
                    });
                }
            }
        }
        let mut members: Vec<usize> = (0..n).filter(|_| rng.random_bool(0.8)).collect();
        for i in (1..members.len()).rev() {
            members.swap(i, rng.random_range(0..=i));
        }
        let links = BatchLinks::from_edges(n, &edges);
        let scores = LinkScores::from_edges(n, &edges);
        let sequential = graph_similarities(&members, &links, &scores);
        // Just above the k > 32 cut-off of the list path.
        GRAPH_SIM_PAR_MIN.store(33, Ordering::Relaxed);
        let parallel = graph_similarities(&members, &links, &scores);
        GRAPH_SIM_PAR_MIN.store(PAR_GRAPH_SIM_MIN, Ordering::Relaxed);
        assert_eq!(parallel, sequential);
    }

    #[test]
    fn edge_lists_match_a_sequential_build() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let n = 3000;
        // More than one 2^20-edge chunk, with repeated pairs (same score).
        let mut edges: Vec<Edge> = (0..1_300_000)
            .map(|_| {
                let a = rng.random_range(0..n);
                let b = (a + 1 + rng.random_range(0..n - 1)) % n;
                let (lo, hi) = (a.min(b), a.max(b));
                Edge {
                    source_id: lo,
                    target_id: hi,
                    score: ((lo * 31 + hi * 17) % 997) as f32 / 997.0,
                }
            })
            .collect();
        let repeats: Vec<Edge> = edges[..1000]
            .iter()
            .map(|e| Edge {
                source_id: e.source_id,
                target_id: e.target_id,
                score: e.score,
            })
            .collect();
        edges.extend(repeats);
        let mut naive: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        for e in &edges {
            naive[e.source_id].push((e.target_id, e.score));
            naive[e.target_id].push((e.source_id, e.score));
        }
        for list in naive.iter_mut() {
            list.sort_by_key(|&(j, _)| j);
            list.dedup_by_key(|&mut (j, _)| j);
        }
        let lists = EdgeLists::from_edges(n, &edges);
        for i in 0..n {
            let got: Vec<(usize, f32)> = lists
                .list(i)
                .iter()
                .map(|&(j, s)| (j as usize, s))
                .collect();
            assert_eq!(got, naive[i], "spectrum {i}");
        }
    }

    #[test]
    fn graph_matrix_scores_only_count_linked_pairs() {
        // The matrix says A-B = 0.95, but the links (say the mass window or
        // min_shared_peaks) exclude it, so it must not hold a clique.
        let n = 3;
        let mut m = vec![0.0f32; n * n];
        m[1] = 0.95;
        m[2] = 0.9;
        m[n + 2] = 0.9;
        let links = BatchLinks::from_edges(
            3,
            &[
                Edge {
                    source_id: 0,
                    target_id: 2,
                    score: 0.9,
                },
                Edge {
                    source_id: 1,
                    target_id: 2,
                    score: 0.9,
                },
            ],
        );
        let scores = LinkScores::Matrix { similarity: &m, n };
        assert_eq!(
            clusters_with(graph_post(Some(0.8)), (&links, &scores))[0].len(),
            2
        );
    }

    #[test]
    fn graph_falls_back_to_exact_without_scores() {
        assert_eq!(
            clusters_with(graph_post(Some(0.8)), NO_GRAPH),
            clusters_of(post(Some(0.8), None))
        );
    }

    /// Naive complete-linkage agglomeration: repeatedly merge the two
    /// clusters whose least similar pair is most similar, while that reaches
    /// the threshold.
    fn naive_complete_linkage(sim: &[f32], k: usize, threshold: f32) -> Vec<Vec<usize>> {
        let mut clusters: Vec<Vec<usize>> = (0..k).map(|i| vec![i]).collect();
        loop {
            let mut best: Option<(usize, usize, f32)> = None;
            for x in 0..clusters.len() {
                for y in (x + 1)..clusters.len() {
                    let link = clusters[x]
                        .iter()
                        .flat_map(|&a| clusters[y].iter().map(move |&b| sim[a * k + b]))
                        .fold(f32::INFINITY, f32::min);
                    if best.is_none_or(|(_, _, s)| link > s) {
                        best = Some((x, y, link));
                    }
                }
            }
            match best {
                Some((x, y, link)) if link >= threshold => {
                    let moved = clusters.remove(y);
                    clusters[x].extend(moved);
                }
                _ => return clusters,
            }
        }
    }

    fn normalized(mut groups: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
        for g in groups.iter_mut() {
            g.sort();
        }
        groups.sort();
        groups
    }

    #[test]
    fn nn_chain_matches_naive_complete_linkage() {
        // Deterministic pseudo-random symmetric similarity matrices without ties.
        let mut state: u64 = 0x5eed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32) / ((1u64 << 31) as f32)
        };
        for trial in 0..200 {
            let k = 2 + trial % 12;
            let mut sim = vec![1.0f32; k * k];
            for a in 0..k {
                for b in (a + 1)..k {
                    let v = next();
                    sim[a * k + b] = v;
                    sim[b * k + a] = v;
                }
            }
            for threshold in [0.2f32, 0.5, 0.7, 0.9] {
                let fast = complete_linkage_clusters(&sim, k, threshold);
                for group in &fast {
                    for &a in group {
                        for &b in group {
                            assert!(sim[a * k + b] >= threshold, "trial {trial}: not a clique");
                        }
                    }
                }
                assert_eq!(
                    normalized(fast),
                    normalized(naive_complete_linkage(&sim, k, threshold)),
                    "trial {trial}, threshold {threshold}"
                );
            }
        }
    }
}

#[cfg(test)]
mod settings_copy_tests {
    use super::*;

    #[test]
    fn settings_copy_keeps_every_setting() {
        let mut engine = ClusterEngine::default();
        engine.mz_tolerance = MassTolerance::Da(0.02);
        engine.rt_tolerance = Some(30.0);
        engine.adaptive_alpha = Some(0.01);
        engine.null_tail = Some(vec![(0.5, -2.0), (0.9, -6.0)]);
        engine.epsilon = 0.2;
        engine.batch_size_threshold = 7;
        engine.approximate_threshold = 9;
        engine.set_mz_range(40.0, 2000.0);
        engine.set_fragment_tolerance(MassTolerance::Ppm(10.0));
        engine.set_hash_size(512);
        engine.exact = true;
        engine.min_neighbors = 3;
        engine.min_shared_peaks = 4;
        engine.representative_floor = Some(0.85);
        engine.complete_linkage = true;

        let copy = engine.settings_copy();
        assert!(matches!(copy.mz_tolerance, MassTolerance::Da(t) if t == 0.02));
        assert_eq!(copy.rt_tolerance, Some(30.0));
        assert_eq!(copy.adaptive_alpha, Some(0.01));
        assert_eq!(copy.null_tail, engine.null_tail);
        assert_eq!(copy.epsilon, 0.2);
        assert_eq!(
            (copy.batch_size_threshold, copy.approximate_threshold),
            (7, 9)
        );
        assert_eq!(
            (copy.hasher.min_mz, copy.hasher.max_mz, copy.hasher.hash_len),
            (40.0, 2000.0, 512)
        );
        assert!(matches!(copy.hasher.tolerance, MassTolerance::Ppm(t) if t == 10.0));
        assert_eq!(copy.hasher.lookup_table, engine.hasher.lookup_table);
        assert!(copy.exact);
        assert_eq!((copy.min_neighbors, copy.min_shared_peaks), (3, 4));
        assert_eq!(copy.representative_floor, Some(0.85));
        assert!(copy.complete_linkage);
    }
}

#[cfg(test)]
mod budget_tests {
    use super::run_within_budget;
    use std::sync::Mutex;

    #[test]
    fn results_keep_input_order_and_running_cost_stays_within_the_largest() {
        let sizes = [3usize, 10, 1, 7, 10, 2, 5, 9, 4, 6, 8, 1];
        let running = Mutex::new((0u128, 0u128)); // (current, max seen)
        let out = run_within_budget(
            &(0..sizes.len()).collect::<Vec<_>>(),
            |&i| sizes[i],
            |&i| {
                let c = (sizes[i] * sizes[i]) as u128;
                {
                    let mut r = running.lock().unwrap();
                    r.0 += c;
                    r.1 = r.1.max(r.0);
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
                running.lock().unwrap().0 -= c;
                i * 10
            },
        );
        assert_eq!(out, (0..sizes.len()).map(|i| i * 10).collect::<Vec<_>>());
        assert!(running.lock().unwrap().1 <= 100 * super::BUDGET_LARGEST_MULTIPLE);
        assert!(run_within_budget(&[] as &[usize], |&n| n, |_| 0u8).is_empty());
    }
}
