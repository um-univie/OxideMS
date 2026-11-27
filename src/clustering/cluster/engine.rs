use super::dbscan::{
    ClusterLabel, dbscan_bitmatrix, dbscan_upper_triangular_banded,
    dbscan_upper_triangular_packed,
};
use super::flat_clusters::FlatClusters;
use super::mz_partition::{mass_window_ends, mz_charge_boundaries, within_tolerance};
use crate::{
    MSNSpectrum, SpectrumHasher,
    clustering::{
        bitset::{BitSetOpsMSB0, WORDSIZE},
        k_cluster_ivf::{
            Edge, WINDOWED_EDGES_BLOCK_SIZE, WINDOWED_MIN_PARTITION, graph_dbscan, windowed_mass_edges,
        },
    },
    workflow::MassTolerance,
};
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::sparse::linalg::matmul::sparse_sparse_matmul;
use faer::sparse::{SparseRowMat, Triplet};
use faer::{MatMut, MatRef};
use rayon::prelude::*;

const MIN_NEIGHBORS: usize = 2;
const LARGE_BATCH_THRESHOLD: usize = 30_000;
const FAST_BATCH_NUMBER: usize = 10000;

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
fn collect_and_refine(
    dbscan_labels: Vec<ClusterLabel>,
    spectra: &[MSNSpectrum],
    mz_tolerance: MassTolerance,
) -> (Vec<(usize, u64)>, usize) {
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
            for &batch_idx in &sub_data[window[0]..window[1]] {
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
    /// The scan identifier within the source file.
    pub scan_number: usize,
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
    pub epsilon: f32,
    /// Maximum size of a batch to be considered "fast".
    pub batch_size_threshold: usize,
    /// Threshold for switching to approximate graph-based clustering.
    pub approximate_threshold: usize,
    /// Partitions with at least this many spectra are clustered by the exact
    /// sorted-mass windowed edge search instead of one all-pairs matmul
    /// (hashed mode). `usize::MAX` keeps the dense path for every partition
    /// below `approximate_threshold`; both give the same clusters.
    pub windowed_min_partition: usize,
    /// Block size of the windowed edge search.
    pub windowed_block_size: usize,
    /// Component used to vectorize sparse peaks.
    pub hasher: SpectrumHasher,
    /// Whether to use exact peak alignment instead of binning.
    pub exact: bool,
    /// Minimum neighbors for a DBSCAN core point.
    pub min_neighbors: usize,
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
            batch_size_threshold: FAST_BATCH_NUMBER,
            approximate_threshold: LARGE_BATCH_THRESHOLD,
            windowed_min_partition: WINDOWED_MIN_PARTITION,
            windowed_block_size: WINDOWED_EDGES_BLOCK_SIZE,
            hasher: SpectrumHasher::new(101.0, 1500.0, MassTolerance::Da(0.05), hash_size),
            exact: false,
            min_neighbors: MIN_NEIGHBORS,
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

    /// Updates the hasher m/z range and re-initializes the internal lookup tables.
    ///
    /// Must match the `FilterMZ` bounds in the workflow — peaks outside this range
    /// are clamped to edge bins and will produce incorrect similarity scores.
    pub fn set_mz_range(&mut self, min_mz: f64, max_mz: f64) {
        self.hasher.min_mz = min_mz;
        self.hasher.max_mz = max_mz;
        self.hasher.recalculate_lookup_table();
    }

    /// Partitions and refines a set of spectra into manageable batches for clustering.
    ///
    /// This method performs two main steps:
    /// 1. Coarse grouping by charge and precursor m/z within `mz_tolerance`.
    /// 2. Refinement of groups into chains where every spectrum is within tolerance
    ///     of at least one other.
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

        for coarse_group in spectra.chunk_by_mut(|a, b| {
            if a.charge() != b.charge() {
                return false;
            }

            let m_a = a.get_neutral_mass();
            let m_b = b.get_neutral_mass();
            let gap = (m_b - m_a).abs();

            match self.mz_tolerance {
                MassTolerance::Da(tol) => gap <= tol,
                MassTolerance::Ppm(tol) => gap <= m_b * (tol / 1_000_000.0),
            }
        }) {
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
                        let sub: Vec<MSNSpectrum> = mz_group.drain(rs..re).collect();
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
        let mut cluster_assignments: Vec<(usize, u64)> = Vec::new();
        let mut cluster_offset = 0usize;

        let start = std::time::Instant::now();
        if self.verbose {
            println!("Starting fast batch");
        }

        let fast_batches = std::mem::take(&mut self.fast_batches);
        let (fast_assignments, fast_count) = self.process_fast_batches(fast_batches);
        for mut a in fast_assignments {
            a.0 += cluster_offset;
            cluster_assignments.push(a);
        }
        cluster_offset += fast_count;

        if self.verbose {
            println!(
                "Done with fast batch after: {}",
                start.elapsed().as_secs_f32()
            );
            println!("Starting slow batch");
        }
        let start = std::time::Instant::now();

        for batch in std::mem::take(&mut self.slow_batches) {
            let spectra = batch.batch;
            let (local_assignments, local_max) = self.cluster_slow_batch(&spectra);
            for mut a in local_assignments {
                a.0 += cluster_offset;
                cluster_assignments.push(a);
            }
            cluster_offset += local_max;
        }

        if self.verbose {
            println!(
                "Done with slow batch after: {}",
                start.elapsed().as_secs_f32()
            );
        }

        Ok(Self::build_flat_clusters(cluster_assignments))
    }

    /// Processes all fast batches in parallel, returning aggregated assignments and cluster count.
    fn process_fast_batches(&self, batches: Vec<MassSpectrumBatch>) -> (Vec<(usize, u64)>, usize) {
        if batches.is_empty() {
            return (Vec::new(), 0);
        }

        let hash_size = self.hash_size();
        let threshold = 1.0 - self.epsilon;
        let precursor_mz_tolerance = self.mz_tolerance;
        let min_neighbors = self.min_neighbors;
        let hasher = &self.hasher;
        let epsilon = self.epsilon;
        let windowed_min_partition = self.windowed_min_partition;
        let windowed_block_size = self.windowed_block_size;
        let approximate_threshold = self.approximate_threshold;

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

                        if n_spectra == 2 && min_neighbors == 2 {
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
                            return if sim >= threshold {
                                (vec![(0_usize, spectra[0].id), (0_usize, spectra[1].id)], 1)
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
                        let masses: Vec<f64> =
                            spectra.iter().map(|s| s.get_neutral_mass()).collect();

                        for col in 0..n_spectra {
                            for (idx, row) in symbolic.row_idx_of_col(col).enumerate() {
                                // A pair outside the precursor tolerance is never a
                                // neighbor, whatever its similarity.
                                let in_window = row == col || {
                                    let (a, b) = (masses[row], masses[col]);
                                    within_tolerance(a.min(b), a.max(b), precursor_mz_tolerance)
                                };
                                if in_window && sparse_sim.val_of_col(col)[idx] >= threshold {
                                    bit_matrix_buffer
                                        [row * words_per_vertex..(row + 1) * words_per_vertex]
                                        .set_bit(col);
                                    bit_matrix_buffer
                                        [col * words_per_vertex..(col + 1) * words_per_vertex]
                                        .set_bit(row);
                                }
                            }
                        }

                        let labels = dbscan_bitmatrix(
                            &bit_matrix_buffer,
                            n_spectra,
                            MIN_NEIGHBORS,
                            words_per_vertex,
                        );
                        collect_and_refine(labels, spectra, precursor_mz_tolerance)
                    },
                )
                .collect()
        } else {
            batches
                .par_iter()
                .map_init(
                    || (Vec::<f32>::new(), Vec::<f32>::new()),
                    |(spectral_buffer, similarity_matrix_buffer), batch| {
                        let spectra = batch.batch.as_slice();
                        let n_spectra = spectra.len();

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

                        // Spectra arrive sorted by precursor m/z within one charge,
                        // i.e. by neutral mass.
                        let neutral_masses: Vec<f64> =
                            spectra.iter().map(|s| s.get_neutral_mass()).collect();

                        if n_spectra >= windowed_min_partition {
                            let edges = windowed_mass_edges(
                                spectral_buffer,
                                hash_size,
                                &neutral_masses,
                                precursor_mz_tolerance,
                                epsilon,
                                windowed_block_size,
                                approximate_threshold,
                            );
                            let labels = graph_dbscan(n_spectra, &edges, epsilon, MIN_NEIGHBORS);
                            return collect_and_refine(labels, spectra, precursor_mz_tolerance);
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
                            dbscan_upper_triangular_banded(
                                similarity_matrix_buffer,
                                n_spectra,
                                threshold,
                                MIN_NEIGHBORS,
                                &mass_window_ends(&neutral_masses, precursor_mz_tolerance),
                            )
                        };

                        #[cfg(not(target_vendor = "apple"))]
                        let labels = {
                            compute_similarity_matrix(
                                similarity_matrix_buffer,
                                spectral_buffer,
                                hash_size,
                            );
                            dbscan_upper_triangular_banded(
                                similarity_matrix_buffer,
                                n_spectra,
                                threshold,
                                MIN_NEIGHBORS,
                                &mass_window_ends(&neutral_masses, precursor_mz_tolerance),
                            )
                        };

                        collect_and_refine(labels, spectra, precursor_mz_tolerance)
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
    fn cluster_slow_batch(&mut self, spectra: &[MSNSpectrum]) -> (Vec<(usize, u64)>, usize) {
        let n_spectra = spectra.len();
        let hash_size = self.hash_size();
        let epsilon = self.epsilon;
        let precursor_mz_tolerance = self.mz_tolerance;

        let dbscan_labels = if n_spectra > self.approximate_threshold
            || (!self.exact && n_spectra >= self.windowed_min_partition)
        {
            self.cluster_approx_graph(spectra, hash_size, epsilon)
        } else if self.exact {
            self.cluster_exact_sparse(spectra)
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
            let neutral_masses: Vec<f64> = spectra.iter().map(|s| s.get_neutral_mass()).collect();
            self.compute_dense_dbscan(n_spectra, hash_size, &neutral_masses)
        };

        collect_and_refine(dbscan_labels, spectra, precursor_mz_tolerance)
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
    ) -> Vec<ClusterLabel> {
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
        let edges = windowed_mass_edges(
            &self.spectral_buffer,
            hash_size,
            &neutral_masses,
            self.mz_tolerance,
            epsilon,
            self.windowed_block_size,
            // Reuses the same "how big before we need approximate search"
            // threshold that decides dense-vs-this-path in the first place:
            // a block whose candidate window is itself this large is a
            // genuinely dense local neighborhood (not chaining), which is
            // exactly the ANN problem IVF exists for.
            self.approximate_threshold,
        );
        graph_dbscan(n_spectra, &edges, epsilon, MIN_NEIGHBORS)
    }

    /// Clusters a batch using exact sparse cosine similarity via an inverted index.
    fn cluster_exact_sparse(&self, spectra: &[MSNSpectrum]) -> Vec<ClusterLabel> {
        let n_spectra = spectra.len();
        let mz_tolerance = self.hasher.tolerance;
        let threshold = 1.0 - self.epsilon;
        let epsilon = self.epsilon;

        let neutral_masses: Vec<f64> = spectra.iter().map(|s| s.get_neutral_mass()).collect();
        let precursor_tolerance = self.mz_tolerance;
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
                    for (&mz, &int) in mz_i.iter().zip(int_i.iter()) {
                        if int.abs() > 1e-6 {
                            if let Some(matches) = inverted_index.get(mz as usize) {
                                for &(row_j, int_j) in matches {
                                    if row_j > *row_i {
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
                            let (a, b) = (neutral_masses[*row_i], neutral_masses[row_j]);
                            let in_window =
                                within_tolerance(a.min(b), a.max(b), precursor_tolerance);
                            (in_window && score >= threshold).then_some(Edge {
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

        graph_dbscan(n_spectra, &edges, epsilon, MIN_NEIGHBORS)
    }

    /// Sorts cluster assignments and packs them into a [`FlatClusters`].
    fn build_flat_clusters(mut cluster_assignments: Vec<(usize, u64)>) -> FlatClusters {
        cluster_assignments.par_sort_unstable_by_key(|p| p.0);
        let mut data = Vec::with_capacity(cluster_assignments.len());
        let mut offsets = Vec::with_capacity(cluster_assignments.len() / 5);

        if !cluster_assignments.is_empty() {
            let mut current_cluster = cluster_assignments[0].0;
            offsets.push(0);
            for (cluster_id, spectrum_id) in cluster_assignments {
                if cluster_id != current_cluster {
                    offsets.push(data.len());
                    current_cluster = cluster_id;
                }
                data.push(spectrum_id as usize);
            }
            offsets.push(data.len());
        }

        FlatClusters { data, offsets }
    }

    /// Internal method to compute DBSCAN labels using a dense similarity matrix.
    ///
    /// This method abstracts over different hardware-accelerated backends
    /// (Apple BLAS, Generic Parallel BLAS, or GPU).
    fn compute_dense_dbscan(
        &mut self,
        n_spectra: usize,
        hash_size: usize,
        neutral_masses: &[f64],
    ) -> Vec<ClusterLabel> {
        let window_ends = mass_window_ends(neutral_masses, self.mz_tolerance);
        let min_sim = 1.0 - self.epsilon;

        #[cfg(feature = "gpu")]
        if self.use_gpu {
            if let Some(ref gpu_ctx) = self.gpu {
                if n_spectra <= gpu_ctx.max_m {
                    let packed =
                        gpu_ctx.compute(&self.spectral_buffer[..n_spectra * hash_size], n_spectra);
                    return dbscan_upper_triangular_packed(
                        &packed,
                        n_spectra,
                        min_sim,
                        MIN_NEIGHBORS,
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
            return dbscan_upper_triangular_banded(
                &self.similarity_matrix_buffer,
                n_spectra,
                min_sim,
                MIN_NEIGHBORS,
                &window_ends,
            );
        }

        #[cfg(not(target_vendor = "apple"))]
        {
            compute_similarity_matrix_parallel(
                &mut self.similarity_matrix_buffer,
                &self.spectral_buffer,
                hash_size,
            );

            dbscan_upper_triangular_banded(
                &self.similarity_matrix_buffer,
                n_spectra,
                min_sim,
                MIN_NEIGHBORS,
                &window_ends,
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
