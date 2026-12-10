# Performance investigation log

Persistent record of the performance investigation of
`StructurePreservingPredictorCorrector`: state, measurements, decisions,
rejected approaches and remaining work. Raw data are in `results/`; the
scripts are described in `README.md`.

## Baseline

- Branch `feature/performance-optimization`, created from
  `feature/structure-preserving-growth` at `282b480`. That branch's `src/`
  equals `35923f0`; only the test harness differs.
- Reference for A/B comparisons: `git archive 282b480`, unpacked outside the
  repository, run with its own `benchmarks` environment.
- Machine of the local measurements: laptop, 16 logical CPUs, 14 GiB RAM
  (about 5–7 GiB available during the runs), Julia 1.13.2, OpenBLAS.
  Unless stated otherwise every measurement uses `julia -t 1` and 1 BLAS
  thread, and Julia processes run one at a time.

## Equivalence classes

Every change is classified as

1. bitwise identical (bit patterns compared, verified by A/B dumps),
2. floating-point reordering only (differences quantified),
3. tolerance based (iterative solvers).

The production default stays in class 1, or in class 2 with quantified
differences.

## P0 — baseline audit

Status: in progress.

### Steady cost per step (`results/p0_steps.csv`)

Median wall time of a step after a warm-up on a 16-cell grid and a full
collection, 1 Julia thread, 1 BLAS thread.

| case | grid | s/step | MiB allocated/step | GC |
|---|---|---|---|---|
| homogeneous_expansion | 16 | 0.0060 | 8.8 | 4% |
| homogeneous_expansion | 32 | 0.028 | 38 | 5% |
| homogeneous_expansion | 64 | 0.161 | 166 | 15% |
| homogeneous_expansion | 128 | 0.821 | 720 | 13% |
| twisted_expansion graded | 32 | 0.066 | 74 | 7% |
| twisted_expansion graded | 64 | 0.272 | 317 | 13% |
| twisted_expansion graded | 128 | 1.345 | 1360 | 11% |
| twisted_expansion uniform | 64 | 0.214 | 233 | 13% |
| lid_driven_cavity | 32 | 0.053 | 81 | 3% |
| lid_driven_cavity, Lambda_mu = 10 | 32 | 0.054 | 81 | 3% |
| lid_driven_cavity | 64 | 0.481 | 734 | 5% |
| open_cavity | 32 | 0.029 | 35 | 4% |
| channel_obstruction, pressure drive | Ny = 16 | 0.023 | 34 | 5% |
| channel_obstruction, velocity drive | Ny = 16 | 0.023 | 34 | 5% |
| channel_obstruction, pressure drive | Ny = 32 | 0.107 | 149 | 11% |
| kolmogorov_flow, coupled precursor | 32 | 0.033 | 38 | 4% |
| kolmogorov_flow, fluid-only precursor | 32 | 0.027 | 37 | 5% |

The sampling profiles put 50–60 % of a step in the numeric and symbolic
UMFPACK factorizations of the two saddle systems. In the graded twisted
expansion the manufactured forcing takes 35–40 %. GC takes 10–20 %, and the
resource factorizations about 8 %.

The first profiles of the closed cavity attributed 24–45 % of the samples to
"other". These turned out to be OpenBLAS dense kernels inside UMFPACK whose
stacks cannot be unwound. They are now a separate category,
`blas_kernel_unwound`, and the profiler counts only awake threads: Julia ≥ 1.12
also samples its idle interactive thread.

### Sparse systems (`results/p0_linear_algebra_audit.csv`)

`linear_algebra_audit.jl` captures every matrix the scheme factorizes during
a few accepted steps. UMFPACK sizes come from its Info array; the resident
memory increase of holding one factorization was measured as well.

**Factorization memory.** The two measurements agree, for example at N = 128
in the homogeneous expansion:
- each saddle factorization is 70.1 MiB by Info against 66.3 MiB measured;
- fill nnz(L+U)/nnz(K) is 8 at N = 32, 12.6 at N = 64 and 17.4 at N = 128.

**Time per saddle system** (homogeneous expansion):

| grid | LU | symbolic | solve |
|---|---|---|---|
| 32 | 0.0088 s | 0.0012 s | 0.0004 s |
| 64 | 0.055 s | 0.0043 s | 0.0026 s |
| 128 | 0.296 s | 0.018 s | 0.013 s |

- The LU cost grows by about 5.5–6.5× per doubling of N.
- A triangular solve with an existing factorization costs about 1/20 of the
  factorization at N = 128.
- Symbolic analysis is only 6–10 % of the LU.

**Closed cavity.** The bordered (gauged) saddle LU costs 0.20 s at N = 64,
against 0.05 s for the open channel of the same size.

**Coefficient constancy.** The values of each matrix were compared bitwise with
the same role in the previous step:
- Saddle values are bitwise identical between steps with `ConstantViscosity`
  and a fixed step (homogeneous and twisted expansions). The same holds for
  the Kolmogorov precursor (`phi = 0` and the step held at `dt_max`).
- With `HarmonicPhaseViscosity` and `Lambda_mu = 1` (cavities, channel) the
  values change every step. The harmonic mean of two equal values is not
  bitwise constant in `phi`, and the step is Courant-controlled. Lid cavity
  with `Lambda_mu = 10` behaves the same.
- Resource matrices change every step: they depend on the velocity.
- The sparsity patterns of all systems were unchanged across the audited
  steps.

**Symbolic reuse.** `lu!(F, K)` reuses the symbolic analysis of the previous
step's matrix of the same role. It gave solutions bitwise equal to
`lu(K) \ rhs` in every audited case, saddle and resource. This is an observed
property of UMFPACK on these matrices, not a guarantee. It is re-checked by
the A/B comparisons.

### Bottleneck ranking

1. Saddle factorizations: about 55 % of a step. They can be eliminated when
   the matrix repeats, and only their symbolic part (≤ 10 %) can be reused
   otherwise.
2. Manufactured forcing of the twisted expansion: 35–40 % of that benchmark
   (benchmark side).
3. Allocation and GC: 10–20 %, with 0.7–1.4 GiB allocated per step at N = 128.
4. Resource factorizations: about 8 %.
5. Closed cavities: the bordered gauge makes their factorization about 4×
   costlier.
