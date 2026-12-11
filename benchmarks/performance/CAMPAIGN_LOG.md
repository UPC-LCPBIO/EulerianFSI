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

## P1 — redundant work

### Changes

**Factorization cache.** `SparseFactorizationCache` (in
`ClassifiedBoundaryOperators`) is owned by `PredictorCorrectorWorkspace` and
has one entry per role:
- `:predictor`, `:corrector`, `:resource_predictor`, `:resource_corrector`,
  `:pressure`, `:compatible`.

Each entry is a private copy of the matrix and its UMFPACK factorization:
- A matrix that equals the stored one bitwise (pattern and values) reuses the
  factorization.
- Any other matrix replaces the entry.
- With the mode `:full`, a matrix with the same pattern and the same
  exact-zero entries is refactorized with `lu!`, which keeps the symbolic
  analysis. The old entry is removed from the cache first.
- The scheme option `factorization_reuse = :none | :numeric | :full` (default
  `:full`) selects the mode. `:none` is the original path, a fresh `lu` per
  solve.
- `deepcopy` of the cache gives an empty cache. UMFPACK objects hold C
  memory: a copied pointer would be freed by the original's finalizer.
- Dropped entries are freed at once (`finalize`), not left to the collector,
  which does not see their C memory.

**Viscous operator of φ~.** It is now assembled once per step instead of twice:
the second freeze receives `(nu_t, L_t)` from the predictor. The values are the
same, because the same function is applied to the same array.

**Diagnostic pressure and initial projection.** Both solve through the same
cache (roles `:pressure` and `:compatible`). Their matrices are static.

**Quadrature (benchmark side).** The Gauss–Legendre rules are memoized by
order. They were recomputed by an eigen-solve for every sub-cell average.

### Equivalence

**Class (1), bitwise identical.**
- The A/B matrix (16 configurations) agrees bitwise with the archived
  `282b480` tree in every final field, the Ψ cache, the diagnostic pressure,
  the final time and every step report (`run_ab_matrix.sh`,
  `compare_ab_matrix.sh`). The rejected-step configurations do reject steps:
  24 and 12 rejections.
- The Gauss–Legendre memoization was part of this run; `twisted_graded16` and
  `twisted_uniform16` are bitwise identical.
- `test/linear_solver_cache_tests.jl`, unit level:
  - reuse, replacement, symbolic reuse;
  - a ±0 sign flip is a new key, and a new exact zero is no symbolic reuse;
  - a singular matrix leaves the role empty;
  - the cache owns its key copy;
  - `deepcopy` gives an empty cache;
  - `:numeric` and `:none` modes.
- `test/linear_solver_cache_tests.jl`, trajectories: every regression
  configuration with `:none`, `:numeric` and `:full` (bitwise fields, Ψ,
  pressure, reports and ledgers), continuation in a deep-copied workspace,
  and a restored scheme cache in a fresh workspace.

### Measurements

`results/p1_steps.csv`: same protocol as P0, 1 Julia thread, 1 BLAS thread,
laptop. Median seconds per step and allocation per step.

| case | N | P0 s/step | P1 s/step | speedup | P0 MiB/step | P1 MiB/step | factorizations/step | reuses/step | cached factors MiB |
|---|---|---|---|---|---|---|---|---|---|
| homogeneous_expansion | 64 | 0.161 | 0.032 | 5.0 | 166 | 86 | 2.15 | 1.90 | 37.8 |
| homogeneous_expansion | 128 | 0.821 | 0.190 | 4.3 | 720 | 393 | 2.30 | 1.80 | 199.6 |
| twisted_graded | 64 | 0.272 | 0.126 | 2.2 | 317 | 197 | 2.15 | 1.90 | 37.8 |
| twisted_graded | 128 | 1.345 | 0.539 | 2.5 | 1363 | 866 | 2.30 | 1.80 | 198.8 |
| twisted_uniform | 64 | 0.214 | 0.094 | 2.3 | 233 | 151 | 2.15 | 1.90 | 37.8 |
| lid_driven_cavity | 32 | 0.053 | 0.047 | 1.13 | 81 | 75 | 4.03 | 0 | 6.8 |
| lid_driven_cavity | 64 | 0.481 | 0.428 | 1.13 | 734 | 712 | 4.05 | 0 | 37.8 |
| open_cavity | 32 | 0.029 | 0.024 | 1.24 | 35 | 29 | 4.03 | 0 | 5.7 |
| channel_pressure | 16 | 0.023 | 0.019 | 1.20 | 34 | 28 | 4.03 | 0 | 4.9 |
| channel_pressure | 32 | 0.107 | 0.108 | 0.99 | 149 | 127 | 4.05 | 0 | 28.0 |
| kolmogorov_coupled | 32 | 0.033 | 0.008 | 4.2 | 38 | 25 | 2.77 | 1.25 | 6.8 |
| kolmogorov_fluid_only | 32 | 0.027 | 0.008 | 3.6 | 37 | 25 | 2.77 | 1.25 | 6.8 |

**Constant viscosity and a fixed step.** After the first step only the two
resource systems are factorized. Their pattern is unchanged, so their
symbolic analysis is reused.

**Variable viscosity.** All four systems change every step. The symbolic
reuse saves the ordering, about 6–10% of a saddle LU. The speedup of
1.1–1.2× also includes the single viscous assembly.

**Memory.** The cache holds factors of four systems. At N=128 the UMFPACK
numeric and symbolic sizes are 200 MiB, plus matrix copies.
- Peak RSS (VmHWM) is 1379 MiB at N=128 against 1298 MiB at P0 for
  homogeneous_expansion.
- For twisted_graded it is 1389 MiB against 1467 MiB: the lower allocation
  offsets the cache.
- The persistent overhead is about 1.6 KiB per cell at N=128 (200 MiB /
  128²). It grows with the fill (fill ratio 8 / 12.6 / 17.4 at N = 32 / 64 /
  128).
- Projection to N=256, to be checked by measurement: about 4× the cells
  times a fill ratio near 22–24, about 1.1 GiB of cached factors.
- `factorization_reuse = :numeric` keeps the same entries; only `:none`
  stores nothing.

### Profile after P1 (awake samples, exclusive categories)

**homogeneous_expansion 128**
- GC 25%;
- resource LU numeric 21%;
- saddle triangular solves 13%;
- viscous assembly 11%;
- saddle assembly 7%;
- freeze 6%.

**twisted_graded 128**
- manufactured forcing 61%;
- GC 16%;
- resource LU 7%.

The manufactured forcing is now the dominant cost of the twisted expansion
(P4).

**lid_driven_cavity 64**
- saddle LU numeric 40%;
- unwound BLAS kernels 51% (the dense frontal matrices of the saddle LU).

**open_cavity, channel**
- saddle LU numeric 46–62%;
- GC 12–25%.

**Next.** For variable viscosity the remaining cost is the numeric saddle
factorization itself. No class-(1) change removes it; it is the subject of
the ordering study and of P5. The closed cavity's dense kernels are
investigated with `umfpack_options.jl`.

### UMFPACK strategy and ordering

Source: `umfpack_options.jl` and `results/umfpack_options.csv`, using the
predictor saddle matrix of step 2.
- The default (unsymmetric strategy, AMD ordering) is the fastest
  everywhere except the closed cavity.
- Every other setting changes the pivot sequence, so it is class (2): the
  relative difference from the default solution is 1e-14 to 1e-11.

| case | N | default LU s | fill | flops | largest front | dense rows/cols | best alternative |
|---|---|---|---|---|---|---|---|
| lid_driven_cavity | 32 | 0.021 | 7.3 | 1.0e7 | 398×465 | 1/1 | symmetric+METIS 0.019 |
| lid_driven_cavity | 64 | 0.212 | 11.4 | 1.4e8 | 752×936 | 1/1 | symmetric+METIS 0.139 (fill 21.5) |
| open_cavity | 64 | 0.046 | 9.8 | 9.7e7 | 226×324 | 0/0 | none |
| channel_pressure | 32 | 0.042 | 8.9 | 6.9e7 | 172×247 | 0/0 | none |

**The closed-domain bordered matrix.** It costs about 4.6× the open one at
similar flops.
- The gauge border is one dense row and one dense column, and it makes the
  largest frontal matrix about 10× larger.
- The time goes to those dense fronts (the unwound BLAS samples of the
  profile).

**Remedies.** Both change rounding, so both are class (2) at least, and
neither is adopted:
- another ordering: symmetric strategy with METIS, 1.5× at N=64, at twice
  the memory;
- another treatment of the gauge, for example pinning one pressure.

Pinning one pressure would also move the absorption of rounding from the
multiplier to one cell's divergence equation, which changes the realized
divergence. It is not considered further.

## P2 — assembly of unchanged operators

### Changes

**Viscous operator memo.** `ViscousOperatorMemo` lives in the workspace field
`viscous_operators` and keeps the last two viscous operators, each with a
private copy of its viscosity.
- A viscosity equal bitwise to a stored one returns the stored operator. The
  operator is a deterministic function of the viscosity and the fixed grid
  operators.
- It is used by the two operators of a step: `L(phi^n)` in the first
  evaluation and `L(phi~)`, which the second evaluation reuses since P1.
- The memoized operators are never modified. They are not handed to user
  code: the exported tendency evaluation does not use the memo.

**Saddle systems from equal data.** A saddle solve whose `(L, b, gamma)`
(bitwise) and system kind equal those that assembled the stored entry of
its role skips the assembly. The stored entry is the matrix the assembly
would produce. Any other case assembles the matrix and goes through the
matrix comparison of P1. The source copy is dropped whenever the entry is
replaced.

**The reference path.** Both are off with `factorization_reuse = :none`.

### Equivalence

**Class (1).**
- The A/B matrix agrees bitwise with `282b480` (16/16).
- The tests cover the memo:
  - hits;
  - capacity eviction;
  - one ulp of viscosity is a new key;
  - the operators equal a fresh assembly bitwise.
- The tests cover the source check:
  - equal data reuse;
  - a change of `L`, `b` or `gamma`, or of one value of `L`, refactorizes;
  - every solution equals the uncached one bitwise.
- `channel_fluid` assembles its viscous operator once per run.

### Measurements

`results/p2_steps.csv`: median seconds per step, laptop, 1 thread.

| case | N | P0 | P1 | P2 | P0→P2 | MiB/step |
|---|---|---|---|---|---|---|
| homogeneous_expansion | 64 | 0.161 | 0.032 | 0.023 | 7.0 | 54 |
| homogeneous_expansion | 128 | 0.821 | 0.190 | 0.111 | 7.4 | 275 |
| twisted_graded | 64 | 0.272 | 0.126 | 0.115 | 2.4 | 164 |
| twisted_graded | 128 | 1.345 | 0.539 | 0.465 | 2.9 | 748 |
| lid_driven_cavity | 64 | 0.481 | 0.428 | 0.424 | 1.13 | 713 |
| open_cavity | 32 | 0.029 | 0.024 | 0.021 | 1.37 | 30 |
| channel_pressure | 32 | 0.107 | 0.108 | 0.108 | 0.99 | 129 |
| kolmogorov_coupled | 32 | 0.033 | 0.008 | 0.0067 | 5.0 | 18 |
| kolmogorov_fluid_only | 32 | 0.027 | 0.0076 | 0.0064 | 4.3 | 18 |

**Profile of homogeneous_expansion at N=128.**
- resource LU numeric 30%;
- GC 20%;
- saddle triangular solves 18%;
- freeze 9%.

**Profile of twisted_graded at N=128.**
- manufactured data 65%;
- GC 13%;
- resource LU 9%.

## P4 — manufactured data of the twisted expansion (benchmark side)

### Cost per new stage time, N=64, one thread

| item | cost |
|---|---|
| body force | 0.072 s (8.6 µs per MAC point) |
| one `twist_force` call | 7.0 µs, 7.1 KB allocated (nested ForwardDiff on `Vector`s) |
| one `twist_fields` call | 2.4 µs |
| nutrient-source cell means (4 sub-cells × 4² points per cell) | 0.023 s |
| inflow closures on Γ (top row) | 0.001 s per sample, negligible |

The Gauss–Legendre memoization (P1) removed the eigen-solve of every sub-cell
average.

### Change

**Threaded sampling.** The body-force samples and the nutrient-source cell
means are computed on the Julia threads of the session. Every point or cell
is evaluated as in the serial loop and written to its own entry, so the
samples do not depend on the number of threads. The exact solution has no
shared mutable state. With `julia -t 1` nothing changes.

### Equivalence

**Class (1).** `twisted_graded16`, `twisted_uniform16` and
`twisted_graded32` (6 steps) agree bitwise with `282b480` at `-t 1` and at
`-t 4`. A test checks that threaded and serial cell means are equal bitwise.

### Rejected

Rewriting the forcing with static arrays to remove its allocations. StaticArrays
uses `muladd` in small matrix products, which can contract to fused
multiply-adds on dual numbers and change the rounding of the forcing. A
bitwise reproduction could not be guaranteed, so it was not done.

### Measurements

`results/p4_steps.csv`: twisted_graded, 1 BLAS thread, laptop. Seconds per
step.

| N | -t 1 | -t 2 | -t 4 | P0 (-t 1) | P0 / (-t 4) |
|---|---|---|---|---|---|
| 64 | 0.116 | 0.079 | 0.059 | 0.272 | 4.6 |
| 128 | 0.460 | 0.316 | 0.240 | 1.345 | 5.6 |

The solver part stays serial. At `-t 4` the manufactured share drops, by
estimate from the serial profile, from about 65% to about 30% of the step.
