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

Status: complete.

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

Pinning one pressure alone would also move the absorption of rounding from
the multiplier to one cell's divergence equation, which changes the realized
divergence. The opt-in solve of P5 avoids this: it uses the pinned
factorization only to solve the bordered system itself (see "Closed domains:
pinned pressure").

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

## BLAS threads (laptop)

**Equivalence.** With 4 BLAS threads the trajectories are **not** bitwise
identical to 1 BLAS thread:

| configuration | max relative difference in U and the pressure |
|---|---|
| lid_driven_cavity N=64, 8 steps | about 3e-15 |
| lid_driven_cavity N=32, 30 steps | about 1e-14 |
| channel_pressure N=32, 8 steps | about 3e-12 |

The dense kernels of UMFPACK reorder their sums with the number of threads,
so BLAS threads above one are class (2). For bitwise reproducibility across
machines and runs, use one BLAS thread. The growth drivers do not set the
BLAS threads: the BLAS library default applies unless the launcher sets it
(`OPENBLAS_NUM_THREADS`).

**Speed.** `results/blas_threads_steps.csv`, median seconds per step.

| case | BLAS 1 | BLAS 2 | BLAS 4 |
|---|---|---|---|
| lid_driven_cavity N=64 | 0.430 | 0.336 | 0.281 |
| channel_pressure N=32 | 0.108 | 0.112 | 0.110 |
| homogeneous_expansion N=128 | 0.114 | 0.113 | 0.112 |

Only the closed cavity, whose bordered factorization has large dense fronts,
gains: 1.5× with 4 threads.

## P5 — scalable linear algebra (experimental)

### Krylov solution of the saddle systems

Script: `experimental/saddle_iterative.jl`. Results:
`results/p5_saddle_iterative.csv`. Nothing here is used by the solver.

**Symmetric form.**
- With `q = -γ W p` the momentum row times `M` gives `[K D'; D 0]`, where
  `K = M - b M L`.
- Checked on every case: `M H + D'W = 0` and `K = K'` both hold **exactly**
  (defect 0.0). `M L` is symmetric in floating point.
- On the closed cavity the system is singular, with null vector `(0, W 1)`
  and compatible data. The gauge `Σ q = 0` is imposed after the solve.

**Preconditioner.**
- Block diagonal: one Ruge–Stüben AMG V-cycle (symmetric Gauss–Seidel) for
  `K`, plus a Schur approximation.
- The block preconditioner is symmetric to 1e-14 and positive on random
  vectors, so MINRES is admissible. MINRES is written in the script
  (Elman–Silvester–Wathen), because `IterativeSolvers.minres` has no
  preconditioner. GMRES with the same preconditioner was checked on one case.
- **Schur approximation.**
  - `simple`, `D diag(K)⁻¹ D'`: the iterations grow with N (homogeneous
    expansion 102 → 221 → 462 at tolerance 1e-12, N = 64 → 256).
  - Diagnosis: with exact `K` and exact `D diag(K)⁻¹ D'` the iterations do
    not fall, so the approximation itself is the limit, not the AMG cycle.
  - `cc`, Cahouet–Chabard: `AMG(D M⁻¹ D')⁻¹ + b diag(ν_K W_K)`. The weight
    `ν_K W_K` was chosen against `ν_K / W_K`, which needs over 380
    iterations.

**MINRES with Cahouet–Chabard, tolerance 1e-12** (preconditioned residual).
Times exclude a warm-up study; "direct" is one fresh UMFPACK factorization
and solve of the solver's own matrix.

| case | N | iterations | MINRES s | AMG setup s | direct s | divergence defect (direct) | LU nnz | AMG nnz |
|---|---|---|---|---|---|---|---|---|
| open_cavity | 64 | 36 | 0.039 | 0.041 | 0.060 | 8.0e-13 (7.1e-14) | 1.0e6 | 2.5e5 |
| open_cavity | 128 | 43 | 0.297 | 0.106 | 0.307 | 1.9e-12 (1.5e-13) | 6.2e6 | 8.9e5 |
| open_cavity | 256 | 52 | 0.964 | 0.183 | 1.464 | 2.1e-12 (3.5e-13) | 3.6e7 | 3.7e6 |
| lid_driven_cavity | 64 | 28 | 0.072 | 0.007 | 0.228 | 1.9e-13 (1.6e-15) | 1.3e6 | 2.2e5 |
| lid_driven_cavity | 128 | 28 | 0.134 | 0.028 | 4.393 | 8.3e-13 (2.4e-15) | 7.3e6 | 1.0e6 |
| lid_driven_cavity | 256 | 31 | 0.560 | 0.150 | 94.49 | 9.7e-13 (4.6e-15) | 4.2e7 | 4.1e6 |
| channel_pressure | 64 | 29 | 0.230 | 0.026 | 0.337 | 4.5e-12 (1.7e-12) | 5.6e6 | 1.0e6 |
| homogeneous_expansion | 128 | 58 | 0.244 | 0.025 | 0.294 | 1.5e-12 (3.6e-12) | 7.4e6 | 9.2e5 |
| homogeneous_expansion | 256 | 107 | 1.776 | 0.215 | 1.855 | 1.8e-13 (5.1e-12) | 4.0e7 | 3.7e6 |

The divergence defect is `max |D u - g|` divided by `max (|D| |u|)`. The
momentum residual is 1e-13 to 2e-12 in the same scaling.

**Assessment.**
- The iterative solution is class (3). Its divergence and momentum defects
  are set by the tolerance: about 1e-12 relative at tolerance 1e-12, against
  1e-15 to 1e-13 for the direct solution on the cavities.
- The scheme checks the constraint at the next step to 5e-8 + 1e-8 max|G|,
  and the phase transport uses the realized divergence. Using the iterative
  solution would need an analysis of the conservation and boundedness
  statements with an inexact constraint.
- For open domains the direct solver with reuse remains competitive up to
  N = 256 on the laptop.
- The memory of the AMG hierarchies is about 10× smaller than the LU
  factors, which matters beyond N = 256.
- The decisive gain is on the closed cavity: the bordered factorization
  grows about 20× per refinement. This led to the pinned closed-domain
  solver below, which keeps the direct method.
- Not adopted in `src/`. A production use would need, at least: a stopping
  criterion on the true scaled residuals, an exact final projection for the
  constraint, and the full validation of P7.

### Closed domains: pinned pressure (opt-in, class 2)

**Why the bordered factorization is slow.**
- The bordered matrix of a domain without pressure faces has one dense row
  (the gauge `1'W p`) and one dense column (the multiplier in every
  divergence row).
- UMFPACK detects them, but its largest front grows to 752×936 at N=64,
  against 226×324 for the open cavity.
- The factorization time grows about 20× per refinement:
  0.04 / 0.23 / 4.4 / 94 s at N = 32 / 64 / 128 / 256.
- Scaling the border row or column by 1e-6 to 1e3 changes neither the fill
  nor the time (`results` not kept; tested on N = 64 and 128).

**The pinned solve.**
- The unbordered matrix gets the value `v = max |D|` added at the pressure
  of one cell `k` (the first of largest volume):
  `A_r = A_s + v e_k e_k'`. It is nonsingular, because the null vector
  `(0, 1)` and the left null vector `(0, W 1)` are nonzero at that pressure.
- The bordered solution is recovered exactly in exact arithmetic:
  `x = a - μ A_r⁻¹ e + s A_r⁻¹ (v e_k)`, with `(μ, s)` from the two scalar
  conditions `f'x = 0` and `x_k = s`.
- One step of iterative refinement with the residual of the bordered system
  follows. It is always exactly one, so no tolerance enters.

**Accuracy** (one bordered system, step 1 predictor; scratch measurement).

| | divergence defect, relative | difference from bordered |
|---|---|---|
| pinned only, no bordering | 1e-13 to 5e-13 | 1e-12 to 4e-12 |
| with bordering and refinement, N=64 | 5e-17 (bordered: 1.3e-15) | 2.7e-15 |
| with bordering and refinement, N=128 | 6e-17 (bordered: 4.1e-15) | 1.9e-14 |

The pinned matrix alone is poorly conditioned along the gauge direction; the
bordering removes that.

**Option.** `StructurePreservingPredictorCorrector(closed_saddle_solver =
:pinned)`. The default is `:bordered`, which stays bitwise identical to
`282b480`. The option is used by both saddle solves of the step and by the
initial projection. The diagnostic pressure keeps its bordered, static,
cached factorization.

**Equivalence: class (2).** `results/closed_solver_ab.csv`, against
`282b480`.

| configuration | U | V | φ | pressure | resource |
|---|---|---|---|---|---|
| lid32 | 9.2e-15 | 1.5e-14 | 6.7e-16 | 3.4e-15 | 1.4e-15 |
| lid32_lambda10 | 1.0e-14 | 1.9e-14 | 3.3e-16 | 4.7e-15 | 1.4e-15 |
| lid32_restart | 9.2e-15 | 1.5e-14 | 6.7e-16 | 3.4e-15 | 1.4e-15 |
| lid32_rejections | 3.3e-14 | 8.6e-14 | 2.2e-16 | 2.5e-15 | 1.4e-15 |
| lid16_fluid | 1.2e-14 | 1.8e-14 | bitwise | 1.6e-15 | 1.7e-15 |

Values are the largest relative differences over 20–30 steps. Final times
are bitwise equal, and the steps and rejections are the same (24 in
lid32_rejections).

The tests compare the pinned and bordered solutions:
- velocity and pressure to 1e-11;
- divergence defect at most 1e-13 of its scale;
- the multiplier;
- refusal of incompatible data;
- trajectories to 1e-10;
- bitwise equality of the pinned trajectories with and without reuse.

**Measurements.** `results/closed_solver_steps.csv`, lid_driven_cavity,
laptop, 1 thread, seconds per step.

| N | bordered | pinned | speedup | MiB allocated per step (bordered / pinned) | peak RSS MiB |
|---|---|---|---|---|---|
| 32 | 0.047 | 0.025 | 1.9 | 76 / 32 | 1024 / 1054 |
| 64 | 0.433 | 0.126 | 3.4 | 713 / 143 | 1202 / 1185 |
| 128 | 8.81 | 0.736 | 12.0 | 9080 / 627 | 2092 / 1588 |

## P7 — validation at 39dfb7c (last numerical change: 5a26b6d)

**Tests** (Julia 1.13.2, `-t 1`).
- Root suite: 9405 passed, 0 failed or errored. This includes 32 new tests of
  the pinned closed-domain solve.
- Benchmark suite (Julia 1.13.2, `-t 1`): 2730 passed, 0 failed or errored.
- Root suite on Julia 1.12.7 (`-t 1`): 9405 passed, 0 failed or errored.
  The root manifest is unchanged.

**A/B matrix against 282b480**: 16/16 configurations bitwise identical
(default options).

**Production studies rerun.** Outputs under `outputs/performance/validation`.
Same parameters as the stored results, BLAS threads 8 as recorded in their
manifests. Every column of `errors.csv` except `wall_seconds` is identical
as text.

| study | rows | wall s, stored (35923f0) | wall s, now |
|---|---|---|---|
| homogeneous_expansion time (N=16, 64–1024 steps) | 5 | 17.8 | 6.3 |
| homogeneous_expansion space (N=16–64, 1024 steps) | 3 | 324.6 | 45.3 |
| homogeneous_expansion stiff | 4 | 13.6 | 8.9 |
| twisted_expansion graded time (N=16, 64–2048 steps) | 6 | 74.2 | 35.3 |
| twisted_expansion uniform time | 6 | 63.8 | 27.7 |
| twisted_expansion graded and uniform smoke | 2 + 2 | — | — |
| twisted_expansion uniform space (N=16–64, 1024 steps, T=1) | 3 | 505.4 | 146.4 |

**Physical smoke runs**: the drivers' `--mode=smoke` of the archived tree and
of this tree. Same Julia, `OPENBLAS_NUM_THREADS=8`. Every CSV is identical
except timing columns:
- lid_driven_cavity: 3 files;
- open_cavity: 4 files;
- channel_obstruction, pressure drive: 4 files;
- channel_obstruction, velocity drive: 4 files;
- kolmogorov_flow: 4 files, including the precursor.

**Legacy integrators.** `benchmarks/legacy/run_biofilm_growth.jl` was run in
both trees: N=16, T=0.05, direct solver, with `--scheme=sp` (SSP-IMEX) and
`--scheme=fractional_step`. `steps.csv` is identical for both schemes; the
summaries differ only in `wall_seconds`.

**Timings: archived tree against this tree.** `results/final_steps.csv`.
Laptop, 1 Julia thread, 1 BLAS thread, warm, one process at a time. Labels:
`base` (282b480), `final` (default options), `final_pinned`
(`closed_saddle_solver = :pinned`).

| case | N | cells | base s/step | optimized s/step | speedup | pinned s/step | speedup (pinned) | MiB/step base / opt | peak RSS MiB base / opt |
|---|---|---|---|---|---|---|---|---|---|
| homogeneous_expansion | 32 | 1024 | 0.02576 | 0.004592 | 5.6 | — | — | 38 / 13 | 1150 / 1176 |
| homogeneous_expansion | 64 | 4096 | 0.1464 | 0.02375 | 6.2 | — | — | 166 / 54 | 1152 / 1175 |
| homogeneous_expansion | 128 | 16384 | 0.8268 | 0.113 | 7.3 | — | — | 720 / 275 | 1296 / 1355 |
| homogeneous_expansion | 256 | 65536 | 4.706 | 0.57 | 8.3 | — | — | 3154 / 1190 | 2339 / 2796 |
| twisted_graded | 32 | 1024 | 0.06441 | 0.02608 | 2.5 | — | — | 75 / 41 | 1186 / 1188 |
| twisted_graded | 64 | 4096 | 0.27 | 0.1152 | 2.3 | — | — | 317 / 164 | 1191 / 1174 |
| twisted_graded | 128 | 16384 | 1.364 | 0.4665 | 2.9 | — | — | 1363 / 748 | 1426 / 1375 |
| twisted_graded | 256 | 65536 | — | 2.113 | — | — | — | — / 3579 | — / 2736 |
| lid_driven_cavity | 32 | 1024 | 0.05211 | 0.04681 | 1.1 | 0.0262 | 2.0 | 81 / 76 | 1075 / 1054 |
| lid_driven_cavity | 64 | 4096 | 0.464 | 0.421 | 1.1 | 0.1236 | 3.8 | 734 / 713 | 1071 / 1177 |
| lid_driven_cavity | 128 | 16384 | 9.049 | 8.84 | 1.0 | 0.7518 | 12.0 | 9165 / 9090 | 1469 / 1722 |
| lid_driven_cavity | 256 | 65536 | — | — | — | 3.666 | — | — / — | — / 3332 |
| open_cavity | 32 | 1024 | 0.02805 | 0.02317 | 1.2 | — | — | 35 / 30 | 1054 / 1059 |
| open_cavity | 64 | 4096 | 0.1255 | 0.1197 | 1.0 | — | — | 154 / 135 | 1053 / 1161 |
| open_cavity | 128 | 16384 | 0.7492 | 0.675 | 1.1 | — | — | 680 / 608 | 1254 / 1618 |
| open_cavity | 256 | 65536 | 3.936 | 3.294 | 1.2 | — | — | 2974 / 2688 | 1972 / 3496 |
| channel_pressure | 16 | 1024 | 0.02283 | 0.01931 | 1.2 | — | — | 34 / 29 | 1049 / 1134 |
| channel_pressure | 32 | 4096 | 0.1068 | 0.1073 | 1.0 | — | — | 149 / 129 | 1049 / 1155 |
| channel_pressure | 64 | 16384 | 0.669 | 0.6228 | 1.1 | — | — | 644 / 565 | 1328 / 1565 |
| channel_velocity | 16 | 1024 | 0.02251 | 0.01852 | 1.2 | — | — | 33 / 29 | 1047 / 1095 |
| channel_velocity | 32 | 4096 | 0.1066 | 0.1036 | 1.0 | — | — | 147 / 127 | 1049 / 1161 |
| channel_velocity | 64 | 16384 | 0.6805 | 0.6369 | 1.1 | — | — | 653 / 574 | 1369 / 1637 |
| kolmogorov_coupled | 32 | 1024 | 0.03137 | 0.005083 | 6.2 | — | — | 38 / 20 | 1015 / 1127 |
| kolmogorov_coupled | 64 | 4096 | 0.1489 | 0.02337 | 6.4 | — | — | 169 / 63 | 1037 / 1132 |
| kolmogorov_coupled | 128 | 16384 | 0.8435 | 0.1219 | 6.9 | — | — | 721 / 351 | 1314 / 1590 |

The lid_driven_cavity rows at N=256 were not run with the bordered solver:
its factorization alone takes 94 s (P5), and the step does two or three.
The twisted_graded base row at N=256 was not run.

**Reading.**
- Constant viscosity and equal steps (homogeneous_expansion,
  kolmogorov_coupled): 6–8× faster. The saddle factorizations are reused, the
  viscous operator is memoized, and the resource factorization is the main
  remaining cost.
- twisted_graded: 2.3–2.9× faster at one Julia thread. The manufactured data
  dominate; the threaded sampling (P4) scales with `-t`.
- Variable viscosity (open_cavity, channel): 1.0–1.2× faster. The saddle
  factorizations change every step and dominate. The reuse of the symbolic
  analysis brings little.
- Closed cavity: no gain with the default bordered solve; 2–12× with the
  opt-in pinned solve.

**Memory.**
- The cache keeps its factorizations between steps. With variable viscosity
  this raises the peak RSS at N=256 from 1972 to 3496 MiB (open_cavity),
  with no reuse of the numeric factorizations.
- `factorization_reuse = :none` stores nothing and gives the memory of the
  original code, bitwise equal (tests).
