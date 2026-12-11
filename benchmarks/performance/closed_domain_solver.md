# The pinned solve of the closed-domain saddle systems

This note derives the opt-in solver `closed_saddle_solver = :pinned` of
`solve_classified_saddle` (`src/ClassifiedBoundaryOperators.jl`). It
computes the solution of the bordered system used by the default solver
(`:bordered`) from the factorization of a different matrix, one without
the bordered matrix's dense row and column. The note makes no assumption
beyond those of the bordered system itself.

## 1. The bordered system

The domain has no pressure faces. Let:
- `D` be the divergence;
- `H` the pressure gradient;
- `L` the viscous operator;
- `W` the diagonal matrix of cell volumes;
- `1` the vector of ones over the cells.

The two discrete identities of the scheme hold: `H 1 = 0` (the gradient of a constant vanishes) and `M H = −Dᵀ W`, with `M` the face mass matrix. Hence

    1ᵀ W D = (Dᵀ W 1)ᵀ = −(M H 1)ᵀ = 0,                                  (1.1)

which is the discrete divergence theorem with no boundary flux.

A saddle solve with coefficients `b ≥ 0`, `γ > 0` uses

    A_s = [ I − bL   γH ]        (size m = n_u + n_c)
          [   D       0 ]

and solves the bordered system

    [ A_s  e ] [ x ]   [ r ]
    [ fᵀ   0 ] [ μ ] = [ h ],       e = (0, 1),  f = (0, W 1),  h = 0,     (1.2)

for `x = (u, p)` and the multiplier `μ`.
- `e` adds `μ` to every divergence row.
- `f` is the cell-volume gauge `1ᵀ W p = h` of the pressure.
- With compatible data, `1ᵀ W g = 0` for the divergence data `g`, the multiplier is zero in exact arithmetic (see §5).
- Incompatible data are refused before any solve, by both solvers.

**Assumption (that of the default solver):** the bordered matrix `B` of (1.2) is nonsingular.

**Consequences of the assumption.**
- `n = (0, 1)` satisfies `A_s n = (γ H 1, 0) = 0`.
- `ℓ = (0, W 1)` satisfies `ℓᵀ A_s = (1ᵀ W D, 0) = 0`, by (1.1).
- Since `B` is nonsingular, `A_s` has corank exactly one. A second null vector `z`, independent of `n`, would give a combination `z' = z − αn` with `fᵀz' = 0`, and `(z', 0)` would be a null vector of `B`.
- So `N(A_s) = span{n}` and `N(A_sᵀ) = span{ℓ}`.
- Both border conditions hold: `fᵀ n = 1ᵀ W 1 = |Ω| > 0` and `ℓᵀ e = 1ᵀ W 1 > 0`.

## 2. The pinned matrix and its invertibility

Choose a cell `k̂` (the code takes the first cell of largest volume). Let `k = n_u + k̂` be the index of its pressure unknown, and `v > 0` (the code takes `v = max |D_ij|`, the scale of the divergence rows). Define

    A_r = A_s + v e_k e_kᵀ.                                               (2.1)

It has the sparsity pattern of `A_s`, because the diagonal pressure entry is already stored. It has no dense row or column.

**`A_r` is nonsingular.** Let `A_r z = 0`. Then `A_s z = −v z_k e_k`.
- Multiplying by `ℓᵀ` gives `0 = −v z_k ℓ_k = −v z_k W_k̂`, so `z_k = 0`.
- Then `A_s z = 0`, so `z = αn`.
- Finally `z_k = α n_k = α = 0`.

So `z = 0`. The two facts used are that the left null vector `ℓ` is nonzero at `k` (`W_k̂ > 0`) and that the right null vector `n` is nonzero at `k` (`n_k = 1`). Both hold for every cell.

## 3. Recovery of the bordered solution

**Reduction to a scalar problem.** Let `(x, μ)` solve (1.2) and set `s = x_k`. Since `A_s = A_r − v e_k e_kᵀ`, the first block row of (1.2) reads

    A_r x = r − μ e + s v e_k,

so

    x = a − μ β + s c,    a = A_r⁻¹ r,  β = A_r⁻¹ e,  c = A_r⁻¹ (v e_k).   (3.1)

The two scalars `μ` and `s` are fixed by the two remaining conditions:
- the gauge `fᵀ x = h`;
- the consistency `x_k = s`.

Writing out both conditions gives:

    [ −fᵀβ    fᵀc     ] [ μ ]   [ h − fᵀa ]
    [ −β_k   c_k − 1  ] [ s ] = [  −a_k   ].                               (3.2)

**The 2×2 matrix of (3.2) is nonsingular.** Suppose `(μ, s) ≠ 0` solves (3.2) with zero right-hand side, and put `x = −μβ + sc`. Then:
- `fᵀ x = 0` and `x_k = s`;
- `A_s x + μ e = A_r x − v x_k e_k + μ e = −μ e + s v e_k − v s e_k + μ e = 0`.

So `(x, μ)` is in the null space of `B`, which gives `x = 0` and `μ = 0`, and then `s = x_k = 0`: a contradiction.

**Equivalence.** Conversely, (3.1) with the solution of (3.2) satisfies (1.2):
- the first block row holds by construction;
- the second is the first row of (3.2).

So in exact arithmetic the pinned solve returns the solution of the bordered system: the same velocity, the same gauged pressure and the same multiplier.

**Cost.** The computation needs one factorization of `A_r` and three triangular solves (`a`, `β`, `c`).
- `β` and `c` do not depend on the right-hand side, but are recomputed at each solve; caching them is possible.
- For a given matrix `A_r`, the factorization is reused across solves exactly as for the bordered matrix.

## 4. Iterative refinement

In floating point the computed `a`, `β`, `c` carry errors of order `κ(A_r) ε`, which are not uniform in direction. `A_r` is a rank-one perturbation of a singular matrix: its smallest singular value is controlled by `v`, `W_k̂` and the geometry, and the directions near `n` are the least accurate. The combination (3.1)–(3.2) removes most of this, but not all. In the first experiments the divergence defect of the unrefined solve was 1e-13 to 5e-13 relative, against about 1e-15 for the bordered LU.

The solver therefore applies **exactly one** step of iterative refinement with the residual of the bordered system (1.2):

    ρ_1 = r − A_s x − μ e,    with  A_s x = A_r x − v x_k e_k,
    ρ_2 = h − fᵀ x,
    (δx, δμ) = solution of (1.2) with right-hand side (ρ_1, ρ_2), by (3.1)–(3.2),
    x ← x + δx,   μ ← μ + δμ.

Properties of this step:
- **No tolerance.** The number of steps is fixed, so the result does not depend on a convergence criterion.
- **Exact matrix in the residual.** The residual is formed with the exact sparse matrices: `A_r x` by a sparse product, then the pinned term subtracted.
- **Standard behaviour.** As for any step of fixed-precision refinement with a backward-stable factorization, the residual of (1.2) after the step is of the order of the rounding of the residual computation.

Measured on the predictor systems of the lid-driven cavity:
- divergence defect relative to `max |D| |u|`: 5e-17 at N = 64 and 6e-17 at N = 128, against 1.3e-15 and 4.1e-15 for the bordered LU;
- difference from the bordered solution: 2.7e-15 and 1.9e-14 relative.

## 5. The pressure gauge and the multiplier

The gauge `1ᵀ W p = h` is the second condition of (3.2). The returned pressure therefore has the same normalization as the bordered solution, up to rounding.

From (1.2), `ℓᵀ` applied to the first block row gives `μ ℓᵀe = ℓᵀ r`, that is `μ = (1ᵀ W g) / (1ᵀ W 1)`. With compatible data, `1ᵀ W g = 0` and `μ = 0`. The computed multiplier is a rounding-level quantity for both solvers, and the tests bound it by 1e-13 of the data scale.

## 6. What changes and what does not

**Unchanged:**
- the discrete equations: the solution of (1.2) is defined by the same matrices, data and gauge;
- the divergence constraint that the scheme imposes;
- the diagnostic pressure, which keeps its own bordered, cached factorization;
- the treatment of incompatible data.

**Changed:**
- the rounding of the solution, so the solver is class (2): the trajectories agree with the bordered solve to 1e-14 to 1e-13 relative over tens of steps, and the stored production comparisons are in `CAMPAIGN_LOG.md`;
- the cost, because the factorized matrix has no dense row or column:
  - UMFPACK's largest front at N = 64 drops from 752×936 to that of the open cavity;
  - one factorization takes 0.05 s instead of 0.20 s at N = 64, 0.26 s instead of 2.0–4.4 s at N = 128, and 1.2 s instead of 44–94 s at N = 256;
  - the bordered ranges come from two measurements on different predictor matrices of the same runs.
