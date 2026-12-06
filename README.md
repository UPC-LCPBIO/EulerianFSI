# EulerianFSI.jl

A two-dimensional, fully Eulerian solver for fluid–structure interaction with hyperelastic solids, written in Julia. The original incompressible FSI configuration is preserved; optional growth introduces a prescribed nonzero velocity divergence.

The solver uses a staggered MAC grid, a fractional-step IMEX time integrator, and conservative diffuse-interface transport. Three phase-field discretizations are available: **CDI**, **ACDI**, and **UWCDI**.

## Installation

Julia 1.12 is recommended. From the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Examples

Lid-driven cavity with a deformable disk:

```bash
julia --project=. scripts/benchmarks/run_sugiyama_lid_driven_cavity.jl --N=128 --T=20 --phase-field=acdi
```

Wall-supported filament under Kolmogorov forcing:

```bash
julia --project=. scripts/benchmarks/run_wall_supported_filament_kolmogorov_flow.jl --N=128 --T=10 --phase-field=uwcdi
```

Select `--phase-field=current_cdi`, `acdi`, or `uwcdi`. Use `--N`, `--T`, and the optional method-specific flags to change the configuration. Results, diagnostics, and figures are saved under `outputs/`.

For refinement studies, use `scripts/benchmarks/analyze_convergence.jl` on a completed cavity study directory.

## Layout

- `src/` — FSI solver and numerical methods
- `scripts/benchmarks/` — example simulations and convergence analysis
- `data/benchmarks/` — reference cavity trajectory
- `test/` — numerical checks

Run the tests with:

```bash
julia --project=. test/runtests.jl
```

The benchmark drivers retain their configured defaults unless overridden from the command line.

## Optional volumetric growth and resource transport (development)

The solver additionally supports a single-velocity growth formulation with
`∇·u = G(ϕ,c)` and a kinematic growth tensor `K_g` satisfying
`tr(K_g) = G`. Available closures include constant and Monod-type volumetric
sources, isotropic or directionally prescribed growth, resource diffusion,
conservative resource advection, and saturating consumption.

All original FTaC benchmark scripts remain unchanged. The legacy six-array
`FSIState(U,V,phi,sigma_xx,sigma_yy,sigma_xy)` constructor automatically
creates a zero resource field; the five-argument `FSIBoundaryConditions`
constructor reuses phase-field boundary conditions for the unused resource.
`FSIModels()` defaults to `NoGrowth()`, `NoDiffusion()`, and
`NoResourceConsumption()`.

New simulations should explicitly construct:

```julia
state = FSIState(U, V, phi, c, sigma_xx, sigma_yy, sigma_xy)
bcs = FSIBoundaryConditions(bc_U, bc_V, bc_correction, bc_phi, bc_c, bc_sigma)
models = FSIModels(
    growth_source=SaturatingResourceGrowth(0.1, 0.5),
    growth_tensor=IsotropicGrowthTensor(),
    diffusivity=ConstantDiffusivity(0.01),
    resource_consumption=SaturatingResourceConsumption(0.05, 0.5),
)
```

Then build an `IMEXContext` and use `make_velocity_compatible!` before the
first `integrate_step!`. The boundary conditions **must** permit the net flux
required by the growth source:

```math
\int_\Omega G\,dV = \int_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS.
```

Consequently, the original sealed/periodic benchmark domains cannot simply
be run with everywhere-positive growth. Configure an open-flow problem or a
compatible volume source and verify the boundary treatment before use.

## Structure-preserving time integration (optional)

`StructurePreservingSSPIMEX2` is an alternative three-stage IMEX scheme. The
four-stage scheme remains the default. Select it with

```julia
numerics = IMEXNumerics(
    scheme=StructurePreservingSSPIMEX2(),
    structure_extension=GeometricStructureExtension(20.0, 4.0),
)
```

- The structural tensor is advanced as `σ = exp(Ψ)` with traceless `Ψ`
  (`LogStructureTensor`). In exact arithmetic `σ` is symmetric positive
  definite with `det σ = 1` for every `Ψ`. In Float64 the reconstructed
  components carry relative errors of about `ε e^{2r}` in `det σ` and in the
  smaller eigenvalue, where `r = |Ψ|` and `ε` is the machine epsilon. These
  errors are about `1e-7` at `r = 10`, and positive definiteness of the stored
  components is not ensured beyond `r ≈ 18`. The step report records
  `maximum_log_tensor_norm` (`r_max`) for monitoring.
- The phase field is transported by UWCDI with the realized divergence of the
  discrete velocity as source. Under the transport CFL condition, `0 ≤ ϕ ≤ 1`
  holds up to round-off, and the biomass balance closes to round-off
  (`StructurePreservingStepReport`).
- An inadmissible step throws `InadmissibleTimeStep` without modifying the
  state; `integrate_step_admissible!` retries it with a halved time step.
- The pressure is treated by incremental correction. In temporal
  self-convergence tests at fixed mesh resolution, second-order behaviour was
  observed for the lid-driven cavity and, with `open_outlet=true`, for growth
  in an x-periodic channel with an open upper edge. Without the outlet option,
  the velocity converged at about first order in the open-channel case. These
  are numerical observations for these configurations, not general
  convergence guarantees.

Restrictions:

- Supported closures are `PirozzoliUWCDIPhaseField`, `NoRelaxation`, an active
  viscosity, and `NoStructureExtension` or `GeometricStructureExtension`.
  Other closures are refused.
- The extension rate is `(1-ϕ)^m (κ₀ + β s)`, where `s` is the deviatoric
  stretching rate. `β = extension_strain_weight` defaults to 1, an empirical
  choice. `β = 0` recovers the geometric rate. The `safety_cutoff` reset is
  not applied.
- The log-tensor transport uses Koren-limited `κ = 1/3` reconstruction. The
  unlimited reconstruction is third-order upwind-biased on uniform meshes,
  but the limiter reduces it to first order at extrema and steep gradients,
  so global convergence is lower wherever limiting is active. On stretched
  meshes the operator remains conservative, but its formal accuracy is
  reduced further.
- `open_outlet=true` treats the upper-edge normal velocity as a momentum
  unknown. It is implemented only for an x-periodic channel with Dirichlet
  data for `U`, `V` and the correction potential on the upper edge. The
  correction potential must vanish there and the tangential velocity must be
  constant along the edge. Other configurations are refused. It is not a
  general open-boundary condition.

Examples:

```bash
julia --project=. scripts/benchmarks/run_sugiyama_lid_driven_cavity.jl --N=128 --T=20 --phase-field=uwcdi --scheme=sp
julia --project=. scripts/benchmarks/run_biofilm_growth.jl --N=64 --T=4
```

## Structure-preserving predictor-corrector for growth in an open channel (optional)

`StructurePreservingPredictorCorrector` is a linearly implicit
predictor-corrector for isotropic growth driven by a resource. It applies to
an x-periodic channel with a no-slip wall at `y = 0` and an open boundary `Γ`
at `y = 1`. On `Γ` the tangential velocity vanishes, the pressure is
prescribed and the normal velocity is free. The scheme owns its boundary data;
every keyword has an admissible default:

```julia
boundary = OpenChannelBoundaryData(
    outlet_pressure=0.0,                    # p_Γ
    phi_inflow=0.0,                         # ϕ entering through Γ, in [0, 1]
    sigma_inflow=(xx=1.0, yy=1.0, xy=0.0),  # σ entering through Γ (SPD, det σ = 1)
    resource_inflow=1.0,                    # c entering through Γ
    resource_wall=Neumann(0.0),             # y = 0: zero diffusive flux or Dirichlet(c_D)
    resource_outlet=Dirichlet(1.0),         # y = 1: the same choice, independent of c_in
)
models = FSIModels(
    growth_source=SaturatingResourceGrowth(Da_g, K_G),
    resource_consumption=SaturatingResourceConsumption(Da_c, K_C),
    viscosity=HarmonicPhaseViscosity(1 / Re, Λ_μ / Re),
    diffusivity=HarmonicPhaseDiffusivity(1 / Pe, Λ_D / Pe),
    elastic_stress=LinearInternalTensorStress(1 / Ca),
    phase_field_method=PirozzoliUWCDIPhaseField(N),  # α_h = 1/h
)
numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary))
context = build_imex_context(metrics, models; numerics=numerics)
work = allocate_imex_workspace(metrics)
make_velocity_compatible!(state, context, work)
report, dt_taken, rejections = integrate_step_admissible!(state, t, dt, context, work)
p = diagnostic_pressure(state, t + dt_taken, context, work)
```

Usage notes:

- **Data forms.** Each datum is a number, a vector with one value per cell
  column, or a function `(x, t)`. Inadmissible data are refused, and inflow
  tensors are never normalized.
- **Boundary conditions.** The two-argument `build_imex_context` derives them
  from the scheme. With the three-argument form, the boundary conditions must
  equal `open_channel_boundary_conditions(boundary)`; any other setup is
  refused, with the offending field and side named.
- **One step.** A step takes two Courant tests: one on `u^n` before any
  solve, one on the provisional velocity. It then takes a predictor and a
  corrector, each with one resource solve and one coupled saddle-point solve
  constrained by the growth rate of that stage. All solves are sparse direct.
- **Pressure.** The stage multipliers are discarded and no pressure history
  is kept. The pressure is `diagnostic_pressure`.
- **Elastic state.** The trace-free logarithm `Ψ` is held in the workspace and
  is the authoritative elastic state. `σ = exp(Ψ)` is written at each
  accepted step.
- **Monitoring.** `PredictorCorrectorStepReport` gives the Courant numbers,
  `θ`, the ranges of `ϕ` and `c`, the constraint residuals, the
  floating-point defects of the discrete balances and `r_max`.

Established for the verified configuration (the unit square on a uniform
`N × N` grid with `N ≥ 3`, the closures above and `IsotropicGrowthTensor`), in
exact arithmetic with exact linear solves, each under its own conditions:

- **Elastic admissibility, unconditionally.** For finite `Ψⁿ` and finite stage
  velocities, every stage `Ψ` is finite and trace-free for every `Δt`, so
  `exp(Ψ)` is symmetric positive definite with unit determinant. No Courant
  condition and no constraint `D u = G` is needed.
- **Solvability for every `Δt`.** Both saddle-point systems are uniquely
  solvable whenever the indicator of the viscous operator lies in `[0, 1]`.
- **Indicator bounds, conditionally.** If `ϕⁿ ∈ [0, 1]`, the first Courant
  test gives `ϕ̃ ∈ [0, 1]`, and the second gives `ϕⁿ⁺¹ ∈ [0, 1]`.
- **Resource non-negativity, under the stated assumptions.** From an admissible
  state (`0 ≤ ϕⁿ ≤ 1`, `cⁿ ≥ 0`) with non-negative data, the consumption
  coefficient is non-negative and `c̃ ≥ 0` for every `Δt`. If the first Courant
  test also holds and `ũ` is finite, `cⁿ⁺¹ ≥ 0`. The corrector weight `θ`
  exceeds `1/2` only where this is needed.
- **Discrete balances** of the indicator, its complement, the mixture volume
  and the resource, for every step whose stage systems are solvable.
- **Fixed-grid second order in time, conditionally.** This includes the stress
  and the diagnostic pressure. It requires the regularity assumptions of the
  analysis and sufficiently small steps, on which `θ = 1/2`. The constants
  depend on `N`.

The manuscript configuration uses `α = N`, i.e. `α_h = 1/h`. The structural
properties above hold for every `α ≥ 1`, but interior consistency requires
`1/α = O(h)`.

Admissibility in floating point:

- **External fields.** These are initial states and fields changed since the
  last step. They must satisfy `0 ≤ ϕ ≤ 1` and `c ≥ 0` exactly, or an
  `ArgumentError` is raised. Elastic tensors must be symmetric positive
  definite and unimodular to rounding.
- **Fields produced by the scheme.** The workspace recognizes them by bitwise
  equality. Departures from the bounds up to `1024 ε` (relative to the
  resource scale for `c`) are attributed to rounding, accepted unmodified and
  reported. Larger departures raise a `DomainError`, and the step is not
  committed. The consumption coefficient must be non-negative up to the
  matching rounding allowance.
- **No modification.** No field is clipped or normalized.

The tests check these properties in Float64:
- balance defects at rounding level;
- bounds and positivity, including stiff backflow into empty cells;
- error ratios of 4.000 for the state and for the pressure at `N = 3`, with a
  reference converged to rounding.

Not established or not verified:

- **Floating-point admissibility of σ for large `|Ψ|`.** See the remarks on
  `ε e^{2r}` above.
- **Spatial convergence rates.** Some boundary rows of the resource diffusion
  and of the tangential viscous operator have pointwise defects of order one.
- **Accuracy on steps with `θ > 1/2`.** These steps are first order in the
  resource.
- **Accumulation of rounding.** It is not proved that rounding departures from
  the bounds stay below the allowance over arbitrarily many steps. None were
  observed in the tests.
- **Repair of rejected steps.** It is not established whether a rejected step
  can always be repaired by a finite number of step reductions.
- **Other configurations.** Rectangular, anisotropic or non-uniform grids,
  other boundary configurations and three dimensions are refused by the
  configuration gate. The operators read all geometry from `MeshMetrics`, but
  these cases have not been analysed.
- **Excluded from the formulation.** Discrete energy estimates, a
  sharp-interface limit, and relaxation of the elastic memory carried by the
  fluid.

### Tests

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

The GitHub Actions workflow also runs these checks for branches and PRs.
