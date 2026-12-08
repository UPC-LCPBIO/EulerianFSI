# EulerianFSI.jl

A two-dimensional, fully Eulerian finite-difference solver for
fluid–structure interaction (FSI) with hyperelastic solids, written in Julia.

A single velocity field is defined on the whole domain. The solid is
represented by a conservative diffuse-interface indicator `ϕ`, and its elastic
state by a cell-centred structural tensor `σ`. The solver can optionally model
volumetric growth driven by a transported resource `c`, through the
constraint `∇·u = G(ϕ, c)`.

## Overview

- **Discretization:** staggered MAC grid, uniform or stretched
  (`generate_grid`: `:uniform`, `:tanh_edges`, `:sinh_center`,
  `:chebyshev_edges`, `:drop_centered`, `:boundary_layer_bottom`).
- **Time integrators**, selected with `IMEXNumerics(scheme=...)`:
  - `FourStageIMEXFractionalStep` (default): four-stage IMEX scheme with a
    fractional-step projection;
  - `StructurePreservingSSPIMEX2`: three-stage IMEX scheme with a logarithmic
    representation of the structural tensor;
  - `StructurePreservingPredictorCorrector`: linearly implicit
    predictor-corrector for resource-driven growth in an open channel.
- **Phase-field transport:** `CurrentCDIPhaseField` (CDI),
  `JainACDIPhaseField` (ACDI [1]) and `PirozzoliUWCDIPhaseField` (UWCDI [2]).
- **Closures:**
  - growth sources: `NoGrowth`, `ConstantIntrinsicGrowth` (`G = ϕ g₀`) and
    `SaturatingResourceGrowth` (Monod type, `G = ϕ g c/(K + c)`);
  - growth tensors: `IsotropicGrowthTensor` and `DirectionalGrowthTensor`,
    with `tr K_g = G`;
  - constant or harmonic phase-weighted viscosity and resource diffusivity;
  - `SaturatingResourceConsumption`;
  - `LinearInternalTensorStress`;
  - `MaxwellRelaxation`;
  - `DiffuseAreaCapillarity`;
  - constant and Kolmogorov body forces;
  - a geometric extension of `σ` outside the solid
    (`GeometricStructureExtension`).
- **Linear solvers:** sparse direct or GMRES for the stage systems, with an
  algebraic-multigrid-preconditioned projection.
- **Face-classified MAC operators** (`ClassifiedBoundaryOperators`): these
  are divergence, gradient, viscous, saddle-point and resource operators for
  walls with tangential data, velocity inlets and pressure faces on any side,
  with a weighted pressure gauge for closed domains. They are verified
  algebraically and reproduce the open-channel operators bitwise. No time
  integrator uses them yet.

## Installation

The package requires Julia ≥ 1.10, and continuous integration uses Julia 1.12.
From the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Repository layout

- `src/`: solver modules (grid, operators, projection, transport,
  constitutive closures, time integration).
- `scripts/benchmarks/`: simulation drivers and a convergence post-processor.
- `scripts/benchmarks/growth/`: benchmarks of
  `StructurePreservingPredictorCorrector`, with their own environment,
  references and tests (see [Growth benchmarks](#growth-benchmarks)).
- `data/benchmarks/`: a digitized reference trajectory for the lid-driven
  cavity [3].
- `test/`: unit, property and temporal-convergence tests.

## Example drivers

Lid-driven cavity with a deformable disk, compared with the digitized
reference trajectory of [3]:

```bash
julia --project=. scripts/benchmarks/run_sugiyama_lid_driven_cavity.jl --N=128 --T=20 --phase-field=acdi
```

Wall-supported hyperelastic filament under Kolmogorov forcing:

```bash
julia --project=. scripts/benchmarks/run_wall_supported_filament_kolmogorov_flow.jl --N=128 --T=10 --phase-field=uwcdi
```

Biofilm growth in an x-periodic channel with an open upper edge (uses
`StructurePreservingSSPIMEX2` with `open_outlet=true` by default):

```bash
julia --project=. scripts/benchmarks/run_biofilm_growth.jl --N=64 --T=4
```

- `--phase-field` accepts `current_cdi` (default), `acdi` or `uwcdi`.
- `--N` and `--T` set the resolution and the final time. Method-specific
  options are listed in the argument parser of each driver.
- The cavity driver accepts `--scheme=sp` to select
  `StructurePreservingSSPIMEX2`, which requires `--phase-field=uwcdi`.
- The drivers keep their configured defaults unless these are overridden from
  the command line.
- Results, diagnostics and figures are written under `outputs/`.
- `scripts/benchmarks/analyze_convergence.jl --study-dir=<path>` summarizes a
  completed cavity mesh-refinement study.

The drivers of `StructurePreservingPredictorCorrector` are described in
[Growth benchmarks](#growth-benchmarks).

## Default four-stage IMEX scheme

`FourStageIMEXFractionalStep` combines:

- a third-order explicit tableau;
- a second-order implicit tableau;
- a projection that enforces `D_h u = G` at every stage.

Because the velocity is advanced by a fractional step, the method is not
assigned a global formal order of accuracy. The projection produces a
numerical correction potential, which is not identified with the physical
pressure.

## Volumetric growth and resource transport

With growth, the velocity satisfies `∇·u = G(ϕ, c)`, and the kinematic growth
tensor `K_g` satisfies `tr(K_g) = G`. The resource is transported by
conservative upwind advection, implicit diffusion and saturating consumption.
No field is clipped.

A simulation with a resource field uses the full constructors:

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

Next, build an `IMEXContext` with `build_imex_context` and call
`make_velocity_compatible!` before the first `integrate_step!`.

The boundary conditions **must** permit the net flux that the growth source
requires:

```math
\int_\Omega G\,dV = \int_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS.
```

Sealed or fully periodic domains are therefore incompatible with
everywhere-positive growth. Such problems need an open-flow configuration or a
compatible volume source, and the boundary treatment should be verified
before use.

Constructors for configurations without a resource:

- `FSIState(U, V, phi, sigma_xx, sigma_yy, sigma_xy)` creates a zero resource
  field. It is suitable only for configurations without resource-dependent
  growth.
- The five-argument `FSIBoundaryConditions` reuses the phase-field boundary
  conditions for the unused resource.
- `FSIModels()` defaults to a system without growth, viscosity, diffusion,
  consumption, elasticity or capillarity.

## `StructurePreservingSSPIMEX2`

An alternative three-stage IMEX scheme, which can be selected as follows:

```julia
numerics = IMEXNumerics(
    scheme=StructurePreservingSSPIMEX2(),
    structure_extension=GeometricStructureExtension(20.0, 4.0),
)
```

The scheme combines:

- an explicit SSPRK(2,2) part;
- an implicit trapezoidal part, for viscosity and resource diffusion;
- incremental pressure correction.

The structural tensor is advanced as `σ = exp(Ψ)`, where `Ψ` is traceless
(`LogStructureTensor`, following [4]).

### Properties

- **Elastic admissibility, in exact arithmetic.** `σ = exp(Ψ)` is symmetric
  positive definite with `det σ = 1` for every `Ψ`.
- **Elastic admissibility, in Float64.** The reconstructed components carry
  relative errors of about `ε e^{2r}` in `det σ` and in the smaller
  eigenvalue. Here `r = |Ψ|` and `ε` is the machine epsilon. These errors are
  about `1e-7` at `r = 10`. Beyond `r ≈ 18`, positive definiteness of the
  stored components is not ensured. The step report records
  `maximum_log_tensor_norm` (`r_max`) for monitoring.
- **Phase field.** The phase field is transported by UWCDI, with the realized
  divergence of the discrete velocity as source. Under the transport CFL
  condition, `0 ≤ ϕ ≤ 1` holds up to round-off, and the biomass balance closes
  to round-off (`StructurePreservingStepReport`).
- **Step rejection.** An inadmissible step throws `InadmissibleTimeStep`
  without modifying the state. `integrate_step_admissible!` retries such a
  step with a halved time step, up to `max_rejections` times.

### Numerical verification

The test suite checks temporal self-convergence at fixed mesh resolution
(`N = 16`). It requires an observed order above 1.85 in two configurations:

- the lid-driven cavity;
- growth in an x-periodic channel with an open upper edge, with
  `open_outlet=true`.

Without the outlet option, the velocity converged at about first order in the
open-channel case. These results are observations for these configurations,
not general convergence guarantees.

### Restrictions

- **Closures.** The supported closures are `PirozzoliUWCDIPhaseField`,
  `NoRelaxation`, an active viscosity model, and `NoStructureExtension` or
  `GeometricStructureExtension`. Other closures are refused.
- **Extension rate.** The extension rate is `(1-ϕ)^m (κ₀ + β s)`, where `s` is
  the deviatoric stretching rate.
  - `β = extension_strain_weight` defaults to 1, an empirical choice.
  - `β = 0` recovers the geometric rate.
  - The `safety_cutoff` reset is not applied.
- **Log-tensor transport.** The log tensor is transported with Koren-limited
  `κ = 1/3` reconstruction.
  - The unlimited reconstruction is third-order upwind-biased on uniform
    meshes.
  - The limiter reduces it to first order at extrema and steep gradients, so
    global convergence is lower wherever limiting is active.
  - On stretched meshes the operator remains conservative, but its formal
    accuracy is reduced further.
- **Open outlet.** `open_outlet=true` treats the upper-edge normal velocity as
  a momentum unknown. It is not a general open-boundary condition. It requires
  all of the following, and any other configuration is refused:
  - an x-periodic channel;
  - Dirichlet data for `U`, `V` and the correction potential on the upper
    edge;
  - a correction potential that vanishes on the upper edge;
  - a tangential velocity that is constant along the upper edge.

## `StructurePreservingPredictorCorrector`

A linearly implicit predictor-corrector for isotropic growth driven by a
resource. It applies to an x-periodic channel `[0, Lx] × [0, Ly]` with:

- a no-slip wall at `y = 0`;
- an open boundary `Γ` at `y = Ly`, on which the tangential velocity
  vanishes, the pressure is prescribed and the normal velocity is free.

The scheme owns its boundary data, and every keyword has an admissible
default. In the example below, `metrics`, `state`, the cell width `h`, `t`,
`dt` and the dimensionless groups are supplied by the user:

```julia
boundary = OpenChannelBoundaryData(
    outlet_pressure=0.0,                    # p_Γ
    phi_inflow=0.0,                         # ϕ entering through Γ, in [0, 1]
    sigma_inflow=(xx=1.0, yy=1.0, xy=0.0),  # σ entering through Γ (SPD, det σ = 1)
    resource_inflow=1.0,                    # c entering through Γ
    resource_wall=Neumann(0.0),             # y = 0: zero diffusive flux or Dirichlet(c_D)
    resource_outlet=Dirichlet(1.0),         # y = Ly: the same choice, independent of c_in
    resource_source=0.0,                    # optional volume source S_c ≥ 0 (default 0)
)
models = FSIModels(
    growth_source=SaturatingResourceGrowth(Da_g, K_G),
    resource_consumption=SaturatingResourceConsumption(Da_c, K_C),
    viscosity=HarmonicPhaseViscosity(1 / Re, Λ_μ / Re),
    diffusivity=HarmonicPhaseDiffusivity(1 / Pe, Λ_D / Pe),
    elastic_stress=LinearInternalTensorStress(1 / Ca),
    phase_field_method=PirozzoliUWCDIPhaseField(1 / h),  # α = α_h = 1/h
)
numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary))
context = build_imex_context(metrics, models; numerics=numerics)
work = allocate_imex_workspace(metrics)
make_velocity_compatible!(state, context, work)
report, dt_taken, rejections = integrate_step_admissible!(state, t, dt, context, work)
p = diagnostic_pressure(state, t + dt_taken, context, work)
```

### Usage

- **Data forms.** Each boundary datum is a number, a vector with one value per
  cell column, or a function `(x, t)`. The volume source `resource_source` is
  a number, a matrix of cell values, a function `(x, y, t)` sampled at the
  cell centres, or a function `t -> matrix`; it must be non-negative.
  Inadmissible data are refused, and inflow tensors are never normalized.
- **Volume source.** `S_c ≥ 0` adds `W S_c` to the affine resource load at the
  stage times of that load. A non-negative load keeps the positivity
  argument, and the source appears in the resource balance and in the ledger.
  The default zero source leaves results bitwise unchanged.
- **Read-only interface.** The step report carries a `ledger` with the
  components of every balance. `predictor_corrector_tendencies` exposes the
  semi-discrete right-hand sides, for reference integrators.
  `predictor_corrector_cache` and `restore_predictor_corrector_cache!`
  transfer the workspace state (the authoritative `Ψ` and the committed
  fields) for exact restarts.
- **Boundary conditions.** The two-argument `build_imex_context` derives them
  from the scheme. With the three-argument form, the boundary conditions must
  equal `open_channel_boundary_conditions(boundary)`. Any other setup is
  refused, with the offending field and side named.
- **One step.** A step proceeds as follows. All solves are sparse direct.
  1. A Courant test on `uⁿ`, before any solve.
  2. A predictor, with one resource solve and one coupled saddle-point solve
     constrained by the growth rate of that stage.
  3. A Courant test on the provisional velocity.
  4. A corrector, with the same two solves as the predictor.
- **Pressure.** The stage multipliers are discarded, and no pressure history
  is kept. The pressure is obtained from `diagnostic_pressure`.
- **Elastic state.** The trace-free logarithm `Ψ` is held in the workspace and
  is the authoritative elastic state. `σ = exp(Ψ)` is written at each
  accepted step.
- **Monitoring.** `PredictorCorrectorStepReport` gives:
  - the Courant numbers;
  - `θ`;
  - the ranges of `ϕ` and `c`;
  - the constraint residuals;
  - the floating-point defects of the discrete balances;
  - `r_max`.

### Configuration gate

The scheme accepts only the configuration covered by its analysis. Everything
else is refused with an `ArgumentError`. The accepted configuration consists
of:

- **Geometry.** An x-periodic rectangle `[0, Lx] × [0, Ly]` on a uniform
  grid of square cells, `h = Lx/Nx = Ly/Ny`, with `Nx, Ny ≥ 3`. The unit
  square with `N × N` cells is the case `Lx = Ly = 1`. Every stencil and
  boundary row is then that of the unit square with the same `h`, and the
  arguments below are cellwise or algebraic, independent of the number of
  cells.
- **Boundary conditions.** `open_channel_boundary_conditions(boundary)`.
- **Closures.**

  | Closure                | Accepted models                                                 |
  |:-----------------------|:----------------------------------------------------------------|
  | `viscosity`            | `HarmonicPhaseViscosity`, `ConstantViscosity`                   |
  | `diffusivity`          | `HarmonicPhaseDiffusivity`, `ConstantDiffusivity`               |
  | `elastic_stress`       | `LinearInternalTensorStress`, `NoElasticStress`                 |
  | `growth_source`        | `SaturatingResourceGrowth` with a non-negative rate, `NoGrowth` |
  | `resource_consumption` | `SaturatingResourceConsumption`, `NoResourceConsumption`        |
  | `phase_field_method`   | `PirozzoliUWCDIPhaseField(α; normal_reconstruction=:standard)`  |

  In addition, the configuration requires `IsotropicGrowthTensor`,
  `NoRelaxation`, `NoCapillarity` and `NoStructureExtension`. Any body force
  is accepted.

### Established properties

These properties hold for the accepted configuration, in exact arithmetic
with exact linear solves, each under its own conditions.

- **Elastic admissibility, unconditionally.** For finite `Ψⁿ` and finite stage
  velocities, every stage `Ψ` is finite and trace-free for every `Δt`. Hence
  `exp(Ψ)` is symmetric positive definite with unit determinant. Neither a
  Courant condition nor the constraint `D u = G` is needed.
- **Solvability for every `Δt`.** Both saddle-point systems are uniquely
  solvable whenever the indicator of the viscous operator lies in `[0, 1]`.
- **Indicator bounds, conditionally.** Suppose `ϕⁿ ∈ [0, 1]`. Then the first
  Courant test gives `ϕ̃ ∈ [0, 1]`, and the second gives `ϕⁿ⁺¹ ∈ [0, 1]`.
- **Resource non-negativity, under the stated assumptions.**
  - Start from an admissible state (`0 ≤ ϕⁿ ≤ 1`, `cⁿ ≥ 0`) with non-negative
    data. Then the consumption coefficient is non-negative, and `c̃ ≥ 0` for
    every `Δt`.
  - If, in addition, the first Courant test holds and `ũ` is finite, then
    `cⁿ⁺¹ ≥ 0`.
  - The corrector weight `θ` exceeds `1/2` only where this is needed.
- **Discrete balances.** The indicator, its complement, the mixture volume
  and the resource satisfy discrete balances on every step whose stage
  systems are solvable.
- **Fixed-grid second order in time, conditionally.** This order also covers
  the stress and the diagnostic pressure. It requires the regularity
  assumptions of the analysis and sufficiently small steps, on which
  `θ = 1/2`. The constants depend on the grid.

The compression parameter `α ≥ 1` of `PirozzoliUWCDIPhaseField` is `α_h`:

- `α = 1/h` (`N` on the `N × N` unit square) is the consistent choice.
- The structural properties above hold for every `α ≥ 1`.
- Interior consistency requires `1/α = O(h)`.

### Admissibility in floating point

- **External fields.** These are initial states and fields changed since the
  last step.
  - The indicator and the resource must satisfy `0 ≤ ϕ ≤ 1` and `c ≥ 0`
    exactly; otherwise an `ArgumentError` is raised.
  - Elastic tensors must be symmetric positive definite and unimodular to
    rounding, `|det σ − 1| ≤ 64 ε ‖σ‖_F²`.
- **Fields produced by the scheme.** The workspace recognizes these fields by
  bitwise equality.
  - Departures from the bounds up to `1024 ε` are attributed to rounding.
    For `c`, this tolerance is relative to the resource scale. Such
    departures are accepted unmodified and reported.
  - Larger departures raise a `DomainError`, and the step is not committed.
  - The consumption coefficient must be non-negative up to the matching
    rounding allowance.
- **No modification.** No field is clipped or normalized.

### Numerical verification

The tests check the following in Float64:

- balance defects at rounding level;
- bounds and positivity, including stiff backflow into empty cells;
- temporal convergence at `N = 3` against an RK4 reference converged to
  rounding. The observed error ratios under step halving are 4.000, for both
  the state and the diagnostic pressure;
- on rectangles: agreement to rounding (about `3·10⁻¹⁵`) of `[0, k] × [0, 1]`
  with `k` copies of the unit square, and temporal ratios between 3.993 and
  4.000 on `6 × 3`, `3 × 4` and `3 × 5` grids. The agreement is not bitwise,
  because the factorizations of the larger systems order their operations
  differently.

### Not established or not verified

- **Floating-point admissibility of `σ` for large `|Ψ|`.** See the remarks on
  `ε e^{2r}` above.
- **Spatial convergence rates.** Some boundary rows of the resource diffusion
  and of the tangential viscous operator have pointwise defects of order one.
- **Accuracy on steps with `θ > 1/2`.** These steps are first order in the
  resource.
- **Order with a volume source.** The fixed-grid argument for time-dependent
  data is applied to a smooth source, but no separate proof is written. It
  is checked numerically (see [Growth benchmarks](#growth-benchmarks)).
- **Accumulation of rounding.** It is not proved that rounding departures from
  the bounds stay below the allowance over arbitrarily many steps. No such
  departures above the allowance were observed in the tests.
- **Repair of rejected steps.** It is not established whether a finite number
  of step reductions can always repair a rejected step.
- **Other configurations.** The configuration gate refuses:
  - anisotropic or non-uniform grids;
  - other boundary configurations;
  - three dimensions.

  The operators read all geometry from `MeshMetrics`, but these cases have not
  been analysed.
- **Excluded from the formulation.** The formulation does not include:
  - discrete energy estimates;
  - a sharp-interface limit;
  - relaxation of the elastic memory carried by the fluid.

## Growth benchmarks

`scripts/benchmarks/growth/` contains drivers, independent references and
diagnostics for `StructurePreservingPredictorCorrector` on its verified
configuration. It has its own environment, which adds ForwardDiff (for the
manufactured solutions), SHA and TOML. The solver's `Project.toml` and
`Manifest.toml` are not changed. From the repository root:

```bash
julia --project=scripts/benchmarks/growth -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/test/runtests.jl
julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_homogeneous_expansion.jl --variant=time
julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_twisted_expansion.jl --phase=graded --study=smoke
julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/run_kolmogorov_strip.jl --mode=smoke
```

Every parameter can be overridden as `--name=value` (lists as `--grids=16,32`).
Each run writes a manifest with the parameters, their hash, the git revision
and the checksums of both environments, and tables of errors or time series,
under `outputs/`. Observed ratios are computed from the measured errors, and
no rate is assumed. The default runs are small; spatial refinement studies
and long windows are run only on request.

| Driver | Case | Studies |
|:-------|:-----|:--------|
| `run_homogeneous_expansion.jl` | Material filling the channel, expanding by nutrient-driven growth, with an exact solution from a scalar ODE system | `smoke`, `space`, `time` (against a semi-discrete reference), `stiff` (`θ > 1/2`), `diffusion` (reduced nutrient control) |
| `run_twisted_expansion.jl` | Manufactured solution: an expansion composed with a smooth, area-preserving twist, with a uniform (`--phase=uniform`) or graded (`--phase=graded`) indicator; the graded case uses the volume source | `smoke`, `time`, `stiff` |
| `run_kolmogorov_strip.jl` | Kolmogorov-type forcing on the open strip: a pure-fluid precursor, a checkpoint, then a continuation with no solid, an elastic disk or a growing disk | `smoke`, `precursor`, `continue`, `laminar` |

Shared infrastructure (`src/`): typed parameters with command-line
overrides, Gauss–Legendre cell and face means, initial profiles,
diagnostics, a step controller, and checkpoints. The controller reaches
output times exactly and retries rejected steps with halved steps. It also
accumulates the balance ledgers. A checkpoint stores the state, the
workspace cache, the controller and the ledgers exactly, so a restarted run
continues bitwise, including after rejected steps. The semi-discrete
reference integrates the scheme's own semi-discrete equations with RK4 on
the constrained subspace, for fixed-grid temporal studies.

Measured with the default parameters (fixed grid, `θ = 1/2`, against a
semi-discrete reference converged far below the errors):

- **Homogeneous expansion (`N = 16`, 64–512 steps).** The state and
  diagnostic-pressure error ratios are 3.998, 3.999 and 4.000. In space
  (`N = 16, 32, 64`) the state is exact up to the temporal error, and the
  pressure ratios are 4.000. The stiff variant (`θ ≈ 1`) has ratios of about 2.
- **Twisted expansion (`N = 16`, 64–2048 steps).** The ratios approach 4
  from below: 2.82, 3.14, 3.46, 3.70 and 3.86 with a uniform indicator, and
  2.76, 3.09, 3.42, 3.67 and 3.83 with a graded indicator and the volume
  source.
- **Kolmogorov laminar flow (`N = 16, 32, 64`).** The deviation from the
  continuous laminar profile at `t = 1` has ratios of 3.70 and 3.92.

Limitations:

- **Passive elastic memory.** During a pure-fluid precursor, the log tensor
  is still transported where `ϕ = 0`, without effect on the flow, and its
  norm grows. At `N = 32`, `Re = 500`, `r_max` reached 12.9 by `t = 10`.
  Beyond `r ≈ 18` the stored components are no longer positive definite, and
  the precursor stops. A hydrodynamics-only precursor is not provided.
  Insertion resets `B = I`.
- **No regime claims.** The Kolmogorov drivers make no claim about the flow
  regime (unsteady, periodic or chaotic).
- **Manufactured force.** The force is sampled pointwise at the velocity
  points, as for every body force of the scheme.
- **Grid and boundaries.** x-periodic rectangles with square cells are
  accepted. Closed or partially open cavities, moving walls and inlets or
  pressure boundaries on other sides are outside the verified configuration.
  The face-classified operators of `ClassifiedBoundaryOperators` assemble and
  verify the algebra for them, but the scheme does not use them yet.
  Benchmarks that need them (a growing disk in a lid-driven cavity, a channel
  obstructed by growth) are not provided.

## Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

GitHub Actions runs the test suite on pull requests and on pushes to the main
development branches.

## References

1. Jain, *J. Comput. Phys.* 469, 111529 (2022).
   doi:10.1016/j.jcp.2022.111529
2. Pirozzoli, Di Giorgio and Rossi, *Computers & Fluids* 301, 106768 (2025).
3. Sugiyama, Ii, Takeuchi, Takagi and Matsumoto, *J. Comput. Phys.* 230,
   596–627 (2011). doi:10.1016/j.jcp.2010.09.032
4. Fattal and Kupferman, *J. Non-Newtonian Fluid Mech.* 123, 281–285 (2004).

## License

MIT. See `LICENSE`.
