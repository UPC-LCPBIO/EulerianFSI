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
  algebraically and reproduce the open-channel operators bitwise. The
  predictor-corrector uses them for every configuration: the open channel is
  evaluated as a partially open domain with one opening over its whole top
  side.

## Installation

The package requires Julia ≥ 1.10, and continuous integration uses Julia 1.12.
From the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Repository layout

- `src/`: solver modules (grid, operators, projection, transport,
  constitutive closures, time integration).
- `benchmarks/`: benchmarks of `StructurePreservingPredictorCorrector`, one
  directory per benchmark, with shared utilities, references, tests and
  their own environment (see the [benchmark guide](benchmarks/README.md) and
  [Growth benchmarks](#growth-benchmarks)).
- `benchmarks/legacy/`: earlier simulation drivers and a convergence
  post-processor, run in the root environment.
- `data/benchmarks/`: a digitized reference trajectory for the lid-driven
  cavity [3].
- `test/`: unit, property and temporal-convergence tests.

## Example drivers

Lid-driven cavity with a deformable disk, compared with the digitized
reference trajectory of [3]:

```bash
julia --project=. benchmarks/legacy/run_sugiyama_lid_driven_cavity.jl --N=128 --T=20 --phase-field=acdi
```

Wall-supported hyperelastic filament under Kolmogorov forcing:

```bash
julia --project=. benchmarks/legacy/run_wall_supported_filament_kolmogorov_flow.jl --N=128 --T=10 --phase-field=uwcdi
```

Biofilm growth in an x-periodic channel with an open upper edge (uses
`StructurePreservingSSPIMEX2` with `open_outlet=true` by default):

```bash
julia --project=. benchmarks/legacy/run_biofilm_growth.jl --N=64 --T=4
```

- `--phase-field` accepts `current_cdi` (default), `acdi` or `uwcdi`.
- `--N` and `--T` set the resolution and the final time. Method-specific
  options are listed in the argument parser of each driver.
- The cavity driver accepts `--scheme=sp` to select
  `StructurePreservingSSPIMEX2`, which requires `--phase-field=uwcdi`.
- The drivers keep their configured defaults unless these are overridden from
  the command line.
- Results, diagnostics and figures are written under `outputs/`.
- `benchmarks/legacy/analyze_convergence.jl --study-dir=<path>` summarizes a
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

It also applies, without growth, to domains closed by moving walls (see
[Closed domains](#closed-domains)), and, with growth, to domains bounded by
walls with openings and velocity inlets, among them a channel driven by the
pressure difference between an inlet and an outlet, or fed by a prescribed
inflow (see [Partially open domains](#partially-open-domains)).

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

- **Geometry.** An x-periodic rectangle `[0, Lx] × [0, Ly]` (for a closed
  domain, also a rectangle bounded in both directions) on a uniform
  grid of square cells, `h = Lx/Nx = Ly/Ny`, with `Nx, Ny ≥ 3`. The unit
  square with `N × N` cells is the case `Lx = Ly = 1`. Every stencil and
  boundary row is then that of the unit square with the same `h`, and the
  arguments below are cellwise or algebraic, independent of the number of
  cells.
- **Boundary conditions.** `open_channel_boundary_conditions(boundary)`,
  `closed_domain_boundary_conditions(boundary, metrics)` for a closed domain,
  or `partially_open_boundary_conditions(boundary, metrics)` for a partially
  open domain.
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

### Closed domains

`ClosedDomainBoundaryData` selects a domain bounded by impermeable walls with
prescribed tangential velocities: a cavity `[0, Lx] × [0, Ly]`, or a channel
periodic in `x` between walls at `y = 0` and `y = Ly`. The grid conditions of
the gate apply unchanged.

```julia
boundary = ClosedDomainBoundaryData(
    top_velocity=(x, t) -> 16x^2 * (1 - x)^2 * (1 - exp(-(t / 0.25)^2)),  # a smooth lid
    resource_top=Neumann(0.0),             # each wall: Neumann(0.0) or Dirichlet(c_D)
)
numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary))
context = build_imex_context(metrics, models; numerics=numerics)   # models with NoGrowth
```

- **Operators.** The scheme uses the face-classified operators of
  `ClassifiedBoundaryOperators`, with every boundary face a wall. The
  unknowns are the interior normal velocities.
- **Wall data.** Each wall velocity is a number, a vector of vertex values or
  a function `(s, t)` of the coordinate along the wall. Each evaluation
  samples it once, at its own time (`tⁿ` for the predictor tendencies,
  `tⁿ⁺¹` for the provisional ones). The same samples enter the affine viscous
  load, the convection and the velocity gradient of the log kinematics.
- **Corners.** The values at a corner vertex do not enter the viscous
  operator, its load or the convection. They enter only the velocity
  gradient of the corner cell, as the mean of the two vertex values of its
  wall face. A uniform lid speed is taken at both lid corners.
- **Growth.** No fluid crosses the walls, so `⟨G⟩ = 0` is necessary: the gate
  requires `NoGrowth`, and the constraint is `D u = 0`.
- **Pressure gauge.** The pressure is fixed by `Σ_K |K| p_K = 0` in both stage
  systems, in the compatible initialization and in `diagnostic_pressure`, by
  bordering the systems with that constraint. Incompatible right-hand sides
  are refused before the solve, never absorbed by the multiplier. The
  multipliers, zero in exact arithmetic, are reported in the ledger.
- **Time accuracy.** The fixed-grid temporal argument requires wall data
  twice continuously differentiable in time and an exactly compatible
  initial state. It is checked numerically against a semi-discrete reference
  with a smooth lid. No order is claimed for a lid set impulsively into
  motion.

### Partially open domains

`PartiallyOpenBoundaryData` selects a cavity bounded by walls with
prescribed tangential velocities and openings in any of its sides, or an
x-periodic channel with openings in its bottom and top sides. On the faces of
an opening the tangential velocity vanishes, the normal velocity is free and a
pressure datum is prescribed. A side may instead contain an inlet, on whose
faces the normal velocity is prescribed (see **Inlets** below). The grid
conditions of the gate apply unchanged, and growth is admitted.

```julia
aperture = BoundaryOpening((0.375, 0.625);   # whole faces of the side y = 0
    pressure=0.0,                             # pressure datum on the opening
    phi_inflow=0.0, sigma_inflow=(xx=1.0, yy=1.0, xy=0.0), resource_inflow=1.0)
boundary = PartiallyOpenBoundaryData(
    bottom_opening=aperture,                  # and/or top_opening
    top_velocity=(x, t) -> 16x^2 * (1 - x)^2 * (1 - exp(-(t / 0.25)^2)),  # a smooth lid
    resource_top=Dirichlet(1.0),              # each side: Neumann(0.0) or Dirichlet(c_D)
)
numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary))
context = build_imex_context(metrics, models; numerics=numerics)   # growth allowed
```

A channel `[0, 4] × [0, 1]` driven by a pressure difference has an inlet and
an outlet over the whole height of the sides `x = 0` and `x = 4`:

```julia
boundary = PartiallyOpenBoundaryData(
    left_opening=BoundaryOpening((0.0, 1.0); pressure=2.4, resource_inflow=1.0),   # inlet (pressure datum)
    right_opening=BoundaryOpening((0.0, 1.0); pressure=0.0, resource_inflow=1.0),  # outlet (backflow data)
    resource_left=Dirichlet(1.0),
)
```

The same channel fed by a prescribed, here pulsating, inflow:

```julia
inflow(y, t) = 6y * (1 - y) * (1 + 0.5sin(5t))          # inward normal velocity
inflow_rate(y, t) = 6y * (1 - y) * 2.5cos(5t)            # its time derivative
boundary = PartiallyOpenBoundaryData(
    left_opening=BoundaryInlet((0.0, 1.0); velocity=inflow, acceleration=inflow_rate,
                               phi_inflow=0.0, resource_inflow=1.0),
    right_opening=BoundaryOpening((0.0, 1.0); pressure=0.0, resource_inflow=1.0),
    resource_left=Dirichlet(1.0),
)
make_velocity_compatible!(state, context, workspace; t=t0)   # imposes b(t0) on the inlet
```

- **Openings.** An opening is one interval, or several disjoint intervals, of
  the coordinate along the side (`x` on the bottom and top sides, `y` on the
  sides `x = 0` and `x = Lx`). Every endpoint must be a grid line, so that
  the opening consists of whole faces. An endpoint between grid lines is
  refused, never rounded. A periodic side has no opening.
- **Opening data.** The pressure datum and the inflow data (indicator, SPD
  unimodular tensor, resource) are each a number, one value per face of the
  opening, or a function `(s, t)` of the coordinate along the side. The
  inflow data enter only where the flow enters, through the first-order
  upwind donors of the transport and of the resource operator; an outflow
  face uses the interior value. An inlet and an outlet may both carry
  inflow and outflow on different faces at the same time.
- **Inlets.** A `BoundaryInlet` covers whole faces of a side, like an
  opening; a periodic side has none, and an inlet needs at least one opening
  elsewhere, which fixes the pressure. Its `velocity` is the inward normal
  velocity: a number, one value per face (the face means), or a function
  `(s, t)`, averaged over each face by four-point Gauss–Legendre quadrature.
  For a function, the face values approximate the exact face means: they
  coincide for polynomials of degree at most 7 along the face, and otherwise
  differ by the quadrature error. The face values form the vector `b(t)`,
  and the scheme takes them as its data: the constraint, the ledgers and the
  balances hold for these values, and the discrete inflow equals the exact
  inflow only up to the quadrature error. Both stages solve
  `D u + D_P b(tⁿ⁺¹) = G`, and the new velocity
  carries `b(tⁿ⁺¹)` on the inlet faces. Every evaluation reads the inlet
  values from the velocity arrays, so the realized divergence `D u + D_P b`,
  the donors of the inflow data, both Courant tests and the ledgers use the
  same face values. A step refuses a velocity whose inlet values differ from
  `b(tⁿ)` beyond the rounding of the time level, and
  `make_velocity_compatible!(...; t)` imposes them. A time-dependent
  velocity needs its time derivative as `acceleration` (same forms, same
  quadrature, so that its face values are exactly the derivative of the
  quadrature values `b(t)`): the diagnostic pressure gains `D_P db/dt`,
  which is never approximated by differences. The tangential velocity on an
  inlet is the wall-velocity data of its side and need not vanish. The
  inflow data are those of an opening.
- **Wall data.** As for closed domains. The tangential velocity of a side must
  vanish at every vertex of its openings, the junctions with the walls
  included. Data that do not are refused: static data when the context is
  built, functions at the evaluation that samples them. The convection then
  does not depend on the tangential wall data.
- **Rows of the opening faces.** As on `Γ` of the open channel, with the
  outward normal of the side: the half-cell normal momentum flux and `G u`,
  the stress divergence and body force at the face, and the traction load
  `s_f (2 EX(ν G) − p_f)/d_f`.
- **Growth.** With at least one opening, `D` has full row rank and `D H` is
  invertible. Every growth field is then algebraically admissible, and by the
  discrete divergence theorem the net outflow through the openings equals
  `⟨1, G⟩_W` at every stage. Inflow through part of an opening is admitted.
  The walls of a side with an opening keep zero normal velocity and carry no
  flux.
- **Poiseuille flow.** In an empty channel with a pressure drop `Δp` over
  `Lx` and viscosity `ν`, the discrete steady state is
  `U_j = A (y_j (1 − y_j) + h²/4)`, `V = 0`, with `A = Δp/(2 ν Lx)` and the
  linear pressure. It differs from the continuous profile by `A h²/4`
  everywhere, the shift that makes the wall rows `ν (U₂ − 3U₁)/h²` exact;
  the half-cell rows of the inlet and outlet faces reduce to the same
  difference, so the profile is steady on the whole channel.
- **Pressure.** No gauge is needed. Shifting the pressure datum by a constant
  shifts the diagnostic pressure by that constant and leaves the velocity
  unchanged.
- **Ledger.** The advective resource transfer is through the openings. The
  diffusive transfers of a Dirichlet side are split into its wall faces
  (`resource_diffusive_wall`) and its opening faces
  (`resource_diffusive_outlet`).
- **Time accuracy.** As for closed domains, with opening and inlet data twice
  continuously differentiable in time. A change of sign of the velocity of an
  opening face changes the donors on that face. The tendencies stay Lipschitz
  across it, and the argument admits finitely many such events. Sign changes
  of interior face velocities and changes of the active branch of the
  limiter of the log tensor are events of the same kind. They keep the
  order, but make the observed ratios fluctuate, depending on where each
  event falls within its step. The order is checked numerically against a
  semi-discrete reference.

### Fluid-only configuration

`StructurePreservingPredictorCorrector(; boundary, fluid_only=true)` selects
the fluid-only configuration of the same scheme, for flows without growing
material, such as the precursor of a run into which a solid is inserted
later. It requires, and checks:

- `ϕ = 0` and `σ = I` exactly in the incoming state (initialization and every
  step);
- inflow indicators `ϕ_in = 0` on every opening and inlet (static data when
  the context is built, functions at every evaluation that samples them);
- a vanishing growth rate and consumption coefficient at every evaluation.

Any departure is refused with an `ArgumentError` before anything is
committed. The configuration skips the transport and kinematics of the log
tensor and keeps `Ψ = 0`, `σ = I`. Every other operator and stage is that of
the complete scheme.

Under these conditions the complete scheme gives `R = 0`, `G = 0` and zero
consumption, and its elastic stress `ϕ c_e (exp Ψ − I)` vanishes for every
`Ψ`. The log tensor then enters no equation of the velocity, the indicator or
the resource. The two configurations therefore produce the same velocity,
resource, indicator, diagnostic pressure and balance ledgers, step by step
and through rejections: bitwise, up to the signs of exact zeros. The
complete scheme also carries the passive log tensor of the fluid, which the
fluid-only configuration does not. A solid is inserted by a new simulation
with the complete scheme from the fluid-only state, with `B = I` in the
solid. The tests check this equivalence on the open channel with a
Kolmogorov force, a closed cavity, an open cavity with inflow through its
aperture and a channel with a time-dependent inlet, together with the
refusals, exact restarts and the continuation after insertion.

### Established properties

These properties hold for the accepted configurations (with the changes
listed under [Closed domains](#closed-domains) and
[Partially open domains](#partially-open-domains)), in exact arithmetic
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
- **Constraint residuals.** The stage systems are solved by sparse direct
  factorization, without scaling or iterative refinement, so the velocities
  satisfy `D u + D_P b = G` only up to the residual of the solve. The report
  gives its absolute value `max_K |D u + D_P b − G|` for the incoming,
  provisional and new velocities. It grows with the grid. In the empty
  obstruction channel on `128 × 32` cells (120 steps to `t = 0.25`) the
  largest residual of either stage is `1.9·10⁻⁹` with the pressure drive and
  `6.0·10⁻¹⁰` with the velocity drive, about `2·10⁻¹¹` and `6·10⁻¹²`
  relative to the cellwise scale `Σ_f |D_Kf| |u_f| ≈ 96` of the terms it
  cancels. On `64 × 16` cells it is at most `3.9·10⁻¹¹`. The value depends
  on the sequence of steps: the same run advanced without intermediate
  output times gives `1.4·10⁻⁹` and `9.2·10⁻¹⁰`.
- **Conservation in floating point.** The balances of the indicator, its
  complement and the resource hold to rounding (defects of order `10⁻¹⁵`
  relative to the integrals). The mixture balance is the divergence theorem
  applied to the computed velocity, so its defect is `⟨1, r⟩_W` for the
  residual `r` of the solve: at most `|Ω| max |r|`, and in the runs above
  `5.9·10⁻¹³` and `2.1·10⁻¹³`. A test bounds the residual of the solves
  directly, in absolute and relative terms. It does not rely on the mixture
  defect, whose tolerance depends on the residual.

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
  differently;
- on closed domains:
  - exact checks of the gauge, and refusal of incompatible data;
  - plane Couette flow between walls, steady to rounding for a fluid. For an
    elastic solid, the error in `B` against the exact `B(t)` has ratios
    4.0015, 4.0008 and 4.0004 (16 to 128 steps);
  - walls oscillating in time, with temporal ratios of 4.02, 4.005, 4.001
    and 4.0003 against a semi-discrete reference (8 to 128 steps);
  - atomic rejection and retry, and an elastic disk in a lid-driven cavity
    (see [Growth benchmarks](#growth-benchmarks));
- on partially open domains:
  - in rational arithmetic: the rank of `D` and `D H`, unique solvability of
    the stage systems, the divergence theorem with growth, and the shift of
    the traction load by `H(κ 1)` under a shift `κ` of the pressure datum;
  - the rows of the opening faces against their literal formulas (bitwise),
    a convection independent of the tangential wall data, and one sample of
    each datum per evaluation;
  - the strip written as a partially open domain, bitwise identical to
    `OpenChannelBoundaryData` in the states, the diagnostic pressure and the
    ledgers;
  - a reflection of the opening from the bottom side to the top side, and a
    shift of the pressure datum, both reproduced to `2.5·10⁻¹⁴`;
  - balances with inflow through part of an aperture, with defects
    ≤ `5.7·10⁻¹⁶`;
  - temporal ratios of 3.990, 3.995, 3.998 and 3.999 for the state, and of
    3.989, 3.995, 3.997 and 3.999 for the diagnostic pressure, on a `4 × 4`
    cavity with growth, a lid and an aperture (8 to 128 steps), along a
    trajectory with no sign or limiter-branch changes;
- on channels with openings in the sides `x = 0` and `x = Lx`:
  - in rational arithmetic: rank, solvability, the divergence theorem and
    the pressure datum, as above, and the discrete Poiseuille flow as an
    exact steady solution of `L u + E_Γ = H p`, `D u = 0`;
  - the rows of the inlet and outlet faces against their literal formulas,
    and the donors of the indicator, the log tensor and the resource on
    faces with inflow and outflow;
  - a domain with openings in its bottom and top sides and its image under
    `(x, y) → (y, x)`, whose openings lie in the sides `x = 0` and `x = Lx`:
    the trajectories agree to `2·10⁻¹⁴` over twelve steps with rejections,
    a step with `θ > 1/2`, growth and moving walls;
  - the Poiseuille control at `Ny = 8, 16, 32` (`Nx = 4 Ny`, `ν = 0.05`,
    `Δp = 2.4`): steady to `3·10⁻¹²`, at distance `1.5 h²` from the
    continuous profile, with flux `1 + 2h²`;
  - balances, bounds and backflow through part of the outlet, a shift of
    the pressure data, and atomic rejection;
  - temporal ratios between 3.98 and 3.995 for the state, the reconstructed
    tensor, the elastic stress and the diagnostic pressure on an `8 × 4`
    channel with growth and a moving wall (8 to 32 steps);
- with velocity inlets:
  - the face means, signs and time derivatives of the prescribed vector, the
    samples of one step, and the refusal of data and configurations;
  - in rational arithmetic: rank, solvability of `D u = G − D_P b` and the
    divergence theorem with inlet faces (an inlet and an opening sharing a
    corner included), and the discrete Poiseuille flow with a prescribed
    inlet as an exact steady solution of `L u + ℓ(b) + E_Γ = H p`,
    `D u + D_P b = 0`;
  - the viscous rows next to an inlet with nonzero tangential velocity
    against their literal formulas, and the donors of the inflow data;
  - the Poiseuille control at `Ny = 8, 16, 32` with the discrete profile
    prescribed at the inlet: steady to `1.4·10⁻¹²`, pressure `2νA(Lx − x)`
    to `1.6·10⁻¹²`; the face means of `6y(1 − y)` carry the flux 1 exactly;
  - the diagnostic pressure against the differentiated constraint, with
    `dG/dt` and `db/dt` by central differences: residual `3.6·10⁻⁷` at
    `δ = 10⁻⁴` against an inlet term of 8.6, decreasing as `δ²`;
  - balances with a pulsating inlet and backflow through part of the outlet
    (defects ≤ `6.1·10⁻¹⁵`), an inlet in the bottom side of a periodic
    channel, a shift of the pressure datum, and atomic rejection in both
    stages with time-dependent data;
  - a domain with an inlet in its bottom side and its transposed image, with
    the inlet in the side `x = 0`, over ten steps with rejections;
  - temporal ratios of 4.010 and 4.005 for the state and 3.998 and 3.999 for
    the diagnostic pressure on an `8 × 4` channel with a pulsating inlet,
    growth, time-dependent outlet pressure and a moving wall (8 to 32 steps),
    along a trajectory with no sign or limiter-branch changes.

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
  - boundary configurations other than the open channel, closed domains and
    partially open domains, such as openings or inlets in a periodic side;
  - growth in a closed domain;
  - three dimensions.

  The operators read all geometry from `MeshMetrics`, but these cases have not
  been analysed.
- **Excluded from the formulation.** The formulation does not include:
  - discrete energy estimates;
  - a sharp-interface limit;
  - relaxation of the elastic memory carried by the fluid.

## Growth benchmarks

`benchmarks/` contains the benchmarks of
`StructurePreservingPredictorCorrector` on its verified configurations: one
directory per benchmark, whose script `run.jl` defines the case (parameters,
domain, initial and boundary data, models, scheme, time integration and
diagnostics, in that order) and runs its studies, with independent
references and shared utilities. It has its own environment, which adds
ForwardDiff (for the manufactured solutions), SHA and TOML and takes the
package from this repository. The solver's `Project.toml` and
`Manifest.toml` are not changed. The [benchmark guide](benchmarks/README.md)
explains how to run, modify and extend them. From the repository root:

```bash
julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmarks benchmarks/test/runtests.jl
julia --project=benchmarks benchmarks/homogeneous_expansion/run.jl --mode=time
julia --project=benchmarks benchmarks/twisted_expansion/run.jl --phase=graded --mode=smoke
julia --project=benchmarks benchmarks/kolmogorov_flow/run.jl --mode=smoke
julia --project=benchmarks benchmarks/lid_driven_cavity/run.jl --mode=smoke
julia --project=benchmarks benchmarks/open_cavity/run.jl --mode=smoke
julia --project=benchmarks benchmarks/channel_obstruction/run.jl --mode=smoke
```

Every parameter can be overridden as `--name=value` (lists as `--grids=16,32`).
Each run writes a manifest with the parameters, their hash, the git revision
and the checksums of both environments, and tables of errors or time series,
under `outputs/`. Observed ratios are computed from the measured errors, and
no rate is assumed. The default runs are small; spatial refinement studies
and long windows are run only on request.

| Benchmark | Case | Studies |
|:-------|:-----|:--------|
| `homogeneous_expansion` | Material filling the channel, expanding by nutrient-driven growth, with an exact solution from a scalar ODE system | `smoke`, `space`, `time` (against a semi-discrete reference), `stiff` (`θ > 1/2`), `diffusion` (reduced nutrient control) |
| `twisted_expansion` | Manufactured solution: an expansion composed with a smooth, area-preserving twist, with a uniform (`--phase=uniform`) or graded (`--phase=graded`) indicator; the graded case uses the volume source | `smoke`, `time`, `stiff` |
| `kolmogorov_flow` | Kolmogorov-type forcing on the open strip: a pure-fluid precursor (with the complete scheme, or with its fluid-only configuration: `--precursor_model=fluid_only`), a checkpoint, then a continuation with the complete scheme with no solid, an elastic disk or a growing disk | `smoke`, `precursor`, `continue`, `laminar` |
| `lid_driven_cavity` | An elastic disk in a closed lid-driven cavity, without growth. The impulsive lid is the setting of Sugiyama et al. (2011); a smooth lid is used for temporal verification | `smoke`, `run` (`--configuration=impulsive` or `smooth`, `--solid=false` for the fluid), `temporal` (smooth lid) |
| `open_cavity` | An elastic disk growing in a lid-driven cavity with an aperture `3/8 ≤ x ≤ 5/8` in its bottom side, through which the volume produced by growth leaves. The lid is ramped smoothly to a constant speed. A verification configuration, not a calibrated model | `smoke`, `run` (`--configuration=control`, `growing` or `faster`), `temporal` (with the joins of the transport counted) |
| `channel_obstruction` | Two colonies attached to the walls of a channel `[0, 4] × [0, 1]` grow on a resource carried in by a flow driven by the pressure drop between an inlet and an outlet (`Δp = 2.4`, the drop that drives a mean velocity 1 through the empty channel), or by a prescribed parabolic inflow of mean velocity 1 (`--drive=velocity`), with which the pressure drop is whatever the colonies require. Reports the fluid cross-section, its relative reduction, the gap between the colonies, fluxes at sections and brackets of reduction levels; stops when the gap is no longer resolved. Not a calibrated model, and no closing time is predicted | `smoke`, `run` (`--configuration=empty`, `control` or `growing`), `continue` (from a checkpoint) |

Shared utilities (`benchmarks/common/`): typed parameters with command-line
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
- **Lid-driven cavity, smooth lid (elastic disk, `N = 16`, 32–256 steps to
  `t = 0.5`).** The ratios are 4.010, 3.987 and 3.977 for the complete state,
  4.117, 4.057 and 4.017 for the stress `σ`, and 3.840, 3.915 and 3.957 for
  the mean-zero diagnostic pressure.
- **Open cavity (`N = 16`, 24–192 steps to `t = 0.75`, across the end of the
  lid ramp at `t = 0.5`).** For the growing disk the ratios are 4.036, 4.020
  and 4.009 for the complete state, 4.397, 4.163 and 4.075 for the stress,
  and 3.780, 3.875 and 3.933 for the diagnostic pressure. The control and the
  faster growth give state ratios within 0.01 of these, and stress and
  pressure ratios within 0.06. Along the 192-step runs, face velocities
  change sign 231–503 times and the limiter of the log tensor changes branch
  1606–2996 times. The aperture faces change sign only
  in the control, at the first step from rest. Each change is a join of the
  right-hand side (see [Partially open domains](#partially-open-domains)).
- **Open cavity runs (`N = 16, 32` to `t = 2`).** The net outflow through the
  aperture equals the integrated growth at every stage, with mixture defects
  ≤ 2.3·10⁻¹³ and phase, complement and resource defects ≤ 3.7·10⁻¹⁵. The
  constraint residual is ≤ 1.4·10⁻¹⁰, `θ = 1/2` throughout, and there are no
  rejections. At `N = 32` the volume of the body, `⟨ϕ⟩`, grows from 0.1280
  to 0.1329 (growing) and to 0.1380 (faster). In the control the lid drives
  flow in through part of the aperture, and the net flux stays at rounding
  level.

Limitations:

- **Passive elastic memory.** The log tensor is also transported where
  `ϕ = 0`. There it has no effect on the flow and it is not relaxed: it
  records the deformation history of the fluid. Its norm grows without bound
  under a sustained stretching history (linearly in time in a steady
  extensional flow), and stays bounded under others, such as a rigid
  rotation or a deformation that is later reversed.
  - During a pure-fluid Kolmogorov precursor with the complete scheme at
    `N = 32`, `Re = 500`, `r_max` reached 12.9 by `t = 10`. Beyond `r ≈ 18`
    the stored components are no longer positive definite, and the
    precursor stops. The fluid-only precursor
    (`--precursor_model=fluid_only`, see
    [Fluid-only configuration](#fluid-only-configuration)) does not carry
    this memory. Insertion resets `B = I` in either case.
  - In the open cavity at `N = 32`, `r_max` is 3.5, 3.9 and 4.6 at
    `t = 0.5, 1, 2`, always in fluid cells (`ϕ < 10⁻⁷`), first under the lid
    and then near the right wall. At the same times, `r` stays below 0.8
    inside the disk (`ϕ ≥ 0.5`).
  - The formulation includes no relaxation of this memory, and none is added.
- **No regime claims.** The Kolmogorov drivers make no claim about the flow
  regime (unsteady, periodic or chaotic).
- **Manufactured force.** The force is sampled pointwise at the velocity
  points, as for every body force of the scheme.
- **Grid and boundaries.** The verified configurations use square cells.
  They are x-periodic rectangles, closed domains without growth, and
  partially open domains (cavities with openings in any side, x-periodic
  channels with openings in the bottom and top sides), with or without
  velocity inlets.
- **Channel obstruction.** Only smoke runs (`Ny = 16` to `t = 0.5`,
  `Ny = 32` to `t = 0.25`, with each drive) have been made. The model is a
  diffuse one-domain model, not a contact model: a run stops when the gap
  between the colonies falls below `max(8h, 2 w₀, 2 w)` (`w` the measured
  transition width), and complete obstruction is outside its scope. On
  `Ny = 8` the colonies (height 0.15) are not resolved by this rule at
  `t = 0`.
- **Open cavity.** No physical calibration is made. The runs are short
  (`t ≤ 2`), and longer runs and finer grids are not reported.
- **Lid-driven cavity: elastic runs over longer times.** Runs of the elastic
  disk to `t = 8.2` complete with exact ledgers and admissible tensors, but
  with the impulsive lid the flow does not stay physical. From `t ≈ 3.5` the
  kinetic energy rises far above that of the pure fluid: at `t = 8.2` it is
  9.6 at `N = 16` and 5.0 at `N = 32`, against 0.029 and 0.033 for the fluid.
  The growth does not depend on the time step: at `N = 16`, three maximum
  steps (0.01, 0.0025, 0.000625) agree to three digits up to `t = 6`. The
  pressure and the elastic stress peak in the cell at the downstream lid
  corner. A tail of the indicator (`ϕ ≈ 0.02`) reaches that cell, where the
  log tensor carried passively by the fluid is large (`|Ψ| ≈ 8–11`), so the
  stress `ϕ (B − I)/Ca` is large although `ϕ` is small. With the smooth lid
  at `N = 32` the energy stays bounded to `t = 8.2`, but the same corner
  stress has begun to rise. The plateau of the indicator also decays
  (`max ϕ` 0.89 at `t = 3.5` for `N = 32` with the impulsive lid). The
  formulation has no relaxation of the memory carried by the fluid; these
  runs are reported, not corrected.
- **Lid-driven cavity.** No quantitative comparison with published results
  is made. The digitized curve in `data/benchmarks` has no documented
  provenance, and the published initialization and interface conventions
  are not recorded in the repository. The impulsive lid is outside the
  smoothness assumptions of the temporal argument.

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
