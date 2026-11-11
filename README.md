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

### Tests

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

The GitHub Actions workflow also runs these checks for branches and PRs.
