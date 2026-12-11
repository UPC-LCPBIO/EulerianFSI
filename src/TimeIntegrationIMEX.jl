raw"""
    TimeIntegrationIMEX

Four-stage IMEX fractional-step time integration for the one-velocity Eulerian
FSI-growth formulation.

The dynamic state contains only

(\mathbf{v},\phi,c,\sigma).

At every stage, the scalar growth source and growth tensor are algebraic fields
constructed from the current stage state,

G_s = \mathcal{G}(\phi_s,c_s),
\qquad
K_{g,s} = \mathcal{K}(G_s),

and the velocity projection enforces

\nabla_h\cdot\mathbf{v}_s = G_s.

There is no auxiliary growth potential, expansion velocity, or second material
velocity. The correction produced by the projection module is retained as a
numerical correction potential `q`; this module does not identify it with the
physical pressure without a separate pressure-recovery derivation.

The explicit tableau is third order, while the implicit tableau used by the
inherited algorithm is only second order. In addition, velocity is advanced by
a fractional-step projection. The method is therefore documented here as a
four-stage IMEX fractional-step scheme without claiming a global formal order.

`StructurePreservingSSPIMEX2` is an alternative three-stage scheme that advances
the structural tensor in the logarithmic representation of `LogStructureTensor`.
`StructurePreservingPredictorCorrector` is a linearly implicit predictor-corrector
for an open channel with resource-driven growth, whose stages solve coupled
saddle-point systems constrained by the growth rate of each stage, for
closed domains without growth, whose pressure carries a mean-zero gauge, and
for partially open domains (walls with openings) with growth. Both are
selected through `IMEXNumerics(scheme=...)`; the four-stage scheme remains the
default.
"""
module TimeIntegrationIMEX

using LinearAlgebra
using SparseArrays
using IterativeSolvers

using ..MeshGeneration
using ..BoundaryConditions
using ..Operators
using ..Projection
using ..OpenChannelOperators
using ..ClassifiedBoundaryOperators
using ..MomentumTransport
using ..ResourceTransport
using ..InterfaceTransport
using ..InterfaceRegularization
using ..PhaseFieldMethods
using ..Capillarity
using ..StructuralConstitutive
using ..StructureTensor
using ..LogStructureTensor
using ..GrowthModels
using ..TransportConstitutive

export FSIState,
       FSIBoundaryConditions,
       FSIModels,
       LinearSolverOptions,
       FourStageIMEXFractionalStep,
       StructurePreservingSSPIMEX2,
       InadmissibleTimeStep,
       IMEXNumerics,
       IMEXContext,
       IMEXWorkspace,
       StepReport,
       StructurePreservingStepReport,
       build_imex_context,
       allocate_imex_workspace,
       make_velocity_compatible!,
       integrate_step!,
       integrate_step_admissible!,
       transport_cfl_number,
       reset_pressure_history!,
       PredictorCorrectorBoundaryData,
       OpenChannelBoundaryData,
       open_channel_boundary_conditions,
       ClassifiedDomainBoundaryData,
       ClosedDomainBoundaryData,
       closed_domain_boundary_conditions,
       BoundaryOpening,
       BoundaryInlet,
       PartiallyOpenBoundaryData,
       partially_open_boundary_conditions,
       StructurePreservingPredictorCorrector,
       PredictorCorrectorStepReport,
       diagnostic_pressure,
       predictor_corrector_tendencies,
       predictor_corrector_cache,
       restore_predictor_corrector_cache!

# ==============================================================================
# TIME TABLEAU
# ==============================================================================

"""Marker type for the inherited four-stage IMEX fractional-step tableau."""
struct FourStageIMEXFractionalStep end

const A_EXPLICIT = (
    (0.0, 0.0, 0.0, 0.0),
    (8 / 15, 0.0, 0.0, 0.0),
    (1 / 4, 5 / 12, 0.0, 0.0),
    (1 / 4, 0.0, 3 / 4, 0.0),
)

const A_IMPLICIT = (
    (0.0, 0.0, 0.0, 0.0),
    (4 / 15, 4 / 15, 0.0, 0.0),
    (4 / 15, 1 / 3, 1 / 15, 0.0),
    (4 / 15, 1 / 3, 7 / 30, 1 / 6),
)

const STAGE_ABSCISSA = (0.0, 8 / 15, 2 / 3, 1.0)
const NSTAGES = 4
const NHISTORY = 3

raw"""
    StructurePreservingSSPIMEX2(; cfl_max=1.0, max_rejections=30, extension_strain_weight=1.0,
                                open_outlet=false)

Three-stage IMEX scheme for the coupled system with the structural tensor
advanced as `sigma = exp(Psi)`.

- Explicit part (phase field, log tensor, momentum forces, resource
  transport): SSPRK(2,2) in Shu--Osher form,
  `X_2 = X_n + dt E(Y_1)`, `X_3 = (X_n + X_2 + dt E(Y_2))/2`.
- Implicit part (viscosity, resource diffusion): trapezoidal rule,
  `A_I = [0 0 0; 1/2 1/2 0; 1/2 0 1/2]`; the scheme is stiffly accurate.
- Velocity stages: incremental pressure correction. The viscous predictor of
  stage `s` carries `-grad_h Q_s` with `Q_2 = (dt/dt_prev) q_3^{n-1}` and
  `Q_3 = q_2^n`, and the projection enforces `D_h v_s = G_s`.
- Phase field: UWCDI flux with the realized divergence `D_h v_s` of the
  transport velocity as source.
- Log tensor: Koren-limited conservative transport (`log_tensor_advection`)
  and the exact log kinematics (`log_kinematic_tendency`). The geometric
  extension `-kappa Psi` is integrated exactly by the Strang composition
  `exp(-kappa dt/2) o SSPRK(2,2) o exp(-kappa dt/2)` with the rate

\kappa = (1 - \phi)^m (\kappa_0 + \beta s),
\qquad s = |\mathrm{dev}\,\mathrm{sym}\,L_e|,

  where `kappa_0` and `m` are those of `GeometricStructureExtension` and
  `beta = extension_strain_weight`. `beta = 0` gives the geometric rate. The
  default `beta = 1` is an empirical choice. The `safety_cutoff` reset of
  `GeometricStructureExtension` is not applied.

In exact arithmetic every reconstructed tensor is symmetric positive definite
with `det(sigma) = 1`. In Float64 the reconstruction error grows like
`eps exp(2 r)` with `r = |Psi|`; the step report records the maximum of `r`
(see `LogStructureTensor`). A step is admissible when every transport stage satisfies
`transport_cfl_number <= cfl_max`; otherwise `integrate_step!` throws
`InadmissibleTimeStep` without modifying the state, and
`integrate_step_admissible!` retries with `dt/2` up to `max_rejections` times.

Supported closures: `PirozzoliUWCDIPhaseField`, `NoRelaxation`, an active
viscosity model, and `NoStructureExtension` or `GeometricStructureExtension`.
The pressure history is reset by `reset_pressure_history!`.

`open_outlet = true` treats the normal velocity on the upper edge `Gamma` as a
momentum unknown on the half control volume between the last cell centre and
`Gamma`, with a prescribed tangential velocity and `q = 0` on `Gamma`. The
normal viscous stress on `Gamma` is taken as `2 mu G`, which assumes that the
tangential datum is constant along `Gamma` (e.g. `u = 0`); the tangential
stress uses that datum. It is restricted to an x-periodic channel with
Dirichlet data for `U`, `V` and the correction potential on the upper edge, a
vanishing correction potential and a constant tangential velocity there, and
is refused for any other configuration. With `open_outlet = false` the upper
edge keeps the face-velocity treatment of the four-stage scheme.
"""
struct StructurePreservingSSPIMEX2
    cfl_max::Float64
    max_rejections::Int
    extension_strain_weight::Float64
    open_outlet::Bool

    function StructurePreservingSSPIMEX2(;
        cfl_max::Real = 1.0,
        max_rejections::Integer = 30,
        extension_strain_weight::Real = 1.0,
        open_outlet::Bool = false,
    )
        0.0 < cfl_max <= 1.0 || throw(ArgumentError("cfl_max must lie in (0, 1]."))
        max_rejections >= 0 || throw(ArgumentError("max_rejections must be non-negative."))
        (isfinite(extension_strain_weight) && extension_strain_weight >= 0) || throw(ArgumentError(
            "extension_strain_weight must be finite and non-negative."
        ))
        return new(Float64(cfl_max), Int(max_rejections), Float64(extension_strain_weight), open_outlet)
    end
end

const SP_A_EXPLICIT = (
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.5, 0.5, 0.0),
)

const SP_A_IMPLICIT = (
    (0.0, 0.0, 0.0),
    (0.5, 0.5, 0.0),
    (0.5, 0.0, 0.5),
)

const SP_STAGE_ABSCISSA = (0.0, 1.0, 1.0)
const SP_WEIGHTS = (0.5, 0.5)
const SP_NSTAGES = 3
const SP_NHISTORY = 2

"""
    InadmissibleTimeStep(stage, cfl, limit, reason)

Thrown by `StructurePreservingSSPIMEX2` when a stage violates its admissibility
condition. The state passed to `integrate_step!` is left unchanged.
"""
struct InadmissibleTimeStep <: Exception
    stage::Int
    cfl::Float64
    limit::Float64
    reason::String
end

Base.showerror(io::IO, e::InadmissibleTimeStep) = print(
    io,
    "InadmissibleTimeStep at stage $(e.stage): ", e.reason,
    " (transport CFL number = ", e.cfl, ", admissible limit = ", e.limit, ")",
)

# ==============================================================================
# PUBLIC DATA STRUCTURES
# ==============================================================================

"""
    FSIState(U, V, phi, resource, sigma_xx, sigma_yy, sigma_xy)

Dynamic variables advanced by the time integrator. All arrays are stored as
`Float64` matrices. `U` and `V` are the full MAC velocity arrays; the remaining
fields are cell centred.
"""
mutable struct FSIState
    U::Matrix{Float64}
    V::Matrix{Float64}
    phi::Matrix{Float64}
    resource::Matrix{Float64}
    sigma_xx::Matrix{Float64}
    sigma_yy::Matrix{Float64}
    sigma_xy::Matrix{Float64}
end

# Backward compatibility: the 6-array state, used by the benchmarks without a
# resource, has no transported resource. It is initialized to zero; this
# state is only suitable for configurations without resource-dependent growth.
function FSIState(U, V, phi, sigma_xx, sigma_yy, sigma_xy)
    return FSIState(U, V, phi, zeros(Float64, size(phi)), sigma_xx, sigma_yy, sigma_xy)
end

"""
    FSIBoundaryConditions(U, V, correction, phi, resource, sigma)

Boundary conditions consumed by the one-velocity solver. `correction` refers to
the projection correction potential, not to a recovered physical pressure.
`sigma` is a named tuple with fields `xx`, `yy`, and `xy`.
"""
struct FSIBoundaryConditions{BU,BV,BQ,BP,BC,BS}
    U::BU
    V::BV
    correction::BQ
    phi::BP
    resource::BC
    sigma::BS

    function FSIBoundaryConditions(U::BU, V::BV, correction::BQ, phi::BP, resource::BC, sigma::BS) where {BU,BV,BQ,BP,BC,BS}
        hasproperty(sigma, :xx) || throw(ArgumentError("sigma boundary data require an `xx` entry."))
        hasproperty(sigma, :yy) || throw(ArgumentError("sigma boundary data require a `yy` entry."))
        hasproperty(sigma, :xy) || throw(ArgumentError("sigma boundary data require an `xy` entry."))
        return new{BU,BV,BQ,BP,BC,BS}(U, V, correction, phi, resource, sigma)
    end
end

# Backward compatibility: for cases without a resource, reuse the phase-field
# boundary setup. For simulations transporting c, always specify its BCs
# explicitly using the 6-argument constructor above.
FSIBoundaryConditions(U, V, correction, phi, sigma) =
    FSIBoundaryConditions(U, V, correction, phi, phi, sigma)

"""
    FSIModels(; kwargs...)

Constitutive and forcing models coordinated by the time integrator. The default
constructor represents a no-growth, inviscid, non-diffusive, non-reactive,
non-elastic and non-capillary system.
"""
struct FSIModels{GS,GK,MU,DI,RC,TR,ES,CAP,PF,BF}
    growth_source::GS
    growth_tensor::GK
    viscosity::MU
    diffusivity::DI
    resource_consumption::RC
    tensor_relaxation::TR
    elastic_stress::ES
    capillarity::CAP
    phase_field_method::PF
    body_force::BF
end

function FSIModels(;
    growth_source = NoGrowth(),
    growth_tensor = IsotropicGrowthTensor(),
    viscosity = NoViscosity(),
    diffusivity = NoDiffusion(),
    resource_consumption = NoResourceConsumption(),
    tensor_relaxation = NoRelaxation(),
    elastic_stress = NoElasticStress(),
    capillarity = NoCapillarity(),
    phase_field_method = nothing,
    interface_flux = NoInterfaceFlux(),
    body_force = NoBodyForce(),
)
    # Compatibility with the original `interface_flux` API. New configurations
    # should select the complete operator through `phase_field_method`.
    pf_method = if phase_field_method === nothing
        LegacySplitPhaseFieldMethod(interface_flux)
    else
        interface_flux isa NoInterfaceFlux || throw(ArgumentError(
            "Specify either phase_field_method or the legacy interface_flux keyword, not both."
        ))
        phase_field_method
    end
    pf_method isa AbstractPhaseFieldMethod || throw(ArgumentError(
        "phase_field_method must be an AbstractPhaseFieldMethod."
    ))

    return FSIModels(
        growth_source,
        growth_tensor,
        viscosity,
        diffusivity,
        resource_consumption,
        tensor_relaxation,
        elastic_stress,
        capillarity,
        pf_method,
        body_force,
    )
end

"""Linear solver configuration for the stage velocity and resource systems."""
struct LinearSolverOptions
    velocity_method::Symbol
    resource_method::Symbol
    reltol::Float64
    maxiter::Int
    restart::Int
    direct_fallback::Bool
    fallback_reltol::Float64
    verbose::Bool
end

function LinearSolverOptions(;
    velocity_method::Symbol = :direct,
    resource_method::Symbol = :gmres,
    reltol::Real = 1e-8,
    maxiter::Integer = 800,
    restart::Integer = 100,
    direct_fallback::Bool = true,
    fallback_reltol::Real = 1e-6,
    verbose::Bool = false,
)
    velocity_method in (:direct, :gmres) || throw(ArgumentError(
        "velocity_method must be :direct or :gmres."
    ))
    resource_method in (:direct, :gmres) || throw(ArgumentError(
        "resource_method must be :direct or :gmres."
    ))
    reltol > 0 || throw(ArgumentError("Linear-solver reltol must be positive."))
    maxiter > 0 || throw(ArgumentError("Linear-solver maxiter must be positive."))
    restart > 0 || throw(ArgumentError("Linear-solver restart must be positive."))
    fallback_reltol > 0 || throw(ArgumentError("fallback_reltol must be positive."))
    return LinearSolverOptions(
        velocity_method,
        resource_method,
        Float64(reltol),
        Int(maxiter),
        Int(restart),
        direct_fallback,
        Float64(fallback_reltol),
        verbose,
    )
end

"""
    IMEXNumerics(; kwargs...)

Numerical choices that are not constitutive physics. No phase clipping or FCT
policy is hidden in this object. Phase-interface regularization is supplied
through `FSIModels.phase_field_method`, while structural-tensor extension through
the diffuse interface is supplied by `structure_extension`.
"""
struct IMEXNumerics{S,LS,SE}
    scheme::S
    linear_solvers::LS
    structure_extension::SE
    projection_reltol::Float64
    projection_maxiter::Int
    projection_restart::Int
    stage1_constraint_atol::Float64
    stage1_constraint_rtol::Float64
    check_stage1_constraint::Bool
end

function IMEXNumerics(;
    scheme = FourStageIMEXFractionalStep(),
    linear_solvers = LinearSolverOptions(),
    structure_extension = NoStructureExtension(),
    projection_reltol::Real = 1e-10,
    projection_maxiter::Integer = 3000,
    projection_restart::Integer = 50,
    stage1_constraint_atol::Real = 5e-8,
    stage1_constraint_rtol::Real = 1e-8,
    check_stage1_constraint::Bool = true,
)
    projection_reltol > 0 || throw(ArgumentError("projection_reltol must be positive."))
    projection_maxiter > 0 || throw(ArgumentError("projection_maxiter must be positive."))
    projection_restart > 0 || throw(ArgumentError("projection_restart must be positive."))
    stage1_constraint_atol >= 0 || throw(ArgumentError("stage1_constraint_atol must be non-negative."))
    stage1_constraint_rtol >= 0 || throw(ArgumentError("stage1_constraint_rtol must be non-negative."))
    return IMEXNumerics(
        scheme,
        linear_solvers,
        structure_extension,
        Float64(projection_reltol),
        Int(projection_maxiter),
        Int(projection_restart),
        Float64(stage1_constraint_atol),
        Float64(stage1_constraint_rtol),
        check_stage1_constraint,
    )
end

"""
Preassembled geometry and solver context that does not change within a step.
`scheme_operators` holds static operators owned by the selected scheme
(`nothing` for the four-stage and SSP IMEX schemes).
"""
struct IMEXContext{M,B,MO,N,P,VG,SO}
    metrics::M
    bcs::B
    models::MO
    numerics::N
    projection_system::P
    velocity_gradients::VG
    scheme_operators::SO
end

IMEXContext(metrics, bcs, models, numerics, projection_system, velocity_gradients) =
    IMEXContext(metrics, bcs, models, numerics, projection_system, velocity_gradients, nothing)

"""
    StepReport

Numerical diagnostics accumulated over one full IMEX step.
"""
struct StepReport
    maximum_projection_constraint_linf::Float64
    maximum_growth_trace_error::Float64
    minimum_phi::Float64
    maximum_phi::Float64
    minimum_resource::Float64
    minimum_sigma_eigenvalue::Float64
    maximum_abs_sigma_determinant_error::Float64
    non_spd_cells::Int
end

# ==============================================================================
# WORKSPACE
# ==============================================================================

"""Log-tensor state and pressure history of `StructurePreservingSSPIMEX2`."""
mutable struct StructurePreservingWorkspace
    psi_p_n::Matrix{Float64}
    psi_q_n::Matrix{Float64}
    psi_p_stage::Matrix{Float64}
    psi_q_stage::Matrix{Float64}
    E_psi_p::Vector{Matrix{Float64}}
    E_psi_q::Vector{Matrix{Float64}}
    relaxed_p_n::Matrix{Float64}
    relaxed_q_n::Matrix{Float64}
    stretching_rate::Vector{Matrix{Float64}}
    divergence::Matrix{Float64}

    # Tensor last written by the scheme; Psi is reused while the state matches it.
    sigma_xx_last::Matrix{Float64}
    sigma_yy_last::Matrix{Float64}
    sigma_xy_last::Matrix{Float64}
    psi_valid::Bool

    # Total potential of the last stage of the last accepted step.
    potential_history::Matrix{Float64}
    dt_history::Float64
    stage_potential::Vector{Matrix{Float64}}
    potential_guess::Matrix{Float64}
    gradient_operators::Any

    # Outlet normal velocity: explicit and implicit stage histories, value at t_n.
    outlet_explicit::Vector{Vector{Float64}}
    outlet_implicit::Vector{Vector{Float64}}
    outlet_velocity_n::Vector{Float64}
end

function StructurePreservingWorkspace(Nx::Int, Ny::Int)
    return StructurePreservingWorkspace(
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        [zeros(Nx, Ny) for _ in 1:SP_NHISTORY],
        [zeros(Nx, Ny) for _ in 1:SP_NHISTORY],
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        [zeros(Nx, Ny) for _ in 1:SP_NHISTORY],
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        false,
        zeros(Nx, Ny),
        0.0,
        [zeros(Nx, Ny) for _ in 1:SP_NSTAGES],
        zeros(Nx, Ny),
        nothing,
        [zeros(Nx) for _ in 1:SP_NHISTORY],
        [zeros(Nx) for _ in 1:SP_NHISTORY],
        zeros(Nx),
    )
end

"""
State of `StructurePreservingPredictorCorrector` between accepted steps: the
trace-free logarithm `Psi = (p, q)`, which is the authoritative elastic state,
and the tensor components, indicator and resource last committed by the
scheme. `psi_valid` marks that a step has been committed. The committed fields
identify the internally generated parts of an incoming state (see the
admissibility policy of the scheme); `psi_reconstructions` counts the
accepted steps whose `Psi` had to be reconstructed from `sigma`.
"""
mutable struct PredictorCorrectorWorkspace
    psi_p::Matrix{Float64}
    psi_q::Matrix{Float64}
    sigma_xx_last::Matrix{Float64}
    sigma_yy_last::Matrix{Float64}
    sigma_xy_last::Matrix{Float64}
    phi_last::Matrix{Float64}
    resource_last::Matrix{Float64}
    psi_valid::Bool
    psi_reconstructions::Int
    # Sparse factorizations of the systems of the scheme. Entries are keyed by
    # their exact matrices and never carry state between steps; see
    # `SparseFactorizationCache`.
    factorizations::SparseFactorizationCache
    # The last viscous operators, keyed by their viscosities, for the grid
    # operators the memo was filled for; see `ViscousOperatorMemo`.
    viscous_operators::ViscousOperatorMemo
    # The scalar differential operators of the phase boundary conditions,
    # keyed by the conditions; see `ScalarOperatorMemo`.
    scalar_operators::ScalarOperatorMemo
end

PredictorCorrectorWorkspace(Nx::Int, Ny::Int) = PredictorCorrectorWorkspace(
    zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny),
    zeros(Nx, Ny), zeros(Nx, Ny), false, 0, SparseFactorizationCache(), ViscousOperatorMemo(),
    ScalarOperatorMemo(),
)

mutable struct IMEXWorkspace
    # Time-n base state used by every stage.
    uv_n::Vector{Float64}
    c_n::Vector{Float64}
    phi_n::Matrix{Float64}
    sigma_xx_n::Matrix{Float64}
    sigma_yy_n::Matrix{Float64}
    sigma_xy_n::Matrix{Float64}

    # Current stage state and predictor vectors.
    U_stage::Matrix{Float64}
    V_stage::Matrix{Float64}
    phi_stage::Matrix{Float64}
    c_stage::Matrix{Float64}
    sigma_xx_stage::Matrix{Float64}
    sigma_yy_stage::Matrix{Float64}
    sigma_xy_stage::Matrix{Float64}
    uv_stage::Vector{Float64}
    uv_predictor::Vector{Float64}
    rhs_uv::Vector{Float64}
    rhs_c::Vector{Float64}
    c_predictor::Vector{Float64}

    # Stage histories required by stages 2:4.
    E_uv::Vector{Vector{Float64}}
    I_uv::Vector{Vector{Float64}}
    E_c::Vector{Vector{Float64}}
    I_c::Vector{Vector{Float64}}
    E_phi::Vector{Matrix{Float64}}
    E_sigma_xx::Vector{Matrix{Float64}}
    E_sigma_yy::Vector{Matrix{Float64}}
    E_sigma_xy::Vector{Matrix{Float64}}

    # Algebraic fields shared consistently within a stage.
    G::Matrix{Float64}
    Kg_xx::Matrix{Float64}
    Kg_xy::Matrix{Float64}
    Kg_yx::Matrix{Float64}
    Kg_yy::Matrix{Float64}
    viscosity::Matrix{Float64}
    diffusivity::Matrix{Float64}
    resource_sink::Matrix{Float64}

    # Momentum and constitutive scratch fields.
    force_x::Matrix{Float64}
    force_y::Matrix{Float64}
    scratch_force_x::Matrix{Float64}
    scratch_force_y::Matrix{Float64}
    stress_xx::Matrix{Float64}
    stress_yy::Matrix{Float64}
    stress_xy::Matrix{Float64}

    # Projection correction warm start.
    correction::Matrix{Float64}

    # State of StructurePreservingSSPIMEX2.
    structure_preserving::StructurePreservingWorkspace

    # State of StructurePreservingPredictorCorrector.
    predictor_corrector::PredictorCorrectorWorkspace
end

function allocate_imex_workspace(metrics::MeshMetrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    N = Nx * Ny
    return IMEXWorkspace(
        zeros(2N),
        zeros(N),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),

        zeros(Nx + 1, Ny),
        zeros(Nx, Ny + 1),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(2N),
        zeros(2N),
        zeros(2N),
        zeros(N),
        zeros(N),

        [zeros(2N) for _ in 1:NHISTORY],
        [zeros(2N) for _ in 1:NHISTORY],
        [zeros(N) for _ in 1:NHISTORY],
        [zeros(N) for _ in 1:NHISTORY],
        [zeros(Nx, Ny) for _ in 1:NHISTORY],
        [zeros(Nx, Ny) for _ in 1:NHISTORY],
        [zeros(Nx, Ny) for _ in 1:NHISTORY],
        [zeros(Nx, Ny) for _ in 1:NHISTORY],

        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),

        zeros(Nx + 1, Ny),
        zeros(Nx, Ny + 1),
        zeros(Nx + 1, Ny),
        zeros(Nx, Ny + 1),
        zeros(Nx, Ny),
        zeros(Nx, Ny),
        zeros(Nx, Ny),

        zeros(Nx, Ny),

        StructurePreservingWorkspace(Nx, Ny),
        PredictorCorrectorWorkspace(Nx, Ny),
    )
end

# ==============================================================================
# CONTEXT CONSTRUCTION AND VALIDATION
# ==============================================================================

function _validate_periodicity(metrics::MeshMetrics, bcs::FSIBoundaryConditions)
    for (name, bc) in (
        ("U", bcs.U),
        ("V", bcs.V),
        ("correction", bcs.correction),
        ("phi", bcs.phi),
        ("resource", bcs.resource),
        ("sigma_xx", bcs.sigma.xx),
        ("sigma_yy", bcs.sigma.yy),
        ("sigma_xy", bcs.sigma.xy),
    )
        metrics.periodic_x == is_periodic_x(bc) || throw(ArgumentError(
            "$name boundary conditions do not match MeshMetrics periodicity in x."
        ))
        metrics.periodic_y == is_periodic_y(bc) || throw(ArgumentError(
            "$name boundary conditions do not match MeshMetrics periodicity in y."
        ))
    end
    return nothing
end

function build_imex_context(
    metrics::MeshMetrics,
    bcs::FSIBoundaryConditions,
    models::FSIModels;
    numerics::IMEXNumerics = IMEXNumerics(),
    use_projection_amg::Bool = true,
)
    if numerics.scheme isa StructurePreservingPredictorCorrector
        return _build_predictor_corrector_context(metrics, bcs, models, numerics)
    end
    _validate_periodicity(metrics, bcs)
    projection_system = build_projection_system(
        metrics,
        bcs.correction;
        use_amg=use_projection_amg,
    )

    velocity_gradients = viscosity_active(models.viscosity) ?
        build_velocity_gradient_operators(metrics, bcs.U, bcs.V) : nothing

    return IMEXContext(
        metrics,
        bcs,
        models,
        numerics,
        projection_system,
        velocity_gradients,
    )
end

function _validate_state(state::FSIState, metrics::MeshMetrics)
    expected_U = (metrics.Nx + 1, metrics.Ny)
    expected_V = (metrics.Nx, metrics.Ny + 1)
    expected_C = (metrics.Nx, metrics.Ny)

    size(state.U) == expected_U || throw(DimensionMismatch(
        "state.U must have size $expected_U; received $(size(state.U))."
    ))
    size(state.V) == expected_V || throw(DimensionMismatch(
        "state.V must have size $expected_V; received $(size(state.V))."
    ))

    for (name, field) in (
        ("state.phi", state.phi),
        ("state.resource", state.resource),
        ("state.sigma_xx", state.sigma_xx),
        ("state.sigma_yy", state.sigma_yy),
        ("state.sigma_xy", state.sigma_xy),
    )
        size(field) == expected_C || throw(DimensionMismatch(
            "$name must have size $expected_C; received $(size(field))."
        ))
        all(isfinite, field) || throw(ArgumentError("$name contains non-finite values."))
    end

    all(isfinite, state.U) || throw(ArgumentError("state.U contains non-finite values."))
    all(isfinite, state.V) || throw(ArgumentError("state.V contains non-finite values."))
    return nothing
end

# ==============================================================================
# COMPACT MAC STORAGE HELPERS
# ==============================================================================

@inline _cell_index(i, j, Nx) = i + (j - 1) * Nx

function _extract_compact_velocity!(output, U, V, metrics::MeshMetrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    N = Nx * Ny
    length(output) == 2N || throw(DimensionMismatch("Compact velocity vector has incorrect length."))
    @inbounds for j in 1:Ny, i in 1:Nx
        k = _cell_index(i, j, Nx)
        output[k] = U[i, j]
        output[N + k] = V[i, j]
    end
    return output
end

function _inject_compact_predictor!(U, V, compact, metrics::MeshMetrics, bcs::FSIBoundaryConditions)
    Nx, Ny = metrics.Nx, metrics.Ny
    N = Nx * Ny
    length(compact) == 2N || throw(DimensionMismatch("Compact velocity vector has incorrect length."))

    @inbounds for j in 1:Ny, i in 1:Nx
        k = _cell_index(i, j, Nx)
        U[i, j] = compact[k]
        V[i, j] = compact[N + k]
    end

    if metrics.periodic_x
        U[Nx + 1, :] .= U[1, :]
    elseif bcs.U.right isa Dirichlet
        @inbounds for j in 1:Ny
            U[Nx + 1, j] = Float64(boundary_value(bcs.U.right, j))
        end
    else
        throw(ArgumentError(
            "The compact predictor currently requires a Dirichlet or Periodic U-right boundary."
        ))
    end

    if metrics.periodic_y
        V[:, Ny + 1] .= V[:, 1]
    elseif bcs.V.top isa Dirichlet
        @inbounds for i in 1:Nx
            V[i, Ny + 1] = Float64(boundary_value(bcs.V.top, i))
        end
    else
        throw(ArgumentError(
            "The compact predictor currently requires a Dirichlet or Periodic V-top boundary."
        ))
    end

    return nothing
end

function _copy_cell_to_vector!(output, field)
    length(output) == length(field) || throw(DimensionMismatch("Cell vector has incorrect length."))
    copyto!(output, vec(field))
    return output
end

function _copy_vector_to_cell!(field, input)
    length(input) == length(field) || throw(DimensionMismatch("Cell vector has incorrect length."))
    copyto!(vec(field), input)
    return field
end

# ==============================================================================
# LINEAR ALGEBRA HELPERS
# ==============================================================================

function _relative_residual(A, x, b)
    scale = max(norm(b), eps(Float64))
    return norm(A * x - b) / scale
end

function _solve_linear_system!(x, A, b, x0, options::LinearSolverOptions, method::Symbol, name::AbstractString)
    if method === :direct
        copyto!(x, A \ b)
        return x
    end

    method === :gmres || throw(ArgumentError("Unsupported linear solver method $method."))
    copyto!(x, x0)

    try
        gmres!(
            x,
            A,
            b;
            restart=options.restart,
            reltol=options.reltol,
            maxiter=options.maxiter,
        )
    catch err
        if options.direct_fallback
            @warn "$name GMRES failed; falling back to a sparse direct solve." exception=(err, catch_backtrace())
            copyto!(x, A \ b)
            return x
        end
        rethrow()
    end

    rr = _relative_residual(A, x, b)
    options.verbose && println("$name relative residual = ", rr)

    if !isfinite(rr) || rr > options.fallback_reltol
        if options.direct_fallback
            @warn "$name GMRES residual $rr exceeds fallback tolerance; using direct solve."
            copyto!(x, A \ b)
        else
            throw(ErrorException("$name GMRES residual is too large: $rr"))
        end
    end
    return x
end

function _shifted_identity(matrix::SparseMatrixCSC{Float64,Int}, alpha::Float64)
    n = size(matrix, 1)
    size(matrix, 2) == n || throw(DimensionMismatch("Implicit operator must be square."))
    return spdiagm(0 => ones(Float64, n)) - alpha * matrix
end

function _impose_row_dirichlet(A::SparseMatrixCSC{Float64,Int}, rhs, indices, values)
    isempty(indices) && return A, rhs
    length(indices) == length(values) || throw(DimensionMismatch(
        "Dirichlet index/value lists must have equal length."
    ))

    n = size(A, 1)
    constrained = falses(n)
    @inbounds for index in indices
        1 <= index <= n || throw(BoundsError(constrained, index))
        constrained[index] = true
    end

    rows, cols, vals = findnz(A)
    keep = .!constrained[rows]
    constrained_matrix = sparse(rows[keep], cols[keep], vals[keep], n, n)
    constrained_rhs = copy(rhs)

    @inbounds for (index, value) in zip(indices, values)
        constrained_matrix[index, index] = 1.0
        constrained_rhs[index] = value
    end
    return constrained_matrix, constrained_rhs
end

function _enforce_compact_dirichlet_values!(compact, metrics::MeshMetrics, bcs::FSIBoundaryConditions)
    indices, values = velocity_dirichlet_data(metrics, bcs.U, bcs.V)
    @inbounds for (index, value) in zip(indices, values)
        compact[index] = value
    end
    return compact
end

# ==============================================================================
# STAGE FIELD CONSTRUCTION
# ==============================================================================

function _copy_time_n_state!(work::IMEXWorkspace, state::FSIState, context::IMEXContext)
    _extract_compact_velocity!(work.uv_n, state.U, state.V, context.metrics)
    _copy_cell_to_vector!(work.c_n, state.resource)
    copyto!(work.phi_n, state.phi)
    copyto!(work.sigma_xx_n, state.sigma_xx)
    copyto!(work.sigma_yy_n, state.sigma_yy)
    copyto!(work.sigma_xy_n, state.sigma_xy)

    apply_structure_extension!(
        context.numerics.structure_extension,
        work.sigma_xx_n,
        work.sigma_yy_n,
        work.sigma_xy_n,
        work.phi_n,
    )
    return nothing
end

function _set_stage_one!(work::IMEXWorkspace, state::FSIState)
    copyto!(work.U_stage, state.U)
    copyto!(work.V_stage, state.V)
    copyto!(work.phi_stage, work.phi_n)
    _copy_vector_to_cell!(work.c_stage, work.c_n)
    copyto!(work.sigma_xx_stage, work.sigma_xx_n)
    copyto!(work.sigma_yy_stage, work.sigma_yy_n)
    copyto!(work.sigma_xy_stage, work.sigma_xy_n)
    copyto!(work.uv_stage, work.uv_n)
    return nothing
end

function _build_explicit_stage!(work::IMEXWorkspace, s::Int, dt::Float64, context::IMEXContext)
    copyto!(work.phi_stage, work.phi_n)
    copyto!(work.sigma_xx_stage, work.sigma_xx_n)
    copyto!(work.sigma_yy_stage, work.sigma_yy_n)
    copyto!(work.sigma_xy_stage, work.sigma_xy_n)

    for j in 1:(s - 1)
        a = Float64(A_EXPLICIT[s][j])
        if a != 0.0
            @. work.phi_stage += dt * a * work.E_phi[j]
            @. work.sigma_xx_stage += dt * a * work.E_sigma_xx[j]
            @. work.sigma_yy_stage += dt * a * work.E_sigma_yy[j]
            @. work.sigma_xy_stage += dt * a * work.E_sigma_xy[j]
        end
    end

    apply_structure_extension!(
        context.numerics.structure_extension,
        work.sigma_xx_stage,
        work.sigma_yy_stage,
        work.sigma_xy_stage,
        work.phi_stage,
    )
    return nothing
end

function _build_resource_stage!(
    work::IMEXWorkspace,
    s::Int,
    dt::Float64,
    context::IMEXContext,
    diffusion_operator;
    explicit_tableau=A_EXPLICIT,
    implicit_tableau=A_IMPLICIT,
)
    copyto!(work.rhs_c, work.c_n)
    for j in 1:(s - 1)
        a_exp = Float64(explicit_tableau[s][j])
        a_imp = Float64(implicit_tableau[s][j])
        if a_exp != 0.0 || a_imp != 0.0
            @. work.rhs_c += dt * (a_exp * work.E_c[j] + a_imp * work.I_c[j])
        end
    end

    if diffusion_operator === nothing
        _copy_vector_to_cell!(work.c_stage, work.rhs_c)
        return nothing
    end

    a_ss = Float64(implicit_tableau[s][s])
    alpha = dt * a_ss
    @. work.rhs_c += alpha * diffusion_operator.boundary
    lhs = _shifted_identity(diffusion_operator.matrix, alpha)

    options = context.numerics.linear_solvers
    _solve_linear_system!(
        work.c_predictor,
        lhs,
        work.rhs_c,
        work.c_n,
        options,
        options.resource_method,
        "resource stage $s",
    )
    _copy_vector_to_cell!(work.c_stage, work.c_predictor)
    return nothing
end

function _build_velocity_stage!(work::IMEXWorkspace, s::Int, dt::Float64, context::IMEXContext, viscous_operator)
    copyto!(work.rhs_uv, work.uv_n)
    for j in 1:(s - 1)
        a_exp = Float64(A_EXPLICIT[s][j])
        a_imp = Float64(A_IMPLICIT[s][j])
        if a_exp != 0.0 || a_imp != 0.0
            @. work.rhs_uv += dt * (a_exp * work.E_uv[j] + a_imp * work.I_uv[j])
        end
    end

    if viscous_operator === nothing
        copyto!(work.uv_predictor, work.rhs_uv)
        _enforce_compact_dirichlet_values!(work.uv_predictor, context.metrics, context.bcs)
    else
        a_ss = Float64(A_IMPLICIT[s][s])
        alpha = dt * a_ss
        @. work.rhs_uv += alpha * viscous_operator.boundary
        lhs = _shifted_identity(viscous_operator.matrix, alpha)

        indices, values = velocity_dirichlet_data(
            context.metrics,
            context.bcs.U,
            context.bcs.V,
        )
        lhs_bc, rhs_bc = _impose_row_dirichlet(lhs, work.rhs_uv, indices, values)

        options = context.numerics.linear_solvers
        _solve_linear_system!(
            work.uv_predictor,
            lhs_bc,
            rhs_bc,
            work.uv_n,
            options,
            options.velocity_method,
            "velocity stage $s",
        )
    end

    _inject_compact_predictor!(
        work.U_stage,
        work.V_stage,
        work.uv_predictor,
        context.metrics,
        context.bcs,
    )

    result = project!(
        work.U_stage,
        work.V_stage,
        work.G,
        context.projection_system,
        context.metrics;
        correction_guess=work.correction,
        reltol=context.numerics.projection_reltol,
        maxiter=context.numerics.projection_maxiter,
        restart=context.numerics.projection_restart,
    )
    copyto!(work.correction, result.correction)
    _extract_compact_velocity!(work.uv_stage, work.U_stage, work.V_stage, context.metrics)
    return result
end

# ==============================================================================
# STAGE CONSTITUTIVE FIELDS
# ==============================================================================

function _evaluate_growth!(work::IMEXWorkspace, context::IMEXContext)
    growth_source!(
        work.G,
        context.models.growth_source,
        work.phi_stage,
        work.c_stage,
    )
    growth_tensor!(
        work.Kg_xx,
        work.Kg_xy,
        work.Kg_yx,
        work.Kg_yy,
        context.models.growth_tensor,
        work.G,
    )
    diagnostics = growth_diagnostics(
        work.G,
        work.Kg_xx,
        work.Kg_xy,
        work.Kg_yx,
        work.Kg_yy,
    )
    return diagnostics.maximum_trace_error
end

function _build_diffusion_operator!(work::IMEXWorkspace, context::IMEXContext)
    diffusivity_field!(
        work.diffusivity,
        context.models.diffusivity,
        work.phi_stage,
        context.metrics,
    )
    diffusion_active(context.models.diffusivity) || return nothing
    return build_diffusion_operator(
        context.metrics,
        work.diffusivity,
        context.bcs.resource,
    )
end

function _build_viscous_operator!(work::IMEXWorkspace, context::IMEXContext)
    viscosity_field!(
        work.viscosity,
        context.models.viscosity,
        work.phi_stage,
        context.metrics,
    )
    viscosity_active(context.models.viscosity) || return nothing
    return build_viscous_operator(
        context.metrics,
        work.viscosity,
        context.velocity_gradients,
        context.bcs.U,
        context.bcs.V,
    )
end

# ==============================================================================
# EXPLICIT AND IMPLICIT STAGE TENDENCIES
# ==============================================================================

function _accumulate_elastic_force!(work::IMEXWorkspace, context::IMEXContext)
    tau_xx, tau_yy, tau_xy = elastic_stress(
        context.models.elastic_stress,
        work.sigma_xx_stage,
        work.sigma_yy_stage,
        work.sigma_xy_stage,
    )

    @. work.stress_xx = work.phi_stage * tau_xx
    @. work.stress_yy = work.phi_stage * tau_yy
    @. work.stress_xy = work.phi_stage * tau_xy

    Fx, Fy = symmetric_stress_divergence(
        work.stress_xx,
        work.stress_yy,
        work.stress_xy,
        context.metrics,
    )
    work.force_x .+= Fx
    work.force_y .+= Fy
    return nothing
end

function _accumulate_growth_viscous_force!(work::IMEXWorkspace, context::IMEXContext)
    viscosity_active(context.models.viscosity) || return nothing

    @. work.stress_xx = -2.0 * work.viscosity * work.Kg_xx
    @. work.stress_yy = -2.0 * work.viscosity * work.Kg_yy
    @. work.stress_xy = -work.viscosity * (work.Kg_xy + work.Kg_yx)

    Fx, Fy = symmetric_stress_divergence(
        work.stress_xx,
        work.stress_yy,
        work.stress_xy,
        context.metrics,
    )
    work.force_x .+= Fx
    work.force_y .+= Fy
    return nothing
end

"""Explicit momentum forces of stage `s`, stored in `E_uv[s]`."""
function _momentum_explicit_tendency!(work::IMEXWorkspace, s::Int, t_stage::Float64, context::IMEXContext)
    metrics = context.metrics
    bcs = context.bcs
    models = context.models

    Cu, Cv = material_convection(
        work.U_stage,
        work.V_stage,
        work.G,
        metrics,
        bcs.U,
        bcs.V,
    )
    @. work.force_x = -Cu
    @. work.force_y = -Cv

    body_force!(
        work.scratch_force_x,
        work.scratch_force_y,
        models.body_force,
        t_stage,
        metrics,
    )
    work.force_x .+= work.scratch_force_x
    work.force_y .+= work.scratch_force_y

    Fx_cap, Fy_cap = capillary_force(models.capillarity, work.phi_stage, metrics, bcs.phi)
    work.force_x .+= Fx_cap
    work.force_y .+= Fy_cap

    _accumulate_elastic_force!(work, context)
    _accumulate_growth_viscous_force!(work, context)
    _extract_compact_velocity!(work.E_uv[s], work.force_x, work.force_y, metrics)
    return nothing
end

"""Explicit resource transport and consumption of stage `s`, stored in `E_c[s]`."""
function _resource_explicit_tendency!(work::IMEXWorkspace, s::Int, context::IMEXContext)
    metrics = context.metrics
    bcs = context.bcs
    models = context.models

    if models.growth_source isa NoGrowth &&
       models.diffusivity isa NoDiffusion &&
       models.resource_consumption isa NoResourceConsumption
        # Resource is absent from the original system without growth,
        # diffusion or consumption. Avoid imposing scalar inflow BCs on a
        # field that has no physical role in that case.
        fill!(work.E_c[s], 0.0)
    else
        resource_sink!(
            work.resource_sink,
            models.resource_consumption,
            work.phi_stage,
            work.c_stage,
            metrics,
        )
        E_c_matrix = resource_explicit_rhs(
            work.U_stage,
            work.V_stage,
            work.c_stage,
            work.resource_sink,
            metrics,
            bcs.resource,
        )
        _copy_cell_to_vector!(work.E_c[s], E_c_matrix)
    end
    return nothing
end

"""Implicit histories of stage `s`, evaluated on the projected stage state."""
function _implicit_histories!(work::IMEXWorkspace, s::Int, viscous_operator, diffusion_operator)
    if viscous_operator === nothing
        fill!(work.I_uv[s], 0.0)
    else
        work.I_uv[s] .= apply_operator(viscous_operator, work.uv_stage)
    end

    if diffusion_operator === nothing
        fill!(work.I_c[s], 0.0)
    else
        _copy_cell_to_vector!(work.rhs_c, work.c_stage)
        work.I_c[s] .= apply_operator(diffusion_operator, work.rhs_c)
    end
    return nothing
end

function _evaluate_stage_tendencies!(
    work::IMEXWorkspace,
    s::Int,
    t_stage::Float64,
    context::IMEXContext,
    viscous_operator,
    diffusion_operator,
)
    metrics = context.metrics
    bcs = context.bcs
    models = context.models

    _momentum_explicit_tendency!(work, s, t_stage, context)

    # ------------------------------------------------------------------
    # Interface transport.
    # ------------------------------------------------------------------
    work.E_phi[s] .= phase_field_rhs(
        models.phase_field_method,
        work.U_stage,
        work.V_stage,
        work.phi_stage,
        work.G,
        metrics,
        bcs.phi,
    )

    _resource_explicit_tendency!(work, s, context)

    # ------------------------------------------------------------------
    # Structural tensor.
    # ------------------------------------------------------------------
    rhs_xx, rhs_yy, rhs_xy = structure_tensor_rhs(
        work.sigma_xx_stage,
        work.sigma_yy_stage,
        work.sigma_xy_stage,
        work.U_stage,
        work.V_stage,
        work.Kg_xx,
        work.Kg_xy,
        work.Kg_yx,
        work.Kg_yy,
        models.tensor_relaxation,
        metrics,
        bcs.sigma,
        bcs.U,
        bcs.V;
        phi=work.phi_stage,
        structure_extension=context.numerics.structure_extension,
    )
    copyto!(work.E_sigma_xx[s], rhs_xx)
    copyto!(work.E_sigma_yy[s], rhs_yy)
    copyto!(work.E_sigma_xy[s], rhs_xy)

    _implicit_histories!(work, s, viscous_operator, diffusion_operator)
    return nothing
end

# ==============================================================================
# CONSTRAINT INITIALIZATION
# ==============================================================================

raw"""
    make_velocity_compatible!(state, context, workspace; t=0.0)

Evaluate the growth source from the current `phi` and resource fields and
project the supplied velocity onto

\nabla_h\cdot\mathbf{v}=G.

This operation is intended for simulation initialization. The projected
velocity is written directly into `state`. The pressure history of
`StructurePreservingSSPIMEX2` is reset.

With `StructurePreservingPredictorCorrector`, the velocity is replaced by the
`M`-orthogonal projection `u^0` onto `D u = G(phi^0, c^0)`, the solution of
`u^0 + H p^0 = u_init`, `D u^0 = G` (with `<1, p^0>_W = 0` on a closed domain;
on a closed or partially open domain the normal wall velocities are set to
zero). With inlets (`BoundaryInlet`) the constraint is
`D u^0 + D_P b(t) = G` and the inlet faces receive `b(t)`, the inlet data at
the initial time `t`; `t` is used only for the inlet data. The multiplier
`p^0` is discarded, the correction potential is not used, and a named tuple
with the residual `constraint_linf = max |D u^0 + D_P b - G|` of the realized
divergence is returned. An indicator or resource not
committed by the scheme must satisfy `0 <= phi <= 1` and `c >= 0` exactly;
it is refused, not clipped, otherwise.
"""
function make_velocity_compatible!(
    state::FSIState,
    context::IMEXContext,
    work::IMEXWorkspace;
    t::Real = 0.0,
)
    isfinite(t) || throw(ArgumentError("t must be finite."))
    if context.numerics.scheme isa StructurePreservingPredictorCorrector
        return _make_velocity_compatible_predictor_corrector!(state, context, work; t = Float64(t))
    end
    _validate_state(state, context.metrics)
    growth_source!(work.G, context.models.growth_source, state.phi, state.resource)

    result = project!(
        state.U,
        state.V,
        work.G,
        context.projection_system,
        context.metrics;
        correction_guess=work.correction,
        reltol=context.numerics.projection_reltol,
        maxiter=context.numerics.projection_maxiter,
        restart=context.numerics.projection_restart,
    )
    copyto!(work.correction, result.correction)
    reset_pressure_history!(work)
    return result
end

function _stage_one_constraint_linf(work::IMEXWorkspace, context::IMEXContext)
    residual = divergence(work.U_stage, work.V_stage, context.metrics) .- work.G
    return maximum(abs, residual)
end

function _check_stage_one_constraint!(linf::Float64, work::IMEXWorkspace, context::IMEXContext)
    context.numerics.check_stage1_constraint || return nothing
    scale = max(maximum(abs, work.G), 1.0)
    tolerance = context.numerics.stage1_constraint_atol +
                context.numerics.stage1_constraint_rtol * scale
    linf <= tolerance || throw(ArgumentError(
        "The velocity entering stage 1 does not satisfy the prescribed divergence constraint. " *
        "Maximum |div(v)-G| = $linf, tolerance = $tolerance. " *
        "Initialize the state with make_velocity_compatible! or provide a compatible velocity."
    ))
    return nothing
end

# ==============================================================================
# MAIN INTEGRATION STEP
# ==============================================================================

"""
    integrate_step!(state, t, dt, context, workspace)

Advance `state` from `t` to `t + dt` with the four-stage IMEX fractional-step
scheme, or with `StructurePreservingSSPIMEX2` when that scheme is selected, in
which case a `StructurePreservingStepReport` is returned. With
`StructurePreservingPredictorCorrector`, one step of that scheme is taken and a
`PredictorCorrectorStepReport` is returned.

For stages `s > 1`, the operation order is

phi_s, sigma_s
      -> resource implicit solve c_s
      -> G_s
      -> K_g,s
      -> viscous velocity predictor
      -> projection: div(v_s) = G_s
      -> explicit/implicit stage tendencies.

The same stage growth field `G_s` is used by projection, material momentum
convection, interface transport, and growth kinematics.
"""
function integrate_step!(
    state::FSIState,
    t::Real,
    dt::Real,
    context::IMEXContext,
    work::IMEXWorkspace,
)
    _validate_state(state, context.metrics)
    isfinite(t) || throw(ArgumentError("t must be finite."))
    isfinite(dt) || throw(ArgumentError("dt must be finite."))
    dt > 0 || throw(ArgumentError("dt must be strictly positive."))
    if context.numerics.scheme isa StructurePreservingSSPIMEX2
        return _integrate_step_structure_preserving!(state, Float64(t), Float64(dt), context, work)
    end
    if context.numerics.scheme isa StructurePreservingPredictorCorrector
        return _integrate_step_predictor_corrector!(state, Float64(t), Float64(dt), context, work)
    end
    context.numerics.scheme isa FourStageIMEXFractionalStep || throw(ArgumentError(
        "Unsupported IMEX scheme $(typeof(context.numerics.scheme))."
    ))

    dt_f = Float64(dt)
    t_f = Float64(t)
    _copy_time_n_state!(work, state, context)

    maximum_projection_constraint_linf = 0.0
    maximum_growth_trace_error = 0.0

    for s in 1:NSTAGES
        if s == 1
            _set_stage_one!(work, state)
        else
            _build_explicit_stage!(work, s, dt_f, context)
        end

        # Resource state first: G_s may depend on c_s and must be known before
        # the velocity projection.
        diffusion_operator = _build_diffusion_operator!(work, context)
        if s > 1
            _build_resource_stage!(work, s, dt_f, context, diffusion_operator)
        end

        trace_error = _evaluate_growth!(work, context)
        maximum_growth_trace_error = max(maximum_growth_trace_error, trace_error)

        # Viscosity is evaluated from the same phi_s used to construct K_g,s.
        viscous_operator = _build_viscous_operator!(work, context)

        if s == 1
            _extract_compact_velocity!(work.uv_stage, work.U_stage, work.V_stage, context.metrics)
            constraint_linf = _stage_one_constraint_linf(work, context)
            _check_stage_one_constraint!(constraint_linf, work, context)
            maximum_projection_constraint_linf = max(
                maximum_projection_constraint_linf,
                constraint_linf,
            )
        else
            projection_result = _build_velocity_stage!(
                work,
                s,
                dt_f,
                context,
                viscous_operator,
            )
            maximum_projection_constraint_linf = max(
                maximum_projection_constraint_linf,
                projection_result.constraint_linf,
            )
        end

        # Only stages 1:3 are required as histories by this stiffly accurate
        # tableau. Stage 4 is already the final state.
        if s <= NHISTORY
            t_stage = t_f + Float64(STAGE_ABSCISSA[s]) * dt_f
            _evaluate_stage_tendencies!(
                work,
                s,
                t_stage,
                context,
                viscous_operator,
                diffusion_operator,
            )
        end
    end

    # The fourth stage is the n+1 state.
    copyto!(state.U, work.U_stage)
    copyto!(state.V, work.V_stage)
    copyto!(state.phi, work.phi_stage)
    copyto!(state.resource, work.c_stage)
    copyto!(state.sigma_xx, work.sigma_xx_stage)
    copyto!(state.sigma_yy, work.sigma_yy_stage)
    copyto!(state.sigma_xy, work.sigma_xy_stage)

    sigma_diagnostics = structure_tensor_diagnostics(
        state.sigma_xx,
        state.sigma_yy,
        state.sigma_xy,
    )

    return StepReport(
        maximum_projection_constraint_linf,
        maximum_growth_trace_error,
        minimum(state.phi),
        maximum(state.phi),
        minimum(state.resource),
        sigma_diagnostics.minimum_eigenvalue,
        sigma_diagnostics.maximum_abs_determinant_error,
        sigma_diagnostics.non_spd_count,
    )
end

# ==============================================================================
# STRUCTURE-PRESERVING SCHEME
# ==============================================================================

"""
    StructurePreservingStepReport

Diagnostics of one accepted step of `StructurePreservingSSPIMEX2`. The first
eight fields have the meaning of `StepReport`. With `M = sum_i phi_i |K_i|`
and the stage weights `b = (1/2, 1/2)`:

- `transport_cfl`: maximum stage transport CFL number;
- `biomass_change`: `M^{n+1} - M^n`;
- `biomass_production_realized`: `dt sum_s b_s sum_i phi_{s,i} (D_h v_s)_i |K_i|`;
- `biomass_production_model`: the same sum with `G_s` instead of `D_h v_s`;
- `biomass_boundary_outflow`: `dt sum_s b_s` times the net outward UWCDI flux
  through the non-periodic boundary at stage `s`;
- `biomass_balance_defect`: `change - production_realized + boundary_outflow`,
  which vanishes up to round-off;
- `maximum_divergence_residual`: `max_s ||D_h v_s - G_s||_inf`;
- `maximum_log_tensor_norm`: `r_max = max_i |Psi_i|` at `t_{n+1}`, with
  `|Psi| = sqrt(p^2 + q^2)`. The reconstructed Float64 components have errors
  in `det(sigma)` and in the smaller eigenvalue of relative size about
  `eps exp(2 r_max)`; positive definiteness of the stored components is not
  ensured for `r_max >~ 18`.
"""
struct StructurePreservingStepReport
    maximum_projection_constraint_linf::Float64
    maximum_growth_trace_error::Float64
    minimum_phi::Float64
    maximum_phi::Float64
    minimum_resource::Float64
    minimum_sigma_eigenvalue::Float64
    maximum_abs_sigma_determinant_error::Float64
    non_spd_cells::Int
    transport_cfl::Float64
    biomass_change::Float64
    biomass_production_realized::Float64
    biomass_production_model::Float64
    biomass_boundary_outflow::Float64
    biomass_balance_defect::Float64
    maximum_divergence_residual::Float64
    maximum_log_tensor_norm::Float64
end

"""
    transport_cfl_number(U, V, dt, metrics)

`max_i dt [(|U_{i-1/2,j}| + |U_{i+1/2,j}|)/dx_i + (|V_{i,j-1/2}| + |V_{i,j+1/2}|)/dy_j]`.
A forward-Euler UWCDI update with the realized-divergence source keeps
`0 <= phi <= 1` when this number does not exceed one.
"""
function transport_cfl_number(U, V, dt::Real, metrics::MeshMetrics)
    rate = 0.0
    @inbounds for j in 1:metrics.Ny, i in 1:metrics.Nx
        cell_rate = (abs(U[i, j]) + abs(U[i + 1, j])) / metrics.dx_c[i] +
                    (abs(V[i, j]) + abs(V[i, j + 1])) / metrics.dy_c[j]
        rate = max(rate, cell_rate)
    end
    return Float64(dt) * rate
end

"""
    reset_pressure_history!(workspace)

Discard the pressure-potential history of `StructurePreservingSSPIMEX2`, so
that the next step starts without a stage-2 predictor. Required whenever the
state is modified outside `integrate_step!`; `make_velocity_compatible!` calls
it.
"""
function reset_pressure_history!(work::IMEXWorkspace)
    sp = work.structure_preserving
    sp.dt_history = 0.0
    fill!(sp.potential_history, 0.0)
    fill!(sp.potential_guess, 0.0)
    return work
end

function _cell_integral(field, metrics::MeshMetrics)
    total = 0.0
    @inbounds for j in 1:metrics.Ny, i in 1:metrics.Nx
        total += field[i, j] * metrics.dx_c[i] * metrics.dy_c[j]
    end
    return total
end

function _cell_integral_product(a, b, metrics::MeshMetrics)
    total = 0.0
    @inbounds for j in 1:metrics.Ny, i in 1:metrics.Nx
        total += a[i, j] * b[i, j] * metrics.dx_c[i] * metrics.dy_c[j]
    end
    return total
end

"""Net outward UWCDI flux of `phi` through the non-periodic boundary."""
function _phase_boundary_outflow(model::PirozzoliUWCDIPhaseField, U, V, phi, metrics::MeshMetrics, bc_phi)
    fx, fy = PhaseFieldMethods._uwcdi_fluxes(model, U, V, phi, metrics, bc_phi)
    total = 0.0
    if !metrics.periodic_x
        @inbounds for j in 1:metrics.Ny
            total += (fx[metrics.Nx + 1, j] - fx[1, j]) * metrics.dy_c[j]
        end
    end
    if !metrics.periodic_y
        @inbounds for i in 1:metrics.Nx
            total += (fy[i, metrics.Ny + 1] - fy[i, 1]) * metrics.dx_c[i]
        end
    end
    return total
end

function _validate_structure_preserving_models(context::IMEXContext)
    models = context.models
    models.phase_field_method isa PirozzoliUWCDIPhaseField || throw(ArgumentError(
        "StructurePreservingSSPIMEX2 requires PirozzoliUWCDIPhaseField; " *
        "received $(typeof(models.phase_field_method))."
    ))
    models.tensor_relaxation isa NoRelaxation || throw(ArgumentError(
        "StructurePreservingSSPIMEX2 supports NoRelaxation only: Maxwell relaxation " *
        "does not preserve det(sigma) = 1."
    ))
    viscosity_active(models.viscosity) || throw(ArgumentError(
        "StructurePreservingSSPIMEX2 requires an active viscosity model."
    ))
    context.numerics.structure_extension isa Union{NoStructureExtension,GeometricStructureExtension} ||
        throw(ArgumentError(
            "StructurePreservingSSPIMEX2 supports NoStructureExtension and GeometricStructureExtension only."
        ))
    context.numerics.scheme.open_outlet && _validate_open_outlet(context)
    return nothing
end

"""Extension rate `(1 - phi)^m (kappa_0 + beta s)`."""
@inline _extension_rate(::NoStructureExtension, beta::Float64, phi::Float64, stretching::Float64) = 0.0

@inline function _extension_rate(model::GeometricStructureExtension, beta::Float64, phi::Float64, stretching::Float64)
    weight = (1.0 - clamp(phi, 0.0, 1.0))^model.exponent
    return weight * (model.max_rate + beta * stretching)
end

function _sp_load_psi!(sp::StructurePreservingWorkspace, state::FSIState)
    if sp.psi_valid &&
       state.sigma_xx == sp.sigma_xx_last &&
       state.sigma_yy == sp.sigma_yy_last &&
       state.sigma_xy == sp.sigma_xy_last
        return nothing
    end
    psi_from_sigma!(sp.psi_p_n, sp.psi_q_n, state.sigma_xx, state.sigma_yy, state.sigma_xy)
    return nothing
end

"""
Log-tensor tendency of stage `s` without the extension term: Koren transport in
the form `-div(v Psi) + Psi D_h v` and the exact log kinematics. Stage 1 also
forms `exp(-kappa_n dt/2) Psi_n`, at which its tendency is evaluated.
"""
function _sp_tensor_tendency!(work::IMEXWorkspace, s::Int, dt::Float64, context::IMEXContext, bc_p, bc_q)
    metrics = context.metrics
    sp = work.structure_preserving
    extension = context.numerics.structure_extension
    beta = context.numerics.scheme.extension_strain_weight

    du_dx, du_dy, dv_dx, dv_dy = velocity_gradient(
        work.U_stage, work.V_stage, metrics, context.bcs.U, context.bcs.V,
    )
    Kxx = StructureTensor._as_center_field(work.Kg_xx, metrics, "Kg_xx")
    Kxy = StructureTensor._as_center_field(work.Kg_xy, metrics, "Kg_xy")
    Kyx = StructureTensor._as_center_field(work.Kg_yx, metrics, "Kg_yx")
    Kyy = StructureTensor._as_center_field(work.Kg_yy, metrics, "Kg_yy")

    stretching = sp.stretching_rate[s]
    @inbounds for k in eachindex(stretching)
        A11 = du_dx[k] - Kxx[k]
        A12 = du_dy[k] - Kxy[k]
        A21 = dv_dx[k] - Kyx[k]
        A22 = dv_dy[k] - Kyy[k]
        stretching[k] = sqrt((0.5 * (A11 - A22))^2 + (0.5 * (A12 + A21))^2)
    end

    if s == 1
        @inbounds for k in eachindex(stretching)
            f = exp(-0.5 * dt * _extension_rate(extension, beta, Float64(work.phi_n[k]), stretching[k]))
            sp.relaxed_p_n[k] = f * sp.psi_p_n[k]
            sp.relaxed_q_n[k] = f * sp.psi_q_n[k]
        end
        p = sp.relaxed_p_n
        q = sp.relaxed_q_n
    else
        p = sp.psi_p_stage
        q = sp.psi_q_stage
    end

    adv_p = log_tensor_advection(p, work.U_stage, work.V_stage, metrics, bc_p)
    adv_q = log_tensor_advection(q, work.U_stage, work.V_stage, metrics, bc_q)
    divv = sp.divergence
    Ep = sp.E_psi_p[s]
    Eq = sp.E_psi_q[s]
    @inbounds for k in eachindex(p)
        kp, kq = log_kinematic_tendency(
            p[k], q[k],
            du_dx[k] - Kxx[k], du_dy[k] - Kxy[k], dv_dx[k] - Kyx[k], dv_dy[k] - Kyy[k],
        )
        Ep[k] = adv_p[k] + p[k] * divv[k] + kp
        Eq[k] = adv_q[k] + q[k] * divv[k] + kq
    end
    return nothing
end

"""
Explicit SSPRK(2,2) stages of `phi` and `Psi` with the Strang-split extension.
The stage-2 tensor seen by the momentum equation is
`exp(-kappa(phi_2, s_1) dt/2) Psi_2`; the final log tensor is
`exp(-kappa(phi_3, s_2) dt/2) Psi_3`.
"""
function _sp_build_explicit_stage!(work::IMEXWorkspace, s::Int, dt::Float64, context::IMEXContext)
    sp = work.structure_preserving
    extension = context.numerics.structure_extension
    beta = context.numerics.scheme.extension_strain_weight
    if s == 2
        @. work.phi_stage = work.phi_n + dt * work.E_phi[1]
        @. sp.psi_p_stage = sp.relaxed_p_n + dt * sp.E_psi_p[1]
        @. sp.psi_q_stage = sp.relaxed_q_n + dt * sp.E_psi_q[1]
        stretching = sp.stretching_rate[1]
        p = similar(sp.psi_p_stage)
        q = similar(sp.psi_q_stage)
        @inbounds for k in eachindex(p)
            f = exp(-0.5 * dt * _extension_rate(extension, beta, Float64(work.phi_stage[k]), stretching[k]))
            p[k] = f * sp.psi_p_stage[k]
            q[k] = f * sp.psi_q_stage[k]
        end
        sigma_from_psi!(work.sigma_xx_stage, work.sigma_yy_stage, work.sigma_xy_stage, p, q)
    elseif s == 3
        @. work.phi_stage = 0.5 * work.phi_n + 0.5 * (work.phi_stage + dt * work.E_phi[2])
        @. sp.psi_p_stage = 0.5 * sp.relaxed_p_n + 0.5 * (sp.psi_p_stage + dt * sp.E_psi_p[2])
        @. sp.psi_q_stage = 0.5 * sp.relaxed_q_n + 0.5 * (sp.psi_q_stage + dt * sp.E_psi_q[2])
        stretching = sp.stretching_rate[2]
        @inbounds for k in eachindex(stretching)
            f = exp(-0.5 * dt * _extension_rate(extension, beta, Float64(work.phi_stage[k]), stretching[k]))
            sp.psi_p_stage[k] *= f
            sp.psi_q_stage[k] *= f
        end
        sigma_from_psi!(work.sigma_xx_stage, work.sigma_yy_stage, work.sigma_xy_stage, sp.psi_p_stage, sp.psi_q_stage)
    else
        throw(ArgumentError("Invalid explicit stage $s."))
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Open outlet: half-cell momentum of the upper-edge normal velocity
# ------------------------------------------------------------------------------

"""
Check the assumptions of the outlet formulation: an x-periodic channel,
Dirichlet data for `U`, `V` and the correction potential on the upper edge,
a vanishing correction potential (`q = 0` on `Gamma`), and a tangential
velocity that is constant along `Gamma`, so that `d_x u = 0` there and the
normal viscous stress reduces to `2 mu G`.
"""
function _validate_open_outlet(context::IMEXContext)
    metrics = context.metrics
    bcs = context.bcs
    Nx = metrics.Nx
    (metrics.periodic_x && !metrics.periodic_y) || throw(ArgumentError(
        "open_outlet is implemented for an x-periodic channel with an open upper edge only."
    ))
    (bcs.correction.top isa Dirichlet && bcs.U.top isa Dirichlet && bcs.V.top isa Dirichlet) || throw(ArgumentError(
        "open_outlet requires Dirichlet data for the correction potential and for U and V on the upper edge."
    ))
    tol = 100 * eps(Float64)
    for i in 1:Nx
        abs(Float64(boundary_value(bcs.correction.top, i))) <= tol || throw(ArgumentError(
            "open_outlet requires a vanishing correction potential on the upper edge."
        ))
    end
    u_ref = Float64(boundary_value(bcs.U.top, 1))
    for i in 1:Nx
        abs(Float64(boundary_value(bcs.U.top, i)) - u_ref) <= tol * max(1.0, abs(u_ref)) || throw(ArgumentError(
            "open_outlet requires a tangential velocity that is constant along the upper edge."
        ))
    end
    return nothing
end

raw"""
Outlet operators of the stage. With `h = dy_f[Ny+1]/2`, the distance from the
last cell centre to `Gamma`, the viscous tendency of `V_Gamma` is

(\tau_{yy}|_\Gamma - \tau_{yy,N_y})/h + \partial_x \tau_{yx}|_\Gamma,
\qquad \tau_{yy}|_\Gamma = 2\mu G_\Gamma,

where `G_Gamma` is linearly extrapolated and the shear stress uses the
tangential velocity datum. The tendency is returned as
`C u + L V_Gamma + b`. `B` corrects the interior rows adjacent to `Gamma`,
which use `V_Gamma` instead of the datum `g`.
"""
function _outlet_operators(work::IMEXWorkspace, context::IMEXContext)
    metrics = context.metrics
    bcs = context.bcs
    Nx, Ny = metrics.Nx, metrics.Ny
    N = Nx * Ny
    mu = work.viscosity
    mu_corner = interpolate_center_to_corners(mu, metrics)
    h = metrics.dy_f[end] / 2.0
    dyc = metrics.dy_c[Ny]
    dyf = metrics.dy_f[Ny]
    G = work.G
    IB, JB, VB = Int[], Int[], Float64[]
    IC, JC, VC = Int[], Int[], Float64[]
    IL, JL, VL = Int[], Int[], Float64[]
    b = zeros(Nx)
    g = zeros(Nx)
    @inbounds for i in 1:Nx
        ip = i == Nx ? 1 : i + 1
        im = i == 1 ? Nx : i - 1
        g[i] = Float64(boundary_value(bcs.V.top, i))
        gU_i = Float64(boundary_value(bcs.U.top, i))
        gU_ip = Float64(boundary_value(bcs.U.top, ip))
        muc = mu[i, Ny]
        mki = mu_corner[i, Ny + 1]
        mkip = mu_corner[i + 1, Ny + 1]
        G_gamma = Ny > 1 ? G[i, Ny] + (G[i, Ny] - G[i, Ny - 1]) * h / dyf : G[i, Ny]

        # Interior rows adjacent to Gamma.
        push!(IB, N + _cell_index(i, Ny, Nx)); push!(JB, i); push!(VB, 2.0 * muc / (dyc * dyf))
        w = mki / (metrics.dx_f[i] * dyc)
        push!(IB, _cell_index(i, Ny, Nx)); push!(JB, i); push!(VB, w)
        push!(IB, _cell_index(i, Ny, Nx)); push!(JB, im); push!(VB, -w)

        # Normal stress.
        push!(IL, i); push!(JL, i); push!(VL, -2.0 * muc / (dyc * h))
        push!(IC, i); push!(JC, N + _cell_index(i, Ny, Nx)); push!(VC, 2.0 * muc / (dyc * h))
        b[i] += 2.0 * muc * G_gamma / h

        # Shear stress at the two upper corners.
        dxc = metrics.dx_c[i]
        push!(IC, i); push!(JC, _cell_index(ip, Ny, Nx)); push!(VC, -mkip / (h * dxc))
        push!(IC, i); push!(JC, _cell_index(i, Ny, Nx)); push!(VC, mki / (h * dxc))
        b[i] += (mkip * gU_ip - mki * gU_i) / (h * dxc)
        a1 = mkip / (metrics.dx_f[i + 1] * dxc)
        a0 = mki / (metrics.dx_f[i] * dxc)
        push!(IL, i); push!(JL, ip); push!(VL, a1)
        push!(IL, i); push!(JL, i); push!(VL, -a1 - a0)
        push!(IL, i); push!(JL, im); push!(VL, a0)
    end
    return (
        B=sparse(IB, JB, VB, 2N, Nx),
        C=sparse(IC, JC, VC, Nx, 2N),
        L=sparse(IL, JL, VL, Nx, Nx),
        b=b,
        g=g,
        h=h,
    )
end

"""
Explicit outlet tendency of stage `s`: the forces on the upper faces of
`force_y` minus the half-cell convection
`(V_Gamma^2 - v_Ny^2)/h + d_x(u v)|_Gamma - G_Gamma V_Gamma`.
"""
function _outlet_explicit_tendency!(work::IMEXWorkspace, s::Int, context::IMEXContext, outlet)
    metrics = context.metrics
    Nx, Ny = metrics.Nx, metrics.Ny
    V = work.V_stage
    Sy = interpolate_center_to_y_faces(work.G, metrics)
    E = work.structure_preserving.outlet_explicit[s]
    @inbounds for i in 1:Nx
        ip = i == Nx ? 1 : i + 1
        im = i == 1 ? Nx : i - 1
        vg = V[i, Ny + 1]
        vc = metrics.wB_f2cy[Ny] * V[i, Ny] + metrics.wT_f2cy[Ny] * V[i, Ny + 1]
        gU_i = Float64(boundary_value(context.bcs.U.top, i))
        gU_ip = Float64(boundary_value(context.bcs.U.top, ip))
        uv_i = gU_i * 0.5 * (V[im, Ny + 1] + vg)
        uv_ip = gU_ip * 0.5 * (vg + V[ip, Ny + 1])
        convection = (vg^2 - vc^2) / outlet.h + (uv_ip - uv_i) / metrics.dx_c[i] - Sy[i, Ny + 1] * vg
        E[i] = work.force_y[i, Ny + 1] - convection
    end
    s == 1 && copyto!(work.structure_preserving.outlet_velocity_n, view(V, :, Ny + 1))
    return nothing
end

function _outlet_implicit_history!(work::IMEXWorkspace, s::Int, context::IMEXContext, outlet)
    Ny = context.metrics.Ny
    v_gamma = Vector{Float64}(work.V_stage[:, Ny + 1])
    work.I_uv[s] .+= outlet.B * (v_gamma .- outlet.g)
    work.structure_preserving.outlet_implicit[s] .= outlet.C * work.uv_stage .+ outlet.L * v_gamma .+ outlet.b
    return nothing
end

"""Stage matrix and right-hand side of the velocity unknowns extended by `V_Gamma`."""
function _outlet_stage_system(work::IMEXWorkspace, s::Int, dt::Float64, viscous_operator, outlet)
    sp = work.structure_preserving
    Nx = length(outlet.g)
    alpha = dt * Float64(SP_A_IMPLICIT[s][s])
    lhs = _shifted_identity(viscous_operator.matrix, alpha)
    M = [lhs (-alpha .* outlet.B); (-alpha .* outlet.C) (spdiagm(0 => ones(Nx)) - alpha .* outlet.L)]
    rhs = copy(sp.outlet_velocity_n)
    for j in 1:(s - 1)
        a_exp = Float64(SP_A_EXPLICIT[s][j])
        a_imp = Float64(SP_A_IMPLICIT[s][j])
        if a_exp != 0.0 || a_imp != 0.0
            @. rhs += dt * (a_exp * sp.outlet_explicit[j] + a_imp * sp.outlet_implicit[j])
        end
    end
    rhs .+= alpha .* outlet.b
    return M, rhs
end

"""Gradient `G_x Q` of the projection correction space without boundary lifting."""
function _potential_gradient(Q, work::IMEXWorkspace, context::IMEXContext)
    sp = work.structure_preserving
    if sp.gradient_operators === nothing
        sp.gradient_operators = build_scalar_differential_operators(
            context.metrics,
            context.projection_system.bc_correction,
        )
    end
    ops = sp.gradient_operators
    metrics = context.metrics
    gx = reshape(ops.gradient_x * vec(Q), metrics.Nx + 1, metrics.Ny)
    gy = reshape(ops.gradient_y * vec(Q), metrics.Nx, metrics.Ny + 1)
    return gx, gy
end

function _pressure_predictor(work::IMEXWorkspace, s::Int, dt::Float64)
    sp = work.structure_preserving
    if s == 2
        sp.dt_history > 0.0 || return nothing
        return (dt / sp.dt_history) .* sp.potential_history
    end
    return copy(sp.stage_potential[2])
end

raw"""
Velocity stage `s` with incremental pressure correction:

(I - \alpha L) w = r_s - G_x Q_s, \qquad v_s = w - \nabla_h \delta q_s,
\qquad D_h v_s = G_s, \qquad q_s = Q_s + \delta q_s.

Faces with prescribed velocity also receive `-G_x Q_s`, so that every face of
`v_s` equals its value in the non-incremental scheme up to the potential. The
projection is applied to `w + G_x Q_s` and returns the total potential `q_s`.
With an open outlet, `V_Gamma` is solved together with `w`.
"""
function _sp_build_velocity_stage!(
    work::IMEXWorkspace,
    s::Int,
    dt::Float64,
    context::IMEXContext,
    viscous_operator,
    outlet,
)
    metrics = context.metrics
    bcs = context.bcs
    sp = work.structure_preserving
    Nx, Ny = metrics.Nx, metrics.Ny
    N = Nx * Ny

    copyto!(work.rhs_uv, work.uv_n)
    for j in 1:(s - 1)
        a_exp = Float64(SP_A_EXPLICIT[s][j])
        a_imp = Float64(SP_A_IMPLICIT[s][j])
        if a_exp != 0.0 || a_imp != 0.0
            @. work.rhs_uv += dt * (a_exp * work.E_uv[j] + a_imp * work.I_uv[j])
        end
    end
    alpha = dt * Float64(SP_A_IMPLICIT[s][s])
    @. work.rhs_uv += alpha * viscous_operator.boundary
    outlet === nothing || (work.rhs_uv .-= alpha .* (outlet.B * outlet.g))
    lhs = _shifted_identity(viscous_operator.matrix, alpha)
    indices, values = velocity_dirichlet_data(metrics, bcs.U, bcs.V)

    predictor = _pressure_predictor(work, s, dt)
    Q = predictor === nothing ? zeros(Nx, Ny) : predictor
    gx, gy = _potential_gradient(Q, work, context)
    @inbounds for j in 1:Ny, i in 1:Nx
        k = _cell_index(i, j, Nx)
        work.rhs_uv[k] -= gx[i, j]
        work.rhs_uv[N + k] -= gy[i, j]
    end

    options = context.numerics.linear_solvers
    if outlet === nothing
        lhs_bc, rhs_bc = _impose_row_dirichlet(lhs, work.rhs_uv, indices, values)
        _solve_linear_system!(
            work.uv_predictor,
            lhs_bc,
            rhs_bc,
            work.uv_n,
            options,
            options.velocity_method,
            "velocity stage $s",
        )
        _inject_compact_predictor!(work.U_stage, work.V_stage, work.uv_predictor, metrics, bcs)
    else
        M, rhs_gamma = _outlet_stage_system(work, s, dt, viscous_operator, outlet)
        rhs_ext = vcat(work.rhs_uv, rhs_gamma .- view(gy, :, Ny + 1))
        M_bc, rhs_bc = _impose_row_dirichlet(M, rhs_ext, indices, values)
        x = zeros(2N + Nx)
        _solve_linear_system!(
            x,
            M_bc,
            rhs_bc,
            vcat(work.uv_n, sp.outlet_velocity_n),
            options,
            options.velocity_method,
            "velocity stage $s",
        )
        copyto!(work.uv_predictor, view(x, 1:(2N)))
        _inject_compact_predictor!(work.U_stage, work.V_stage, work.uv_predictor, metrics, bcs)
        work.V_stage[:, Ny + 1] .= view(x, (2N + 1):(2N + Nx))
    end

    if !metrics.periodic_x
        if bcs.U.left isa Dirichlet
            @inbounds for j in 1:Ny
                work.U_stage[1, j] -= gx[1, j]
            end
        end
        @inbounds for j in 1:Ny
            work.U_stage[Nx + 1, j] -= gx[Nx + 1, j]
        end
    end
    if !metrics.periodic_y
        if bcs.V.bottom isa Dirichlet
            @inbounds for i in 1:Nx
                work.V_stage[i, 1] -= gy[i, 1]
            end
        end
        # An outlet V_Gamma is an unknown that already carries -G_x Q.
        if outlet === nothing
            @inbounds for i in 1:Nx
                work.V_stage[i, Ny + 1] -= gy[i, Ny + 1]
            end
        end
    end

    work.U_stage .+= gx
    work.V_stage .+= gy
    result = project!(
        work.U_stage,
        work.V_stage,
        work.G,
        context.projection_system,
        metrics;
        correction_guess=predictor === nothing ? sp.potential_guess : Q,
        reltol=context.numerics.projection_reltol,
        maxiter=context.numerics.projection_maxiter,
        restart=context.numerics.projection_restart,
    )
    copyto!(sp.stage_potential[s], result.correction)
    copyto!(sp.potential_guess, result.correction)
    _extract_compact_velocity!(work.uv_stage, work.U_stage, work.V_stage, metrics)
    return result
end

function _sp_check_admissible(work::IMEXWorkspace, s::Int, dt::Float64, context::IMEXContext)
    limit = context.numerics.scheme.cfl_max
    cfl = transport_cfl_number(work.U_stage, work.V_stage, dt, context.metrics)
    cfl <= limit || throw(InadmissibleTimeStep(
        s, cfl, limit, "stage velocity violates the transport CFL condition",
    ))
    return cfl
end

function _integrate_step_structure_preserving!(
    state::FSIState,
    t_f::Float64,
    dt_f::Float64,
    context::IMEXContext,
    work::IMEXWorkspace,
)
    _validate_structure_preserving_models(context)
    metrics = context.metrics
    bcs = context.bcs
    models = context.models
    scheme = context.numerics.scheme
    sp = work.structure_preserving
    bc_p, bc_q = psi_boundary_conditions(bcs.sigma, metrics)

    _copy_time_n_state!(work, state, context)
    _sp_load_psi!(sp, state)

    mass_n = _cell_integral(work.phi_n, metrics)
    production_realized = 0.0
    production_model = 0.0
    boundary_outflow = 0.0
    maximum_projection_constraint_linf = 0.0
    maximum_growth_trace_error = 0.0
    maximum_divergence_residual = 0.0
    maximum_cfl = 0.0

    for s in 1:SP_NSTAGES
        if s == 1
            _set_stage_one!(work, state)
            copyto!(sp.psi_p_stage, sp.psi_p_n)
            copyto!(sp.psi_q_stage, sp.psi_q_n)
            sigma_from_psi!(work.sigma_xx_stage, work.sigma_yy_stage, work.sigma_xy_stage, sp.psi_p_stage, sp.psi_q_stage)
        else
            _sp_build_explicit_stage!(work, s, dt_f, context)
        end

        diffusion_operator = _build_diffusion_operator!(work, context)
        if s > 1
            _build_resource_stage!(
                work, s, dt_f, context, diffusion_operator;
                explicit_tableau=SP_A_EXPLICIT,
                implicit_tableau=SP_A_IMPLICIT,
            )
        end
        trace_error = _evaluate_growth!(work, context)
        maximum_growth_trace_error = max(maximum_growth_trace_error, trace_error)
        viscous_operator = _build_viscous_operator!(work, context)
        outlet = scheme.open_outlet ? _outlet_operators(work, context) : nothing

        if s == 1
            _extract_compact_velocity!(work.uv_stage, work.U_stage, work.V_stage, metrics)
            constraint_linf = _stage_one_constraint_linf(work, context)
            _check_stage_one_constraint!(constraint_linf, work, context)
            maximum_projection_constraint_linf = max(maximum_projection_constraint_linf, constraint_linf)
        else
            projection_result = _sp_build_velocity_stage!(work, s, dt_f, context, viscous_operator, outlet)
            maximum_projection_constraint_linf = max(
                maximum_projection_constraint_linf,
                projection_result.constraint_linf,
            )
        end

        sp.divergence .= divergence(work.U_stage, work.V_stage, metrics)
        maximum_divergence_residual = max(maximum_divergence_residual, maximum(abs, sp.divergence .- work.G))

        if s <= SP_NHISTORY
            maximum_cfl = max(maximum_cfl, _sp_check_admissible(work, s, dt_f, context))
            t_stage = t_f + SP_STAGE_ABSCISSA[s] * dt_f
            _momentum_explicit_tendency!(work, s, t_stage, context)
            outlet === nothing || _outlet_explicit_tendency!(work, s, context, outlet)

            work.E_phi[s] .= phase_field_rhs(
                models.phase_field_method,
                work.U_stage,
                work.V_stage,
                work.phi_stage,
                sp.divergence,
                metrics,
                bcs.phi,
            )
            weight = SP_WEIGHTS[s] * dt_f
            production_realized += weight * _cell_integral_product(work.phi_stage, sp.divergence, metrics)
            production_model += weight * _cell_integral_product(work.phi_stage, work.G, metrics)
            boundary_outflow += weight * _phase_boundary_outflow(
                models.phase_field_method, work.U_stage, work.V_stage, work.phi_stage, metrics, bcs.phi,
            )

            _resource_explicit_tendency!(work, s, context)
            _sp_tensor_tendency!(work, s, dt_f, context, bc_p, bc_q)
            (all(isfinite, sp.E_psi_p[s]) && all(isfinite, sp.E_psi_q[s])) || throw(InadmissibleTimeStep(
                s, maximum_cfl, scheme.cfl_max, "non-finite log-tensor tendency",
            ))
            _implicit_histories!(work, s, viscous_operator, diffusion_operator)
            outlet === nothing || _outlet_implicit_history!(work, s, context, outlet)
        end
    end

    (all(isfinite, sp.psi_p_stage) && all(isfinite, sp.psi_q_stage)) || throw(InadmissibleTimeStep(
        SP_NSTAGES, maximum_cfl, scheme.cfl_max, "non-finite log tensor",
    ))

    # The last stage is the n+1 state.
    copyto!(state.U, work.U_stage)
    copyto!(state.V, work.V_stage)
    copyto!(state.phi, work.phi_stage)
    copyto!(state.resource, work.c_stage)
    copyto!(state.sigma_xx, work.sigma_xx_stage)
    copyto!(state.sigma_yy, work.sigma_yy_stage)
    copyto!(state.sigma_xy, work.sigma_xy_stage)

    copyto!(sp.psi_p_n, sp.psi_p_stage)
    copyto!(sp.psi_q_n, sp.psi_q_stage)
    copyto!(sp.sigma_xx_last, state.sigma_xx)
    copyto!(sp.sigma_yy_last, state.sigma_yy)
    copyto!(sp.sigma_xy_last, state.sigma_xy)
    sp.psi_valid = true
    copyto!(sp.potential_history, sp.stage_potential[SP_NSTAGES])
    sp.dt_history = dt_f

    change = _cell_integral(state.phi, metrics) - mass_n
    sigma_diagnostics = structure_tensor_diagnostics(state.sigma_xx, state.sigma_yy, state.sigma_xy)

    return StructurePreservingStepReport(
        maximum_projection_constraint_linf,
        maximum_growth_trace_error,
        minimum(state.phi),
        maximum(state.phi),
        minimum(state.resource),
        sigma_diagnostics.minimum_eigenvalue,
        sigma_diagnostics.maximum_abs_determinant_error,
        sigma_diagnostics.non_spd_count,
        maximum_cfl,
        change,
        production_realized,
        production_model,
        boundary_outflow,
        change - production_realized + boundary_outflow,
        maximum_divergence_residual,
        maximum(hypot.(sp.psi_p_n, sp.psi_q_n)),
    )
end

"""
    integrate_step_admissible!(state, t, dt, context, workspace) -> (report, dt_taken, rejections)

Call `integrate_step!` and, on `InadmissibleTimeStep`, halve `dt` and retry, at
most `scheme.max_rejections` times. Only accepted steps modify `state`. For
schemes other than `StructurePreservingSSPIMEX2` and
`StructurePreservingPredictorCorrector` no retry is attempted.
"""
function integrate_step_admissible!(
    state::FSIState,
    t::Real,
    dt::Real,
    context::IMEXContext,
    work::IMEXWorkspace,
)
    scheme = context.numerics.scheme
    max_rejections = scheme isa Union{StructurePreservingSSPIMEX2,StructurePreservingPredictorCorrector} ?
        scheme.max_rejections : 0
    trial = Float64(dt)
    rejections = 0
    while true
        try
            report = integrate_step!(state, t, trial, context, work)
            return report, trial, rejections
        catch err
            if err isa InadmissibleTimeStep && rejections < max_rejections
                rejections += 1
                trial *= 0.5
                continue
            end
            rethrow()
        end
    end
end

include("StructurePreservingPredictorCorrector.jl")
include("ClassifiedDomainPredictorCorrector.jl")
include("ClosedDomainPredictorCorrector.jl")
include("PartiallyOpenPredictorCorrector.jl")

end # module TimeIntegrationIMEX
