# ==============================================================================
# Twisted expansion: growth with a localized material twist (manufactured solution)
# ==============================================================================
#
# The exact motion x = R_t(E_t(a)) on the unit x-periodic channel composes an
# expansion E_t with a smooth, area-preserving twist R_t supported in the disk
# of radius 0.16 about (0.5, 0.4) (reference.jl). Two indicators:
#
#   --phase=uniform   phi = 1; E_t is the homogeneous expansion of
#                     ../homogeneous_expansion (nutrient c(t), stretch d(t))
#   --phase=graded    phi_0(X, Y) = 0.65 + 0.15 cos(2 pi X) + 0.15 Y, c = 1 kept
#                     by the nutrient source S_c = C(phi, 1) + G(phi, 1)
#
# The body force that makes the motion an exact solution is sampled at the
# velocity points (manufactured_forcing.jl).
#
# Usage, from the repository root:
#
#   julia --project=benchmarks benchmarks/twisted_expansion/run.jl
#   julia --project=benchmarks benchmarks/twisted_expansion/run.jl --phase=graded --mode=time
#   julia --project=benchmarks benchmarks/twisted_expansion/run.jl --mode=smoke --grids=16 --Re=10
#
# Studies (--mode, or its original spelling --study). Each study sets T, the
# grids, the step counts and (stiff) Pe before the command-line overrides:
#
#   smoke   N = 16, 32 to T = 0.05 with 16 steps, errors against the exact solution
#   time    N = 16 to T = 1, 64 to 512 steps, errors against the semi-discrete
#           reference on the same grid (2048 substeps, checked against 1024)
#   stiff   Pe = 1e-3 (theta close to 1), N = 16 to T = 0.05 with 16 steps:
#           positivity and the nutrient balance with the source, no order
#
# Spatial refinement (N >= 32 to T = 1) is not a default study; it is run with
# explicit --grids and --step_counts.
#
# Outputs: output_directory/<phase>-<study>/manifest.toml and errors.csv.
# Observed ratios are computed from the measured errors; no rate is assumed.

isdefined(@__MODULE__, :BenchmarkUtilities) ||
    include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))

module TwistedExpansionBenchmark

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

using ..BenchmarkUtilities
using EulerianFSI
using LinearAlgebra
using Printf
using ForwardDiff
using EulerianFSI.TransportConstitutive: AbstractBodyForce
import EulerianFSI.TransportConstitutive: body_force!

# Exact solution (closed-form maps differentiated with ForwardDiff; it never
# calls the solver) and the sampled manufactured body force.
include(joinpath(@__DIR__, "reference.jl"))
include(joinpath(@__DIR__, "manufactured_forcing.jl"))

export twisted_expansion_parameters, twisted_expansion_study!, twisted_reference, build_twisted_expansion,
       twisted_expansion_errors

# ==============================================================================
# 1. Physical parameters
# ==============================================================================
#
# The twist (centre (0.5, 0.4), radius 0.16, angle t^2 beta(r^2/R^2)) and the
# graded profile are fixed by the manufactured solution (reference.jl).

physical_parameters() = Pair{String,Any}[
    "phase" => "uniform",            # indicator: uniform (phi = 1) | graded
    "Re" => 5.0,                     # Reynolds number: viscosity 1/Re
    "Ca" => 10 / 7,                  # Cauchy number: elastic modulus 1/Ca
    "Pe" => 10.0,                    # Peclet number of the nutrient: diffusivity 1/Pe
    "Da_g" => 0.6,                   # growth G = Da_g phi c/(K_G + c)
    "K_G" => 1.0,
    "Da_c" => 0.2,                   # consumption Da_c phi c/(K_C + c)
    "K_C" => 1.0,
]

# ==============================================================================
# 2. Numerical parameters
# ==============================================================================

numerical_parameters() = Pair{String,Any}[
    "study" => "smoke",              # study: smoke | time | stiff
    # Mesh and time steps: every N of `grids` with every count of `step_counts`
    "grids" => [16.0, 32.0],         # N of the N x N grids
    "step_counts" => [16.0],         # equal steps over [0, T] (no Courant target, no retries)
    "T" => 0.05,                     # final time
    # Phase field and scheme
    "delta_normal" => 0.01,          # UWCDI regularization of the interface normal
    "cfl_max" => 1.0,                # admissible transport Courant number of the scheme
    # Quadrature of the exact face and cell means, and of the nutrient source
    "quadrature_points" => 8,
    "quadrature_subdivisions" => 2,
    "source_quadrature_points" => 4,
    "source_quadrature_subdivisions" => 2,
    # Reference
    "reference_substeps" => 4096,    # RK4 substeps of the semi-discrete reference (time study)
    # Output (relative to the repository root)
    "output_directory" => "outputs/benchmarks/growth/twisted_expansion",
]

"""
Parameters of the twisted expansion (sections 1 and 2). `phase` is `uniform`
or `graded`; `grids` and `step_counts` list the runs (equal steps over
`[0, T]`, no Courant target, no retries). The quadrature settings apply to the
exact face and cell means.
"""
twisted_expansion_parameters() =
    CaseParameters("twisted_expansion", 1, vcat(physical_parameters(), numerical_parameters(), solver_option_parameters()))

# ==============================================================================
# 3. Computational domain and mesh
# ==============================================================================
#
# The unit channel [0, 1]^2, periodic in x, with a fixed wall at y = 0 and the
# open boundary Gamma at y = 1, on N x N uniform cells. The simulation itself
# is built on this grid by `build_channel_simulation` (common/Runner.jl).

"""The uniform `N x N` grid of the unit channel."""
channel_grid(N::Integer) = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)

# ==============================================================================
# 4. Initial conditions
# ==============================================================================
#
# The initial and boundary data, the body force and the nutrient source are
# those of the exact solution of the parameters.

"""The exact solution of the parameters (with the homogeneous expansion for the uniform phase)."""
function twisted_reference(p::CaseParameters)
    if p["phase"] == "uniform"
        ref = homogeneous_expansion_reference(Da_g=p["Da_g"], Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"],
                                              c0=1.0, T=max(p["T"], 1.0))
        return TwistedExpansion(:uniform_phase; expansion=ref, Re=p["Re"], Ca=p["Ca"], Da_g=p["Da_g"],
                                Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"])
    elseif p["phase"] == "graded"
        return TwistedExpansion(:graded_phase; Re=p["Re"], Ca=p["Ca"], Da_g=p["Da_g"], Da_c=p["Da_c"],
                                K_G=p["K_G"], K_C=p["K_C"])
    end
    throw(ArgumentError("phase must be uniform or graded."))
end

"""
Initial state: the cell means of `phi_0` (one for the uniform phase), `c = 1`,
`B = I` (`Psi = 0`), and the exact face means of the velocity at `t = 0`,
which `build_channel_simulation` projects to the compatible space.
"""
function twisted_initial_state(p::CaseParameters, tw::TwistedExpansion, grid)
    N = grid.Nx
    n, m = p["quadrature_points"], p["quadrature_subdivisions"]
    phi = tw.variant === :graded_phase ? cell_averages((x, y) -> phi_label(tw, x, y), grid; n=n, subdivisions=m) :
                                         ones(N, N)
    U, V = face_mean_velocities((x, y) -> twist_velocity(tw, [x, y], 0.0)[1],
                                (x, y) -> twist_velocity(tw, [x, y], 0.0)[2], grid; n=n, subdivisions=m)
    return (phi=phi, resource=ones(N, N), U=U, V=V)
end

# ==============================================================================
# 5. Boundary conditions
# ==============================================================================

"""
Boundary data on `Gamma`: `p_Gamma = 0`, and the exact `phi`, `B` and `c` on
`Gamma` as inflow data (unused while the flow leaves everywhere); zero
diffusive flux on both boundaries. The graded phase also carries the nutrient
source of section 6, which the scheme takes with its boundary data.
"""
function twisted_boundary(p::CaseParameters, tw::TwistedExpansion, grid)
    top(x, t) = twist_fields(tw, [x, 1.0], t)
    sigma_in = (xx=(x, t) -> top(x, t).B[1, 1], yy=(x, t) -> top(x, t).B[2, 2], xy=(x, t) -> top(x, t).B[1, 2])
    boundary_kwargs = (outlet_pressure=0.0, phi_inflow=(x, t) -> top(x, t).phi, sigma_inflow=sigma_in,
                       resource_inflow=(x, t) -> top(x, t).c)
    if tw.variant === :graded_phase
        boundary_kwargs = merge(boundary_kwargs, (resource_source=nutrient_source(p, tw, grid),))
    end
    return OpenChannelBoundaryData(; boundary_kwargs...)
end

# ==============================================================================
# 6. Physical and constitutive models
# ==============================================================================

"""
Models: `phi`-independent viscosity `1/Re` and diffusivity `1/Pe` (both
relative coefficients equal to one), elastic modulus `1/Ca`, the saturating
growth and consumption of the parameters, and the manufactured body force
sampled at the MAC points.
"""
function twisted_models(p::CaseParameters, tw::TwistedExpansion, N::Integer)
    return FSIModels(
        growth_source=SaturatingResourceGrowth(p["Da_g"], p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
        viscosity=ConstantViscosity(1 / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / p["Pe"]),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=phase_field_method(p, N),
        body_force=ManufacturedBodyForce((x, y, t) -> twist_force(tw, [x, y], t)),
    )
end

"""
Exact cell means of a source `f(x, y, t)` at the stage times requested by the
scheme (a callable `t -> matrix`), cached for the last `capacity` times since
consecutive steps share a stage time. The cells are evaluated on the Julia
threads of the session (`julia -t n`); the means do not depend on their
number.
"""
mutable struct CellMeanSource{F,G}
    f::F
    grid::G
    n::Int
    subdivisions::Int
    capacity::Int
    times::Vector{Float64}
    values::Vector{Matrix{Float64}}
    evaluations::Int
end

CellMeanSource(f, grid; n::Integer, subdivisions::Integer, capacity::Integer=4) =
    CellMeanSource(f, grid, Int(n), Int(subdivisions), Int(capacity), Float64[], Matrix{Float64}[], 0)

function (source::CellMeanSource)(t::Real)
    k = findfirst(==(Float64(t)), source.times)
    k === nothing || return source.values[k]
    values = cell_averages((x, y) -> source.f(x, y, t), source.grid; n=source.n, subdivisions=source.subdivisions,
                           threaded=Threads.nthreads() > 1)
    source.evaluations += 1
    push!(source.times, Float64(t))
    push!(source.values, values)
    if length(source.times) > source.capacity
        popfirst!(source.times)
        popfirst!(source.values)
    end
    return values
end

"""
The manufactured nutrient source of the graded phase,
`S_c = C(phi_ref, 1) + G(phi_ref, 1)` of the exact indicator (not of the
computed one), as exact cell means (`source_quadrature_points`,
`source_quadrature_subdivisions`).
"""
nutrient_source(p::CaseParameters, tw::TwistedExpansion, grid) =
    CellMeanSource((x, y, t) -> twist_resource_source(tw, [x, y], t), grid;
                   n=p["source_quadrature_points"], subdivisions=p["source_quadrature_subdivisions"])

# ==============================================================================
# 7. Numerical method
# ==============================================================================
#
# StructurePreservingPredictorCorrector with the admissible Courant number
# cfl_max (built by `build_channel_simulation`), and the UWCDI phase-field
# transport of the indicator.

"""The phase-field method: UWCDI with the regularization `delta_normal`."""
phase_field_method(p::CaseParameters, N::Integer) = PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"])

# ==============================================================================
# 8. Time integration
# ==============================================================================

"""Equal steps `T/steps` over `[0, T]`: no Courant target and no retries."""
fixed_steps(T::Real, steps::Integer) = ControllerSettings(dt_max=T / steps, cfl_target=Inf, max_rejections=0)

"""
    build_twisted_expansion(p, tw; N, steps) -> (sim, initialization)

The twisted expansion on an `N x N` grid with `steps` equal steps over
`[0, T]` (sections 3-7). `initialization` reports the size of the projection
of the initial face means to the compatible space.
"""
function build_twisted_expansion(p::CaseParameters, tw::TwistedExpansion; N::Integer, steps::Integer)
    grid = channel_grid(N)
    initial = twisted_initial_state(p, tw, grid)
    return build_channel_simulation(p; N=N, boundary=twisted_boundary(p, tw, grid), models=twisted_models(p, tw, N),
                                    phi=initial.phi, resource=initial.resource, U=initial.U, V=initial.V,
                                    settings=fixed_steps(p["T"], steps), cfl_max=p["cfl_max"])
end

# ==============================================================================
# 9. Diagnostics and output
# ==============================================================================

"""
    twisted_expansion_errors(sim, tw, p) -> NamedTuple

Absolute errors at the current time (maximum norms):

- `U`, `V`: against the exact face means of the velocity;
- `phi`, `resource`: against the exact cell means;
- `B`: stored tensor components against the exact `B` at the cell centres
  (pointwise; the scheme's tensor is a cell value of `exp(Psi)`);
- `elastic_stress`: `phi_h/Ca (B_h - I)` against `phi/Ca (B - I)` at the centres;
- `pressure`: the diagnostic pressure (the exact pressure is zero);
- `outlet`: the outlet velocities `V[:, N + 1]` against the exact face means
  on `Gamma`, and `outlet_modes`, the largest error of the amplitudes of the
  horizontal Fourier modes `k = 1, ..., N/2` of that profile.
"""
function twisted_expansion_errors(sim::Simulation, tw::TwistedExpansion, p::CaseParameters)
    t = sim.controller.t
    grid = sim.grid
    N = grid.Nx
    s = sim.state
    n, m = p["quadrature_points"], p["quadrature_subdivisions"]
    Ue, Ve = face_mean_velocities((x, y) -> twist_velocity(tw, [x, y], t)[1],
                                  (x, y) -> twist_velocity(tw, [x, y], t)[2], grid; n=n, subdivisions=m)
    phi_e = tw.variant === :graded_phase ?
        cell_averages((x, y) -> twist_fields(tw, [x, y], t).phi, grid; n=n, subdivisions=m) : ones(N, N)
    c_e = tw.variant === :graded_phase ? ones(N, N) : fill(twist_fields(tw, [0.5, 0.9], t).c, N, N)
    B_err = 0.0
    S_err = 0.0
    for j in 1:N, i in 1:N
        f = twist_fields(tw, [grid.x_p[i], grid.y_p[j]], t)
        Bh = [s.sigma_xx[i, j] s.sigma_xy[i, j]; s.sigma_xy[i, j] s.sigma_yy[i, j]]
        B_err = max(B_err, maximum(abs, Bh .- f.B))
        S_err = max(S_err, maximum(abs, s.phi[i, j] / p["Ca"] .* (Bh .- [1 0; 0 1]) .- f.elastic))
    end
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    outlet_error = s.V[:, N + 1] .- Ve[:, N + 1]
    modes = [abs(sum(outlet_error[i] * cis(-2pi * k * grid.x_p[i]) for i in 1:N)) / N for k in 1:(N ÷ 2)]
    errors = (
        U = maximum(abs, s.U .- Ue), V = maximum(abs, s.V .- Ve),
        phi = maximum(abs, s.phi .- phi_e), resource = maximum(abs, s.resource .- c_e),
        B = B_err, elastic_stress = S_err, pressure = maximum(abs, pressure),
        outlet = maximum(abs, outlet_error), outlet_modes = maximum(modes),
    )
    return merge(errors, (state = max(errors.U, errors.V, errors.phi, errors.resource, errors.B),))
end

"""Step statistics of `run_fixed_steps!` written in the error tables."""
const STATS_COLUMNS = ["theta_min", "theta_max", "dt_lambda_max", "phase_defect", "complement_defect",
                       "mixture_defect", "resource_defect", "phi_min", "phi_max", "resource_min",
                       "constraint", "log_tensor_max"]

# ==============================================================================
# 10. Studies and command-line entry point
# ==============================================================================

"""
Defaults of each study (applied before the command-line overrides):

- `smoke`: `N = 16, 32` to `T = 0.05` with 16 steps; errors against the
  exact solution;
- `time`: `N = 16`, `T = 1`, 64 to 512 steps (theta = 1/2 for the default
  parameters); errors against the semi-discrete reference on the same grid
  (2048 reference substeps, checked against 1024);
- `stiff`: `Pe = 1e-3` (theta close to 1), `N = 16` to `T = 0.05` with 16
  steps: positivity and the resource balance with the source, no order.

Spatial refinement (`N >= 32` to `T = 1`) is not a default study; it is run
only with explicit `--grids` and `--step_counts`.
"""
function twisted_expansion_study!(p::CaseParameters, study::AbstractString)
    p["study"] = study
    if study == "smoke"
        p["T"] = 0.05; p["grids"] = [16.0, 32.0]; p["step_counts"] = [16.0]
    elseif study == "time"
        p["T"] = 1.0; p["grids"] = [16.0]; p["step_counts"] = [64.0, 128.0, 256.0, 512.0]
        p["reference_substeps"] = 2048
    elseif study == "stiff"
        p["T"] = 0.05; p["Pe"] = 1e-3; p["grids"] = [16.0]; p["step_counts"] = [16.0]
    else
        throw(ArgumentError("Unknown study $study; use smoke, time or stiff."))
    end
    return p
end

"""
    main(args)

Command-line entry point: `--phase=uniform|graded`, `--mode=<study>` (or
`--study=<study>`) and `--name=value` overrides of any parameter of sections
1 and 2.
"""
function main(args)
    args = configure_blas_threads!(args)
    args = rename_option(args, "mode" => "study")
    p = twisted_expansion_parameters()
    p["phase"] = option_value(args, "phase", "uniform")
    twisted_expansion_study!(p, option_value(args, "study", "smoke"))
    apply_overrides!(p, args)
    tw = twisted_reference(p)
    directory = joinpath(repository_root(), p["output_directory"], "$(p["phase"])-$(p["study"])")
    mkpath(directory)
    write_run_manifest(joinpath(directory, "manifest.toml"), p)
    against_reference = p["study"] == "time"
    error_columns = against_reference ? ["phi", "psi", "resource", "U", "V", "pressure", "state"] :
        ["U", "V", "phi", "resource", "B", "elastic_stress", "pressure", "outlet", "outlet_modes", "state"]
    columns = vcat(["N", "steps", "dt", "status", "rejections", "wall_seconds", "force_evaluations",
                    "initial_constraint", "projection_change_max"], error_columns,
                   ["state_ratio", "pressure_ratio"], STATS_COLUMNS,
                   against_reference ? ["reference_substeps", "reference_change"] : String[])
    rows = []
    for N in Int.(p["grids"])
        reference_state, reference_change = nothing, NaN
        if against_reference
            sim0, _ = build_twisted_expansion(p, tw; N=N, steps=Int(p["step_counts"][1]))
            z0 = semidiscrete_state(sim0)
            nsub = p["reference_substeps"]
            elapsed = @elapsed begin
                reference_state = semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=nsub)
                coarse = semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=nsub ÷ 2)
            end
            reference_change = maximum(maximum(abs, getfield(reference_state, f) .- getfield(coarse, f))
                                       for f in fieldnames(SemidiscreteState))
            @printf("N = %d: semi-discrete reference with %d substeps, change against %d: %.3e (%.1f s)\n",
                    N, nsub, nsub ÷ 2, reference_change, elapsed)
        end
        for steps in Int.(p["step_counts"])
            sim, init = build_twisted_expansion(p, tw; N=N, steps=steps)
            result = run_fixed_steps!(sim, p["T"])
            errors = if result.status !== :completed
                NamedTuple{Tuple(Symbol.(error_columns))}(ntuple(_ -> NaN, length(error_columns)))
            elseif against_reference
                semidiscrete_errors(sim, reference_state)
            else
                twisted_expansion_errors(sim, tw, p)
            end
            row = Dict{String,Any}("N" => N, "steps" => steps, "dt" => p["T"] / steps,
                                   "status" => String(result.status), "rejections" => result.rejections,
                                   "wall_seconds" => result.wall_seconds,
                                   "force_evaluations" => sim.context.models.body_force.evaluations,
                                   "initial_constraint" => init.constraint_linf,
                                   "projection_change_max" => init.projection_change_max,
                                   "reference_substeps" => p["reference_substeps"],
                                   "reference_change" => reference_change)
            for c in error_columns
                row[c] = getfield(errors, Symbol(c))
            end
            for c in STATS_COLUMNS
                row[c] = result.stats[c]
            end
            push!(rows, row)
            @printf("N = %3d  steps = %4d  %-9s  state = %.3e  pressure = %.3e  theta in [%.3f, %.3f]  projection %.1e  (%.1f s)\n",
                    N, steps, result.status, row["state"], row["pressure"], row["theta_min"], row["theta_max"],
                    row["projection_change_max"], result.wall_seconds)
            isempty(result.message) || println("    ", result.message)
            against_reference || @printf("    U %.3e  V %.3e  phi %.3e  c %.3e  B %.3e  elastic %.3e  outlet %.3e (modes %.3e)\n",
                                         row["U"], row["V"], row["phi"], row["resource"], row["B"],
                                         row["elastic_stress"], row["outlet"], row["outlet_modes"])
        end
    end
    for key in ("state", "pressure")
        for k in eachindex(rows)
            rows[k]["$(key)_ratio"] = k == 1 ? NaN : rows[k - 1][key] / rows[k][key]
        end
    end
    table = CSVTable(joinpath(directory, "errors.csv"), columns)
    foreach(r -> write_row!(table, r), rows)
    close_table!(table)
    for r in rows[2:end]
        @printf("  N = %3d  steps = %4d  state ratio %.3f  pressure ratio %.3f\n",
                r["N"], r["steps"], r["state_ratio"], r["pressure_ratio"])
    end
end

end # module TwistedExpansionBenchmark

# Run the selected study only when this file is executed as a script; including
# it (from the tests or the REPL) only defines the module.
if abspath(PROGRAM_FILE) == @__FILE__
    TwistedExpansionBenchmark.main(ARGS)
end
