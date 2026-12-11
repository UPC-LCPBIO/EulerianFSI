# ==============================================================================
# Homogeneous expansion of a material filling the x-periodic channel
# ==============================================================================
#
# A material fills the unit channel (phi = 1) and expands by nutrient-driven
# growth G = Da_g c/(K_G + c), while it consumes the nutrient. The fields are
# horizontally homogeneous: u = (0, g y), B = diag(1/d, d), p = a (1 - y^2),
# with (c, d) the solution of a scalar ODE system (reference.jl). The reduced
# diffusion control (phi = 1, no growth, u = 0) checks the nutrient transport
# alone against the decay of a cosine mode.
#
# Usage, from the repository root:
#
#   julia --project=benchmarks benchmarks/homogeneous_expansion/run.jl
#   julia --project=benchmarks benchmarks/homogeneous_expansion/run.jl --mode=time
#   julia --project=benchmarks benchmarks/homogeneous_expansion/run.jl --mode=space --grids=16,32 --Pe=5
#
# Studies (--mode, or its original spelling --variant). Each study sets the
# grids, step counts and Peclet number below before the command-line
# overrides are applied, so every value can still be overridden:
#
#   smoke      N = 8, 16, 64 steps to T = 1, errors against the exact solution
#   space      N = 16, 32, 64, 1024 steps (theta = 1/2 at every grid)
#   time       N = 16, 64 to 512 steps, errors against the semi-discrete
#              reference on the same grid (reference_substeps RK4 substeps)
#   stiff      Pe = 1e-3 (theta > 1/2), N = 16, 32 to 256 steps; no order expected
#   diffusion  the diffusion control, Pe = Pe_values, N = 16, 32, 16 to 64 steps
#              to diffusion_T
#
# Outputs: output_directory/<study>/manifest.toml and errors.csv. Observed
# ratios and orders are computed from the measured errors and the actual h or
# dt; no rate is assumed.

isdefined(@__MODULE__, :BenchmarkUtilities) ||
    include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))

module HomogeneousExpansionBenchmark

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

using ..BenchmarkUtilities
using EulerianFSI
using Printf

# Exact solution of the scaled model: scalar formulas and a BigFloat RK4
# integration of (c, d); it never calls the solver.
include(joinpath(@__DIR__, "reference.jl"))

export homogeneous_expansion_parameters, homogeneous_expansion_variant!, build_homogeneous_expansion,
       homogeneous_expansion_errors, build_diffusion_control, diffusion_control_errors

# ==============================================================================
# 1. Physical parameters
# ==============================================================================

physical_parameters() = Pair{String,Any}[
    "Re" => 5.0,                     # Reynolds number: viscosity 1/Re
    "Ca" => 10 / 7,                  # Cauchy number: elastic modulus 1/Ca
    "Pe" => 10.0,                    # Peclet number of the nutrient: diffusivity 1/Pe
    "Da_g" => 0.6,                   # growth G = Da_g phi c/(K_G + c)
    "K_G" => 1.0,
    "Da_c" => 0.2,                   # consumption Da_c phi c/(K_C + c)
    "K_C" => 1.0,
    "c0" => 1.0,                     # initial nutrient
    "Pe_values" => [1.0, 0.01],      # Peclet numbers of the diffusion control
]

# ==============================================================================
# 2. Numerical parameters
# ==============================================================================

numerical_parameters() = Pair{String,Any}[
    "variant" => "smoke",            # study: smoke | space | time | stiff | diffusion
    # Mesh and time steps: every N of `grids` with every count of `step_counts`
    "grids" => [8.0, 16.0],          # N of the N x N grids
    "step_counts" => [64.0],         # equal steps over [0, T] (no Courant target, no retries)
    "T" => 1.0,                      # final time
    "diffusion_T" => 0.1,            # final time of the diffusion control
    # Phase field and scheme
    "delta_normal" => 0.01,          # UWCDI regularization of the interface normal
    "cfl_max" => 1.0,                # admissible transport Courant number of the scheme
    # References
    "reference_substeps" => 4096,    # RK4 substeps of the semi-discrete reference (time study)
    "reference_tolerance" => 1e-20,  # refinement tolerance of the exact (c, d)
    # Output (relative to the repository root)
    "output_directory" => "outputs/benchmarks/growth/homogeneous_expansion",
]

"""
Parameters of the homogeneous expansion (sections 1 and 2). `steps` fixes the
number of equal steps over `[0, T]` (no Courant target, no retries); `grids`
and `step_counts` list the runs of a variant.
"""
homogeneous_expansion_parameters() =
    CaseParameters("homogeneous_expansion", 1, vcat(physical_parameters(), numerical_parameters(), solver_option_parameters()))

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

"""
Initial state of the expansion: `phi = 1`, `c = c0`, `B = I` (`Psi = 0`), and
the exact velocity `(0, g(0) y)` at the faces.
"""
function expansion_initial_state(p::CaseParameters, ref::HomogeneousExpansionReference, grid)
    N = grid.Nx
    g0 = expansion_state(ref, 0.0; Re=p["Re"], Ca=p["Ca"]).g
    return (phi=ones(N, N), resource=fill(p["c0"], N, N), U=zeros(N + 1, N),
            V=[g0 * y for x in grid.x_p, y in grid.y_v])
end

"""
Initial state of the diffusion control: `phi = 1`, zero velocity and the cell
averages of `1 + 0.9 cos(pi y)`.
"""
function diffusion_initial_state(grid, Pe::Real)
    N = grid.Nx
    return (phi=ones(N, N), resource=diffusion_cosine_cell_averages(grid, 0.0; Pe=Pe), U=zeros(N + 1, N),
            V=zeros(N, N + 1))
end

# ==============================================================================
# 5. Boundary conditions
# ==============================================================================

"""
Boundary data of the expansion on `Gamma`: `p_Gamma = 0`, and as inflow data
(never used, since the flow leaves everywhere) those of the exact solution:
`phi_in = 1`, `sigma_in = diag(1/d, d)`, `c_in = c`. Zero diffusive flux on
both boundaries.
"""
function expansion_boundary(p::CaseParameters, ref::HomogeneousExpansionReference)
    Re, Ca = p["Re"], p["Ca"]
    exact(t) = expansion_state(ref, t; Re=Re, Ca=Ca)
    return OpenChannelBoundaryData(
        outlet_pressure=0.0, phi_inflow=1.0,
        sigma_inflow=(xx=(x, t) -> 1 / exact(t).d, yy=(x, t) -> exact(t).d, xy=0.0),
        resource_inflow=(x, t) -> exact(t).c,
    )
end

"""Boundary data of the diffusion control: `p_Gamma = 0`, zero diffusive flux on both boundaries."""
diffusion_boundary() = OpenChannelBoundaryData(outlet_pressure=0.0, phi_inflow=1.0, resource_inflow=1.0)

# ==============================================================================
# 6. Physical and constitutive models
# ==============================================================================

"""
Saturating growth and consumption, constant viscosity `1/Re` and diffusivity
`1/Pe`, and the linear internal-tensor stress with modulus `1/Ca`.
"""
function expansion_models(p::CaseParameters, N::Integer; Pe=p["Pe"])
    return FSIModels(
        growth_source=SaturatingResourceGrowth(p["Da_g"], p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
        viscosity=ConstantViscosity(1 / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / Pe),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=phase_field_method(p, N),
    )
end

"""The diffusion control: no growth or consumption, diffusivity `1/Pe`."""
function diffusion_models(p::CaseParameters, N::Integer, Pe::Real)
    return FSIModels(
        viscosity=ConstantViscosity(1 / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / Pe),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=phase_field_method(p, N),
    )
end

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
    build_homogeneous_expansion(p, ref; N, steps) -> (sim, initialization)

The homogeneous expansion on an `N x N` grid with `steps` equal steps over
`[0, T]` (sections 3-7). The initial velocity is projected to the compatible
space; `initialization` reports the size of that projection.
"""
function build_homogeneous_expansion(p::CaseParameters, ref::HomogeneousExpansionReference; N::Integer,
                                     steps::Integer)
    grid = channel_grid(N)
    initial = expansion_initial_state(p, ref, grid)
    return build_channel_simulation(p; N=N, boundary=expansion_boundary(p, ref), models=expansion_models(p, N),
        phi=initial.phi, resource=initial.resource, U=initial.U, V=initial.V,
        settings=fixed_steps(p["T"], steps), cfl_max=p["cfl_max"])
end

"""
    build_diffusion_control(p; N, steps, Pe, T) -> (sim, initialization)

The reduced diffusion problem: `phi = 1`, no growth or consumption, zero
velocity, zero diffusive flux on both boundaries, diffusivity `1/Pe` and the
initial cell averages of `1 + 0.9 cos(pi y)`, over `[0, T]` with `steps`
equal steps.
"""
function build_diffusion_control(p::CaseParameters; N::Integer, steps::Integer, Pe::Real, T::Real)
    grid = channel_grid(N)
    initial = diffusion_initial_state(grid, Pe)
    sim, init = build_channel_simulation(p; N=N, boundary=diffusion_boundary(), models=diffusion_models(p, N, Pe),
        phi=initial.phi, resource=initial.resource, U=initial.U, V=initial.V, settings=fixed_steps(T, steps),
        cfl_max=p["cfl_max"])
    return sim, init
end

# ==============================================================================
# 9. Diagnostics and output
# ==============================================================================

"""
Errors of a homogeneous-expansion run against the exact solution at the
current time (maximum norms): `phi - 1`; the resource; `U`; `V - g y` at the
faces; the logarithm against `diag(-log d, log d)`; `sigma_yy - d`; the
diagnostic pressure against `p` at the cell centres; and the total resource
against `c`.
"""
function homogeneous_expansion_errors(sim::Simulation, ref::HomogeneousExpansionReference, p::CaseParameters)
    t = sim.controller.t
    e = expansion_state(ref, t; Re=p["Re"], Ca=p["Ca"])
    grid = sim.grid
    s = sim.state
    cache = predictor_corrector_cache(sim.work)
    V_exact = [e.g * y for x in grid.x_p, y in grid.y_v]
    p_exact = [e.pressure_coefficient * (1 - y^2) for x in grid.x_p, y in grid.y_p]
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    errors = (
        phi = maximum(abs, s.phi .- 1),
        resource = maximum(abs, s.resource .- e.c),
        U = maximum(abs, s.U),
        V = maximum(abs, s.V .- V_exact),
        psi = max(maximum(abs, cache.psi_p .- e.psi_p), maximum(abs, cache.psi_q)),
        sigma_yy = maximum(abs, s.sigma_yy .- e.d),
        pressure = maximum(abs, pressure .- p_exact),
        total_resource = abs(cell_integral(s.resource, sim.metrics) - e.c),
    )
    state = max(errors.phi, errors.resource, errors.U, errors.V, errors.psi)
    return merge(errors, (state = state, d = e.d, c = e.c, g = e.g))
end

"""Maximum and W-weighted L2 errors of the resource against the exact cell averages."""
function diffusion_control_errors(sim::Simulation, Pe::Real)
    exact = diffusion_cosine_cell_averages(sim.grid, sim.controller.t; Pe=Pe)
    difference = sim.state.resource .- exact
    return (resource_max = maximum(abs, difference), resource_l2 = cell_norm(difference, sim.metrics),
            velocity_max = max(maximum(abs, sim.state.U), maximum(abs, sim.state.V)),
            phi = maximum(abs, sim.state.phi .- 1))
end

_observed(e, h) = [NaN; [log(e[k - 1] / e[k]) / log(h[k - 1] / h[k]) for k in 2:length(e)]]
_ratio(e) = [NaN; [e[k - 1] / e[k] for k in 2:length(e)]]

"""Step statistics of `run_fixed_steps!` written in the error tables."""
const STATS_COLUMNS = ["theta_min", "theta_max", "dt_lambda_max", "phase_defect", "complement_defect",
                       "mixture_defect", "resource_defect", "phi_min", "phi_max", "resource_min",
                       "constraint", "log_tensor_max"]

# ==============================================================================
# 10. Studies and command-line entry point
# ==============================================================================

"""
Defaults of each variant (applied before the command-line overrides):

- `smoke`: `N = 8, 16`, 64 steps; errors against the exact solution;
- `space`: `N = 16, 32, 64`, 1024 steps (dt lambda <= 2, theta = 1/2, at
  every grid); errors against the exact solution;
- `time`: `N = 16`, 64 to 512 steps (theta = 1/2 throughout); errors against
  the semi-discrete reference on the same grid;
- `stiff`: `Pe = 1e-3` (dt lambda far above 2, so theta > 1/2), `N = 16`,
  32 to 256 steps; errors against the exact solution, no order expected;
- `diffusion`: the reduced diffusion control (`phi = 1`, no growth or
  consumption, `u = 0`), `Pe = 1, 0.01`, `N = 16, 32`, 16 to 64 steps over
  the same `T = diffusion_T` for both Peclet numbers (with `T` scaled by
  `Pe` the two problems would coincide in scaled time); for `Pe = 0.01` the
  mode has decayed by `exp(-pi^2 T/Pe)` and the run checks the stiff limit
  (`theta` close to 1).
"""
function homogeneous_expansion_variant!(p::CaseParameters, variant::AbstractString)
    p["variant"] = variant
    if variant == "smoke"
        p["grids"] = [8.0, 16.0]; p["step_counts"] = [64.0]
    elseif variant == "space"
        p["grids"] = [16.0, 32.0, 64.0]; p["step_counts"] = [1024.0]
    elseif variant == "time"
        p["grids"] = [16.0]; p["step_counts"] = [64.0, 128.0, 256.0, 512.0]
    elseif variant == "stiff"
        p["Pe"] = 1e-3; p["grids"] = [16.0]; p["step_counts"] = [32.0, 64.0, 128.0, 256.0]
    elseif variant == "diffusion"
        p["grids"] = [16.0, 32.0]; p["step_counts"] = [16.0, 32.0, 64.0]; p["Pe_values"] = [1.0, 0.01]
    else
        throw(ArgumentError("Unknown variant $variant; use smoke, space, time, stiff or diffusion."))
    end
    return p
end

function run_expansion(p, ref, directory)
    variant = p["variant"]
    grids = Int.(p["grids"])
    step_counts = Int.(p["step_counts"])
    against_reference = variant == "time"
    error_columns = against_reference ?
        ["phi", "psi", "resource", "U", "V", "pressure", "state"] :
        ["phi", "resource", "U", "V", "psi", "sigma_yy", "pressure", "total_resource", "state"]
    columns = vcat(["N", "steps", "dt", "status", "rejections", "wall_seconds"], error_columns,
                   ["state_ratio", "state_order", "pressure_ratio", "pressure_order"], STATS_COLUMNS,
                   against_reference ? ["reference_substeps", "reference_change"] : String[])
    table = CSVTable(joinpath(directory, "errors.csv"), columns)
    rows = []
    for N in grids
        reference_state = nothing
        reference_change = NaN
        if against_reference
            sim0, _ = build_homogeneous_expansion(p, ref; N=N, steps=step_counts[1])
            z0 = semidiscrete_state(sim0)
            nsub = p["reference_substeps"]
            reference_state = semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=nsub)
            coarse = semidiscrete_reference(sim0.context, z0, 0.0, p["T"]; substeps=nsub ÷ 2)
            reference_change = maximum(maximum(abs, getfield(reference_state, f) .- getfield(coarse, f))
                                       for f in fieldnames(SemidiscreteState))
            @printf("N = %d: semi-discrete reference with %d substeps, change against %d: %.3e\n",
                    N, nsub, nsub ÷ 2, reference_change)
        end
        for steps in step_counts
            sim, init = build_homogeneous_expansion(p, ref; N=N, steps=steps)
            result = run_fixed_steps!(sim, p["T"])
            errors = if result.status !== :completed
                NamedTuple{Tuple(Symbol.(error_columns))}(ntuple(_ -> NaN, length(error_columns)))
            elseif against_reference
                semidiscrete_errors(sim, reference_state)
            else
                homogeneous_expansion_errors(sim, ref, p)
            end
            row = Dict{String,Any}("N" => N, "steps" => steps, "dt" => p["T"] / steps,
                                   "status" => String(result.status), "rejections" => result.rejections,
                                   "wall_seconds" => result.wall_seconds,
                                   "reference_substeps" => p["reference_substeps"], "reference_change" => reference_change)
            for c in error_columns
                row[c] = getfield(errors, Symbol(c))
            end
            for c in STATS_COLUMNS
                row[c] = result.stats[c]
            end
            push!(rows, row)
            @printf("N = %3d  steps = %4d  %-9s  state = %.3e  pressure = %.3e  theta in [%.3f, %.3f]  max dt lambda = %.2f\n",
                    N, steps, result.status, row["state"], row["pressure"], row["theta_min"], row["theta_max"],
                    row["dt_lambda_max"])
            isempty(result.message) || println("    ", result.message)
        end
    end
    # Observed ratios along the refinement direction of the variant.
    h = [length(grids) > 1 ? 1 / r["N"] : r["dt"] for r in rows]
    for key in ("state", "pressure")
        e = [r[key] for r in rows]
        ratio, order = _ratio(e), _observed(e, h)
        for (k, r) in enumerate(rows)
            r["$(key)_ratio"] = ratio[k]
            r["$(key)_order"] = order[k]
        end
    end
    for r in rows
        write_row!(table, r)
    end
    close_table!(table)
    for r in rows
        @printf("  N = %3d  steps = %4d  state ratio %.3f (order %.2f)  pressure ratio %.3f (order %.2f)\n",
                r["N"], r["steps"], r["state_ratio"], r["state_order"], r["pressure_ratio"], r["pressure_order"])
    end
    return rows
end

function run_diffusion(p, directory)
    columns = ["Pe", "N", "steps", "T", "status", "resource_max", "resource_l2", "velocity_max", "phi",
               "theta_min", "theta_max", "dt_lambda_max", "resource_min", "resource_defect"]
    table = CSVTable(joinpath(directory, "errors.csv"), columns)
    for Pe in p["Pe_values"], N in Int.(p["grids"]), steps in Int.(p["step_counts"])
        T = p["diffusion_T"]
        sim, _ = build_diffusion_control(p; N=N, steps=steps, Pe=Pe, T=T)
        result = run_fixed_steps!(sim, T)
        e = diffusion_control_errors(sim, Pe)
        row = Dict{String,Any}("Pe" => Pe, "N" => N, "steps" => steps, "T" => T, "status" => String(result.status),
                               "resource_max" => e.resource_max, "resource_l2" => e.resource_l2,
                               "velocity_max" => e.velocity_max, "phi" => e.phi)
        for c in ("theta_min", "theta_max", "dt_lambda_max", "resource_min", "resource_defect")
            row[c] = result.stats[c]
        end
        write_row!(table, row)
        @printf("Pe = %-5g N = %3d  steps = %3d  %-9s  max error %.3e  L2 %.3e  theta in [%.3f, %.3f]  min c %.4f\n",
                Pe, N, steps, result.status, e.resource_max, e.resource_l2, row["theta_min"], row["theta_max"],
                row["resource_min"])
    end
    close_table!(table)
end

"""
    main(args)

Command-line entry point: `--mode=<study>` (or `--variant=<study>`) and
`--name=value` overrides of any parameter of sections 1 and 2.
"""
function main(args)
    args = configure_blas_threads!(args)
    args = rename_option(args, "mode" => "variant")
    p = homogeneous_expansion_parameters()
    homogeneous_expansion_variant!(p, option_value(args, "variant", "smoke"))
    apply_overrides!(p, args)
    directory = joinpath(repository_root(), p["output_directory"], p["variant"])
    mkpath(directory)
    if p["variant"] == "diffusion"
        write_run_manifest(joinpath(directory, "manifest.toml"), p)
        run_diffusion(p, directory)
        return
    end
    ref = homogeneous_expansion_reference(Da_g=p["Da_g"], Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"],
                                          c0=p["c0"], T=p["T"], tolerance=p["reference_tolerance"])
    @printf("Reference: %d RK4 steps in BigFloat, refinement change %.2e, closed-form identity defect %.2e\n",
            ref.steps, ref.refinement_change, ref.identity_defect)
    write_run_manifest(joinpath(directory, "manifest.toml"), p; extra=Dict(
        "reference" => Dict("rk4_steps" => ref.steps, "refinement_change" => ref.refinement_change,
                            "identity_defect" => ref.identity_defect),
    ))
    run_expansion(p, ref, directory)
end

end # module HomogeneousExpansionBenchmark

# Run the selected study only when this file is executed as a script; including
# it (from the tests or the REPL) only defines the module.
if abspath(PROGRAM_FILE) == @__FILE__
    HomogeneousExpansionBenchmark.main(ARGS)
end
