# Biofilm growth in an x-periodic channel with an open upper edge.
#
# Configuration (unit square, x-periodic):
#   - biofilm cap phi = 1 for (x - 0.5)^2 + y^2 <= R^2 on the lower wall;
#   - lower wall: no-slip and impermeable (v = 0, dq/dn = 0);
#   - upper edge: open, q = 0 and u = 0, so that the net outflow balances the
#     volumetric growth, int_Omega G dV = int_top v.n dS;
#   - nutrient: c = 1 on the upper edge, no flux through the wall;
#   - growth G = phi g_max c/(K + c), isotropic growth tensor K_g = (G/2) I,
#     saturating consumption;
#   - elastic stress phi G_e (sigma - I), constant viscosity, no relaxation.
#
# The default `--scheme=sp` uses StructurePreservingSSPIMEX2 with the open
# outlet; `--scheme=fractional_step` runs the four-stage IMEX fractional-step
# scheme on the same problem.
#
# Usage:
#   julia --project=. scripts/benchmarks/run_biofilm_growth.jl \
#         [--scheme=sp|fractional_step] [--N=32] [--T=4] [--dt=...] [--open-outlet=true|false] \
#         [--solver=iterative|direct] [--max-rejections=30] [--output-root=...]
#
# The diagnostics written up to a failure are kept, and a failed simulation
# exits with status 1.

using LinearAlgebra
using Printf

using EulerianFSI

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))

Base.@kwdef mutable struct GrowthConfig
    N::Int = 32
    T::Float64 = 4.0
    dt::Float64 = NaN                  # default 0.1/N
    scheme::Symbol = :sp
    open_outlet::Bool = true           # :sp only
    max_rejections::Int = 30           # :sp only
    radius::Float64 = 0.3
    g_max::Float64 = 0.4
    K_growth::Float64 = 0.5
    consumption::Float64 = 0.05
    K_consumption::Float64 = 0.5
    diffusivity::Float64 = 0.01
    viscosity::Float64 = 0.05
    elastic_modulus::Float64 = 0.5
    extension_rate::Float64 = 20.0
    extension_exponent::Float64 = 4.0
    solver::Symbol = :iterative        # :iterative (GMRES, AMG projection) or :direct
    output_root::String = joinpath(ROOT, "outputs", "benchmarks", "biofilm_growth")
end

function parse_args!(cfg::GrowthConfig, args)
    for arg in args
        occursin("=", arg) || throw(ArgumentError("Options take the form --name=value: $arg"))
        key, value = split(arg, "=", limit=2)
        if key == "--N"
            cfg.N = parse(Int, value)
        elseif key == "--T"
            cfg.T = parse(Float64, value)
        elseif key == "--dt"
            cfg.dt = parse(Float64, value)
        elseif key == "--scheme"
            cfg.scheme = Symbol(lowercase(value))
        elseif key == "--open-outlet"
            cfg.open_outlet = parse(Bool, value)
        elseif key == "--g-max"
            cfg.g_max = parse(Float64, value)
        elseif key == "--elastic-modulus"
            cfg.elastic_modulus = parse(Float64, value)
        elseif key == "--max-rejections"
            cfg.max_rejections = parse(Int, value)
        elseif key == "--solver"
            cfg.solver = Symbol(lowercase(value))
        elseif key == "--output-root"
            cfg.output_root = abspath(value)
        else
            throw(ArgumentError("Unknown command-line option: $arg"))
        end
    end
    cfg.scheme in (:sp, :fractional_step) || throw(ArgumentError("--scheme must be sp or fractional_step."))
    cfg.solver in (:iterative, :direct) || throw(ArgumentError("--solver must be iterative or direct."))
    cfg.N >= 8 || throw(ArgumentError("N must be at least 8."))
    cfg.T > 0 || throw(ArgumentError("T must be positive."))
    return cfg
end

function growth_boundary_conditions()
    px = Periodic()
    wall = Dirichlet(0.0)
    bc_u = BoundaryConditionSetup(px, px, wall, wall)
    bc_v = BoundaryConditionSetup(px, px, wall, wall)
    bc_q = BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0))
    bc_phi = BoundaryConditionSetup(px, px, Neumann(0.0), Neumann(0.0))
    bc_c = BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(1.0))
    bc_s = BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(1.0))
    bc_sxy = BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0))
    return FSIBoundaryConditions(bc_u, bc_v, bc_q, bc_phi, bc_c, (xx=bc_s, yy=bc_s, xy=bc_sxy))
end

cell_integral(f, m) = sum(f[i, j] * m.dx_c[i] * m.dy_c[j] for i in 1:m.Nx, j in 1:m.Ny)

function run_benchmark(cfg::GrowthConfig)
    N = cfg.N
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=true, periodic_y=false)
    bcs = growth_boundary_conditions()
    models = FSIModels(
        growth_source=SaturatingResourceGrowth(cfg.g_max, cfg.K_growth),
        growth_tensor=IsotropicGrowthTensor(),
        viscosity=ConstantViscosity(cfg.viscosity),
        diffusivity=ConstantDiffusivity(cfg.diffusivity),
        resource_consumption=SaturatingResourceConsumption(cfg.consumption, cfg.K_consumption),
        tensor_relaxation=NoRelaxation(),
        elastic_stress=LinearInternalTensorStress(cfg.elastic_modulus),
        phase_field_method=PirozzoliUWCDIPhaseField(1.0),
    )
    scheme = cfg.scheme === :sp ?
        StructurePreservingSSPIMEX2(open_outlet=cfg.open_outlet, max_rejections=cfg.max_rejections) :
        FourStageIMEXFractionalStep()
    linear_solvers = cfg.solver === :direct ?
        LinearSolverOptions(velocity_method=:direct, resource_method=:direct) :
        LinearSolverOptions(
            velocity_method=:gmres,
            resource_method=:gmres,
            reltol=1e-10,
            maxiter=800,
            restart=100,
            direct_fallback=true,
            fallback_reltol=1e-8,
        )
    numerics = IMEXNumerics(
        scheme=scheme,
        linear_solvers=linear_solvers,
        structure_extension=GeometricStructureExtension(cfg.extension_rate, cfg.extension_exponent),
        projection_reltol=1e-12,
    )
    context = build_imex_context(metrics, bcs, models; numerics=numerics, use_projection_amg=(cfg.solver === :iterative))
    work = allocate_imex_workspace(metrics)

    phi = [((x - 0.5)^2 + y^2 <= cfg.radius^2) ? 1.0 : 0.0 for x in grid.x_p, y in grid.y_p]
    state = FSIState(zeros(N + 1, N), zeros(N, N + 1), phi, ones(N, N), ones(N, N), ones(N, N), zeros(N, N))
    make_velocity_compatible!(state, context, work)
    fill!(work.correction, 0.0)

    dt0 = isnan(cfg.dt) ? 0.1 / N : cfg.dt
    tag = cfg.scheme === :sp ? (cfg.open_outlet ? "sp_open_outlet" : "sp") : "fractional_step"
    output_dir = joinpath(cfg.output_root, "$(tag)_$(cfg.solver)_N$(N)")
    mkpath(output_dir)

    mass0 = cell_integral(state.phi, metrics)
    t = 0.0
    step = 0
    worst = (det=0.0, min_eig=Inf, phi_min=Inf, phi_max=-Inf, div=0.0, defect=0.0, r_max=0.0)
    status = "completed"
    wall0 = time()
    io = open(joinpath(output_dir, "steps.csv"), "w")
    println(io, "step,time,dt,rejections,min_phi,max_phi,max_abs_det_minus_1,min_sigma_eigenvalue,non_spd_cells," *
                "max_divergence_residual,biomass,biomass_change,biomass_production_realized,biomass_boundary_outflow," *
                "biomass_balance_defect,transport_cfl,outlet_flux,min_resource,max_log_tensor_norm")
    try
        while t < cfg.T - 1e-12
            dt = min(dt0, cfg.T - t)
            mass_before = cell_integral(state.phi, metrics)
            if cfg.scheme === :sp
                report, dt, rejections = integrate_step_admissible!(state, t, dt, context, work)
                change = report.biomass_change
                production = report.biomass_production_realized
                outflow = report.biomass_boundary_outflow
                defect = report.biomass_balance_defect
                cfl = report.transport_cfl
                divergence_residual = report.maximum_divergence_residual
                r_max = report.maximum_log_tensor_norm
            else
                report = integrate_step!(state, t, dt, context, work)
                rejections = 0
                change = cell_integral(state.phi, metrics) - mass_before
                production = outflow = defect = NaN
                cfl = transport_cfl_number(state.U, state.V, dt, metrics)
                divergence_residual = report.maximum_projection_constraint_linf
                r_max = NaN
            end
            t += dt
            step += 1
            worst = (
                det=max(worst.det, report.maximum_abs_sigma_determinant_error),
                min_eig=min(worst.min_eig, report.minimum_sigma_eigenvalue),
                phi_min=min(worst.phi_min, report.minimum_phi),
                phi_max=max(worst.phi_max, report.maximum_phi),
                div=max(worst.div, divergence_residual),
                defect=isnan(defect) ? worst.defect : max(worst.defect, abs(defect)),
                r_max=isnan(r_max) ? worst.r_max : max(worst.r_max, r_max),
            )
            outlet_flux = sum(state.V[i, N + 1] * metrics.dx_c[i] for i in 1:N)
            @printf(io, "%d,%.10e,%.10e,%d,%.16e,%.16e,%.6e,%.6e,%d,%.6e,%.16e,%.16e,%.16e,%.16e,%.6e,%.6e,%.16e,%.6e,%.6e\n",
                step, t, dt, rejections, report.minimum_phi, report.maximum_phi,
                report.maximum_abs_sigma_determinant_error, report.minimum_sigma_eigenvalue, report.non_spd_cells,
                divergence_residual, cell_integral(state.phi, metrics), change, production, outflow, defect, cfl,
                outlet_flux, report.minimum_resource, r_max)
        end
    catch err
        status = "failed at t = $(t): " * sprint(showerror, err)
        println(stderr, status)
    finally
        close(io)
    end

    mass = cell_integral(state.phi, metrics)
    elastic_energy = cell_integral(
        0.5 * cfg.elastic_modulus .* state.phi .* (state.sigma_xx .+ state.sigma_yy .- 2.0),
        metrics,
    )
    open(joinpath(output_dir, "summary.txt"), "w") do s
        println(s, "scheme = ", cfg.scheme === :sp ? "StructurePreservingSSPIMEX2" : "FourStageIMEXFractionalStep")
        cfg.scheme === :sp && println(s, "open_outlet = ", cfg.open_outlet)
        println(s, "N = $N\nT = $(cfg.T)\nstatus = $status\nsteps = $step\nwall_seconds = $(time() - wall0)")
        println(s, "biomass_initial = $mass0\nbiomass_final = $mass\nbiomass_relative_growth = $((mass - mass0) / mass0)")
        println(s, "elastic_energy_final = $elastic_energy")
        println(s, "max_abs_det_minus_1 = $(worst.det)\nmin_sigma_eigenvalue = $(worst.min_eig)")
        println(s, "min_phi = $(worst.phi_min)\nmax_phi = $(worst.phi_max)")
        println(s, "max_divergence_residual = $(worst.div)")
        if cfg.scheme === :sp
            println(s, "max_step_biomass_balance_defect = $(worst.defect)")
            println(s, "max_log_tensor_norm = $(worst.r_max)")
        end
    end
    print(read(joinpath(output_dir, "summary.txt"), String))
    return status == "completed"
end

"""Run the benchmark and return the process exit status: 0 on completion, 1 on failure."""
main(args) = run_benchmark(parse_args!(GrowthConfig(), args)) ? 0 : 1

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
