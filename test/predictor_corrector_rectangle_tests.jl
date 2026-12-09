using Test
using LinearAlgebra
using EulerianFSI
using EulerianFSI.OpenChannelOperators
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.LogStructureTensor

# The predictor-corrector on x-periodic rectangles [0, Lx] x [0, Ly] with
# square cells: the configuration gate, equivalence with the unit square by
# tiling, second order in time against a semi-discrete reference, and bounds,
# constraints and balances with Courant-limited steps.

const _RTI = EulerianFSI.TimeIntegrationIMEX

function _rect_metrics(Lx, Ly, Nx, Ny; stretch_x=:uniform, stretch_y=:uniform, periodic_x=true, periodic_y=false)
    grid = generate_grid(Lx, Ly, Nx, Ny; stretch_x=stretch_x, stretch_y=stretch_y)
    return grid, build_mesh_metrics(grid; periodic_x=periodic_x, periodic_y=periodic_y)
end

_rect_context(metrics, models, boundary) = build_imex_context(metrics, models;
    numerics=IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary)))

# The closures of the scheme tests, with alpha = 1/h and a normal regularization
# well above rounding, so that the normals of fields that agree to rounding
# agree to rounding.
function _rect_models(h; delta_normal=0.01)
    return FSIModels(growth_source=SaturatingResourceGrowth(0.5, 1.0), viscosity=HarmonicPhaseViscosity(0.1, 0.5),
                     diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
                     resource_consumption=SaturatingResourceConsumption(0.3, 1.0),
                     elastic_stress=LinearInternalTensorStress(0.5),
                     phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=delta_normal))
end

# Data of period one in x, so that [0, k] x [0, 1] carries k copies of the
# problem on the unit square.
_rect_periodic_boundary() = OpenChannelBoundaryData(
    phi_inflow=(x, t) -> 0.2 + 0.1 * sin(2pi * x),
    resource_inflow=(x, t) -> 0.9 + 0.05 * cos(2pi * x),
    outlet_pressure=(x, t) -> 0.1 * sin(2pi * x) + 0.2 * t,
    resource_wall=Dirichlet((x, t) -> 0.5 + 0.1 * cos(2pi * x)),
    resource_source=(x, y, t) -> 0.1 * (1 + sin(2pi * x)) * y,
)

# A disk of solid at height 0.4 in every unit of x, with a resource, a log
# tensor and a velocity guess of period one in x.
function _rect_periodic_state(grid)
    distance(x, y) = hypot(abs(mod(x, 1.0) - 0.5), y - 0.4)
    phi = [0.5 + 0.45 * tanh((0.25 - distance(x, y)) / 0.08) for x in grid.x_p, y in grid.y_p]
    c = [1.0 + 0.3 * cos(2pi * x) * y for x in grid.x_p, y in grid.y_p]
    p = [0.3 * cos(2pi * x) * y for x in grid.x_p, y in grid.y_p]
    q = [0.2 * sin(2pi * x) * (1 - y) for x in grid.x_p, y in grid.y_p]
    sxx, syy, sxy = similar(p), similar(p), similar(p)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    U = [0.2 * sin(2pi * x) * cos(pi * y) for x in grid.x_u, y in grid.y_p]
    U[end, :] .= U[1, :]
    V = [0.1 * sin(2pi * x) * y for x in grid.x_p, y in grid.y_v]
    V[:, 1] .= 0.0
    return FSIState(U, V, phi, c, sxx, syy, sxy)
end

function _rect_check_report(report, scale)
    @test 0.0 <= report.minimum_provisional_phi && report.maximum_provisional_phi <= 1.0
    @test 0.0 <= report.minimum_phi && report.maximum_phi <= 1.0
    @test report.minimum_resource >= 0 && report.minimum_provisional_resource >= 0
    @test report.provisional_constraint_linf <= 1e-12 && report.constraint_linf <= 1e-12
    @test abs(report.phase_balance_defect) <= 1e-14 * scale
    @test abs(report.complement_balance_defect) <= 1e-14 * scale
    @test abs(report.mixture_balance_defect) <= 1e-14 * scale
    @test abs(report.resource_balance_defect) <= 1e-13 * scale
    @test report.non_spd_cells == 0
end

@testset "Predictor-corrector: the x-periodic rectangle gate" begin
    models = _rect_models(1 / 6)
    numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector())
    accepted(m) = build_imex_context(m, models; numerics=numerics).scheme_operators isa ClassifiedMACOperators
    refused(m) = try
        build_imex_context(m, models; numerics=numerics)
        false
    catch e
        e isa ArgumentError
    end
    # Uniform square cells on any rectangle, with at least three cells in each
    # direction; the unit square is the case Lx = Ly = 1.
    for (Lx, Ly, Nx, Ny) in ((1.0, 1.0, 3, 3), (2.0, 1.0, 12, 6), (1.0, 2.0, 4, 8), (0.6, 1.0, 3, 5),
                             (2.0, 2.0, 5, 5), (1.5, 0.5, 9, 3), (4.0, 1.0, 16, 4))
        @test accepted(_rect_metrics(Lx, Ly, Nx, Ny)[2])
    end
    # Anisotropic cells, too few cells, non-uniform spacing, other periodicity.
    @test refused(_rect_metrics(2.0, 1.0, 5, 5)[2])                       # cells 0.4 x 0.2
    @test refused(_rect_metrics(1.0, 1.0, 5, 6)[2])
    @test refused(_rect_metrics(2 / 3, 1.0, 2, 3)[2])                     # square cells, Nx = 2
    @test refused(_rect_metrics(1.0, 0.4, 5, 2)[2])                       # square cells, Ny = 2
    @test refused(_rect_metrics(2.0, 1.0, 10, 5; stretch_y=:chebyshev_edges)[2])
    @test refused(_rect_metrics(2.0, 1.0, 10, 5; periodic_x=false)[2])
    @test refused(_rect_metrics(2.0, 1.0, 10, 5; periodic_y=true)[2])
    err = try build_imex_context(_rect_metrics(2.0, 1.0, 5, 5)[2], models; numerics=numerics); nothing catch e; e end
    @test err isa ArgumentError && occursin("square", err.msg) && occursin("x-periodic rectangle", err.msg)
end

@testset "Predictor-corrector: a periodic rectangle reproduces the tiled unit square" begin
    # [0, k] x [0, 1] with kN x N cells against k copies of the N x N unit
    # square. Operators, data and fields agree cell by cell; the sparse
    # factorizations of the larger systems order their operations differently,
    # so the agreement is to rounding, not bitwise.
    tile_cells(A, k) = repeat(A, k, 1)
    tile_faces(A, k) = vcat(repeat(A[1:end-1, :], k, 1), A[end:end, :])
    dt, steps = 0.01, 12
    for (N, k) in ((8, 2), (6, 3))
        square, rectangle = map((1, k)) do copies
            grid, metrics = _rect_metrics(Float64(copies), 1.0, copies * N, N)
            context = _rect_context(metrics, _rect_models(1 / N), _rect_periodic_boundary())
            work = allocate_imex_workspace(metrics)
            state = _rect_periodic_state(grid)
            make_velocity_compatible!(state, context, work)
            inflow = any(<(0), state.V[:, end]) && any(>(0), state.V[:, end])
            reports = [integrate_step!(state, (n - 1) * dt, dt, context, work) for n in 1:steps]
            pressure = diagnostic_pressure(state, steps * dt, context, work)
            (state=state, work=work, reports=reports, pressure=pressure, inflow=inflow)
        end
        @test square.inflow && rectangle.inflow                 # inflow on part of Gamma
        s, r = square.state, rectangle.state
        @test maximum(abs, r.U .- tile_faces(s.U, k)) <= 1e-13
        @test maximum(abs, r.V .- tile_cells(s.V, k)) <= 1e-13
        for f in (:phi, :resource, :sigma_xx, :sigma_yy, :sigma_xy)
            @test maximum(abs, getfield(r, f) .- tile_cells(getfield(s, f), k)) <= 1e-13
        end
        pcs, pcr = square.work.predictor_corrector, rectangle.work.predictor_corrector
        @test maximum(abs, pcr.psi_p .- tile_cells(pcs.psi_p, k)) <= 1e-13
        @test maximum(abs, pcr.psi_q .- tile_cells(pcs.psi_q, k)) <= 1e-13
        @test maximum(abs, rectangle.pressure .- tile_cells(square.pressure, k)) <= 1e-13
        for (a, b) in zip(square.reports, rectangle.reports)
            @test a.theta == b.theta == 0.5
            @test abs(a.transport_cfl - b.transport_cfl) <= 1e-13
            @test abs(k * a.ledger.growth_production[1] - b.ledger.growth_production[1]) <= 1e-13 * k
            @test abs(k * a.ledger.phase_outflow[2] - b.ledger.phase_outflow[2]) <= 1e-13 * k
            @test abs(k * a.ledger.resource_source[2] - b.ledger.resource_source[2]) <= 1e-13 * k
            _rect_check_report(b, k)
        end
    end
end

# Fixed-grid temporal errors on [0, Lx] x [0, Ly] against the classical
# Runge-Kutta solution of the reduced semi-discrete system, as in the
# verification on the unit square: affine material fields with the ranges of
# that fixture, inflow and outflow data, a time-dependent Dirichlet resource
# datum and outlet pressure. The velocity is the projection of a smooth field,
# so that no face velocity changes sign and no limiter branch changes along
# the trajectory, as the order argument assumes (both were checked for these
# grids). With a rough velocity the trajectory may cross limiter branches; the
# error then still decreases, but the ratios fluctuate.
function _rect_order_study(Lx, Ly, Nx, Ny; T=0.008, counts=(8, 16, 32))
    m = Nx * Ny
    h = Lx / Nx
    sigma_in = sigma_from_psi(0.04, -0.03)
    boundary = OpenChannelBoundaryData(
        phi_inflow=0.25,
        sigma_inflow=(xx=sigma_in[1], yy=sigma_in[2], xy=sigma_in[3]),
        resource_inflow=0.8,
        resource_outlet=Dirichlet((x, t) -> 0.6 + 0.1 * t),
        outlet_pressure=(x, t) -> 0.05 * sin(2pi * x / Lx) + 0.4 * t,
    )
    grid, metrics = _rect_metrics(Lx, Ly, Nx, Ny)
    models = FSIModels(
        growth_source=SaturatingResourceGrowth(1.0, 1.0),
        resource_consumption=SaturatingResourceConsumption(0.7, 1.0),
        viscosity=ConstantViscosity(0.04),
        diffusivity=ConstantDiffusivity(0.06),
        elastic_stress=LinearInternalTensorStress(1.0),
        phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=0.01),
    )
    context = _rect_context(metrics, models, boundary)
    ops = context.scheme_operators
    W = ops.cell_volume
    B = Matrix(ops.H) / Matrix(ops.D * ops.H)            # lift: D B = I
    P = I - B * Matrix(ops.D)                            # projection onto ker D along ran H
    lift_defect = max(maximum(abs, Matrix(ops.D) * B - I), maximum(abs, P * Matrix(ops.H)))

    sx, sy = 3 / Nx, 3 / Ny
    phi0 = [0.32 + 0.03sx * (i - 1) + 0.04sy * (j - 1) for i in 1:Nx, j in 1:Ny]
    p0 = [0.09 + 0.013sx * (i - 1) - 0.008sy * (j - 1) for i in 1:Nx, j in 1:Ny]
    q0 = [-0.06 + 0.007sy * (j - 1) + 0.006sx * (i - 1) for i in 1:Nx, j in 1:Ny]
    c0 = [0.5 + 0.11sx * (i - 1) + 0.045sy * (j - 1) for i in 1:Nx, j in 1:Ny]
    sxx, syy, sxy = zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny)
    sigma_from_psi!(sxx, syy, sxy, p0, q0)
    template = FSIState(zeros(Nx + 1, Ny), zeros(Nx, Ny + 1), phi0, c0, sxx, syy, sxy)
    p0, q0, _ = _RTI._pc_current_psi(allocate_imex_workspace(metrics).predictor_corrector, template)
    growth(phi, c) = _RTI._pc_growth(phi, c, context)
    Ug = [0.07 * sin(2pi * x / Lx + 0.3) * (1 + y) for x in grid.x_u, y in grid.y_p]
    Vg = [0.05 * cos(2pi * x / Lx) * y for x in grid.x_p, y in grid.y_v]
    v0 = P * classified_velocity_vector(ops, Ug, Vg)
    u0 = v0 .+ B * vec(growth(phi0, c0))
    arrays(u) = classified_velocity_arrays!(zeros(Nx + 1, Ny), zeros(Nx, Ny + 1), ops, u)

    function reduced(z, t)
        phi = reshape(z[1:m], Nx, Ny)
        p = reshape(z[m+1:2m], Nx, Ny)
        q = reshape(z[2m+1:3m], Nx, Ny)
        mass = z[3m+1:4m]
        c = reshape(mass ./ W, Nx, Ny)
        U, V = arrays(z[4m+1:end] .+ B * vec(growth(phi, c)))
        F = _RTI._pc_freeze(phi, p, q, c, U, V, t, context)
        return vcat(vec(F.R), vec(F.Jp), vec(F.Jq), F.A * mass .+ F.s, P * (F.E .+ F.Lu))
    end
    function rk4(substeps)
        # Local, so that a second integration does not overwrite the reference.
        local z = vcat(vec(phi0), vec(p0), vec(q0), W .* vec(c0), v0)
        k = T / substeps
        for l in 0:substeps-1
            t = l * k
            k1 = reduced(z, t)
            k2 = reduced(z .+ (k / 2) .* k1, t + k / 2)
            k3 = reduced(z .+ (k / 2) .* k2, t + k / 2)
            k4 = reduced(z .+ k .* k3, t + k)
            z = z .+ (k / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        end
        return z
    end
    z = rk4(512)
    reference_change = maximum(abs, (rk4(256) .- z) .* vcat(ones(3m), 1 ./ W, ones(2m)))
    phi_r = reshape(z[1:m], Nx, Ny)
    p_r = reshape(z[m+1:2m], Nx, Ny)
    q_r = reshape(z[2m+1:3m], Nx, Ny)
    c_r = reshape(z[3m+1:4m] ./ W, Nx, Ny)
    G_r = growth(phi_r, c_r)
    U_r, V_r = arrays(z[4m+1:end] .+ B * vec(G_r))
    nu_r = fill(0.04, Nx, Ny)
    T_r = _RTI._pc_cell_stress(phi_r, p_r, q_r, G_r, nu_r, models.elastic_stress)
    pressure_r = _RTI._pc_diagnostic_pressure(phi_r, p_r, q_r, c_r, U_r, V_r, T, context)

    state_errors, pressure_errors, thetas, constraints = Float64[], Float64[], Float64[], Float64[]
    for n in counts
        work = allocate_imex_workspace(metrics)
        U, V = arrays(u0)
        state = FSIState(U, V, copy(phi0), copy(c0), copy(sxx), copy(syy), copy(sxy))
        for l in 0:n-1
            report = integrate_step!(state, l * T / n, T / n, context, work)
            push!(thetas, report.theta)
            push!(constraints, report.constraint_linf)
        end
        pc = work.predictor_corrector
        stress = _RTI._pc_cell_stress(state.phi, pc.psi_p, pc.psi_q, growth(state.phi, state.resource),
                                      nu_r, models.elastic_stress)
        push!(state_errors, maximum((
            maximum(abs, state.U .- U_r), maximum(abs, state.V .- V_r),
            maximum(abs, state.phi .- phi_r), maximum(abs, state.resource .- c_r),
            maximum(abs, pc.psi_p .- p_r), maximum(abs, pc.psi_q .- q_r),
            maximum(maximum(abs, a .- b) for (a, b) in zip(stress, T_r)),
        )))
        push!(pressure_errors, maximum(abs, diagnostic_pressure(state, T, context, work) .- pressure_r))
    end
    return (state=state_errors, pressure=pressure_errors, reference_change=reference_change,
            thetas=thetas, constraints=constraints, lift_defect=lift_defect)
end

@testset "Predictor-corrector: second order in time on x-periodic rectangles" begin
    # Wide and tall rectangles, with Nx != Ny.
    for (Lx, Ly, Nx, Ny) in ((2.0, 1.0, 6, 3), (1.0, 4 / 3, 3, 4), (0.6, 1.0, 3, 5))
        r = _rect_order_study(Lx, Ly, Nx, Ny)
        @test r.lift_defect <= 1e-12
        @test all(==(0.5), r.thetas)
        @test maximum(r.constraints) <= 1e-13
        @test all(3.7 .< r.state[1:2] ./ r.state[2:3] .< 4.4)
        @test all(3.7 .< r.pressure[1:2] ./ r.pressure[2:3] .< 4.4)
        @test r.state[3] > 1e3 * eps()                    # well above rounding
        @test 0 < r.reference_change <= 1e-3 * r.state[3]
    end
end

@testset "Predictor-corrector: bounds, constraints and balances on a tall rectangle" begin
    # [0, 1] x [0, 2] with 6 x 12 cells, Courant-limited steps and inflow on
    # part of Gamma.
    grid, metrics = _rect_metrics(1.0, 2.0, 6, 12)
    context = _rect_context(metrics, _rect_models(1 / 6), _rect_periodic_boundary())
    work = allocate_imex_workspace(metrics)
    state = _rect_periodic_state(grid)
    make_velocity_compatible!(state, context, work)
    @test any(<(0), state.V[:, end]) && any(>(0), state.V[:, end])
    rate = _RTI.transport_cfl_number(state.U, state.V, 1.0, metrics)
    t = 0.0
    for n in 1:6
        report, dt_taken, _ = integrate_step_admissible!(state, t, 0.95 / rate, context, work)
        t += dt_taken
        _rect_check_report(report, 2)
        @test report.theta == 0.5
        pc = work.predictor_corrector
        sxx, syy, sxy = similar(state.phi), similar(state.phi), similar(state.phi)
        sigma_from_psi!(sxx, syy, sxy, pc.psi_p, pc.psi_q)
        @test sxx == state.sigma_xx && syy == state.sigma_yy && sxy == state.sigma_xy
    end
    @test t > 0
end
