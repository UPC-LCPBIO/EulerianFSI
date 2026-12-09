using Test
using LinearAlgebra
using SparseArrays
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.LogStructureTensor
using EulerianFSI.Operators: velocity_gradient, symmetric_stress_divergence
using EulerianFSI.MomentumTransport: conservative_convection

# The predictor-corrector on partially open domains: cavities and x-periodic
# channels bounded by walls, with openings (pressure faces) in the bottom and
# top sides, growth, moving walls and inflow through the openings. The checks
# cover the configuration gate, exact algebra of the assembled operators
# (rank, solvability for every step, the divergence theorem and the mixture
# identity), the rows of the pressure faces, the sampling of the data, the
# strip as a special case, reflection and pressure-datum invariance, the
# compatible initialization, balances and bounds with backflow, atomic
# rejection, and second order in time on a fixed grid.

const _PO = EulerianFSI.TimeIntegrationIMEX
const _POQ = Rational{BigInt}

function _po_metrics(Lx, Ly, Nx, Ny; periodic_x=false, periodic_y=false, stretch_y=:uniform)
    grid = generate_grid(Lx, Ly, Nx, Ny; stretch_x=:uniform, stretch_y=stretch_y)
    return grid, build_mesh_metrics(grid; periodic_x=periodic_x, periodic_y=periodic_y)
end

_po_numerics(boundary; cfl_max=1.0) =
    IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=boundary, cfl_max=cfl_max))
_po_context(metrics, models, boundary; cfl_max=1.0) =
    build_imex_context(metrics, models; numerics=_po_numerics(boundary; cfl_max=cfl_max))

function _po_models(h; growth=SaturatingResourceGrowth(0.2, 1.0), viscosity=HarmonicPhaseViscosity(0.05, 0.2),
                    elastic=LinearInternalTensorStress(0.5), body_force=NoBodyForce())
    return FSIModels(growth_source=growth, viscosity=viscosity, diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
                     resource_consumption=SaturatingResourceConsumption(0.3, 1.0), elastic_stress=elastic,
                     phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=0.01),
                     body_force=body_force)
end

_po_smooth_lid(Lx; speed=1.0, tau=0.1) = (x, t) -> speed * 16 * (x / Lx)^2 * (1 - x / Lx)^2 * (1 - exp(-(t / tau)^2))

_po_sigma(p, q) = (s = sigma_from_psi(p, q); (xx = s[1], yy = s[2], xy = s[3]))

# An elastic disk with a pre-strained log tensor and a resource, in a swirl
# whose normal velocities vanish on the boundary of the unit cavity. With
# `flip`, the mirror image under y -> 1 - y.
function _po_disk_state(grid; swirl=0.3, flip=false)
    Nx, Ny = length(grid.x_p), length(grid.y_p)
    Y(y) = flip ? 1 - y : y
    sign = flip ? -1 : 1
    phi = [0.5 + 0.45 * tanh((0.2 - hypot(x - 0.6, Y(y) - 0.55)) / 0.06) for x in grid.x_p, y in grid.y_p]
    c = [1.0 + 0.3 * cos(pi * x) * Y(y) for x in grid.x_p, y in grid.y_p]
    p = [0.2 * sin(pi * x) * Y(y) for x in grid.x_p, y in grid.y_p]
    q = [sign * 0.1 * cos(pi * Y(y)) * x for x in grid.x_p, y in grid.y_p]
    sxx, syy, sxy = similar(p), similar(p), similar(p)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    U = [swirl * sin(pi * x) * cos(pi * Y(y)) for x in grid.x_u, y in grid.y_p]
    U[1, :] .= 0.0
    U[Nx + 1, :] .= 0.0
    V = [-sign * swirl * cos(pi * x) * sin(pi * Y(y)) for x in grid.x_p, y in grid.y_v]
    V[:, 1] .= 0.0
    V[:, Ny + 1] .= 0.0
    return FSIState(U, V, phi, c, sxx, syy, sxy)
end

_po_copy(s::FSIState) = FSIState(copy(s.U), copy(s.V), copy(s.phi), copy(s.resource),
                                 copy(s.sigma_xx), copy(s.sigma_yy), copy(s.sigma_xy))
_po_fields(s::FSIState) = (s.U, s.V, s.phi, s.resource, s.sigma_xx, s.sigma_yy, s.sigma_xy)
_po_same(a::FSIState, b::FSIState) = all(isequal(x, y) for (x, y) in zip(_po_fields(a), _po_fields(b)))
_po_cache(work) = (copy(work.predictor_corrector.psi_p), copy(work.predictor_corrector.psi_q),
                   work.predictor_corrector.psi_valid, work.predictor_corrector.psi_reconstructions)

function _po_refused(f)
    try
        f()
        return false
    catch e
        return e isa ArgumentError
    end
end

_po_message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "" end

"""Rank by exact Gaussian elimination."""
function _po_rank(A::AbstractMatrix)
    M = Matrix{_POQ}(A)
    m, n = size(M)
    r = 0
    for c in 1:n
        r == m && break
        p = findfirst(i -> !iszero(M[i, c]), (r + 1):m)
        p === nothing && continue
        p += r
        M[[r + 1, p], :] = M[[p, r + 1], :]
        for i in (r + 2):m
            iszero(M[i, c]) || (M[i, :] .-= (M[i, c] / M[r + 1, c]) .* M[r + 1, :])
        end
        r += 1
    end
    return r
end

"""The classified geometry that the scheme builds for `boundary`, in exact arithmetic with cells of width `h`."""
function _po_exact_operators(boundary, metrics, h::Rational)
    classes = _PO._classified_face_classes(boundary, metrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    dx, dy = fill(_POQ(h), Nx), fill(_POQ(h), Ny)
    fx = metrics.periodic_x ? fill(_POQ(h), Nx + 1) : vcat(_POQ(h), fill(_POQ(h), Nx - 1), _POQ(h))
    fy = vcat(_POQ(h), fill(_POQ(h), Ny - 1), _POQ(h))
    geometry = ClassifiedMACGeometry(Nx, Ny, dx, dy, fx, fy; periodic_x=metrics.periodic_x, periodic_y=false, classes...)
    return build_classified_operators(geometry)
end

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

@testset "Partially open domains: the configuration gate" begin
    h = 1 / 8
    models = _po_models(h)
    opening = BoundaryOpening((0.375, 0.625))
    aperture = PartiallyOpenBoundaryData(bottom_opening=opening, top_velocity=1.0)
    build(m; models=models, boundary=aperture) = build_imex_context(m, models; numerics=_po_numerics(boundary))
    _, cavity = _po_metrics(1.0, 1.0, 8, 8)
    _, channel = _po_metrics(1.0, 1.0, 8, 8; periodic_x=true)
    # Accepted: an aperture in a cavity, an opening at a corner, several
    # intervals, openings in both sides, an opening of a channel, growth.
    for (metrics, boundary, faces) in (
        (cavity, aperture, [(:bottom, 4), (:bottom, 5)]),
        (cavity, PartiallyOpenBoundaryData(top_opening=BoundaryOpening((0.75, 1.0)), left_velocity=1.0),
         [(:top, 7), (:top, 8)]),
        (cavity, PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening([(0.5, 0.75), (0.0, 0.125)]),
                                           top_opening=BoundaryOpening((0.25, 0.375)), top_velocity=(x, t) -> x),
         [(:bottom, 1), (:bottom, 5), (:bottom, 6), (:top, 3)]),
        (channel, PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.875, 1.0)), top_velocity=0.5),
         [(:bottom, 8)]),
        (_po_metrics(2.0, 1.0, 16, 8)[2], PartiallyOpenBoundaryData(top_opening=BoundaryOpening((0.5, 1.5))),
         [(:top, i) for i in 5:12]),
    )
        context = build(metrics; boundary=boundary)
        ops = context.scheme_operators
        @test ops isa ClassifiedMACOperators
        @test collect(zip(ops.pressure_side, mod1.(ops.pressure_cell, metrics.Nx))) == faces
    end
    # An opening must consist of whole faces of its side.
    for intervals in ((0.3, 0.625), (0.375, 0.6), (0.5, 1.25), (-0.125, 0.25))
        boundary = PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening(intervals))
        @test occursin("grid lines", _po_message(() -> build(cavity; boundary=boundary)))
    end
    # At least one opening; intervals ordered and disjoint; admissible data.
    @test occursin("ClosedDomainBoundaryData", _po_message(() -> PartiallyOpenBoundaryData(top_velocity=1.0)))
    @test_throws ArgumentError BoundaryOpening((0.5, 0.5))
    @test_throws ArgumentError BoundaryOpening([(0.0, 0.5), (0.25, 0.75)])
    @test_throws ArgumentError BoundaryOpening(Tuple{Float64,Float64}[])
    @test_throws ArgumentError BoundaryOpening((0.0, NaN))
    @test_throws ArgumentError BoundaryOpening((0.0, 0.5); phi_inflow=1.5)
    @test_throws ArgumentError BoundaryOpening((0.0, 0.5); phi_inflow=[0.5, -0.1])
    @test_throws ArgumentError BoundaryOpening((0.0, 0.5); resource_inflow=-1.0)
    @test_throws ArgumentError BoundaryOpening((0.0, 0.5); pressure=Inf)
    @test_throws ArgumentError BoundaryOpening((0.0, 0.5); pressure="high")
    @test_throws ArgumentError BoundaryOpening((0.0, 0.5); sigma_inflow=(xx=2.0, yy=1.0, xy=0.0))   # not unimodular
    @test_throws ArgumentError BoundaryOpening((0.0, 0.5); sigma_inflow=(xx=-1.0, yy=-1.0, xy=0.0))  # not SPD
    @test_throws ArgumentError BoundaryOpening((0.0, 0.5); sigma_inflow=(xx=1.0, yy=1.0))
    @test_throws ArgumentError PartiallyOpenBoundaryData(bottom_opening=(0.0, 0.5))
    @test_throws ArgumentError PartiallyOpenBoundaryData(bottom_opening=opening, resource_top=Dirichlet(-1.0))
    @test_throws ArgumentError PartiallyOpenBoundaryData(bottom_opening=opening, resource_top=Neumann(0.5))
    @test_throws ArgumentError PartiallyOpenBoundaryData(bottom_opening=opening, resource_source=-1.0)
    @test_throws ArgumentError PartiallyOpenBoundaryData(bottom_opening=opening, left_velocity="fast")
    # The tangential velocity of the side vanishes at every vertex of an
    # opening, junctions included; the other sides are free.
    @test occursin("vertex 4", _po_message(() -> build(cavity; boundary=PartiallyOpenBoundaryData(
        bottom_opening=opening, bottom_velocity=1.0))))
    junction = vcat(zeros(4), 1.0, zeros(4))                       # x = 0.5, inside the opening
    @test _po_refused(() -> build(cavity; boundary=PartiallyOpenBoundaryData(bottom_opening=opening,
                                                                            bottom_velocity=junction)))
    edge = vcat(zeros(3), 1.0, zeros(5))                           # x = 0.375, a junction
    @test _po_refused(() -> build(cavity; boundary=PartiallyOpenBoundaryData(bottom_opening=opening,
                                                                            bottom_velocity=edge)))
    walls = vcat(1.0, 2.0, 3.0, zeros(3), 3.0, 2.0, 1.0)           # nonzero on the wall vertices only
    @test build(cavity; boundary=PartiallyOpenBoundaryData(bottom_opening=opening, bottom_velocity=walls)) isa IMEXContext
    # Data that do not fit the grid.
    @test_throws DimensionMismatch build(cavity; boundary=PartiallyOpenBoundaryData(
        bottom_opening=BoundaryOpening((0.375, 0.625); pressure=[1.0, 2.0, 3.0])))
    @test_throws DimensionMismatch build(cavity; boundary=PartiallyOpenBoundaryData(
        bottom_opening=opening, top_velocity=ones(8)))
    @test_throws DimensionMismatch build(cavity; boundary=PartiallyOpenBoundaryData(
        bottom_opening=opening, resource_left=Dirichlet(ones(9))))
    @test build(cavity; boundary=PartiallyOpenBoundaryData(
        bottom_opening=BoundaryOpening((0.375, 0.625); pressure=[1.0, 2.0], phi_inflow=[0.0, 0.5]))) isa IMEXContext
    @test _po_refused(() -> build(channel; boundary=PartiallyOpenBoundaryData(bottom_opening=opening, left_velocity=1.0)))
    @test _po_refused(() -> build(channel; boundary=PartiallyOpenBoundaryData(bottom_opening=opening,
                                                                             resource_left=Dirichlet(1.0))))
    # Geometry: square cells, at least three cells in each direction, a
    # uniform grid, bounded in y.
    @test occursin("square", _po_message(() -> build(_po_metrics(1.0, 1.0, 8, 6)[2])))
    @test _po_refused(() -> build(_po_metrics(1.0, 1.0, 8, 8; stretch_y=:chebyshev_edges)[2]))
    @test _po_refused(() -> build(_po_metrics(1.0, 1.0, 8, 8; periodic_y=true)[2]))
    @test _po_refused(() -> build(_po_metrics(0.25, 0.25, 2, 2)[2];
                                  boundary=PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.0, 0.125)))))
    # Data callable at an evaluation are checked at that evaluation.
    grid, _ = _po_metrics(1.0, 1.0, 8, 8)
    state = _po_disk_state(grid)
    moving = build(cavity; boundary=PartiallyOpenBoundaryData(bottom_opening=opening,
                                                              bottom_velocity=(x, t) -> t * x * (1 - x)))
    @test make_velocity_compatible!(_po_copy(state), moving, allocate_imex_workspace(cavity)).constraint_linf < 1e-12
    @test occursin("must vanish at its vertex", _po_message(
        () -> integrate_step!(_po_copy(state), 0.5, 0.01, moving, allocate_imex_workspace(cavity))))
    hot = build(cavity; boundary=PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.375, 0.625);
                                                                                        phi_inflow=(x, t) -> 1 + t)))
    @test_throws ArgumentError integrate_step!(_po_copy(state), 0.1, 0.01, hot, allocate_imex_workspace(cavity))
end

@testset "Partially open domains: boundary conditions derived from the scheme data" begin
    _, cavity = _po_metrics(1.0, 1.0, 8, 8)
    _, channel = _po_metrics(1.0, 1.0, 8, 8; periodic_x=true)
    boundary = PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.375, 0.625)), top_velocity=1.0,
                                         resource_top=Dirichlet(0.5), resource_left=Dirichlet(1.0))
    bcs = partially_open_boundary_conditions(boundary, cavity)
    @test bcs.U.bottom === Dirichlet(nothing) && bcs.U.top === Dirichlet(nothing)
    @test bcs.U.left === Dirichlet(0.0) && bcs.V.left === Dirichlet(nothing)
    @test bcs.V.bottom === AdvectiveOutflow(nothing) && bcs.V.top === Dirichlet(0.0)
    @test bcs.correction.bottom === Dirichlet(nothing) && bcs.correction.top === Neumann(0.0)
    @test bcs.phi.bottom === AdvectiveOutflow(nothing) && bcs.phi.top === Neumann(0.0)
    @test bcs.sigma.xy.bottom === AdvectiveOutflow(nothing) && bcs.sigma.xx.left === Neumann(0.0)
    @test bcs.resource.bottom === AdvectiveOutflow(nothing) && bcs.resource.top === Dirichlet(nothing)
    @test bcs.resource.left === Dirichlet(nothing) && bcs.resource.right === Neumann(0.0)
    periodic = partially_open_boundary_conditions(boundary, channel)
    @test periodic.U.left === Periodic() && periodic.phi.right === Periodic() && periodic.V.bottom === AdvectiveOutflow(nothing)
    # Explicit boundary conditions must be the derived ones.
    models = _po_models(1 / 8)
    numerics = _po_numerics(boundary)
    @test build_imex_context(cavity, bcs, models; numerics=numerics).scheme_operators isa ClassifiedMACOperators
    @test _po_refused(() -> build_imex_context(cavity, periodic, models; numerics=numerics))
    closed = closed_domain_boundary_conditions(ClosedDomainBoundaryData(top_velocity=1.0,
                                                                         resource_top=Dirichlet(0.5),
                                                                         resource_left=Dirichlet(1.0)), cavity)
    @test occursin("bottom boundary condition of V", _po_message(
        () -> build_imex_context(cavity, closed, models; numerics=numerics)))
end

# ------------------------------------------------------------------------------
# Exact algebra of the assembled operators
# ------------------------------------------------------------------------------

@testset "Partially open domains: exact rank, solvability, divergence theorem and mixture identity" begin
    # The geometries that the scheme assembles for several partially open
    # domains, in exact arithmetic on 4 x 4 cells of width 1/4.
    _, cavity = _po_metrics(1.0, 1.0, 4, 4)
    _, channel = _po_metrics(1.0, 1.0, 4, 4; periodic_x=true)
    cases = (
        (cavity, PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.25, 0.75)))),
        (cavity, PartiallyOpenBoundaryData(top_opening=BoundaryOpening((0.75, 1.0)))),
        (cavity, PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening([(0.0, 0.25), (0.5, 0.75)]),
                                           top_opening=BoundaryOpening((0.25, 0.5)))),
        (channel, PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.5, 0.75)))),
    )
    for (metrics, boundary) in cases
        ops = _po_exact_operators(boundary, metrics, 1 // 4)
        nc = 16
        D, H = Matrix(ops.D), Matrix(ops.H)
        M, W = Diagonal(ops.velocity_mass), Diagonal(ops.cell_volume)
        @test eltype(D) == _POQ
        @test M * H == -transpose(D) * W
        # D has full row rank and D H is invertible: no pressure gauge.
        @test _po_rank(D) == nc
        @test _po_rank(D * H) == nc
        # The stage matrices are nonsingular for every step size, including b = 0.
        nu = [1 + _POQ(mod(2i + 5j, 7), 6) for i in 1:4, j in 1:4]
        L = Matrix(build_classified_viscous_operator(ops, nu))
        for b in (_POQ(0), _POQ(1, 100), _POQ(1), _POQ(10^6))
            K = [I - b * L H; D zeros(_POQ, nc, nc)]
            @test _po_rank(K) == size(K, 1)
        end
        # Every growth field is admissible: the exact stage solution satisfies
        # D u = G, and its net outflow through the openings equals <1, G>_W
        # (the discrete divergence theorem; the walls carry no flux).
        G = [_POQ(mod(3i + j, 5) - 1, 7) for i in 1:4, j in 1:4]
        r = [_POQ(mod(5k, 9) - 4, 3) for k in 1:ops.nfree]
        b = _POQ(1, 10)
        solution = [I - b * L H; D zeros(_POQ, nc, nc)] \ vcat(r, vec(G))
        u = solution[1:ops.nfree]
        @test D * u == vec(G)
        U = zeros(_POQ, 5, 4)
        V = zeros(_POQ, 4, 5)
        classified_velocity_arrays!(U, V, ops, u)
        flux = classified_boundary_velocity_flux(ops, U, V)
        @test flux.total == sum(ops.cell_volume .* vec(G))
        open_sides = [s for s in (:bottom, :top) if getfield(_PO._classified_openings(boundary), s) !== nothing]
        @test sum(getfield(flux, s) for s in open_sides) == flux.total
        @test all(iszero(getfield(flux, s)) for s in (:left, :right, :bottom, :top) if !(s in open_sides))
        # The datum enters only the pressure-face rows, through the traction
        # load, and a shift by kappa is the gradient of the constant kappa.
        p_datum = [_POQ(k, 3) for k in eachindex(ops.pressure_faces)]
        kappa = _POQ(5, 2)
        load(p) = (e = zeros(_POQ, ops.nfree); e[ops.pressure_faces] .= classified_traction_load(ops, nu, G, p); e)
        shift = H * fill(kappa, nc)
        @test load(p_datum .+ kappa) .- load(p_datum) == shift
        @test count(!iszero, shift) == length(ops.pressure_faces)
        # The pressure of the stage system is unique and absorbs the shift.
        shifted = [I - b * L H; D zeros(_POQ, nc, nc)] \ vcat(r .+ shift, vec(G))
        @test shifted[1:ops.nfree] == u
        @test shifted[ops.nfree+1:end] == solution[ops.nfree+1:end] .+ kappa
    end
end

# ------------------------------------------------------------------------------
# The rows of the pressure faces and the sampling of the data
# ------------------------------------------------------------------------------

@testset "Partially open domains: the explicit rows of the pressure faces" begin
    N = 8
    h = 1 / N
    d = h / 2
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    models = _po_models(h; body_force=ConstantBodyForce(0.05, -0.02))
    pressure(x, t) = 0.3 * sin(2pi * x) + t
    boundary = PartiallyOpenBoundaryData(
        bottom_opening=BoundaryOpening((0.25, 0.5); pressure=pressure, resource_inflow=0.7),
        top_opening=BoundaryOpening((0.5, 0.875); pressure=(x, t) -> -pressure(x, t), phi_inflow=0.2),
        left_velocity=(y, t) -> 0.4 * y * (1 - y), right_velocity=-0.3,
    )
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    state = _po_disk_state(grid)
    make_velocity_compatible!(state, context, allocate_imex_workspace(metrics))
    p = [0.2 * sin(pi * x) * y for x in grid.x_p, y in grid.y_p]
    q = [0.1 * cos(pi * y) * x for x in grid.x_p, y in grid.y_p]
    t = 0.3
    F = _PO._pc_freeze(state.phi, p, q, state.resource, state.U, state.V, t, context)
    @test any(!iszero, F.G)
    Txx, Tyy, Txy = _PO._pc_cell_stress(state.phi, p, q, F.G, F.nu, models.elastic_stress)
    nuG = F.nu .* F.G
    V = state.V
    # Literal rows (interior columns, uniform grid): for the bottom side,
    # outward normal -y,
    #   (v_f^2 - vbar_K^2)/d + G_K v_f + (T_yy,2 - T_yy,1)/h + dTxy/dx + f
    #     + (p_f - 2 EX(nu G))/d,
    # and for the top side, outward normal +y,
    #   -(v_f^2 - vbar_K^2)/d + G_K v_f + (T_yy,N - T_yy,N-1)/h + dTxy/dx + f
    #     + (2 EX(nu G) - p_f)/d,
    # with EX the linear extrapolation to the face and dTxy/dx the centred
    # difference of the extrapolated shear stress along the side.
    ex_bottom(z, i) = (3z[i, 1] - z[i, 2]) / 2
    ex_top(z, i) = (3z[i, N] - z[i, N - 1]) / 2
    checked = 0
    for k in eachindex(ops.pressure_faces)
        K = ops.pressure_cell[k]
        i = mod1(K, N)
        x = (i - 0.5) * h
        row = ops.pressure_faces[k]
        @test F.viscous_load[row] == 0                           # no wall datum enters an opening row
        (2 <= i <= N - 1) || continue
        if ops.pressure_side[k] === :bottom
            vf, vbar = V[i, 1], (V[i, 1] + V[i, 2]) / 2
            shear = (ex_bottom(Txy, i + 1) - ex_bottom(Txy, i - 1)) / (2h)
            literal = (vf^2 - vbar^2) / d + F.G[i, 1] * vf + (Tyy[i, 2] - Tyy[i, 1]) / h + shear - 0.02 +
                      (pressure(x, t) - 2 * ex_bottom(nuG, i)) / d
        else
            vf, vbar = V[i, N + 1], (V[i, N] + V[i, N + 1]) / 2
            shear = (ex_top(Txy, i + 1) - ex_top(Txy, i - 1)) / (2h)
            literal = -(vf^2 - vbar^2) / d + F.G[i, N] * vf + (Tyy[i, N] - Tyy[i, N - 1]) / h + shear - 0.02 +
                      (2 * ex_top(nuG, i) + pressure(x, t)) / d
        end
        @test F.E[row] ≈ literal rtol=1e-13
        checked += 1
    end
    @test checked == 5
    # The rows of the opening faces use the normal velocity of the faces: no
    # wall is assumed, and the walls of the side keep zero normal velocity.
    @test any(!iszero, V[3:4, 1]) && all(iszero, V[[1, 2, 5, 6, 7, 8], 1])
end

@testset "Partially open domains: the convection does not depend on the wall data of an open side" begin
    N = 8
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    boundary = PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.375, 0.625)),
                                         bottom_velocity=vcat(0.5, 1.0, 1.5, zeros(3), -1.0, -0.5, 0.25),
                                         top_velocity=_po_smooth_lid(1.0))
    context = _po_context(metrics, _po_models(1 / N), boundary)
    state = _po_disk_state(grid)
    make_velocity_compatible!(state, context, allocate_imex_workspace(metrics))
    @test all(!iszero, state.V[4:5, 1])
    Z = zeros(N, N)
    F = _PO._pc_freeze(state.phi, Z, Z, state.resource, state.U, state.V, 0.2, context)
    @test F.samples.bottom_velocity == vcat(0.5, 1.0, 1.5, zeros(3), -1.0, -0.5, 0.25)
    # Each product of a tangential value with the interpolated normal velocity
    # at a vertex of the side vanishes: on a wall vertex the normal velocity
    # is zero, on a vertex of the opening (junctions included) the tangential
    # velocity is. Any values on the wall vertices give the same convection.
    convection = conservative_convection(state.U, state.V, metrics, F.bc_U, F.bc_V)
    for values in (fill(7.0, N + 1), randn(N + 1), zeros(N + 1))
        values[4:6] .= 0.0
        other = BoundaryConditionSetup(F.bc_U.left, F.bc_U.right, Dirichlet(values), Dirichlet(-values))
        @test isequal(conservative_convection(state.U, state.V, metrics, other, F.bc_V), convection)
    end
    # A nonzero value at a junction would enter the convection: this is why
    # the tangential velocity must vanish there.
    for vertex in (4, 6)
        values = zeros(N + 1)
        values[vertex] = 1.0
        other = BoundaryConditionSetup(F.bc_U.left, F.bc_U.right, Dirichlet(values), F.bc_U.top)
        @test !isequal(conservative_convection(state.U, state.V, metrics, other, F.bc_V), convection)
    end
end

@testset "Partially open domains: one sample of the opening data per evaluation" begin
    N = 8
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    calls = Dict(name => Float64[] for name in (:pressure, :phi, :sigma, :resource, :lid))
    record(name, value) = (x, t) -> (push!(calls[name], t); value)
    sigma = _po_sigma(0.05, 0.02)
    boundary = PartiallyOpenBoundaryData(
        bottom_opening=BoundaryOpening((0.25, 0.625); pressure=record(:pressure, 0.1), phi_inflow=record(:phi, 0.3),
                                       sigma_inflow=(xx=record(:sigma, sigma.xx), yy=sigma.yy, xy=sigma.xy),
                                       resource_inflow=record(:resource, 0.6)),
        top_velocity=(x, t) -> (push!(calls[:lid], t); x * (1 - x)),
    )
    context = _po_context(metrics, _po_models(1 / N), boundary)
    ops = context.scheme_operators
    state = _po_disk_state(grid)
    make_velocity_compatible!(state, context, allocate_imex_workspace(metrics))
    foreach(empty!, values(calls))
    t, dt = 0.25, 0.01
    integrate_step!(state, t, dt, context, allocate_imex_workspace(metrics))
    # Each datum once per face of the opening (lid: once per vertex) at t^n
    # and at t^{n+1}, and at no other time.
    for name in (:pressure, :phi, :sigma, :resource)
        @test calls[name] == vcat(fill(t, 3), fill(t + dt, 3))
    end
    @test calls[:lid] == vcat(fill(t, N + 1), fill(t + dt, N + 1))
    # The samples of one evaluation, as the operators receive them: the inflow
    # values on the faces of the opening and zero on the walls of the side.
    Z = zeros(N, N)
    F = _PO._pc_freeze(state.phi, Z, Z, state.resource, state.U, state.V, 0.4, context)
    o = F.samples.openings
    @test o.bottom.faces == [3, 4, 5] && o.top === nothing
    @test o.bottom.phi_side == [0, 0, 0.3, 0.3, 0.3, 0, 0, 0]
    @test o.bottom.resource_side == [0, 0, 0.6, 0.6, 0.6, 0, 0, 0]
    @test F.samples.resource_inflow.bottom === o.bottom.resource_side
    @test o.pressure == fill(0.1, 3) && length(o.pressure) == length(ops.pressure_faces)
    psi = _PO._psi_inflow_value(sigma.xx, sigma.yy, sigma.xy)
    @test o.bottom.psi_p == fill(psi[1], 3) && o.bottom.psi_q == fill(psi[2], 3)
    @test F.bc_phi.bottom isa AdvectiveOutflow && F.bc_phi.bottom.backflow_value === o.bottom.phi_side
    @test F.bc_V.bottom === AdvectiveOutflow(nothing) && F.bc_V.top === Dirichlet(0.0)
end

# ------------------------------------------------------------------------------
# Equivalences and invariances
# ------------------------------------------------------------------------------

@testset "Partially open domains: the strip is a partially open domain" begin
    # A channel periodic in x with a wall at y = 0 and an opening over the
    # whole side y = Ly: the same discrete scheme as OpenChannelBoundaryData,
    # with time-dependent inflow, pressure and Dirichlet data, a source and
    # backflow, through a forced rejection.
    sigma = _po_sigma(0.04, -0.03)
    phi_in(x, t) = 0.2 + 0.1 * sin(2pi * x)
    c_in(x, t) = 0.9 + 0.05 * cos(2pi * x)
    p_out(x, t) = 0.1 * sin(2pi * x) + 0.2 * t
    wall = Dirichlet((x, t) -> 0.5 + 0.1 * cos(2pi * x))
    source(x, y, t) = 0.1 * (1 + sin(2pi * x)) * y
    strip = OpenChannelBoundaryData(phi_inflow=phi_in, sigma_inflow=sigma, resource_inflow=c_in, outlet_pressure=p_out,
                                    resource_wall=wall, resource_outlet=Dirichlet(0.4), resource_source=source)
    general = PartiallyOpenBoundaryData(
        top_opening=BoundaryOpening((0.0, 2.0); pressure=p_out, phi_inflow=phi_in, sigma_inflow=sigma,
                                    resource_inflow=c_in),
        resource_bottom=wall, resource_top=Dirichlet(0.4), resource_source=source,
    )
    grid, metrics = _po_metrics(2.0, 1.0, 12, 6; periodic_x=true)
    models = FSIModels(growth_source=SaturatingResourceGrowth(0.5, 1.0), viscosity=HarmonicPhaseViscosity(0.1, 0.5),
                       diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
                       resource_consumption=SaturatingResourceConsumption(0.3, 1.0),
                       elastic_stress=LinearInternalTensorStress(0.5),
                       phase_field_method=PirozzoliUWCDIPhaseField(6; delta_normal=0.01),
                       body_force=ConstantBodyForce(0.05, -0.02))
    function initial()
        distance(x, y) = hypot(abs(mod(x, 1.0) - 0.5), y - 0.4)
        phi = [0.5 + 0.45 * tanh((0.25 - distance(x, y)) / 0.08) for x in grid.x_p, y in grid.y_p]
        c = [1.0 + 0.3 * cos(2pi * x) * y for x in grid.x_p, y in grid.y_p]
        p = [0.3 * cos(2pi * x) * y for x in grid.x_p, y in grid.y_p]
        q = [0.2 * sin(2pi * x) * (1 - y) for x in grid.x_p, y in grid.y_p]
        sxx, syy, sxy = similar(p), similar(p), similar(p)
        sigma_from_psi!(sxx, syy, sxy, p, q)
        U = [0.2 * sin(2pi * x) * cos(pi * y) for x in grid.x_u, y in grid.y_p]
        U[end, :] .= U[1, :]
        V = [0.1 * sin(2pi * x) * y - 0.3 * y for x in grid.x_p, y in grid.y_v]
        V[:, 1] .= 0.0
        return FSIState(U, V, phi, c, sxx, syy, sxy)
    end
    runs = map((strip, general)) do boundary
        context = _po_context(metrics, models, boundary; cfl_max=0.5)
        work = allocate_imex_workspace(metrics)
        state = initial()
        make_velocity_compatible!(state, context, work)
        reports = PredictorCorrectorStepReport[]
        t = 0.0
        inflow = 0
        rejected = 0
        for n in 1:12
            report, taken, rejections = integrate_step_admissible!(state, t, n == 4 ? 0.5 : 0.01, context, work)
            t += taken
            rejected += rejections
            inflow += count(<(0), state.V[:, end])
            push!(reports, report)
        end
        (ops=context.scheme_operators, state=state, reports=reports, inflow=inflow, rejected=rejected,
         pressure=diagnostic_pressure(state, t, context, work))
    end
    a, b = runs
    @test a.ops isa EulerianFSI.OpenChannelOperators.OpenChannelMACOperators && b.ops isa ClassifiedMACOperators
    @test a.inflow > 0 && a.rejected > 0
    @test _po_same(a.state, b.state)
    @test isequal(a.pressure, b.pressure)
    for (ra, rb) in zip(a.reports, b.reports)
        @test isequal(ra.ledger, rb.ledger)
        for f in fieldnames(PredictorCorrectorStepReport)
            f in (:ledger, :resource_balance_defect) && continue
            @test isequal(getfield(ra, f), getfield(rb, f))
        end
        # The resource defect sums the same transfers in another order.
        @test abs(ra.resource_balance_defect - rb.resource_balance_defect) <= 1e-15
    end
end

@testset "Partially open domains: reflection of an opening from the bottom to the top" begin
    # A cavity with an aperture in its bottom side and a lid, and its mirror
    # image under y -> 1 - y: an aperture in the top side and a moving bottom
    # wall. The reflection maps (u, v) to (u, -v), the off-diagonal stress and
    # log component to their negatives, and the outward normal of the opening
    # from -y to +y. The trajectories agree to rounding.
    N = 8
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    models = _po_models(1 / N)
    lid = _po_smooth_lid(1.0; speed=2.0)
    pressure(x, t) = 0.2 * sin(2pi * x) + t
    mirror(side, lid_side, q) = PartiallyOpenBoundaryData(;
        Symbol(side, :_opening) => BoundaryOpening((0.25, 0.625); pressure=pressure, resource_inflow=0.5,
                                                   phi_inflow=0.1, sigma_inflow=_po_sigma(0.05, q)),
        Symbol(lid_side, :_velocity) => lid,
        Symbol(:resource_, lid_side) => Dirichlet(1.0), Symbol(:resource_, side) => Dirichlet(0.3))
    function run(boundary, state)
        context = _po_context(metrics, models, boundary)
        work = allocate_imex_workspace(metrics)
        make_velocity_compatible!(state, context, work)
        t = 0.0
        for n in 1:10
            integrate_step!(state, t, 0.01, context, work)
            t += 0.01
        end
        return state, diagnostic_pressure(state, t, context, work)
    end
    a, pa = run(mirror(:bottom, :top, 0.02), _po_disk_state(grid))
    b, pb = run(mirror(:top, :bottom, -0.02), _po_disk_state(grid; flip=true))
    flip(X) = X[:, end:-1:1]
    scale = maximum(abs, a.V)
    @test scale > 0.05
    @test maximum(abs, a.U .- flip(b.U)) <= 1e-12 && maximum(abs, a.V .+ flip(b.V)) <= 1e-12
    @test maximum(abs, a.phi .- flip(b.phi)) <= 1e-12 && maximum(abs, a.resource .- flip(b.resource)) <= 1e-12
    @test maximum(abs, a.sigma_xx .- flip(b.sigma_xx)) <= 1e-12 && maximum(abs, a.sigma_yy .- flip(b.sigma_yy)) <= 1e-12
    @test maximum(abs, a.sigma_xy .+ flip(b.sigma_xy)) <= 1e-12
    @test maximum(abs, pa .- flip(pb)) <= 1e-11
end

@testset "Partially open domains: the pressure is unique and follows the datum" begin
    N = 8
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    models = _po_models(1 / N)
    lid = _po_smooth_lid(1.0)
    data(shift) = PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.25, 0.625);
                                            pressure=(x, t) -> 0.2 * sin(2pi * x) + t + shift),
                                            top_velocity=lid, resource_top=Dirichlet(1.0))
    runs = map((0.0, 2.5)) do shift
        context = _po_context(metrics, models, data(shift))
        work = allocate_imex_workspace(metrics)
        state = _po_disk_state(grid)
        make_velocity_compatible!(state, context, work)
        reports = [integrate_step!(state, 0.01(n - 1), 0.01, context, work) for n in 1:10]
        (state=state, reports=reports, context=context, work=work,
         pressure=diagnostic_pressure(state, 0.1, context, work))
    end
    a, b = runs
    # No gauge: no multiplier in the ledger.
    @test !haskey(a.reports[1].ledger, :gauge_multiplier)
    # Shifting the datum by kappa shifts the pressure by kappa and leaves the
    # velocity and the material fields unchanged (to rounding).
    @test maximum(abs, b.pressure .- a.pressure .- 2.5) <= 1e-12
    @test maximum(abs, a.state.U .- b.state.U) <= 1e-12 && maximum(abs, a.state.V .- b.state.V) <= 1e-12
    @test maximum(abs, a.state.phi .- b.state.phi) <= 1e-12
    # The diagnostic pressure solves D H p = D (E + L u) - G_phi R - G_c (A m + s)
    # with D H invertible: a plain dense solve, without bordering.
    ops = a.context.scheme_operators
    cache = predictor_corrector_cache(a.work)
    tend = predictor_corrector_tendencies(a.state.phi, cache.psi_p, cache.psi_q, a.state.resource,
                                          a.state.U, a.state.V, 0.1, a.context)
    DH = Matrix(tend.D * tend.H)
    @test rank(DH) == N * N
    residual = DH * vec(a.pressure) .- tend.D * (tend.E .+ tend.L * tend.u)
    # The growth terms: G depends on phi and c, whose rates are R and A m + s.
    @test maximum(abs, residual) > 1e-6                            # growth contributes
    gp = _PO._pc_growth(a.state.phi .+ 1e-6 .* tend.R, a.state.resource, a.context)
    gc = _PO._pc_growth(a.state.phi, a.state.resource .+ 1e-6 .* reshape((tend.A * (ops.cell_volume .* vec(a.state.resource)) .+ tend.s) ./ ops.cell_volume, N, N), a.context)
    rate = (vec(gp) .- vec(tend.G)) ./ 1e-6 .+ (vec(gc) .- vec(tend.G)) ./ 1e-6
    @test maximum(abs, residual .+ rate) <= 1e-4 * maximum(abs, residual)
end

# ------------------------------------------------------------------------------
# Initialization, balances, bounds and rejection
# ------------------------------------------------------------------------------

@testset "Partially open domains: compatible initialization with growth" begin
    N = 8
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    models = _po_models(1 / N; growth=SaturatingResourceGrowth(0.5, 1.0))
    boundary = PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.375, 0.625)), top_velocity=_po_smooth_lid(1.0))
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    state = _po_disk_state(grid)
    G = _PO._pc_growth(state.phi, state.resource, context)
    initial = classified_velocity_vector(ops, state.U, state.V)
    @test maximum(abs, ops.D * initial .- vec(G)) > 0.01
    result = make_velocity_compatible!(state, context, allocate_imex_workspace(metrics))
    u = classified_velocity_vector(ops, state.U, state.V)
    @test result.constraint_linf <= 1e-13
    @test maximum(abs, ops.D * u .- vec(G)) <= 1e-13
    # Net outflow through the aperture equals the integrated growth.
    flux = classified_boundary_velocity_flux(ops, state.U, state.V)
    @test flux.bottom ≈ sum(ops.cell_volume .* vec(G)) rtol=1e-13
    @test flux.left == 0 && flux.right == 0 && flux.top == 0
    # The correction is the M-orthogonal projection: it lies in the range of H.
    D, H = Matrix(ops.D), Matrix(ops.H)
    P = I - H * ((D * H) \ D)
    @test maximum(abs, P * (initial .- u)) <= 1e-13 * maximum(abs, initial .- u)
end

@testset "Partially open domains: balances, wall fluxes and bounds with backflow" begin
    # A lid-driven cavity with an aperture whose pressure datum drives inflow
    # through part of the aperture and outflow through the rest, growth, and
    # Dirichlet resource data on the top side and on the bottom side
    # (aperture included). Also an opening at a domain corner with a moving
    # side wall.
    N = 8
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    models = _po_models(1 / N)
    lid = _po_smooth_lid(1.0)
    cases = (
        PartiallyOpenBoundaryData(
            bottom_opening=BoundaryOpening((0.25, 0.75); pressure=(x, t) -> 0.2 * sin(2pi * (x - 0.25) / 0.5),
                                           resource_inflow=0.5, phi_inflow=0.1, sigma_inflow=_po_sigma(0.1, -0.05)),
            top_velocity=lid, resource_top=Dirichlet(1.0), resource_bottom=Dirichlet(0.2)),
        PartiallyOpenBoundaryData(
            bottom_opening=BoundaryOpening((0.0, 0.25); resource_inflow=0.5),
            left_velocity=(y, t) -> 0.3 * (1 - y) * (1 - exp(-(t / 0.1)^2)), top_velocity=lid,
            resource_top=Dirichlet(1.0)),
    )
    for (case, boundary) in enumerate(cases)
        context = _po_context(metrics, models, boundary)
        ops = context.scheme_operators
        open_faces = findall(==(:pressure), ops.geometry.bottom)
        work = allocate_imex_workspace(metrics)
        state = _po_disk_state(grid)
        make_velocity_compatible!(state, context, work)
        t = 0.0
        inflow = 0
        thetas = Float64[]
        while t < 0.5 - 1e-12
            phi0, c0 = copy(state.phi), copy(state.resource)
            report, dt, _ = integrate_step_admissible!(state, t, min(0.02, 0.5 - t), context, work)
            t += dt
            push!(thetas, report.theta)
            inflow += count(>(0), state.V[open_faces, 1])
            ledger = report.ledger
            # Mixture identity at every stage: net outflow = integrated growth.
            for j in 1:3
                @test abs(ledger.mixture_outflow[j] - ledger.growth_production[j]) <=
                      1e-14 * max(1, abs(ledger.growth_production[j]))
            end
            @test report.constraint_linf <= 1e-12 && report.provisional_constraint_linf <= 1e-12
            # The walls carry exactly zero normal velocity.
            walls = setdiff(1:N, open_faces)
            @test iszero(state.V[walls, 1]) && iszero(state.V[:, N + 1])
            @test iszero(state.U[1, :]) && iszero(state.U[N + 1, :])
            # Phase, complement and resource balances recomposed from the ledger.
            w = ledger.weights
            @test abs(report.phase_balance_defect) <= 1e-14
            @test abs(report.complement_balance_defect) <= 1e-14
            @test abs(report.resource_balance_defect) <= 1e-14
            recomposed = ledger.resource_integral[2] - ledger.resource_integral[1] - dt * sum(
                w[j] * (ledger.resource_source[j] - ledger.consumption[j] - ledger.resource_advective_outflow[j] -
                        ledger.resource_diffusive_wall[j] - ledger.resource_diffusive_outlet[j]) for j in 1:2)
            @test abs(recomposed) <= 1e-14
            # Diffusive transfers through the aperture only when its side has
            # Dirichlet data.
            @test (case == 1) == !iszero(ledger.resource_diffusive_outlet[1])
            @test !iszero(ledger.resource_diffusive_wall[1])
            # Bounds.
            @test 0 <= report.minimum_phi && report.maximum_phi <= 1
            @test report.minimum_resource >= 0 && report.non_spd_cells == 0
        end
        case == 1 && @test inflow > 0
        @test all(>=(0.5), thetas)
    end
end

@testset "Partially open domains: rejection, retry and atomic commit" begin
    N = 8
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    models = _po_models(1 / N)
    boundary = PartiallyOpenBoundaryData(bottom_opening=BoundaryOpening((0.375, 0.625); resource_inflow=0.5),
                                         top_velocity=_po_smooth_lid(1.0))
    context = _po_context(metrics, models, boundary)
    work = allocate_imex_workspace(metrics)
    state = _po_disk_state(grid; swirl=0.8)
    make_velocity_compatible!(state, context, work)
    integrate_step!(state, 0.0, 1e-3, context, work)
    reference = _po_copy(state)
    cache = _po_cache(work)
    cfl_rate = transport_cfl_number(state.U, state.V, 1.0, metrics)
    err = try integrate_step!(state, 1e-3, 2 / cfl_rate, context, work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 1
    @test _po_same(state, reference) && _po_cache(work) == cache
    dt = 1.9 / cfl_rate
    direct_work = deepcopy(work)
    report, dt_taken, rejections = integrate_step_admissible!(state, 1e-3, dt, context, work)
    @test rejections >= 1 && dt_taken == dt / 2^rejections
    direct = _po_copy(reference)
    direct_report = integrate_step!(direct, 1e-3, dt_taken, context, direct_work)
    @test _po_same(direct, state)
    @test isequal(direct_report.ledger, report.ledger)
    # A pressure datum that drives a fast inflow: the provisional velocity
    # violates the Courant condition and nothing is committed.
    fast = _po_context(metrics, models, PartiallyOpenBoundaryData(
        bottom_opening=BoundaryOpening((0.375, 0.625); pressure=(x, t) -> 400.0 * (x - 0.5))))
    fast_work = allocate_imex_workspace(metrics)
    rest = _po_disk_state(grid; swirl=0.0)
    make_velocity_compatible!(rest, fast, fast_work)
    rest_reference = _po_copy(rest)
    err = try integrate_step!(rest, 0.0, 0.2, fast, fast_work); nothing catch e; e end
    @test err isa InadmissibleTimeStep && err.stage == 2 && err.cfl > 1
    @test _po_same(rest, rest_reference) && !fast_work.predictor_corrector.psi_valid
    report, dt_taken, rejections = integrate_step_admissible!(rest, 0.0, 0.2, fast, fast_work)
    @test rejections >= 1 && report.provisional_transport_cfl <= 1
    # A state with a nonzero normal velocity on a wall is refused.
    leaking = _po_copy(state)
    leaking.V[1, 1] = 1e-3
    @test occursin("wall face", _po_message(() -> integrate_step!(leaking, 0.1, 1e-3, context, work)))
end

# ------------------------------------------------------------------------------
# Fixed-grid temporal order
# ------------------------------------------------------------------------------

# Branch of the Koren limiter at each limited face of a cell field (as in
# LogStructureTensor): 0 at an extremum, else the active term of
# min(2|b|, |a + 2b|/3, 2|a|).
function _po_koren_branches(field, U, V)
    Nx, Ny = size(field)
    branch(a, b) = a * b <= 0 ? 0 : argmin((2abs(b), abs(a + 2b) / 3, 2abs(a)))
    out = Int[]
    for j in 1:Ny, i in 2:Nx
        c, s = U[i, j] >= 0 ? (i - 1, -1) : (i, 1)
        (c >= 2 && c <= Nx - 1) && push!(out, branch(field[c, j] - field[c + s, j], field[c - s, j] - field[c, j]))
    end
    for j in 2:Ny, i in 1:Nx
        c, s = V[i, j] >= 0 ? (j - 1, -1) : (j, 1)
        (c >= 2 && c <= Ny - 1) && push!(out, branch(field[i, c] - field[i, c + s], field[i, c - s] - field[i, c]))
    end
    return out
end

# Fixed-grid temporal errors of a growing cavity with an aperture and a lid
# against the classical Runge-Kutta solution of the reduced semi-discrete
# system dv/dt = P (E(t) + L u), u = v + B G, B = H (D H)^{-1}, P = I - B D,
# with affine material fields, a time-dependent lid, aperture pressure and
# Dirichlet resource datum. A join along the trajectory (a change of donor at
# an opening face, or of the branch of the Koren limiter at a face) keeps the
# order when there are finitely many, but its defect depends on where it
# falls within its step, and the observed ratios then fluctuate. For clean
# ratios the default fixture has none: the initial velocity has a clear
# outflow through the aperture, and the log tensor has slopes large enough for
# the kinematic source not to move any face to another limiter branch; no face
# velocity changes sign and no branch changes along every computed trajectory.
# The switching fixture (fixture=:switching) has smaller slopes and a faster
# lid: face velocities change sign and the limiter changes branch along its
# trajectories, and it is kept as supplementary evidence of convergence with
# finitely many branch transitions.
function _po_order_study(N; T=0.02, counts=(8, 16, 32), fixture=:smooth, substeps=512)
    fixture in (:smooth, :switching) || throw(ArgumentError("fixture must be :smooth or :switching"))
    h = 1 / N
    grid, metrics = _po_metrics(1.0, 1.0, N, N)
    boundary = PartiallyOpenBoundaryData(
        bottom_opening=BoundaryOpening((0.25, 0.75); pressure=(x, t) -> 0.05 * sin(2pi * x) + 0.4 * t,
                                       phi_inflow=0.25, sigma_inflow=_po_sigma(0.04, -0.03), resource_inflow=0.8),
        top_velocity=(x, t) -> (fixture === :smooth ? 8 : 16) * x^2 * (1 - x)^2 * (0.5 + sin(5t)),
        resource_top=Dirichlet((x, t) -> 0.6 + 0.1 * t),
    )
    models = FSIModels(growth_source=SaturatingResourceGrowth(1.0, 1.0),
                       resource_consumption=SaturatingResourceConsumption(0.7, 1.0),
                       viscosity=ConstantViscosity(0.04), diffusivity=ConstantDiffusivity(0.06),
                       elastic_stress=LinearInternalTensorStress(1.0),
                       phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=0.01))
    s = 3 / N
    if fixture === :smooth
        phi0 = [0.32 + 0.03s * (i - 1) + 0.04s * (j - 1) for i in 1:N, j in 1:N]
        p0 = [0.09 + 0.13s * (i - 1) - 0.08s * (j - 1) for i in 1:N, j in 1:N]
        q0 = [-0.06 + 0.07s * (j - 1) + 0.12s * (i - 1) for i in 1:N, j in 1:N]
        c0 = [0.5 + 0.11s * (i - 1) + 0.045s * (j - 1) for i in 1:N, j in 1:N]
    else
        phi0 = [0.32 + 0.03 * (i - 1) + 0.04 * (j - 1) for i in 1:N, j in 1:N]
        p0 = [0.09 + 0.013 * (i - 1) - 0.008 * (j - 1) for i in 1:N, j in 1:N]
        q0 = [-0.06 + 0.007 * (j - 1) + 0.006 * (i - 1) for i in 1:N, j in 1:N]
        c0 = [0.5 + 0.11 * (i - 1) + 0.045 * (j - 1) for i in 1:N, j in 1:N]
    end
    Ug = [0.1 * sin(pi * x) * cos(pi * y) for x in grid.x_u, y in grid.y_p]
    Vg = [-0.1 * cos(pi * x) * sin(pi * y) - 0.2 * (1 - y) for x in grid.x_p, y in grid.y_v]
    return _po_order_core((grid=grid, metrics=metrics, boundary=boundary, models=models, phi0=phi0, p0=p0, q0=q0,
                           c0=c0, Ug=Ug, Vg=Vg, nu=0.04); T=T, counts=counts, substeps=substeps)
end

# The order study of a setup: errors of the scheme at T for each step count
# against the RK4 solution of the reduced system with `substeps` substeps
# (and its change against half as many), with the sign of every face velocity
# and the Koren limiter branch of every limited face recorded along each
# trajectory. `setup.nu` is the constant viscosity of the models. The error
# components are U, V, phi, c, the two components of the log tensor, the
# reconstructed tensor exp(Psi) (the stored sigma), the elastic stress
# phi c_e (exp(Psi) - I) and the cell stress of the momentum equation; the
# state error is the largest of them. With inlets the lift solves
# D u = G - D_P b(t) and the velocity arrays carry b(t).
function _po_order_core(setup; T, counts, substeps)
    (; grid, metrics, boundary, models, phi0, p0, q0, c0, Ug, Vg) = setup
    Nx, Ny = metrics.Nx, metrics.Ny
    m = Nx * Ny
    context = _po_context(metrics, models, boundary)
    ops = context.scheme_operators
    W = ops.cell_volume
    B = Matrix(ops.H) / Matrix(ops.D * ops.H)
    P = I - B * Matrix(ops.D)
    lift_defect = max(maximum(abs, Matrix(ops.D) * B - I), maximum(abs, P * Matrix(ops.H)))
    sxx, syy, sxy = zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny)
    sigma_from_psi!(sxx, syy, sxy, p0, q0)
    template = FSIState(zeros(Nx + 1, Ny), zeros(Nx, Ny + 1), phi0, c0, sxx, syy, sxy)
    p0, q0, _ = _PO._pc_current_psi(allocate_imex_workspace(metrics).predictor_corrector, template)
    growth(phi, c) = _PO._pc_growth(phi, c, context)
    inlet(t) = _PO._pc_inlet_velocity(boundary, context, Float64(t))
    function lifted(v, G, t)
        b = inlet(t)
        return b === nothing ? v .+ B * vec(G) : v .+ B * (vec(G) .- ops.D_prescribed * b)
    end
    function arrays(u, t)
        b = inlet(t)
        U, V = zeros(Nx + 1, Ny), zeros(Nx, Ny + 1)
        return b === nothing ? classified_velocity_arrays!(U, V, ops, u) : classified_velocity_arrays!(U, V, ops, u, b)
    end
    v0 = P * classified_velocity_vector(ops, Ug, Vg)
    u0 = lifted(v0, growth(phi0, c0), 0.0)

    function reduced(z, t)
        phi = reshape(z[1:m], Nx, Ny)
        p = reshape(z[m+1:2m], Nx, Ny)
        q = reshape(z[2m+1:3m], Nx, Ny)
        mass = z[3m+1:4m]
        c = reshape(mass ./ W, Nx, Ny)
        U, V = arrays(lifted(z[4m+1:end], growth(phi, c), t), t)
        F = _PO._pc_freeze(phi, p, q, c, U, V, t, context)
        return vcat(vec(F.R), vec(F.Jp), vec(F.Jq), F.A * mass .+ F.s, P * (F.E .+ F.Lu))
    end
    function rk4(n)
        local z = vcat(vec(phi0), vec(p0), vec(q0), W .* vec(c0), v0)
        k = T / n
        for l in 0:n-1
            t = l * k
            k1 = reduced(z, t)
            k2 = reduced(z .+ (k / 2) .* k1, t + k / 2)
            k3 = reduced(z .+ (k / 2) .* k2, t + k / 2)
            k4 = reduced(z .+ k .* k3, t + k)
            z = z .+ (k / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        end
        return z
    end
    z = rk4(substeps)
    reference_change = maximum(abs, (rk4(substeps ÷ 2) .- z) .* vcat(ones(3m), 1 ./ W, ones(length(v0))))
    phi_r = reshape(z[1:m], Nx, Ny)
    p_r = reshape(z[m+1:2m], Nx, Ny)
    q_r = reshape(z[2m+1:3m], Nx, Ny)
    c_r = reshape(z[3m+1:4m] ./ W, Nx, Ny)
    G_r = growth(phi_r, c_r)
    U_r, V_r = arrays(lifted(z[4m+1:end], G_r, T), T)
    nu_r = fill(setup.nu, Nx, Ny)
    T_r = _PO._pc_cell_stress(phi_r, p_r, q_r, G_r, nu_r, models.elastic_stress)
    sigma_r = (zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny))
    sigma_from_psi!(sigma_r..., p_r, q_r)
    elastic(phi, p, q) = _PO._pc_cell_stress(phi, p, q, zeros(Nx, Ny), zeros(Nx, Ny), models.elastic_stress)
    elastic_r = elastic(phi_r, p_r, q_r)
    pressure_r = _PO._pc_diagnostic_pressure(phi_r, p_r, q_r, c_r, U_r, V_r, T, context)

    U0, V0 = arrays(u0, 0.0)
    signs = sign.(vcat(vec(U0), vec(V0)))
    branches = (_po_koren_branches(p0, U0, V0), _po_koren_branches(q0, U0, V0))
    state_errors, pressure_errors, thetas, constraints = Float64[], Float64[], Float64[], Float64[]
    components = NTuple{9,Float64}[]
    smooth = Bool[]
    transitions = (signs = 0, branches = 0)
    for n in counts
        work = allocate_imex_workspace(metrics)
        U, V = arrays(u0, 0.0)
        state = FSIState(U, V, copy(phi0), copy(c0), copy(sxx), copy(syy), copy(sxy))
        pc = work.predictor_corrector
        for l in 0:n-1
            report = integrate_step!(state, l * T / n, T / n, context, work)
            push!(thetas, report.theta)
            push!(constraints, report.constraint_linf)
            now_signs = sign.(vcat(vec(state.U), vec(state.V)))
            now_branches = (_po_koren_branches(pc.psi_p, state.U, state.V), _po_koren_branches(pc.psi_q, state.U, state.V))
            push!(smooth, now_signs == signs && now_branches == branches)
            if n == maximum(counts)
                # Face-steps on another sign or limiter branch than initially.
                transitions = (signs = transitions.signs + count(now_signs .!= signs),
                               branches = transitions.branches + count(now_branches[1] .!= branches[1]) +
                                          count(now_branches[2] .!= branches[2]))
            end
        end
        stress = _PO._pc_cell_stress(state.phi, pc.psi_p, pc.psi_q, growth(state.phi, state.resource),
                                     nu_r, models.elastic_stress)
        difference(x, y) = maximum(maximum(abs, a .- b) for (a, b) in zip(x, y))
        e = (maximum(abs, state.U .- U_r), maximum(abs, state.V .- V_r),
             maximum(abs, state.phi .- phi_r), maximum(abs, state.resource .- c_r),
             maximum(abs, pc.psi_p .- p_r), maximum(abs, pc.psi_q .- q_r),
             difference((state.sigma_xx, state.sigma_yy, state.sigma_xy), sigma_r),
             difference(elastic(state.phi, pc.psi_p, pc.psi_q), elastic_r),
             difference(stress, T_r))
        push!(components, e)
        push!(state_errors, maximum(e))
        push!(pressure_errors, maximum(abs, diagnostic_pressure(state, T, context, work) .- pressure_r))
    end
    return (state=state_errors, pressure=pressure_errors, components=components, reference_change=reference_change,
            thetas=thetas, constraints=constraints, lift_defect=lift_defect, transitions=transitions,
            smooth=all(smooth) && sign.(vcat(vec(U_r), vec(V_r))) == signs, context=context)
end

@testset "Partially open domains: second order in time with growth, a lid and an aperture" begin
    r = _po_order_study(4)
    @test r.lift_defect <= 1e-12
    @test r.smooth
    @test all(==(0.5), r.thetas)
    @test maximum(r.constraints) <= 1e-13
    @test all(3.9 .< r.state[1:2] ./ r.state[2:3] .< 4.1)
    @test all(3.9 .< r.pressure[1:2] ./ r.pressure[2:3] .< 4.1)
    @test r.state[3] > 1e3 * eps()
    @test 0 < r.reference_change <= 1e-3 * r.state[3]
end

@testset "Partially open domains: convergence in time with branch transitions along the trajectory" begin
    # Supplementary evidence. The switching fixture has face velocities that
    # change sign and Koren limiter faces that change branch along its
    # trajectories. Finitely many such transitions keep second order, but the
    # defect of a step containing one depends on where it falls in the step,
    # so the individual ratios fluctuate; the test asserts that transitions
    # occur, that every error component decreases under step halving, and
    # that the mean observed order over the four halvings is two. Measured
    # (8 to 128 steps; 44 sign and 1282 limiter-branch face-steps along the
    # 128-step run): state ratios 4.333, 3.627, 4.337, 3.999 (mean order
    # 2.02); pressure 4.081, 4.036, 3.957, 3.709 (1.98); indicator 3.406,
    # 8.256, 3.165, 3.003.
    # Across a transition the reference integrator also loses its order, so
    # it takes more substeps than for the smooth fixture.
    r = _po_order_study(4; counts=(8, 16, 32, 64, 128), fixture=:switching, substeps=4096)
    @test !r.smooth && r.transitions.signs > 0 && r.transitions.branches > 0
    @test all(==(0.5), r.thetas)
    @test maximum(r.constraints) <= 1e-13
    for k in 1:9
        e = [c[k] for c in r.components]
        @test all(e[1:end-1] .> e[2:end])
    end
    mean_order(e) = log2(e[1] / e[end]) / (length(e) - 1)
    @test 1.9 <= mean_order(r.state) <= 2.1
    @test 1.9 <= mean_order(r.pressure) <= 2.1
    @test 0 < r.reference_change <= 1e-3 * r.state[end]
end
