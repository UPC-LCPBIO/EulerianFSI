using Test
using EulerianFSI
using EulerianFSI.LogStructureTensor

# Regression of the predictor-corrector against reference values computed
# before the open channel was evaluated through the classified operators
# (where it had operators and evaluations of its own). The references are
# two checksums of every field after a short trajectory of each supported
# configuration, and the final time and number of rejections. On the
# machine that computed them the two versions agree bitwise in every
# checksum (and in the complete trajectories, step reports, pressures,
# tendencies and workspace caches). The tolerance, 1e-11 times the sum of
# magnitudes of the field, admits the rounding differences of another
# platform's linear algebra and is far below any change of the
# discretization.

# One short trajectory of each supported configuration: the open channel
# with callable data, Dirichlet sides, a source, backflow and a forced
# rejection; the open channel at phi = 0 with the Kolmogorov force and at
# phi = 1 with time-dependent inflow data; a closed cavity with a lid; an
# open cavity; a pressure-driven channel; a channel with a time-dependent
# inlet; and a periodic channel with an inlet in its bottom side.

function _reg_metrics(Lx, Ly, Nx, Ny; periodic_x=false)
    grid = generate_grid(Lx, Ly, Nx, Ny; stretch_x=:uniform, stretch_y=:uniform)
    return grid, build_mesh_metrics(grid; periodic_x=periodic_x, periodic_y=false)
end

_reg_models(h; growth=SaturatingResourceGrowth(0.2, 1.0), viscosity=HarmonicPhaseViscosity(0.05, 0.2),
            body_force=NoBodyForce()) =
    FSIModels(growth_source=growth, viscosity=viscosity, diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
              resource_consumption=SaturatingResourceConsumption(0.3, 1.0),
              elastic_stress=LinearInternalTensorStress(0.5),
              phase_field_method=PirozzoliUWCDIPhaseField(1 / h; delta_normal=0.01), body_force=body_force)

_reg_sigma(p, q) = (s = sigma_from_psi(p, q); (xx = s[1], yy = s[2], xy = s[3]))
_reg_lid(speed) = (x, t) -> speed * 16 * x^2 * (1 - x)^2 * (1 - exp(-(t / 0.1)^2))

function _reg_state(phi, c, p, q, U, V)
    sxx, syy, sxy = similar(p), similar(p), similar(p)
    sigma_from_psi!(sxx, syy, sxy, p, q)
    return FSIState(U, V, phi, c, sxx, syy, sxy)
end

function _reg_disk_state(grid)
    Nx, Ny = length(grid.x_p), length(grid.y_p)
    phi = [0.5 + 0.45 * tanh((0.2 - hypot(x - 0.6, y - 0.55)) / 0.06) for x in grid.x_p, y in grid.y_p]
    c = [1.0 + 0.3 * cos(pi * x) * y for x in grid.x_p, y in grid.y_p]
    p = [0.2 * sin(pi * x) * y for x in grid.x_p, y in grid.y_p]
    q = [0.1 * cos(pi * y) * x for x in grid.x_p, y in grid.y_p]
    U = [0.3 * sin(pi * x) * cos(pi * y) for x in grid.x_u, y in grid.y_p]
    U[1, :] .= 0.0
    U[Nx + 1, :] .= 0.0
    V = [-0.3 * cos(pi * x) * sin(pi * y) for x in grid.x_p, y in grid.y_v]
    V[:, 1] .= 0.0
    V[:, Ny + 1] .= 0.0
    return _reg_state(phi, c, p, q, U, V)
end

function _reg_colony_state(grid)
    Nx, Ny = length(grid.x_p), length(grid.y_p)
    Lx = grid.x_u[end]
    colony(x, y) = max(0.5 + 0.45 * tanh((0.3 - hypot(x - 0.35Lx, y)) / 0.06),
                       0.5 + 0.45 * tanh((0.3 - hypot(x - 0.6Lx, 1 - y)) / 0.06))
    phi = [colony(x, y) for x in grid.x_p, y in grid.y_p]
    c = [1.0 - 0.2 * x / Lx + 0.05 * y for x in grid.x_p, y in grid.y_p]
    p = [0.1 * sin(pi * x / Lx) * y for x in grid.x_p, y in grid.y_p]
    q = [0.05 * cos(pi * y) * x / Lx for x in grid.x_p, y in grid.y_p]
    U = [2 * y * (1 - y) for x in grid.x_u, y in grid.y_p]
    return _reg_state(phi, c, p, q, U, zeros(Nx, Ny + 1))
end

function _reg_strip_state(grid; phi_value=nothing)
    distance(x, y) = hypot(abs(mod(x, 1.0) - 0.5), y - 0.4)
    phi = phi_value === nothing ? [0.5 + 0.45 * tanh((0.25 - distance(x, y)) / 0.08) for x in grid.x_p, y in grid.y_p] :
          fill(phi_value, length(grid.x_p), length(grid.y_p))
    c = [1.0 + 0.3 * cos(2pi * x) * y for x in grid.x_p, y in grid.y_p]
    p = [0.3 * cos(2pi * x) * y for x in grid.x_p, y in grid.y_p]
    q = [0.2 * sin(2pi * x) * (1 - y) for x in grid.x_p, y in grid.y_p]
    U = [0.2 * sin(2pi * x) * cos(pi * y) for x in grid.x_u, y in grid.y_p]
    U[end, :] .= U[1, :]
    V = [0.1 * sin(2pi * x) * y - 0.3 * y for x in grid.x_p, y in grid.y_v]
    V[:, 1] .= 0.0
    return _reg_state(phi, c, p, q, U, V)
end

function _reg_configuration(name::Symbol)
    if name === :channel_callable
        grid, metrics = _reg_metrics(2.0, 1.0, 12, 6; periodic_x=true)
        boundary = OpenChannelBoundaryData(phi_inflow=(x, t) -> 0.2 + 0.1 * sin(2pi * x), sigma_inflow=_reg_sigma(0.04, -0.03),
                                           resource_inflow=(x, t) -> 0.9 + 0.05 * cos(2pi * x),
                                           outlet_pressure=(x, t) -> 0.1 * sin(2pi * x) + 0.2 * t,
                                           resource_wall=Dirichlet((x, t) -> 0.5 + 0.1 * cos(2pi * x)),
                                           resource_outlet=Dirichlet(0.4),
                                           resource_source=(x, y, t) -> 0.1 * (1 + sin(2pi * x)) * y)
        models = FSIModels(growth_source=SaturatingResourceGrowth(0.5, 1.0), viscosity=HarmonicPhaseViscosity(0.1, 0.5),
                           diffusivity=HarmonicPhaseDiffusivity(0.05, 0.025),
                           resource_consumption=SaturatingResourceConsumption(0.3, 1.0),
                           elastic_stress=LinearInternalTensorStress(0.5),
                           phase_field_method=PirozzoliUWCDIPhaseField(6; delta_normal=0.01),
                           body_force=ConstantBodyForce(0.05, -0.02))
        return (metrics=metrics, models=models, boundary=boundary, state=_reg_strip_state(grid), steps=12, dt=0.01,
                reject_at=4, t0=0.0, cfl_max=0.5)
    elseif name === :channel_fluid
        grid, metrics = _reg_metrics(1.0, 1.0, 16, 16; periodic_x=true)
        models = _reg_models(1 / 16; body_force=KolmogorovBodyForce(0.5, 2pi), viscosity=ConstantViscosity(0.02))
        return (metrics=metrics, models=models, boundary=OpenChannelBoundaryData(resource_inflow=1.0),
                state=_reg_strip_state(grid; phi_value=0.0), steps=15, dt=0.02, reject_at=0, t0=0.0, cfl_max=1.0)
    elseif name === :channel_solid
        grid, metrics = _reg_metrics(1.0, 1.0, 8, 8; periodic_x=true)
        boundary = OpenChannelBoundaryData(phi_inflow=1.0, resource_inflow=(x, t) -> 1.0 - 0.1t,
                                           sigma_inflow=(xx=(x, t) -> exp(0.1t), yy=(x, t) -> exp(-0.1t), xy=0.0),
                                           resource_wall=Dirichlet(1.0))
        return (metrics=metrics, models=_reg_models(1 / 8), boundary=boundary,
                state=_reg_strip_state(grid; phi_value=1.0), steps=10, dt=0.02, reject_at=0, t0=0.0, cfl_max=1.0)
    elseif name === :closed_cavity
        grid, metrics = _reg_metrics(1.0, 1.0, 8, 8)
        boundary = ClosedDomainBoundaryData(top_velocity=_reg_lid(2.0), resource_top=Dirichlet(1.0))
        return (metrics=metrics, models=_reg_models(1 / 8; growth=NoGrowth()), boundary=boundary,
                state=_reg_disk_state(grid), steps=10, dt=0.01, reject_at=0, t0=0.0, cfl_max=1.0)
    elseif name === :open_cavity
        grid, metrics = _reg_metrics(1.0, 1.0, 8, 8)
        boundary = PartiallyOpenBoundaryData(
            bottom_opening=BoundaryOpening((0.25, 0.625); pressure=(x, t) -> 0.2 * sin(2pi * x) + t,
                                           resource_inflow=0.5, phi_inflow=0.1, sigma_inflow=_reg_sigma(0.05, 0.02)),
            top_velocity=_reg_lid(2.0), resource_top=Dirichlet(1.0), resource_bottom=Dirichlet(0.3))
        return (metrics=metrics, models=_reg_models(1 / 8), boundary=boundary, state=_reg_disk_state(grid),
                steps=10, dt=0.01, reject_at=0, t0=0.0, cfl_max=1.0)
    elseif name === :pressure_channel
        grid, metrics = _reg_metrics(4.0, 1.0, 16, 4)
        boundary = PartiallyOpenBoundaryData(left_opening=BoundaryOpening((0.0, 1.0); pressure=2.4, resource_inflow=1.0),
                                             right_opening=BoundaryOpening((0.0, 1.0); pressure=0.0, resource_inflow=1.0),
                                             resource_left=Dirichlet(1.0))
        return (metrics=metrics, models=_reg_models(1 / 4), boundary=boundary, state=_reg_colony_state(grid),
                steps=10, dt=0.01, reject_at=0, t0=0.0, cfl_max=1.0)
    elseif name === :inlet_channel
        grid, metrics = _reg_metrics(4.0, 1.0, 16, 4)
        boundary = PartiallyOpenBoundaryData(
            left_opening=BoundaryInlet((0.0, 1.0); velocity=(y, t) -> 4 * y * (1 - y) * (1 + 0.5 * sin(5t)),
                                       acceleration=(y, t) -> 4 * y * (1 - y) * 2.5 * cos(5t), resource_inflow=1.0),
            right_opening=BoundaryOpening((0.0, 1.0); pressure=0.0, resource_inflow=1.0), resource_left=Dirichlet(1.0))
        return (metrics=metrics, models=_reg_models(1 / 4), boundary=boundary, state=_reg_colony_state(grid),
                steps=10, dt=0.01, reject_at=0, t0=0.1, cfl_max=1.0)
    elseif name === :periodic_inlet
        grid, metrics = _reg_metrics(1.0, 1.0, 8, 8; periodic_x=true)
        boundary = PartiallyOpenBoundaryData(
            bottom_opening=BoundaryInlet((0.25, 0.5); velocity=0.2, resource_inflow=1.0),
            top_opening=BoundaryOpening((0.0, 1.0); pressure=0.0, resource_inflow=0.5))
        return (metrics=metrics, models=_reg_models(1 / 8), boundary=boundary, state=_reg_strip_state(grid),
                steps=10, dt=0.01, reject_at=0, t0=0.0, cfl_max=1.0)
    end
    throw(ArgumentError("unknown configuration $name"))
end

const _REG_CONFIGURATIONS = (:channel_callable, :channel_fluid, :channel_solid, :closed_cavity, :open_cavity,
                             :pressure_channel, :inlet_channel, :periodic_inlet)

# Two checksums of an array: a weighted sum with irregular weights and the sum of magnitudes.
_reg_checksum(x) = (sum((1 + 0.5 * sin(0.7k)) * Float64(v) for (k, v) in enumerate(vec(x))), sum(abs, x))

function _reg_run(name::Symbol)
    c = _reg_configuration(name)
    numerics = IMEXNumerics(scheme=StructurePreservingPredictorCorrector(boundary=c.boundary, cfl_max=c.cfl_max))
    context = build_imex_context(c.metrics, c.models; numerics=numerics)
    work = allocate_imex_workspace(c.metrics)
    state = c.state
    make_velocity_compatible!(state, context, work; t=c.t0)
    t = c.t0
    rejected = 0
    for n in 1:c.steps
        _, taken, rejections = integrate_step_admissible!(state, t, n == c.reject_at ? 0.5 : c.dt, context, work)
        t += taken
        rejected += rejections
    end
    pressure = diagnostic_pressure(state, t, context, work)
    cache = predictor_corrector_cache(work)
    arrays = (U=state.U, V=state.V, phi=state.phi, resource=state.resource, sigma_xx=state.sigma_xx,
              sigma_yy=state.sigma_yy, sigma_xy=state.sigma_xy, psi_p=cache.psi_p, psi_q=cache.psi_q, pressure=pressure)
    return (time=t, rejected=rejected, checksums=map(_reg_checksum, arrays))
end

# Reference values (computed before the consolidation).
const _REG_REFERENCE = Dict(
    :channel_callable => (time=0.23500000000000007, rejected=2, checksums=(
        U=(0.7309454619553062, 1.0826010309388217),
        V=(2.7610704252894704, 2.739098038259237),
        phi=(17.79395700295789, 17.901705150029045),
        resource=(63.73509084125653, 63.751134631843875),
        sigma_xx=(71.48098160077815, 71.43078685295914),
        sigma_yy=(73.83383279608, 73.7850069341633),
        sigma_xy=(0.06780232613024557, 6.272597719535252),
        psi_p=(-1.1715160462253695, 5.046315843396172),
        psi_q=(0.06654887525788164, 6.24855911655238),
        pressure=(5.223594745305987, 5.283945692004196),
    )),
    :channel_fluid => (time=0.3, rejected=0, checksums=(
        U=(0.24355962967736827, 23.33174338297293),
        V=(0.08245893634918332, 8.794081190614772),
        phi=(0.0, 0.0),
        resource=(257.07269382458844, 255.61647568691984),
        sigma_xx=(263.6143149625216, 261.413492485043),
        sigma_yy=(261.3697054663686, 260.4418913117965),
        sigma_xy=(0.7371076783139604, 35.51994176326722),
        psi_p=(1.0754571287188956, 19.868660525304765),
        psi_q=(0.5956672571164824, 35.121045664600345),
        pressure=(0.6572576548254415, 1.050978702625771),
    )),
    :channel_solid => (time=0.19999999999999998, rejected=0, checksums=(
        U=(-0.041365833739356504, 0.2476650835930328),
        V=(3.5419793891915936, 3.509735184046365),
        phi=(64.39888484661222, 64.0),
        resource=(61.56776665414904, 60.89170060340612),
        sigma_xx=(63.63586477811723, 63.18224214720981),
        sigma_yy=(66.28864860922542, 65.93897081628414),
        sigma_xy=(0.5588315405375861, 4.753986007731879),
        psi_p=(-1.3195125600871858, 5.221697367051623),
        psi_q=(0.5553885940125979, 4.737416575898494),
        pressure=(-0.2866425095031814, 2.4894170865341714),
    )),
    :closed_cavity => (time=0.09999999999999999, rejected=0, checksums=(
        U=(0.03880310602629168, 4.880740615057888),
        V=(0.8072765971733957, 4.357977590150723),
        phi=(13.015987131436239, 10.968086891557444),
        resource=(63.420286043441386, 63.85592945157016),
        sigma_xx=(72.1536455747618, 72.00144128680057),
        sigma_yy=(60.77755773323785, 61.218743330485275),
        sigma_xy=(1.997756691003432, 9.818456896861136),
        psi_p=(5.533792580767775, 7.340303560641565),
        psi_q=(1.805549081616925, 9.412271607255573),
        pressure=(1.2785593010754237, 11.444431784910204),
    )),
    :open_cavity => (time=0.09999999999999999, rejected=0, checksums=(
        U=(0.06672055543416022, 4.907939375102331),
        V=(0.09729080505593449, 4.537261801685108),
        phi=(13.085352254607344, 11.020814945720215),
        resource=(60.66645224385036, 61.13533115885287),
        sigma_xx=(72.04811313497913, 71.9006338558998),
        sigma_yy=(60.88098237633369, 61.31812315503799),
        sigma_xy=(1.9675882175673451, 9.817527668516476),
        psi_p=(5.429158369096994, 7.218278131995844),
        psi_q=(1.7736863594768657, 9.410002190671632),
        pressure=(12.86471502692724, 15.529435111045892),
    )),
    :pressure_channel => (time=0.09999999999999999, rejected=0, checksums=(
        U=(26.080660094093652, 25.579009887270118),
        V=(0.009045944693898347, 0.27956357997694586),
        phi=(6.6965026288773615, 7.473221640484583),
        resource=(59.4231700401354, 59.113961747298696),
        sigma_xx=(68.01160803311036, 67.67298954619544),
        sigma_yy=(62.38138488344143, 61.95428101161666),
        sigma_xy=(0.3926229941092633, 8.393949832426632),
        psi_p=(2.8008909786390115, 2.844659937182682),
        psi_q=(0.39165703994173184, 8.341292597928417),
        pressure=(77.75443744448003, 77.78537720735028),
    )),
    :inlet_channel => (time=0.20000000000000007, rejected=0, checksums=(
        U=(67.25182507125798, 65.92349734508127),
        V=(0.030308111699288966, 1.0962603415803227),
        phi=(6.525419637093098, 7.41850905828585),
        resource=(59.579823915854114, 59.262069368990275),
        sigma_xx=(78.45553120429076, 78.28492969334324),
        sigma_yy=(62.25821034814998, 61.94181415308082),
        sigma_xy=(1.1519088053245903, 21.268052349667162),
        psi_p=(7.680535078960157, 8.174237968276573),
        psi_q=(1.074039732080435, 20.137982215185097),
        pressure=(237.40386929294243, 237.59039705958838),
    )),
    :periodic_inlet => (time=0.09999999999999999, rejected=0, checksums=(
        U=(-0.3535550238456648, 1.4035736657001345),
        V=(5.042774641769524, 4.74514056121059),
        phi=(18.28545313108892, 15.520234659876381),
        resource=(64.16662526309855, 63.51507373148291),
        sigma_xx=(64.8554060421117, 64.26400680504254),
        sigma_yy=(65.1394213660809, 64.92270077177282),
        sigma_xy=(0.4353483742362058, 5.442885379464549),
        psi_p=(-0.14093489991276162, 5.029910548823929),
        psi_q=(0.4312684083892213, 5.42201172733004),
        pressure=(0.9153396883025484, 1.4343176408219644),
    )),
)

@testset "Predictor-corrector regression: trajectories of every supported configuration" begin
    bitwise = 0
    for name in _REG_CONFIGURATIONS
        result = _reg_run(name)
        reference = _REG_REFERENCE[name]
        @test isequal(result.time, reference.time)
        @test result.rejected == reference.rejected
        same = true
        for (field, (weighted, magnitude)) in pairs(reference.checksums)
            value = getfield(result.checksums, field)
            tolerance = 1e-11 * max(1.0, magnitude)
            @test abs(value[1] - weighted) <= tolerance
            @test abs(value[2] - magnitude) <= tolerance
            same &= isequal(value, (weighted, magnitude))
        end
        bitwise += same
    end
    @info "Predictor-corrector regression: $bitwise of $(length(_REG_CONFIGURATIONS)) configurations reproduce the reference checksums bitwise."
end
