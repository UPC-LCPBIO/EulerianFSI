# ==============================================================================
# Channel obstruction: two colonies growing in a channel with an inlet and an outlet
# ==============================================================================
#
# The channel [0, Lx] x [0, 1] (Lx = 4, square cells, Nx = 4 Ny) has an inlet
# at x = 0 and an outlet at x = Lx (PartiallyOpenBoundaryData). Two colonies
# attached to the walls consume the nutrient carried in by the flow, grow, and
# narrow the channel. Two drives:
#
#   --drive=pressure   the pressure data inlet_pressure and outlet_pressure
#                      (the default drop 2.4 = 12 Lx/Re carries the Poiseuille
#                      flow of mean velocity 1 through the empty channel)
#   --drive=velocity   the inlet velocity 6 inlet_mean_velocity y (1 - y) and
#                      the outlet pressure
#
# and three configurations: --configuration=growing (Da_g), control (no
# growth, same consumption) and empty (no colonies, the Poiseuille control).
# This prepares an experiment; it is not a calibrated physical model, and no
# closing time is predicted.
#
# Usage, from the repository root:
#
#   julia --project=benchmarks benchmarks/channel_obstruction/run.jl
#   julia --project=benchmarks benchmarks/channel_obstruction/run.jl --mode=run --Ny=32 --T=10 --Re=20
#   julia --project=benchmarks benchmarks/channel_obstruction/run.jl --mode=run --drive=velocity --configuration=control
#   julia --project=benchmarks benchmarks/channel_obstruction/run.jl --mode=continue \
#         --checkpoint=outputs/benchmarks/growth/channel_obstruction/run/pressure_growing_Ny32/checkpoints/t005.0000.toml
#
# Studies (--mode):
#
#   run       one configuration on 4 Ny x Ny cells until T or a stop rule, with
#             a time series every series_interval, field snapshots and a
#             checkpoint every output_interval, and the brackets of the
#             obstruction levels reached
#   continue  the same from --checkpoint=path (written by run, with the same
#             parameters)
#   smoke     the three configurations on 64 x 16 cells to 0.5, then the empty
#             channel on 128 x 32 cells to 0.25, with the drive of the
#             parameters: it sets configuration, Ny, T and output_interval itself
#
# The default T is the ceiling of the protocol, not a prediction of a closing
# time; complete obstruction is outside the model (a diffuse one-domain
# model, not a contact model), and runs stop when the fluid gap is no longer
# resolved. Outputs: output_directory/<study>/<drive>_<configuration>_Ny<Ny>/
# with manifest.toml, the time series, field snapshots and checkpoints.

isdefined(@__MODULE__, :BenchmarkUtilities) ||
    include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))

module ChannelObstructionBenchmark

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

using ..BenchmarkUtilities
using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators: classified_boundary_velocity_flux
using EulerianFSI.GrowthModels: growth_source!
using EulerianFSI.TransportConstitutive: resource_sink!
using Printf

export channel_obstruction_parameters, channel_obstruction_growth_rate, channel_colony_height,
       channel_colony_signed_distance, channel_obstruction_boundary, build_channel_obstruction,
       channel_obstruction_metrics, channel_obstruction_stop, channel_obstruction_series_row,
       CHANNEL_OBSTRUCTION_SERIES_COLUMNS, obstruction_event_brackets

# ==============================================================================
# 1. Physical parameters
# ==============================================================================

physical_parameters() = Pair{String,Any}[
    "drive" => "pressure",           # pressure | velocity
    "configuration" => "growing",    # growing | control (Da_g = 0) | empty (no colonies)
    # Channel length (the height is 1)
    "Lx" => 4.0,
    # Fluid, solid and nutrient
    "Re" => 20.0,                    # Reynolds number: fluid viscosity 1/Re
    "Ca" => 0.1,                     # Cauchy number: elastic modulus 1/Ca
    "Pe" => 100.0,                   # Peclet number: diffusivity 1/Pe in the fluid
    "Lambda_mu" => 1.0,              # solid-to-fluid viscosity ratio (harmonic mean)
    "Lambda_D" => 0.2,               # solid-to-fluid diffusivity ratio (harmonic mean)
    "Da_g" => 0.1,                   # growth G = Da_g phi c/(K_G + c) of the growing configuration
    "K_G" => 0.5,
    "Da_c" => 1.0,                   # consumption Da_c phi c/(K_C + c)
    "K_C" => 0.5,
    # Drive and data on the open ends
    "inlet_pressure" => 2.4,         # pressure drive: inlet pressure datum (12 Lx/Re: mean velocity 1)
    "outlet_pressure" => 0.0,        # outlet pressure datum (both drives)
    "inlet_mean_velocity" => 1.0,    # velocity drive: mean of the inlet parabola
    "phi_inflow" => 0.0,             # indicator where the flow enters (inlet or backflow)
    "resource_inflow" => 1.0,        # nutrient entering through the inlet
    "resource_inlet" => 1.0,         # Dirichlet datum of the nutrient on the inlet side
    "resource_backflow" => 1.0,      # nutrient entering through the outlet (backflow)
    # Colonies: H(x) = colony_height cos^2(pi (x - colony_center)/(2 colony_half_length))
    "colony_height" => 0.15,
    "colony_center" => 2.0,
    "colony_half_length" => 1.0,
]

# ==============================================================================
# 2. Numerical parameters
# ==============================================================================

numerical_parameters() = Pair{String,Any}[
    # Mesh
    "Ny" => 32,                      # cells across the channel (Nx = Lx Ny square cells)
    "width_cells" => 4.0,            # full width of the diffuse interface of the colonies, in cells
    # Phase field and scheme
    "delta_normal" => 0.01,          # UWCDI regularization of the interface normal
    "cfl_max" => 1.0,                # admissible transport Courant number of the scheme
    # Time integration and stop rules
    "T" => 60.0,                     # ceiling of the run (not a predicted closing time)
    "dt_max" => 0.01,                # largest step
    "cfl_target" => 0.2,             # transport Courant number of the step selection
    "elastic_wave_factor" => 0.2,    # step <= factor h/c_e (c_e the elastic wave speed)
    "resolution_cells" => 8.0,       # stop when the gap is below max(resolution_cells h, 2 widths)
    "open_end_phi_limit" => 0.05,    # stop when phi next to an open end exceeds this
    # Diagnostics and output (relative to the repository root)
    "output_interval" => 0.5,        # time between field snapshots and checkpoints
    "series_interval" => 0.05,       # time between rows of the time series
    "sections" => [1.0, 2.0, 3.0],   # abscissae of the section fluxes
    "obstruction_levels" => [0.25, 0.5, 0.75, 0.9],   # levels of 1 - A_min/A_min(0) bracketed in time
    "output_directory" => "outputs/benchmarks/growth/channel_obstruction",
]

raw"""
Parameters of the channel `[0, Lx] x [0, 1]` (`Lx = 4`) on square cells
(`Nx = 4 Ny`), with two colonies attached to the walls, a resource that
enters through the inlet, and growth that narrows the channel (sections 1
and 2). This prepares an experiment; it is not a calibrated physical model,
and no closing time is predicted.

- Drive (`drive`):
  - `pressure`: the pressure datum `inlet_pressure` on the inlet `x = 0` and
    `outlet_pressure` on the outlet `x = Lx`, with zero tangential velocity
    and free normal velocity on both. The default drop `2.4 = 12 Lx / Re` is
    the one for which the empty channel carries the continuous Poiseuille
    flow `u = 6 y (1 - y)` (mean velocity 1); with the colonies the flux is
    whatever the drop drives.
  - `velocity`: the steady inlet velocity
    `u = 6 inlet_mean_velocity y (1 - y)`, prescribed by its face means
    (`BoundaryInlet`, exact for the parabola), with zero tangential velocity,
    and the pressure datum `outlet_pressure` on the outlet. The inflow is
    `inlet_mean_velocity` whatever the colonies; the pressure drop is
    whatever it takes, and `inlet_pressure` is not used.
- Configurations (`configuration`): `control` without growth (`Da_g = 0`,
  same consumption), `growing` with `Da_g`, and `empty`, the channel without
  colonies and without growth (the Poiseuille control).
- Fluid and solid: viscosity `1/Re` in the fluid and `Lambda_mu/Re` in the
  solid (harmonic), elastic modulus `1/Ca`, resource diffusivity `1/Pe` in
  the fluid and `Lambda_D/Pe` in the solid (harmonic), growth
  `G = Da_g phi c/(K_G + c)` and consumption `Da_c phi c/(K_C + c)`. No body
  force.
- Colonies: the bottom colony occupies `0 <= y < H(x)` and the top colony
  `1 - H(x) < y <= 1`, with
  `H(x) = colony_height cos^2(pi (x - colony_center)/(2 colony_half_length))`
  for `|x - colony_center| <= colony_half_length` and `H = 0` elsewhere. The
  indicator is the cell mean of `H_w(d)`, the compact transition of width
  `w = width_cells h` of the signed distance `d` to the curves `y = H(x)` and
  `y = 1 - H(x)` (positive in the colonies). The walls are not interfaces:
  where `H = 0` there is no layer, and the indicator vanishes exactly near
  the inlet and the outlet.
- Boundaries of the material fields: where the flow enters through the inlet
  or (backflow) through the outlet, the indicator `phi_inflow`, the tensor
  `B = I` and the resource `resource_inflow` (inlet) or `resource_backflow`
  (outlet). The resource has the Dirichlet datum `resource_inlet` on the
  inlet side and zero diffusive flux on the outlet and the walls.
- Initial state: the colonies, `B = I`, `c = 1`, and the compatible
  projection (`argmin |u - u_g|_M` subject to `D u = G`, with
  `D u + D_P b = G` and the inlet values `b` imposed for the velocity drive)
  of the face means of the guess `u_g = (6 y (1 - y), 0)`.
- Pseudo-time and stop rules: runs stop at `T`; when the vertical gap between
  the two `phi = 1/2` contours falls below
  `max(resolution_cells h, 2 w_initial, 2 w_measured)` (the loss of a
  resolvable fluid gap, a numerical safeguard, not a contact model; widths
  measured between the `phi = 0.05` and `phi = 0.95` crossings); when the
  indicator in the cells next to the inlet or the outlet exceeds
  `open_end_phi_limit` (solid passing through an open end); or when a step
  fails.
"""
channel_obstruction_parameters() =
    CaseParameters("channel_obstruction", 1, vcat(physical_parameters(), numerical_parameters(),
                        solver_option_parameters(equal_viscosity=true)))

# ==============================================================================
# 3. Computational domain and mesh
# ==============================================================================

"""
The channel `[0, Lx] x [0, 1]` on `Nx x Ny` square cells, `Nx = Lx Ny`, not
periodic: `(grid, metrics)`.
"""
function channel_grid(p::CaseParameters, Ny::Integer)
    Lx = p["Lx"]
    Nx = round(Int, Lx * Ny)
    abs(Nx - Lx * Ny) <= 1e-12 || throw(ArgumentError("Lx * Ny must be an integer for square cells."))
    grid = generate_grid(Lx, 1.0, Nx, Ny; stretch_x=:uniform, stretch_y=:uniform)
    metrics = build_mesh_metrics(grid; periodic_x=false, periodic_y=false)
    return grid, metrics
end

# ==============================================================================
# 4. Initial conditions
# ==============================================================================

# The colony profile H(x) = height cos^2(pi (x - center)/(2 half_length)) on
# |x - center| <= half_length, zero elsewhere.
struct _ColonyProfile
    height::Float64
    center::Float64
    half_length::Float64
end

_ColonyProfile(p::CaseParameters) =
    _ColonyProfile(Float64(p["colony_height"]), Float64(p["colony_center"]), Float64(p["colony_half_length"]))

function (profile::_ColonyProfile)(x::Float64)
    s = x - profile.center
    abs(s) <= profile.half_length || return 0.0
    return profile.height * cos(pi * s / (2 * profile.half_length))^2
end

"""The colony profile `H(x)` of `p`."""
channel_colony_height(p::CaseParameters, x::Real) = _ColonyProfile(p)(Float64(x))

# Signed distance to the bottom colony boundary curve y = H(s), s in the
# footprint, positive in the colony 0 <= y < H(x). Exact (to the tolerance of
# the minimization) where |d| < band; elsewhere a value of the right sign
# with |d| >= band, which is all the compact transition needs.
function _bottom_colony_distance(H::_ColonyProfile, x::Float64, y::Float64, band::Float64)
    c, a = H.center, H.half_length
    lipschitz = H.height * pi / (2a)
    inside = y < H(x)
    sgn = inside ? 1.0 : -1.0
    vertical = abs(y - H(x))
    vertical >= band * sqrt(1 + lipschitz^2) && return sgn * max(band, vertical / sqrt(1 + lipschitz^2))
    lo, hi = c - a, c + a
    if lo <= x <= hi
        lo, hi = max(lo, x - vertical), min(hi, x + vertical)
    end
    f(s) = (s - x)^2 + (H(s) - y)^2
    n = 33
    best, k = Inf, 1
    for m in 1:n
        value = f(lo + (m - 1) * (hi - lo) / (n - 1))
        value < best && ((best, k) = (value, m))
    end
    left = lo + (max(k - 1, 1) - 1) * (hi - lo) / (n - 1)
    right = lo + (min(k + 1, n) - 1) * (hi - lo) / (n - 1)
    golden = (sqrt(5) - 1) / 2
    m1, m2 = right - golden * (right - left), left + golden * (right - left)
    f1, f2 = f(m1), f(m2)
    while right - left > 1e-13
        if f1 <= f2
            right, m2, f2 = m2, m1, f1
            m1 = right - golden * (right - left)
            f1 = f(m1)
        else
            left, m1, f1 = m1, m2, f2
            m2 = left + golden * (right - left)
            f2 = f(m2)
        end
    end
    return sgn * sqrt(min(f((left + right) / 2), best))
end

"""
    channel_colony_signed_distance(p, x, y; band=Inf) -> d

Signed distance to the boundary curves of the colonies of `p`, positive in a
colony. The walls are not part of the interface. With a finite `band`, the
value is exact where `|d| < band` and only of the right sign, with
`|d| >= band`, elsewhere.
"""
channel_colony_signed_distance(p::CaseParameters, x::Real, y::Real; band::Real=Inf) =
    _colony_signed_distance(_ColonyProfile(p), Float64(x), Float64(y), isfinite(band) ? Float64(band) : 2.0)

_colony_signed_distance(H::_ColonyProfile, x::Float64, y::Float64, band::Float64) =
    max(_bottom_colony_distance(H, x, y, band), _bottom_colony_distance(H, x, 1.0 - y, band))

"""The signed distance to the colonies used by the indicator, exact within the transition width."""
function colony_distance(p::CaseParameters, width::Real)
    profile = _ColonyProfile(p)
    return (x, y) -> _colony_signed_distance(profile, Float64(x), Float64(y), width)
end

"""
Initial state before the projection: the colonies (none for `configuration =
empty`), `B = I`, `c = 1`, and the face means of the guess
`u_g = (6 y (1 - y), 0)`, also returned as `(Ug, Vg)`.
`build_channel_obstruction` replaces the velocity by its compatible
projection.
"""
function channel_initial_state(p::CaseParameters, grid, width::Real)
    Nx, Ny = grid.Nx, grid.Ny
    phi = p["configuration"] == "empty" ? zeros(Nx, Ny) : phase_cell_averages(colony_distance(p, width), grid; width=width)
    Ug, Vg = face_mean_velocities((x, y) -> 6y * (1 - y), (x, y) -> 0.0, grid)
    state = FSIState(copy(Ug), copy(Vg), phi, ones(Nx, Ny), ones(Nx, Ny), ones(Nx, Ny), zeros(Nx, Ny))
    return state, Ug, Vg
end

# ==============================================================================
# 5. Boundary conditions
# ==============================================================================

"""
The scheme-owned boundary data of `p`: the inlet (pressure datum or
prescribed parabola), the outlet pressure, the inflow data of the material
fields on both ends, the Dirichlet datum of the nutrient on the inlet side,
and no-slip walls with zero diffusive flux.
"""
function channel_obstruction_boundary(p::CaseParameters)
    drive = p["drive"]
    drive in ("pressure", "velocity") || throw(ArgumentError("drive must be pressure or velocity; received $drive."))
    if drive == "pressure"
        inlet = BoundaryOpening((0.0, 1.0); pressure=p["inlet_pressure"], phi_inflow=p["phi_inflow"],
                                resource_inflow=p["resource_inflow"])
    else
        mean = Float64(p["inlet_mean_velocity"])
        inlet = BoundaryInlet((0.0, 1.0); velocity=(y, t) -> 6 * mean * y * (1 - y), acceleration=0.0,
                              phi_inflow=p["phi_inflow"], resource_inflow=p["resource_inflow"])
    end
    outlet = BoundaryOpening((0.0, 1.0); pressure=p["outlet_pressure"], phi_inflow=p["phi_inflow"],
                             resource_inflow=p["resource_backflow"])
    return PartiallyOpenBoundaryData(left_opening=inlet, right_opening=outlet,
                                     resource_left=Dirichlet(p["resource_inlet"]))
end

# ==============================================================================
# 6. Physical and constitutive models
# ==============================================================================

"""The growth Damkohler number of the configuration of `p`."""
function channel_obstruction_growth_rate(p::CaseParameters)
    configuration = p["configuration"]
    configuration in ("control", "empty") && return 0.0
    configuration == "growing" && return p["Da_g"]
    throw(ArgumentError("configuration must be control, growing or empty; received $configuration."))
end

"""
Saturating growth (rate of the configuration) and consumption, harmonic
viscosity `1/Re`, `Lambda_mu/Re` and diffusivity `1/Pe`, `Lambda_D/Pe`, and
the linear internal-tensor stress with modulus `1/Ca`. No body force.
"""
function channel_models(p::CaseParameters, Ny::Integer)
    return FSIModels(
        growth_source=SaturatingResourceGrowth(channel_obstruction_growth_rate(p), p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
        viscosity=phase_viscosity_model(p, 1 / p["Re"], p["Lambda_mu"] / p["Re"]),
        diffusivity=HarmonicPhaseDiffusivity(1 / p["Pe"], p["Lambda_D"] / p["Pe"]),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=phase_field_method(p, Ny),
    )
end

# ==============================================================================
# 7. Numerical method
# ==============================================================================

"""The phase-field method: UWCDI with the regularization `delta_normal`."""
phase_field_method(p::CaseParameters, Ny::Integer) = PirozzoliUWCDIPhaseField(Ny; delta_normal=p["delta_normal"])

"""StructurePreservingPredictorCorrector on the partially open channel."""
channel_scheme(p::CaseParameters, settings::ControllerSettings) =
    StructurePreservingPredictorCorrector(boundary=channel_obstruction_boundary(p), cfl_max=p["cfl_max"],
                                          max_rejections=settings.max_rejections; solver_scheme_keywords(p)...)

# ==============================================================================
# 8. Time integration
# ==============================================================================

"""Step selection: `dt_max`, the Courant target and the elastic-wave limit."""
function channel_controller(p::CaseParameters)
    return ControllerSettings(dt_max=p["dt_max"], cfl_target=p["cfl_target"],
                              elastic_wave_factor=p["elastic_wave_factor"], elastic_modulus=1 / p["Ca"])
end

"""
    channel_obstruction_stop(sim, initial_width) -> nothing or reason

The case-specific stop rules at the current state: the loss of a resolvable
fluid gap (the gap below `max(resolution_cells h, 2 initial_width,
2 transition_width)`, or merged contours) and solid passing through an open
end (`end_phi > open_end_phi_limit`). The reason names the criterion and its
values.
"""
function channel_obstruction_stop(sim::Simulation, initial_width::Real)
    p = sim.parameters
    m = channel_obstruction_metrics(sim)
    h = 1 / size(sim.state.phi, 2)
    threshold = max(p["resolution_cells"] * h, 2 * (isnan(initial_width) ? 0.0 : initial_width),
                    2 * (isnan(m.transition_width) ? 0.0 : m.transition_width))
    m.merged && return "the phi = 1/2 contours of the colonies merged at x = $(m.gap_x)"
    (!isnan(m.gap) && m.gap < threshold) && return "unresolved gap: $(m.gap) < $(threshold) at x = $(m.gap_x)"
    m.end_phi > p["open_end_phi_limit"] && return "indicator $(m.end_phi) next to an open end"
    return nothing
end

"""
    build_channel_obstruction(p; Ny=p["Ny"], settings) -> (sim, initialization)

The channel of `p` on `4 Ny x Ny` square cells (sections 3-7), initialized
with the colonies (none for `configuration = empty`), `B = I`, `c = 1` and
the compatible projection of the parabolic guess. `initialization` reports
the constraint residual, the `M`-norm of the change made by the projection,
the signed fluxes `Q_in = -int_inlet u.n` and `Q_out = int_outlet u.n` and
their difference against the integrated growth (equal by the discrete
divergence theorem), the symmetry defect `max |phi(x, y) - phi(x, 1 - y)|`,
the largest indicator in the cells next to the inlet and the outlet, the
quadrature error of the indicator, and the initial transition width.
"""
function build_channel_obstruction(p::CaseParameters; Ny::Integer=p["Ny"],
                                   settings::ControllerSettings=channel_controller(p))
    grid, metrics = channel_grid(p, Ny)
    Nx = grid.Nx
    context = build_imex_context(metrics, channel_models(p, Ny); numerics=IMEXNumerics(scheme=channel_scheme(p, settings)))
    work = allocate_imex_workspace(metrics)
    width = p["width_cells"] * (1 / Ny)
    state, Ug, Vg = channel_initial_state(p, grid, width)
    phi = state.phi
    result = make_velocity_compatible!(state, context, work)
    G = zeros(Nx, Ny)
    growth_source!(G, context.models.growth_source, state.phi, state.resource)
    flux = classified_boundary_velocity_flux(context.scheme_operators, state.U, state.V)
    ends = max(maximum(phi[1, :]), maximum(phi[Nx, :]))
    sim = Simulation(p, grid, metrics, context, work, state, settings)
    initial = channel_obstruction_metrics(sim)
    initialization = (
        constraint_linf = result.constraint_linf,
        projection_change_mass_norm = velocity_mass_norm(state.U .- Ug, state.V .- Vg, context),
        inflow = -flux.left,
        outflow = flux.right,
        growth_integral = cell_integral(G, metrics),
        symmetry_defect = maximum(abs, phi .- phi[:, end:-1:1]),
        end_phi = ends,
        quadrature_error = p["configuration"] == "empty" ? 0.0 :
                           phase_quadrature_check(colony_distance(p, width), grid; width=width),
        gap = initial.gap,
        transition_width = initial.transition_width,
        minimum_area = initial.minimum_area,
    )
    return sim, initialization
end

# ==============================================================================
# 9. Diagnostics and output
# ==============================================================================

# Crossing of the level by phi along a column, from the wall at `from` (1 or
# Ny) inwards, between cell centres: the position of the first crossing from
# >= level to < level, or `nothing` if the wall cell is below the level, or
# `missing` if the column never falls below it.
function _column_crossing(column::AbstractVector, h::Float64, level::Float64, from_bottom::Bool)
    n = length(column)
    order = from_bottom ? (1:n) : (n:-1:1)
    position(k) = (k - 0.5) * h
    first = order[1]
    column[first] < level && return nothing
    previous = first
    for k in order[2:end]
        if column[k] < level
            a, b = column[previous], column[k]
            fraction = (a - level) / (a - b)
            return position(previous) + (from_bottom ? 1 : -1) * fraction * h
        end
        previous = k
    end
    return missing
end

raw"""
    channel_obstruction_metrics(sim) -> NamedTuple

Diagnostics of the channel at the current state:

- `area`: the fluid cross-section `A_f(x_i) = sum_j (1 - phi_ij) h` of each
  cell column, `minimum_area` and its abscissa `minimum_area_x`;
- `gap`: the smallest vertical distance between the `phi = 1/2` contours of
  the bottom and top colonies, over the columns where both exist (linear
  interpolation of `phi` between cell centres along the column), its
  abscissa `gap_x`; `0` if a column has no cell below `1/2` (`merged`), `NaN`
  if no column has both contours;
- `transition_width`: in the column of the gap, the largest distance between
  the `phi = 0.95` and `phi = 0.05` crossings of the two colonies (`NaN` if
  undefined);
- `inflow`, `outflow`: `Q_in = -int_inlet u.n` and `Q_out = int_outlet u.n`;
  `section_fluxes`: `int u_x dy` on the grid lines `x = sections`;
  `inlet_backflow_faces` (faces of the inlet with outflow) and
  `outlet_backflow_faces` (faces of the outlet with inflow);
- `end_phi`: the largest indicator in the cells next to the inlet or the
  outlet.
"""
function channel_obstruction_metrics(sim::Simulation)
    s = sim.state
    Nx, Ny = size(s.phi)
    h = 1 / Ny
    area = vec(sum(1 .- s.phi; dims=2)) .* h
    k = argmin(area)
    x_centres = sim.grid.x_p
    gap, gap_column, merged = Inf, 0, false
    for i in 1:Nx
        column = view(s.phi, i, :)
        low = _column_crossing(column, h, 0.5, true)
        high = _column_crossing(column, h, 0.5, false)
        if low === missing || high === missing
            gap, gap_column, merged = 0.0, i, true
            break
        end
        (low === nothing || high === nothing) && continue
        if high - low < gap
            gap, gap_column = high - low, i
        end
    end
    isinf(gap) && (gap = NaN)
    width = NaN
    if gap_column > 0 && !merged
        column = view(s.phi, gap_column, :)
        for from_bottom in (true, false)
            a = _column_crossing(column, h, 0.95, from_bottom)
            b = _column_crossing(column, h, 0.05, from_bottom)
            (a isa Float64 && b isa Float64) || continue
            width = isnan(width) ? abs(b - a) : max(width, abs(b - a))
        end
    end
    flux = classified_boundary_velocity_flux(sim.context.scheme_operators, s.U, s.V)
    sections = [sum(s.U[round(Int, x / h) + 1, :]) * h for x in sim.parameters["sections"]]
    return (
        area = area,
        minimum_area = area[k],
        minimum_area_x = x_centres[k],
        gap = gap,
        gap_x = gap_column > 0 ? x_centres[gap_column] : NaN,
        merged = merged,
        transition_width = width,
        inflow = -flux.left,
        outflow = flux.right,
        section_fluxes = sections,
        inlet_backflow_faces = count(<(0), s.U[1, :]),
        outlet_backflow_faces = count(<(0), s.U[Nx + 1, :]),
        end_phi = max(maximum(s.phi[1, :]), maximum(s.phi[Nx, :])),
    )
end

"""
    obstruction_event_brackets(times, levels_reduction, levels) -> Vector

For each level `O*` of `levels` reached by the relative reduction
`O = 1 - A_min/A_min(0)`, the first pair of stored states that brackets it
(`t_before`, `O_before`, `t_after`, `O_after`) and the linearly interpolated
time `t_interpolated`, an interpolation, not a computed state. Levels not
reached are omitted.
"""
function obstruction_event_brackets(times::AbstractVector, reduction::AbstractVector, levels::AbstractVector)
    events = Dict{String,Any}[]
    for level in levels
        for k in 2:length(times)
            if reduction[k - 1] < level <= reduction[k]
                fraction = (level - reduction[k - 1]) / (reduction[k] - reduction[k - 1])
                push!(events, Dict{String,Any}("level" => level, "t_before" => times[k - 1],
                                               "O_before" => reduction[k - 1], "t_after" => times[k],
                                               "O_after" => reduction[k],
                                               "t_interpolated" => times[k - 1] + fraction * (times[k] - times[k - 1])))
                break
            end
        end
    end
    return events
end

"""Columns of the time series written by `channel_obstruction_series_row`."""
const CHANNEL_OBSTRUCTION_SERIES_COLUMNS = [
    "time", "steps", "rejections", "last_dt", "kinetic_energy", "minimum_area", "minimum_area_x", "reduction",
    "gap", "gap_x", "transition_width", "inflow", "outflow", "section_1", "section_2", "section_3",
    "inlet_backflow_faces", "outlet_backflow_faces", "growth_integral", "phase_integral", "resource_integral",
    "phase_weighted_consumption", "resource_min", "phi_min", "phi_max", "end_phi", "r_max",
    "stored_minimum_eigenvalue", "stored_maximum_abs_determinant_error", "non_spd_cells", "pressure_max",
    "max_constraint", "max_phase_defect", "max_complement_defect", "max_mixture_defect", "max_resource_defect",
    "max_theta",
]

"""
One row of the channel series at the current state; `minimum_area0` is the
smallest fluid cross-section at the initial time, and `interval` the
per-interval maxima of the step reports (constraint, balance defects and
`theta`).
"""
function channel_obstruction_series_row(sim::Simulation, interval::AbstractDict, minimum_area0::Real)
    s = sim.state
    t = sim.controller.t
    m = channel_obstruction_metrics(sim)
    cache = predictor_corrector_cache(sim.work)
    p, q = cache.psi_valid ? (cache.psi_p, cache.psi_q) : (zeros(size(s.phi)), zeros(size(s.phi)))
    structure = structural_diagnostics(p, q, s)
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    G = zeros(size(s.phi))
    growth_source!(G, sim.context.models.growth_source, s.phi, s.resource)
    sink = zeros(size(s.phi))
    resource_sink!(sink, sim.context.models.resource_consumption, s.phi, s.resource, sim.metrics)
    sections = m.section_fluxes
    row = Dict{String,Any}(
        "time" => t, "steps" => sim.controller.steps, "rejections" => sim.controller.rejections,
        "last_dt" => sim.controller.last_dt, "kinetic_energy" => kinetic_energy(s.U, s.V, sim.context),
        "minimum_area" => m.minimum_area, "minimum_area_x" => m.minimum_area_x,
        "reduction" => 1 - m.minimum_area / minimum_area0, "gap" => m.gap, "gap_x" => m.gap_x,
        "transition_width" => m.transition_width, "inflow" => m.inflow, "outflow" => m.outflow,
        "section_1" => length(sections) >= 1 ? sections[1] : NaN,
        "section_2" => length(sections) >= 2 ? sections[2] : NaN,
        "section_3" => length(sections) >= 3 ? sections[3] : NaN,
        "inlet_backflow_faces" => m.inlet_backflow_faces, "outlet_backflow_faces" => m.outlet_backflow_faces,
        "growth_integral" => cell_integral(G, sim.metrics), "phase_integral" => cell_integral(s.phi, sim.metrics),
        "resource_integral" => cell_integral(s.resource, sim.metrics),
        "phase_weighted_consumption" => cell_integral(sink, sim.metrics),
        "resource_min" => minimum(s.resource), "phi_min" => minimum(s.phi), "phi_max" => maximum(s.phi),
        "end_phi" => m.end_phi, "r_max" => structure.r_max,
        "stored_minimum_eigenvalue" => structure.stored_minimum_eigenvalue,
        "stored_maximum_abs_determinant_error" => structure.stored_maximum_abs_determinant_error,
        "non_spd_cells" => structure.stored_non_spd_cells, "pressure_max" => maximum(abs, pressure),
    )
    for key in ("max_constraint", "max_phase_defect", "max_complement_defect", "max_mixture_defect",
                "max_resource_defect", "max_theta")
        row[key] = get(interval, key, 0.0)
    end
    return row
end

"""Per-interval maxima of the step reports, written in the time series."""
const INTERVAL_KEYS = ("max_constraint", "max_phase_defect", "max_complement_defect", "max_mixture_defect",
                       "max_resource_defect", "max_theta")

new_interval() = Dict{String,Float64}(k => 0.0 for k in INTERVAL_KEYS)

function track!(interval, report)
    bump!(key, value) = (interval[key] = max(interval[key], value))
    bump!("max_constraint", max(report.constraint_linf, report.provisional_constraint_linf))
    bump!("max_phase_defect", abs(report.phase_balance_defect))
    bump!("max_complement_defect", abs(report.complement_balance_defect))
    bump!("max_mixture_defect", abs(report.mixture_balance_defect))
    bump!("max_resource_defect", abs(report.resource_balance_defect))
    bump!("max_theta", report.theta)
    return interval
end

"""Field snapshot at the current time: the state and the diagnostic pressure."""
function snapshot(directory, sim)
    s = sim.state
    t = sim.controller.t
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    write_field_snapshot(directory, @sprintf("t%08.4f", t),
                         Dict("phi" => s.phi, "resource" => s.resource, "U" => s.U, "V" => s.V, "sigma_xx" => s.sigma_xx,
                              "sigma_yy" => s.sigma_yy, "sigma_xy" => s.sigma_xy, "pressure" => pressure);
                         metadata=Dict("time" => float_bits(t)))
end

# ==============================================================================
# 10. Studies and command-line entry point
# ==============================================================================

"""
One run of the configuration of `p`, from the initial state or, with
`checkpoint` (a path as given on the command line), from a checkpoint written
by a run with the same parameters.
"""
function run_configuration(p, directory; checkpoint="")
    sim, init = build_channel_obstruction(p)
    restarted = !isempty(checkpoint)
    restarted && load_checkpoint!(sim, input_path(checkpoint))
    label = @sprintf("%s_%s_Ny%d", p["drive"], p["configuration"], p["Ny"])
    subdirectory = joinpath(directory, label)
    mkpath(subdirectory)
    Ny = p["Ny"]
    @printf("%s: Da_g = %g, Re = %g, Ca = %g, Pe = %g, %d x %d cells, T = %g%s\n", label,
            channel_obstruction_growth_rate(p), p["Re"], p["Ca"], p["Pe"], 4Ny, Ny, p["T"],
            restarted ? @sprintf(", continued from t = %.4f", sim.controller.t) : "")
    @printf("  initialization: constraint %.2e, projection change |du|_M %.3e, Q_in %.6f, Q_out %.6f, Q_out - Q_in %.3e = int G %.3e\n",
            init.constraint_linf, init.projection_change_mass_norm, init.inflow, init.outflow,
            init.outflow - init.inflow, init.growth_integral)
    @printf("  colonies: gap %.4f, transition width %.4f, A_min %.4f, symmetry defect %.1e, phi next to the ends %.1e, quadrature %.1e\n",
            init.gap, init.transition_width, init.minimum_area, init.symmetry_defect, init.end_phi, init.quadrature_error)
    area0 = init.minimum_area
    table = CSVTable(joinpath(subdirectory, restarted ? @sprintf("series_from_t%.4f.csv", sim.controller.t) : "series.csv"),
                     CHANNEL_OBSTRUCTION_SERIES_COLUMNS)
    interval, totals = new_interval(), new_interval()
    write_row!(table, channel_obstruction_series_row(sim, interval, area0))
    T = p["T"]
    t_start = sim.controller.t
    outputs = collect(0.0:p["output_interval"]:T)
    series = collect(p["series_interval"]:p["series_interval"]:T)
    targets = filter(t -> t_start < t <= T, sort(unique(vcat(series, outputs, [T]))))
    restarted || snapshot(joinpath(subdirectory, "snapshots"), sim)
    times, reduction = [sim.controller.t], [1 - channel_obstruction_metrics(sim).minimum_area / area0]
    reversals = 0
    previous_inlet = sign.(sim.state.U[1, :])
    on_step = function (s, r, dt)
        track!(interval, r)
        track!(totals, r)
        m = channel_obstruction_metrics(s)
        push!(times, s.controller.t)
        push!(reduction, 1 - m.minimum_area / area0)
        current = sign.(s.state.U[1, :])
        reversals += count(current .!= previous_inlet)
        previous_inlet = current
    end
    stop = (s, r) -> channel_obstruction_stop(s, init.transition_width)
    status, message = :completed, ""
    elapsed = @elapsed for target in targets
        status, message = advance!(sim, target; on_step=on_step, stop=stop)
        write_row!(table, channel_obstruction_series_row(sim, interval, area0))
        interval = new_interval()
        at_output = any(t -> abs(t - sim.controller.t) <= 1e-12, outputs)
        if at_output || status !== :completed
            snapshot(joinpath(subdirectory, "snapshots"), sim)
            save_checkpoint(joinpath(subdirectory, "checkpoints"), sim; label=@sprintf("t%08.4f", sim.controller.t))
        end
        status === :completed || break
    end
    close_table!(table)
    events = obstruction_event_brackets(times, reduction, p["obstruction_levels"])
    final = channel_obstruction_series_row(sim, totals, area0)
    ledger = sim.ledger
    @printf("  %s at t = %.4f after %d steps (%d rejections, %.1f s)\n", status, sim.controller.t,
            sim.controller.steps, sim.controller.rejections, elapsed)
    isempty(message) || println("  stopped: ", message)
    @printf("  A_min %.4f at x = %.3f, reduction %.4f, gap %.4f, width %.4f; phi in [%.2e, %.6f], c_min %.4f\n",
            final["minimum_area"], final["minimum_area_x"], final["reduction"], final["gap"], final["transition_width"],
            final["phi_min"], final["phi_max"], final["resource_min"])
    @printf("  Q_in %.6f, Q_out %.6f, sections x = %s: %s; inlet face sign changes %d\n", final["inflow"],
            final["outflow"], join(p["sections"], ", "),
            join([@sprintf("%.6f", final["section_$k"]) for k in 1:min(3, length(p["sections"]))], ", "), reversals)
    @printf("  r_max %.3f, stored min eigenvalue %.3e, det error %.2e, non-SPD %d, max |p| %.3f\n",
            final["r_max"], final["stored_minimum_eigenvalue"], final["stored_maximum_abs_determinant_error"],
            final["non_spd_cells"], final["pressure_max"])
    @printf("  over the run: constraint %.2e, defects phase %.2e complement %.2e mixture %.2e resource %.2e, max theta %.3f\n",
            totals["max_constraint"], totals["max_phase_defect"], totals["max_complement_defect"],
            totals["max_mixture_defect"], totals["max_resource_defect"], totals["max_theta"])
    @printf("  accumulated: mixture production %.6e outflow %.6e; phase change %.6e = production %.6e - outflow %.6e\n",
            ledger["mixture_production"], ledger["mixture_outflow"], ledger["phase_change"],
            ledger["phase_production"], ledger["phase_outflow"])
    for e in events
        @printf("  obstruction %.2f reached between t = %.4f (O = %.4f) and t = %.4f (O = %.4f); interpolated t = %.4f\n",
                e["level"], e["t_before"], e["O_before"], e["t_after"], e["O_after"], e["t_interpolated"])
    end
    summary = Dict{String,Any}("status" => String(status), "message" => message, "final_time" => sim.controller.t,
                               "steps" => sim.controller.steps, "rejections" => sim.controller.rejections,
                               "wall_seconds" => elapsed, "initial_constraint" => init.constraint_linf,
                               "initial_projection_change" => init.projection_change_mass_norm,
                               "initial_gap" => init.gap, "initial_transition_width" => init.transition_width,
                               "initial_minimum_area" => init.minimum_area,
                               "initial_symmetry_defect" => init.symmetry_defect,
                               "quadrature_error" => init.quadrature_error, "inlet_sign_changes" => reversals,
                               "continued_from" => checkpoint)
    # How the continuation relates to the run that wrote the checkpoint.
    restarted && (summary["continuation"] = checkpoint_continuation(input_path(checkpoint), sim))
    for (k, v) in totals
        summary[k] = v
    end
    for (k, v) in ledger
        summary["ledger_" * k] = v
    end
    extra = Dict{String,Any}("summary" => summary)
    isempty(events) || (extra["obstruction_events"] = Dict(@sprintf("O%.2f", e["level"]) => e for e in events))
    write_run_manifest(joinpath(subdirectory, "manifest.toml"), p; extra=extra)
    return sim, status
end

"""
    main(args)

Command-line entry point: `--mode=<study>`, `--checkpoint=path` (continue)
and `--name=value` overrides of any parameter of sections 1 and 2. A
relative checkpoint path is read from the working directory or, failing
that, from the repository root.
"""
function main(args)
    args = configure_blas_threads!(args)
    p = channel_obstruction_parameters()
    mode = option_value(args, "mode", "smoke")
    mode in ("smoke", "run", "continue") || throw(ArgumentError("Unknown mode $mode."))
    apply_overrides!(p, filter(a -> !startswith(a, "--mode=") && !startswith(a, "--checkpoint="), args))
    directory = joinpath(repository_root(), p["output_directory"], mode)
    mkpath(directory)
    if mode == "run"
        run_configuration(p, directory)
    elseif mode == "continue"
        checkpoint = option_value(args, "checkpoint", "")
        isempty(checkpoint) && throw(ArgumentError("--checkpoint=path is required in continue mode."))
        run_configuration(p, directory; checkpoint=checkpoint)
    else
        note_fixed_options(args, mode, ("configuration", "Ny", "T", "output_interval");
                           hint="Use --mode=run to choose it.")
        for (configuration, Ny, T) in (("empty", 16, 0.5), ("control", 16, 0.5), ("growing", 16, 0.5),
                                       ("empty", 32, 0.25))
            q = deepcopy(p)
            q["configuration"] = configuration
            q["Ny"] = Ny
            q["T"] = T
            q["output_interval"] = T
            run_configuration(q, directory)
        end
    end
end

end # module ChannelObstructionBenchmark

# Run the selected study only when this file is executed as a script; including
# it (from the tests or the REPL) only defines the module.
if abspath(PROGRAM_FILE) == @__FILE__
    ChannelObstructionBenchmark.main(ARGS)
end
