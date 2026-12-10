# Diagnostics of states of the open channel: weighted integrals and norms,
# energies, structural checks and shape metrics. All weights come from the
# grid metrics; the velocity weights are the diagonal of the velocity mass
# matrix of the scheme (half volumes on the outlet).

export cell_integral, cell_norm, velocity_mass_norm, velocity_vector,
       kinetic_energy, corner_vorticity, enstrophy, horizontal_mode_energies,
       structural_diagnostics, shape_metrics, field_statistics,
       cavity_shape_metrics, cavity_series_row, CAVITY_SERIES_COLUMNS

"""Integral `sum_K |K| f_K` of a cell field."""
function cell_integral(f, metrics)
    return sum(f[i, j] * metrics.dx_c[i] * metrics.dy_c[j] for j in 1:metrics.Ny, i in 1:metrics.Nx)
end

"""Weighted L2 norm `sqrt(sum_K |K| f_K^2)` of a cell field."""
cell_norm(f, metrics) = sqrt(cell_integral(f .^ 2, metrics))

"""Velocity vector of `(U, V)` in the unknown layout of the scheme's operators."""
velocity_vector(U, V, context) = _reference_velocity_vector(context.scheme_operators, U, V)

"""`M`-norm `sqrt(u' M u)` of a velocity difference given as MAC arrays."""
function velocity_mass_norm(U, V, context)
    u = velocity_vector(U, V, context)
    return sqrt(sum(context.scheme_operators.velocity_mass .* u .^ 2))
end

"""Kinetic energy `u' M u / 2` of the discrete velocity."""
function kinetic_energy(U, V, context)
    u = velocity_vector(U, V, context)
    return 0.5 * sum(context.scheme_operators.velocity_mass .* u .^ 2)
end

"""
    corner_vorticity(U, V, metrics) -> (omega, weights)

Vorticity `dv/dx - du/dy` at the cell corners `(x_u[i], y_v[j+1])`,
`j = 0, ..., Ny`, of the x-periodic channel, with the boundary conventions of
the viscous operator: `u = 0` on the wall and on the open boundary, at half a
cell from the adjacent `U` points, and `v = 0` on the wall. `weights` are the
corner control areas, halved on both boundaries.
"""
function corner_vorticity(U, V, metrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    omega = zeros(Float64, Nx, Ny + 1)
    weights = zeros(Float64, Nx, Ny + 1)
    for i in 1:Nx
        im = mod1(i - 1, Nx)
        omega[i, 1] = -U[i, 1] / (metrics.dy_f[1] / 2)
        weights[i, 1] = metrics.dx_f[i] * metrics.dy_f[1] / 2
        for j in 1:(Ny - 1)
            omega[i, j + 1] = (V[i, j + 1] - V[im, j + 1]) / metrics.dx_f[i] -
                              (U[i, j + 1] - U[i, j]) / metrics.dy_f[j + 1]
            weights[i, j + 1] = metrics.dx_f[i] * metrics.dy_f[j + 1]
        end
        omega[i, Ny + 1] = (V[i, Ny + 1] - V[im, Ny + 1]) / metrics.dx_f[i] + U[i, Ny] / (metrics.dy_f[Ny + 1] / 2)
        weights[i, Ny + 1] = metrics.dx_f[i] * metrics.dy_f[Ny + 1] / 2
    end
    return omega, weights
end

"""Enstrophy `sum omega^2 w / 2` over the corners of `corner_vorticity`."""
function enstrophy(U, V, metrics)
    omega, w = corner_vorticity(U, V, metrics)
    return 0.5 * sum(w .* omega .^ 2)
end

"""
    horizontal_mode_energies(U, V, metrics; kmax=8) -> Vector

Kinetic energy in the horizontal Fourier modes `k = 1, ..., kmax` of the
velocity on a uniform x-periodic grid: for each row of faces the discrete
Fourier coefficients `a_k` of `U` (and of `V`) are formed, and
`E_k = sum_rows (row height) Lx (|a_k|^2 + |a_{-k}|^2) / 2`, so that
`sum_k E_k` over all modes is the row-integrated kinetic energy (Parseval).
`V` rows use the vertical spacing between cell centres, halved on the outlet.
"""
function horizontal_mode_energies(U, V, metrics; kmax::Integer=8)
    Nx, Ny = metrics.Nx, metrics.Ny
    Lx = metrics.Lx
    kmax = min(kmax, Nx ÷ 2)
    E = zeros(Float64, kmax)
    function row_energy!(E, row, height)
        for k in 1:kmax
            ak = sum(row[i] * cis(-2pi * k * (i - 1) / Nx) for i in 1:Nx) / Nx
            bk = sum(row[i] * cis(2pi * k * (i - 1) / Nx) for i in 1:Nx) / Nx
            factor = (2k == Nx) ? 0.5 : 1.0          # the Nyquist mode appears once
            E[k] += factor * height * Lx * (abs2(ak) + abs2(bk)) / 2
        end
    end
    for j in 1:Ny
        row_energy!(E, view(U, 1:Nx, j), metrics.dy_c[j])
    end
    for j in 2:(Ny + 1)
        height = j <= Ny ? metrics.dy_f[j] : metrics.dy_f[Ny + 1] / 2
        row_energy!(E, view(V, :, j), height)
    end
    return E
end

"""
    structural_diagnostics(psi_p, psi_q, state) -> NamedTuple

Admissibility of the elastic state, from two sources that are reported
separately:

- the authoritative logarithm: `r_max = max |Psi|`, and the closed-form
  smallest eigenvalue `exp(-r_max)` and determinant `1` of `exp(Psi)`;
- the stored Float64 components `state.sigma_*`: their smallest eigenvalue,
  largest `|det - 1|` and number of cells that are not positive definite.
"""
function structural_diagnostics(psi_p, psi_q, state)
    r = hypot.(psi_p, psi_q)
    stored = structure_tensor_diagnostics(state.sigma_xx, state.sigma_yy, state.sigma_xy)
    return (
        r_max = maximum(r),
        exact_minimum_eigenvalue = exp(-maximum(r)),
        stored_minimum_eigenvalue = stored.minimum_eigenvalue,
        stored_maximum_abs_determinant_error = stored.maximum_abs_determinant_error,
        stored_non_spd_cells = stored.non_spd_count,
    )
end

"""
    shape_metrics(phi, grid, metrics; level=0.5, period_x=metrics.Lx) -> NamedTuple

Shape of the material described by the indicator `phi` in an x-periodic
domain:

- `volume = <phi>`;
- `centroid`, with the x-coordinate as a circular mean (periodic-aware);
- `moment_eigenvalues` and `orientation` (radians, of the major axis) of the
  second moments about the centroid, with minimum-image x-distances;
- `perimeter`: the isotropic total variation `int |grad phi|`, from centred
  cell gradients (one-sided in the first and last rows);
- `circularity = 4 pi volume / perimeter^2` (one for a disk);
- `transition_area`: the area where `0.05 < phi < 0.95`, and
  `effective_thickness = transition_area / perimeter`;
- `minimum_top_distance`, `minimum_bottom_distance`: of cells with
  `phi >= level` from `y = Ly` and `y = 0`.

The metrics assume a single connected body; the caller is responsible for
recognising disconnection or outflow events.
"""
function shape_metrics(phi, grid, metrics; level::Real=0.5, period_x::Real=metrics.Lx)
    Nx, Ny = metrics.Nx, metrics.Ny
    w = [metrics.dx_c[i] * metrics.dy_c[j] for i in 1:Nx, j in 1:Ny]
    volume = sum(w .* phi)
    angle = 2pi .* grid.x_p ./ period_x
    s = sum(w[i, j] * phi[i, j] * sin(angle[i]) for i in 1:Nx, j in 1:Ny)
    c = sum(w[i, j] * phi[i, j] * cos(angle[i]) for i in 1:Nx, j in 1:Ny)
    xc = mod(atan(s, c) * period_x / (2pi), period_x)
    yc = sum(w .* phi .* grid.y_p') / volume
    Ixx = Iyy = Ixy = 0.0
    for j in 1:Ny, i in 1:Nx
        dx = grid.x_p[i] - xc
        dx -= period_x * round(dx / period_x)
        dy = grid.y_p[j] - yc
        m = w[i, j] * phi[i, j]
        Ixx += m * dx^2
        Iyy += m * dy^2
        Ixy += m * dx * dy
    end
    I = Symmetric([Ixx Ixy; Ixy Iyy] ./ volume)
    E = eigen(I)
    major = E.vectors[:, 2]
    perimeter = 0.0
    for j in 1:Ny, i in 1:Nx
        ip, im = mod1(i + 1, Nx), mod1(i - 1, Nx)
        gx = (phi[ip, j] - phi[im, j]) / (metrics.dx_f[i] + metrics.dx_f[ip])
        gy = if j == 1
            (phi[i, 2] - phi[i, 1]) / metrics.dy_f[2]
        elseif j == Ny
            (phi[i, Ny] - phi[i, Ny - 1]) / metrics.dy_f[Ny]
        else
            (phi[i, j + 1] - phi[i, j - 1]) / (metrics.dy_f[j] + metrics.dy_f[j + 1])
        end
        perimeter += w[i, j] * hypot(gx, gy)
    end
    transition = sum(w[k] for k in eachindex(phi) if 0.05 < phi[k] < 0.95; init=0.0)
    inside = [phi[i, j] >= level for i in 1:Nx, j in 1:Ny]
    top = any(inside) ? minimum(metrics.Ly - grid.y_p[j] for i in 1:Nx, j in 1:Ny if inside[i, j]) : NaN
    bottom = any(inside) ? minimum(grid.y_p[j] for i in 1:Nx, j in 1:Ny if inside[i, j]) : NaN
    return (
        volume = volume,
        centroid = (xc, yc),
        moment_eigenvalues = (E.values[1], E.values[2]),
        orientation = atan(major[2], major[1]),
        perimeter = perimeter,
        circularity = perimeter > 0 ? 4pi * volume / perimeter^2 : NaN,
        transition_area = transition,
        effective_thickness = perimeter > 0 ? transition / perimeter : NaN,
        minimum_top_distance = top,
        minimum_bottom_distance = bottom,
    )
end

"""Integral, phase-weighted mean and variance of a cell field `c`."""
function field_statistics(c, phi, metrics)
    total = cell_integral(c, metrics)
    area = cell_integral(ones(size(c)), metrics)
    mean = total / area
    phase = cell_integral(phi, metrics)
    return (
        integral = total,
        mean = mean,
        variance = cell_integral((c .- mean) .^ 2, metrics) / area,
        phase_weighted_mean = phase > 0 ? cell_integral(phi .* c, metrics) / phase : NaN,
    )
end

# ------------------------------------------------------------------------------
# Cavities: shape of a body in a domain without periodic direction, and the
# time-series row shared by the lid-driven cavity and the open cavity.
# ------------------------------------------------------------------------------

"""
    cavity_shape_metrics(phi, grid, metrics; level=0.5) -> NamedTuple

Shape of the body described by `phi` in the cavity (no periodic direction):
`volume = <phi>`, the centroid, the eigenvalues and orientation (radians, of
the major axis) of the second moments about the centroid, the perimeter as
the total variation `int |grad phi|` (centred cell gradients, one-sided next
to the walls), the circularity `4 pi volume / perimeter^2`, and the smallest
distance of a cell centre with `phi >= level` from the walls. Without
material (`<phi> = 0`, the pure-fluid control) every shape quantity is `NaN`.
"""
function cavity_shape_metrics(phi, grid, metrics; level::Real=0.5)
    Nx, Ny = metrics.Nx, metrics.Ny
    w = [metrics.dx_c[i] * metrics.dy_c[j] for i in 1:Nx, j in 1:Ny]
    volume = sum(w .* phi)
    volume > 0 || return (volume = volume, centroid = (NaN, NaN), moment_eigenvalues = (NaN, NaN), orientation = NaN,
                          perimeter = NaN, circularity = NaN, minimum_wall_distance = NaN)
    xc = sum(w[i, j] * phi[i, j] * grid.x_p[i] for i in 1:Nx, j in 1:Ny) / volume
    yc = sum(w[i, j] * phi[i, j] * grid.y_p[j] for i in 1:Nx, j in 1:Ny) / volume
    Ixx = Iyy = Ixy = 0.0
    for j in 1:Ny, i in 1:Nx
        m = w[i, j] * phi[i, j]
        dx, dy = grid.x_p[i] - xc, grid.y_p[j] - yc
        Ixx += m * dx^2
        Iyy += m * dy^2
        Ixy += m * dx * dy
    end
    E = eigen(Symmetric([Ixx Ixy; Ixy Iyy] ./ volume))
    major = E.vectors[:, 2]
    derivative(f, k, n, spacing) = k == 1 ? (f(2) - f(1)) / spacing[2] :
                                   k == n ? (f(n) - f(n - 1)) / spacing[n] :
                                   (f(k + 1) - f(k - 1)) / (spacing[k] + spacing[k + 1])
    perimeter = 0.0
    for j in 1:Ny, i in 1:Nx
        gx = derivative(k -> phi[k, j], i, Nx, metrics.dx_f)
        gy = derivative(k -> phi[i, k], j, Ny, metrics.dy_f)
        perimeter += w[i, j] * hypot(gx, gy)
    end
    inside = [(i, j) for i in 1:Nx, j in 1:Ny if phi[i, j] >= level]
    wall_distance = isempty(inside) ? NaN :
        minimum(min(grid.x_p[i], metrics.Lx - grid.x_p[i], grid.y_p[j], metrics.Ly - grid.y_p[j]) for (i, j) in inside)
    return (
        volume = volume,
        centroid = (xc, yc),
        moment_eigenvalues = (E.values[1], E.values[2]),
        orientation = atan(major[2], major[1]),
        perimeter = perimeter,
        circularity = perimeter > 0 ? 4pi * volume / perimeter^2 : NaN,
        minimum_wall_distance = wall_distance,
    )
end

"""Columns of the time series written by `cavity_series_row`."""
const CAVITY_SERIES_COLUMNS = [
    "time", "steps", "rejections", "last_dt", "kinetic_energy", "volume", "centroid_x", "centroid_y",
    "moment_minor", "moment_major", "orientation", "perimeter", "circularity", "minimum_wall_distance",
    "phi_min", "phi_max", "r_max", "stored_minimum_eigenvalue", "stored_maximum_abs_determinant_error",
    "non_spd_cells", "pressure_max", "pressure_weighted_mean", "max_constraint", "max_gauge_multiplier",
    "max_phase_defect", "max_complement_defect", "max_mixture_defect", "max_resource_defect",
    "max_mixture_outflow", "max_phase_outflow", "phase_integral", "resource_integral",
]

"""
One row of the cavity series at the current state. `interval` holds the
largest constraint residual, gauge multiplier, balance defects and boundary
outflows over the steps since the previous row (as accumulated by the driver).
"""
function cavity_series_row(sim::Simulation, interval::AbstractDict)
    s = sim.state
    t = sim.controller.t
    shape = cavity_shape_metrics(s.phi, sim.grid, sim.metrics)
    cache = predictor_corrector_cache(sim.work)
    p, q = cache.psi_valid ? (cache.psi_p, cache.psi_q) : (zeros(size(s.phi)), zeros(size(s.phi)))
    structure = structural_diagnostics(p, q, s)
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    row = Dict{String,Any}(
        "time" => t, "steps" => sim.controller.steps, "rejections" => sim.controller.rejections,
        "last_dt" => sim.controller.last_dt, "kinetic_energy" => kinetic_energy(s.U, s.V, sim.context),
        "volume" => shape.volume, "centroid_x" => shape.centroid[1], "centroid_y" => shape.centroid[2],
        "moment_minor" => shape.moment_eigenvalues[1], "moment_major" => shape.moment_eigenvalues[2],
        "orientation" => shape.orientation, "perimeter" => shape.perimeter, "circularity" => shape.circularity,
        "minimum_wall_distance" => shape.minimum_wall_distance,
        "phi_min" => minimum(s.phi), "phi_max" => maximum(s.phi),
        "r_max" => structure.r_max, "stored_minimum_eigenvalue" => structure.stored_minimum_eigenvalue,
        "stored_maximum_abs_determinant_error" => structure.stored_maximum_abs_determinant_error,
        "non_spd_cells" => structure.stored_non_spd_cells,
        "pressure_max" => maximum(abs, pressure), "pressure_weighted_mean" => cell_integral(pressure, sim.metrics),
        "phase_integral" => cell_integral(s.phi, sim.metrics), "resource_integral" => cell_integral(s.resource, sim.metrics),
    )
    for key in ("max_constraint", "max_gauge_multiplier", "max_phase_defect", "max_complement_defect",
                "max_mixture_defect", "max_resource_defect", "max_mixture_outflow", "max_phase_outflow")
        row[key] = get(interval, key, 0.0)
    end
    return row
end
