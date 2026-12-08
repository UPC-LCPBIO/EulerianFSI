# Initial-condition generators: compact phase transitions, signed distances
# and exact face-mean velocities.

export compact_transition, disk_signed_distance, phase_cell_averages, phase_quadrature_check,
       face_mean_velocities, streamfunction_face_velocities

"""
    compact_transition(d, w)

Compact phase profile of a signed distance `d` (positive inside the material)
with **full** transition width `w`: `0` for `d <= -w/2`, `1` for `d >= w/2`,
and `(1 + sin(pi d / w))/2` in between. It is continuously differentiable,
exactly zero and one outside the transition, and takes values in `[0, 1]`.
"""
function compact_transition(d::Real, w::Real)
    w > 0 || throw(ArgumentError("The transition width must be positive."))
    d <= -w / 2 && return 0.0
    d >= w / 2 && return 1.0
    return 0.5 * (1 + sin(pi * d / w))
end

"""
    disk_signed_distance(x, y, center, radius; period_x=nothing)

Signed distance to the circle of `radius` about `center`, positive inside.
With `period_x`, the minimum-image distance in a domain periodic in `x`.
"""
function disk_signed_distance(x::Real, y::Real, center, radius::Real; period_x=nothing)
    dx = x - center[1]
    if period_x !== nothing
        dx -= period_x * round(dx / period_x)
    end
    return radius - hypot(dx, y - center[2])
end

"""
    phase_cell_averages(signed_distance, grid; width, n=8, subdivisions=4) -> Matrix

Cell averages of `compact_transition(signed_distance(x, y), width)`. The
quadrature integrates a function that is only continuously differentiable
across the edges of the transition, so cells are subdivided; the result is
compared with a finer rule by `phase_quadrature_check`. Averages of values in
`[0, 1]` with positive weights lie in `[0, 1]`; no clipping is applied.
"""
function phase_cell_averages(signed_distance, grid; width::Real, n::Integer=8, subdivisions::Integer=4)
    return cell_averages((x, y) -> compact_transition(signed_distance(x, y), width), grid;
                         n=n, subdivisions=subdivisions)
end

"""
    face_mean_velocities(u, v, grid; n=8, subdivisions=1) -> (U, V)

Exact face means (to quadrature accuracy) of the velocity components
`u(x, y)` and `v(x, y)` on the MAC faces of `grid`: `U[i, j]` is the mean of
`u(x_u[i], y)` over the face height and `V[i, j]` the mean of `v(x, y_v[j])`
over the face width. The face mean of the normal component is the flux per
unit length, so `D u` equals the cell mean of the continuous divergence.
Each face is split into `subdivisions` equal parts with `n` points each.
"""
function face_mean_velocities(u, v, grid; n::Integer=8, subdivisions::Integer=1)
    Nx, Ny = grid.Nx, grid.Ny
    U = zeros(Float64, Nx + 1, Ny)
    V = zeros(Float64, Nx, Ny + 1)
    m = subdivisions
    average(f, a, b) = sum(interval_average(f, a + (k - 1) * (b - a) / m, a + k * (b - a) / m, n) for k in 1:m) / m
    for j in 1:Ny, i in 1:(Nx + 1)
        U[i, j] = average(y -> u(grid.x_u[i], y), grid.y_v[j], grid.y_v[j + 1])
    end
    for j in 1:(Ny + 1), i in 1:Nx
        V[i, j] = average(x -> v(x, grid.y_v[j]), grid.x_u[i], grid.x_u[i + 1])
    end
    return U, V
end

"""
    streamfunction_face_velocities(psi, grid) -> (U, V)

Face means of `u = (d psi/dy, -d psi/dx)` for a stream function `psi(x, y)`,
computed exactly as differences of `psi` at the face end points. The discrete
divergence of the result vanishes up to rounding, for every grid.
"""
function streamfunction_face_velocities(psi, grid)
    Nx, Ny = grid.Nx, grid.Ny
    U = zeros(Float64, Nx + 1, Ny)
    V = zeros(Float64, Nx, Ny + 1)
    for j in 1:Ny, i in 1:(Nx + 1)
        y0, y1 = grid.y_v[j], grid.y_v[j + 1]
        U[i, j] = (psi(grid.x_u[i], y1) - psi(grid.x_u[i], y0)) / (y1 - y0)
    end
    for j in 1:(Ny + 1), i in 1:Nx
        x0, x1 = grid.x_u[i], grid.x_u[i + 1]
        V[i, j] = -(psi(x1, grid.y_v[j]) - psi(x0, grid.y_v[j])) / (x1 - x0)
    end
    return U, V
end

"""
    phase_quadrature_check(signed_distance, grid; width, n=8, subdivisions=4) -> Float64

Largest difference between the cell averages of `phase_cell_averages` and
those of a rule with twice as many subdivisions; recorded in the manifest as
the quadrature error of the initial indicator.
"""
function phase_quadrature_check(signed_distance, grid; width::Real, n::Integer=8, subdivisions::Integer=4)
    coarse = phase_cell_averages(signed_distance, grid; width=width, n=n, subdivisions=subdivisions)
    fine = phase_cell_averages(signed_distance, grid; width=width, n=n, subdivisions=2subdivisions)
    return maximum(abs, coarse .- fine)
end
