# Prescribed body force of a manufactured solution, sampled pointwise at the
# MAC velocity points at the evaluation time.

export ManufacturedBodyForce, mac_points

"""
    mac_points(metrics) -> (xu, yu, xv, yv)

Coordinates of the velocity points of the channel grid, with the origin of the
domain at `(0, 0)`: `U[i, j]` at `(xu[i], yu[j])` (`i = 1, ..., Nx + 1`, the
last column being the periodic image of the first) and `V[i, j]` at
`(xv[i], yv[j])` (`j = 1, ..., Ny + 1`, from the wall to `Gamma`).
"""
function mac_points(metrics)
    xf = [0.0; cumsum(metrics.dx_c)]
    yf = [0.0; cumsum(metrics.dy_c)]
    xc = [(xf[i] + xf[i + 1]) / 2 for i in 1:metrics.Nx]
    yc = [(yf[j] + yf[j + 1]) / 2 for j in 1:metrics.Ny]
    return xf, yc, xc, yf
end

"""
    ManufacturedBodyForce(force; capacity=4)

Body force `force(x, y, t) -> (f_x, f_y)` sampled pointwise at the MAC
points (`mac_points`), including the wall row and the outlet row on `Gamma`,
at the time requested by the scheme (the stage times `t^n` and `t^{n+1}`).
This is the pointwise sampling of a prescribed load used by the scheme for
every body force. The samples of the last `capacity` times and grids are
cached, since consecutive steps share a stage time; `evaluations` counts the
grid evaluations actually performed. The points are sampled on the Julia
threads of the session (`julia -t n`); `force` must therefore be free of
shared mutable state, and the samples are the same for any number of
threads.
"""
mutable struct ManufacturedBodyForce{F} <: AbstractBodyForce
    force::F
    capacity::Int
    keys::Vector{Tuple{Float64,Int,Int}}
    values::Vector{Tuple{Matrix{Float64},Matrix{Float64}}}
    evaluations::Int
end

ManufacturedBodyForce(force; capacity::Integer=4) =
    ManufacturedBodyForce(force, Int(capacity), Tuple{Float64,Int,Int}[], Tuple{Matrix{Float64},Matrix{Float64}}[], 0)

function _sample_force(model::ManufacturedBodyForce, t::Float64, metrics)
    Nx, Ny = metrics.Nx, metrics.Ny
    xu, yu, xv, yv = mac_points(metrics)
    Fx = zeros(Float64, Nx + 1, Ny)
    Fy = zeros(Float64, Nx, Ny + 1)
    # Every point is evaluated independently and written to its own entry, so
    # the samples do not depend on the number of Julia threads (`julia -t`).
    Threads.@threads for j in 1:Ny
        for i in 1:(Nx + 1)
            Fx[i, j] = Float64(model.force(xu[i], yu[j], t)[1])
        end
    end
    Threads.@threads for j in 1:(Ny + 1)
        for i in 1:Nx
            Fy[i, j] = Float64(model.force(xv[i], yv[j], t)[2])
        end
    end
    (all(isfinite, Fx) && all(isfinite, Fy)) || throw(ArgumentError("The manufactured force is not finite at t = $t."))
    model.evaluations += 1
    return Fx, Fy
end

function body_force!(Fx, Fy, model::ManufacturedBodyForce, t::Real, metrics::MeshMetrics)
    size(Fx) == (metrics.Nx + 1, metrics.Ny) && size(Fy) == (metrics.Nx, metrics.Ny + 1) ||
        throw(DimensionMismatch("Force arrays do not match the grid."))
    isfinite(t) || throw(ArgumentError("Body-force evaluation time must be finite."))
    key = (Float64(t), metrics.Nx, metrics.Ny)
    k = findfirst(==(key), model.keys)
    if k === nothing
        push!(model.keys, key)
        push!(model.values, _sample_force(model, Float64(t), metrics))
        if length(model.keys) > model.capacity
            popfirst!(model.keys)
            popfirst!(model.values)
        end
        k = length(model.keys)
    end
    copyto!(Fx, model.values[k][1])
    copyto!(Fy, model.values[k][2])
    return Fx, Fy
end
