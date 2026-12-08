# Independent reference of nutrient-driven homogeneous expansion of a
# material that fills the x-periodic channel (phi = 1), and of the reduced
# diffusion problem used as a nutrient control. Only scalar formulas and
# scalar integrators are used; nothing calls the solver.

export HomogeneousExpansionReference, homogeneous_expansion_reference, expansion_state,
       diffusion_cosine_cell_averages

raw"""
    HomogeneousExpansionReference

Exact solution of the scaled model with `phi = 1`, no body force and
horizontally homogeneous fields, on `[0, 1]^2` periodic in `x` with a fixed
wall at `y = 0` and the open boundary `y = 1` with `p = 0`:

    c' = -Da_c c/(K_C + c) - Da_g c^2/(K_G + c),     c(0) = c0,
    g  = Da_g c/(K_G + c),     d' = g d,     d(0) = 1,
    u = (0, g y),   B = diag(1/d, d),   Psi = diag(-log d, log d),
    p = (g' + g^2)(1 - y^2)/2,   tau_yy = g/Re + (d - 1)/Ca,

with `g' = Da_g K_G c'/(K_G + c)^2`. The material acceleration of `u` is
`(g' + g^2) y`; the extra stress is uniform, so the pressure gradient alone
balances it, and `p(1) = 0`. The divergence of `u` equals `g = G(1, c)`; the
outflow through `y = 1` equals `g`, the total nutrient is `c` and its rate is
`-C - c g`.

`(c, d)` is integrated in BigFloat with the classical Runge-Kutta method on a
uniform grid of `2^k` steps over `[0, T]`, doubling `k` until the change of
`(c, d)` at every grid time of the coarser grid is below `tolerance`. Values
at intermediate times use cubic Hermite interpolation with the exact
derivatives, whose error is far below `tolerance` on the final grid.
`identity_defect` is the largest deviation from the closed form
`d = (Da_c + Da_g c0)/(Da_c + Da_g c)`, valid only for `K_G = K_C` and
`Da_c > 0`; it is a check of the integration, not a substitute for it.
"""
struct HomogeneousExpansionReference
    Da_g::Float64
    Da_c::Float64
    K_G::Float64
    K_C::Float64
    c0::Float64
    T::Float64
    times::Vector{Float64}
    c::Vector{Float64}
    d::Vector{Float64}
    refinement_change::Float64
    identity_defect::Float64
    steps::Int
end

function _expansion_rhs(c, d, Da_g, Da_c, K_G, K_C)
    g = Da_g * c / (K_G + c)
    return -Da_c * c / (K_C + c) - c * g, g * d
end

function _expansion_rk4(n, T, c0, Da_g, Da_c, K_G, K_C)
    h = T / n
    c = c0
    d = one(c0)
    cs = Vector{typeof(c0)}(undef, n + 1)
    ds = similar(cs)
    cs[1], ds[1] = c, d
    for k in 1:n
        a1, b1 = _expansion_rhs(c, d, Da_g, Da_c, K_G, K_C)
        a2, b2 = _expansion_rhs(c + h / 2 * a1, d + h / 2 * b1, Da_g, Da_c, K_G, K_C)
        a3, b3 = _expansion_rhs(c + h / 2 * a2, d + h / 2 * b2, Da_g, Da_c, K_G, K_C)
        a4, b4 = _expansion_rhs(c + h * a3, d + h * b3, Da_g, Da_c, K_G, K_C)
        c += h / 6 * (a1 + 2a2 + 2a3 + a4)
        d += h / 6 * (b1 + 2b2 + 2b3 + b4)
        cs[k + 1], ds[k + 1] = c, d
    end
    return cs, ds
end

function homogeneous_expansion_reference(; Da_g::Real, Da_c::Real, K_G::Real, K_C::Real, c0::Real=1.0,
                                         T::Real=1.0, tolerance::Real=1e-20, precision::Integer=256,
                                         max_doublings::Integer=20)
    (Da_g >= 0 && Da_c >= 0 && K_G > 0 && K_C > 0 && c0 >= 0 && T > 0) || throw(ArgumentError(
        "Invalid parameters of the homogeneous expansion reference."
    ))
    setprecision(BigFloat, precision) do
        B(x) = BigFloat(x)
        args = (B(Da_g), B(Da_c), B(K_G), B(K_C))
        n = 64
        cs, ds = _expansion_rk4(n, B(T), B(c0), args...)
        change = Inf
        for _ in 1:max_doublings
            cf, df = _expansion_rk4(2n, B(T), B(c0), args...)
            change = Float64(max(maximum(abs.(cf[1:2:end] .- cs)), maximum(abs.(df[1:2:end] .- ds))))
            n, cs, ds = 2n, cf, df
            change <= tolerance && break
        end
        change <= tolerance || throw(ErrorException(
            "The homogeneous expansion reference did not converge: change $change > $tolerance."
        ))
        identity = (K_G == K_C && Da_c > 0) ?
            Float64(maximum(abs.(ds .- (args[2] + args[1] * B(c0)) ./ (args[2] .+ args[1] .* cs)))) : NaN
        times = [Float64(B(T) * k / n) for k in 0:n]
        return HomogeneousExpansionReference(Float64(Da_g), Float64(Da_c), Float64(K_G), Float64(K_C),
                                             Float64(c0), Float64(T), times, Float64.(cs), Float64.(ds),
                                             change, identity, n)
    end
end

"""Exact `(c, d, c', d')` at time `t`, by cubic Hermite interpolation of the converged grid."""
function _expansion_values(ref::HomogeneousExpansionReference, t::Real)
    0 <= t <= ref.T * (1 + 1e-14) || throw(DomainError(t, "outside [0, T] of the reference"))
    n = length(ref.times) - 1
    h = ref.T / n
    k = clamp(floor(Int, t / h), 0, n - 1)
    s = (t - k * h) / h
    rate(c, d) = _expansion_rhs(c, d, ref.Da_g, ref.Da_c, ref.K_G, ref.K_C)
    c0, c1, d0, d1 = ref.c[k + 1], ref.c[k + 2], ref.d[k + 1], ref.d[k + 2]
    a0, b0 = rate(c0, d0)
    a1, b1 = rate(c1, d1)
    h00, h10, h01, h11 = 2s^3 - 3s^2 + 1, s^3 - 2s^2 + s, -2s^3 + 3s^2, s^3 - s^2
    c = h00 * c0 + h10 * h * a0 + h01 * c1 + h11 * h * a1
    d = h00 * d0 + h10 * h * b0 + h01 * d1 + h11 * h * b1
    cp, dp = rate(c, d)
    return c, d, cp, dp
end

"""
    expansion_state(ref, t; Re, Ca) -> NamedTuple

Exact quantities at time `t`: `c`, `d`, `g`, `g'` (`gprime`), the pressure
coefficient `a = (g' + g^2)/2` with `p = a (1 - y^2)`, the vertical extra
stress `tau_yy = g/Re + (d - 1)/Ca`, the elastic stress `(d - 1)/Ca` (yy) and
`(1/d - 1)/Ca` (xx), the log components `psi_p = -log d`, `psi_q = 0`, the
outflow `g` and the nutrient rate `c' = -C - c g`.
"""
function expansion_state(ref::HomogeneousExpansionReference, t::Real; Re::Real, Ca::Real)
    c, d, cp, _ = _expansion_values(ref, t)
    g = ref.Da_g * c / (ref.K_G + c)
    gprime = ref.Da_g * ref.K_G * cp / (ref.K_G + c)^2
    return (
        t = Float64(t), c = c, d = d, g = g, gprime = gprime, pressure_coefficient = (gprime + g^2) / 2,
        tau_yy = g / Re + (d - 1) / Ca, elastic_xx = (1 / d - 1) / Ca, elastic_yy = (d - 1) / Ca,
        psi_p = -log(d), psi_q = 0.0, outflow = g, resource_rate = cp,
    )
end

"""
    diffusion_cosine_cell_averages(grid, t; Pe, amplitude=0.9) -> Matrix

Exact cell averages at time `t` of `c = 1 + amplitude exp(-pi^2 t/Pe) cos(pi y)`,
the solution of `c_t = c_yy / Pe` on `0 < y < 1` with zero flux at both ends,
from the closed-form average of `cos(pi y)` over each cell.
"""
function diffusion_cosine_cell_averages(grid, t::Real; Pe::Real, amplitude::Real=0.9)
    decay = amplitude * exp(-pi^2 * t / Pe)
    A = zeros(Float64, grid.Nx, grid.Ny)
    for j in 1:grid.Ny
        y0, y1 = grid.y_v[j], grid.y_v[j + 1]
        A[:, j] .= 1 + decay * (sin(pi * y1) - sin(pi * y0)) / (pi * (y1 - y0))
    end
    return A
end
