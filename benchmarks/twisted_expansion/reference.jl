# Manufactured solutions of growth with a localized material twist: the
# motion chi_t = R_t o E_t of an expansion E_t followed by a smooth,
# radius-preserving twist R_t supported in a disk. All derivatives are taken
# with ForwardDiff of the closed-form maps; nothing calls the solver.
#
# The uniform-phase expansion E_t is the homogeneous expansion, whose exact
# solution (a scalar ODE system, also independent of the solver) is defined
# with that benchmark and loaded here; no other part of that benchmark is.

include(joinpath(@__DIR__, "..", "homogeneous_expansion", "reference.jl"))

export TwistedExpansion, twist_bump, twist_label, twist_motion, twist_velocity, twist_acceleration,
       twist_deformation, twist_fields, twist_force, twist_elastic_divergence, twist_piola_divergence,
       twist_resource_source, twist_log_tensor, expm1_ratio, log1p_ratio

raw"""
    TwistedExpansion(variant; expansion=nothing, Re=5, Ca=10/7, Da_g=0.6, Da_c=0.2,
                     K_G=1, K_C=1, center=(0.5, 0.4), radius=0.16)

Exact motion `x = chi_t(a) = R_t(E_t(a))` of a material on the unit
x-periodic channel, with labels `a = (X, Y)`:

- the twist `R_t(z) = z_c + Q(theta)(z - z_c)` rotates counterclockwise by
  `theta = t^2 beta(|z - z_c|^2/R^2)` with the bump
  `beta(s) = exp(1 - 1/(1 - s))` for `s < 1` and `0` otherwise. The angle
  depends only on the radius, so `R_t` preserves radius and area and its
  inverse is the rotation by `-theta` at the same radius. It is the identity
  outside the disk and is extended periodically in `x`;
- `variant = :uniform_phase`: `E_t(X, Y) = (X, d(t) Y)` with `d`, `g = d'/d`
  and the nutrient `c(t)` of the homogeneous expansion `expansion`;
  `phi = 1`, `J = d`, `div u = g = G(1, c)`;
- `variant = :graded_phase`: `phi_0(X, Y) = A(X) + b Y` with
  `A(X) = 0.65 + 0.15 cos(2 pi X)`, `b = 0.15`, `c = 1`, `g0 = G(1, 1)` and
  `E_t(X, Y) = (X, Y_t)`, `Y_t = int_0^Y exp(g0 t phi_0(X, s)) ds
  = exp(r A) Y expm1(r b Y)/(r b Y)` with `r = g0 t`, so
  `J = exp(r phi_0)` and `div u = g0 phi = G(phi, 1)`. Keeping `c = 1`
  requires the nutrient source `S_c = C(phi, 1) + G(phi, 1)`.

At an Eulerian point `x` with label `a = chi_t^{-1}(x)` the fields are
`u = d chi/dt (a)`, `F = D_a chi`, `J = det F`, `B = F F^T/J`,
`phi = phi_0(a)`, `p = 0`, and the stress is
`tau = nu (grad u + grad u^T - G I) + k phi (B - I)` with `nu = 1/Re` and
`k = 1/Ca`. The body force that makes this an exact solution is
`f = d^2 chi/dt^2 (a) - div tau = d^2 chi/dt^2 (a) - nu Lap u - div(k phi (B - I))`
(using `div u = G`).

The uniform-phase stretch `d(t)` is used through its exact second-order
Taylor jet at the evaluation time (`d' = g d`, `d'' = (g' + g^2) d`), so
that the time derivatives are those of the exact solution and not of an
interpolant.
"""
struct TwistedExpansion
    variant::Symbol
    expansion::Union{Nothing,HomogeneousExpansionReference}
    Re::Float64
    Ca::Float64
    Da_g::Float64
    Da_c::Float64
    K_G::Float64
    K_C::Float64
    center::NTuple{2,Float64}
    radius::Float64
    A0::Float64
    A1::Float64
    b::Float64
end

function TwistedExpansion(variant::Symbol; expansion=nothing, Re=5.0, Ca=10 / 7, Da_g=0.6, Da_c=0.2,
                          K_G=1.0, K_C=1.0, center=(0.5, 0.4), radius=0.16)
    variant in (:uniform_phase, :graded_phase) || throw(ArgumentError(
        "variant must be :uniform_phase or :graded_phase."
    ))
    variant === :uniform_phase && !(expansion isa HomogeneousExpansionReference) && throw(ArgumentError(
        "The uniform-phase variant needs the homogeneous expansion reference."
    ))
    return TwistedExpansion(variant, expansion, Float64(Re), Float64(Ca), Float64(Da_g), Float64(Da_c),
                            Float64(K_G), Float64(K_C), (Float64(center[1]), Float64(center[2])),
                            Float64(radius), 0.65, 0.15, 0.15)
end

# ------------------------------------------------------------------------------
# Scalar building blocks
# ------------------------------------------------------------------------------

raw"""
    twist_bump(s)

`exp(1 - 1/(1 - s))` for `s < 1`, `0` for `s >= 1`. For `1 - s <= 1e-3`
the value and its derivatives up to order eight are below `1e-400` and
round to zero, which is returned exactly; this avoids `0 * Inf` in the
derivatives and is not a mesh-dependent cutoff.
"""
twist_bump(s) = (1 - s) > 1e-3 ? exp(1 - 1 / (1 - s)) : zero(s)

"""`expm1(z)/z`, with its Taylor series for `|z| < 1e-4` (value 1 at 0)."""
expm1_ratio(z) = abs(z) < 1e-4 ? 1 + z / 2 + z^2 / 6 + z^3 / 24 + z^4 / 120 : expm1(z) / z

"""`log1p(w)/w`, with its Taylor series for `|w| < 1e-4` (value 1 at 0)."""
log1p_ratio(w) = abs(w) < 1e-4 ? 1 - w / 2 + w^2 / 3 - w^3 / 4 + w^4 / 5 : log1p(w) / w

_primal(x::ForwardDiff.Dual) = _primal(ForwardDiff.value(x))
_primal(x::Real) = x
_wrap(x) = x - round(_primal(x))                    # periodic offset in [-1/2, 1/2]

function _twist_angle(tw::TwistedExpansion, s, dx, dy)
    return s^2 * twist_bump((dx^2 + dy^2) / tw.radius^2)
end

"""Twist `R_s(z)`, periodic in x."""
function _twist(tw::TwistedExpansion, s, z1, z2)
    dx = _wrap(z1 - tw.center[1])
    dy = z2 - tw.center[2]
    theta = _twist_angle(tw, s, dx, dy)
    c, n = cos(theta), sin(theta)
    return z1 + (c * dx - n * dy - dx), z2 + (n * dx + c * dy - dy)
end

"""Inverse twist: rotation by `-theta` at the same radius."""
function _untwist(tw::TwistedExpansion, t, x1, x2)
    dx = _wrap(x1 - tw.center[1])
    dy = x2 - tw.center[2]
    theta = _twist_angle(tw, t, dx, dy)
    c, n = cos(theta), sin(theta)
    return x1 + (c * dx + n * dy - dx), x2 + (-n * dx + c * dy - dy)
end

_profile_A(tw::TwistedExpansion, X) = tw.A0 + tw.A1 * cos(2pi * X)

"""Initial indicator `phi_0` of the labels."""
phi_label(tw::TwistedExpansion, X, Y) = tw.variant === :uniform_phase ? one(X + Y) : _profile_A(tw, X) + tw.b * Y

_g0(tw::TwistedExpansion) = tw.Da_g / (tw.K_G + 1)

"""Exact second-order jet of the uniform-phase stretch at `t0`, as a function of `s`."""
function _stretch(tw::TwistedExpansion, s, t0::Real)
    e = expansion_state(tw.expansion, t0; Re=tw.Re, Ca=tw.Ca)
    d1 = e.g * e.d
    d2 = (e.gprime + e.g^2) * e.d
    h = s - t0
    return e.d + d1 * h + d2 * h^2 / 2
end

function _expand(tw::TwistedExpansion, s, X, Y, t0)
    if tw.variant === :uniform_phase
        return X, _stretch(tw, s, t0) * Y
    end
    r = _g0(tw) * s
    return X, exp(r * _profile_A(tw, X)) * Y * expm1_ratio(r * tw.b * Y)
end

function _unexpand(tw::TwistedExpansion, t, z1, z2)
    if tw.variant === :uniform_phase
        return z1, z2 / _stretch(tw, t, _primal(t))      # exact jet: t may carry derivatives
    end
    r = _g0(tw) * t
    w = z2 * exp(-r * _profile_A(tw, z1))
    return z1, w * log1p_ratio(r * tw.b * w)
end

# ------------------------------------------------------------------------------
# Motion, labels and kinematics
# ------------------------------------------------------------------------------

"""`chi_s(a)`, with the uniform-phase stretch expanded about `t0`."""
function twist_motion(tw::TwistedExpansion, s, a, t0=s)
    z1, z2 = _expand(tw, s, a[1], a[2], t0)
    x1, x2 = _twist(tw, s, z1, z2)
    return [x1, x2]
end

"""Label `a = chi_t^{-1}(x)`: inverse twist, then inverse expansion (closed form)."""
function twist_label(tw::TwistedExpansion, t, x)
    z1, z2 = _untwist(tw, t, x[1], x[2])
    X, Y = _unexpand(tw, t, z1, z2)
    return [X, Y]
end

"""Velocity `u(x, t) = d chi/dt` at the label of `x`."""
function twist_velocity(tw::TwistedExpansion, x, t::Real)
    a = twist_label(tw, t, x)
    return ForwardDiff.derivative(s -> twist_motion(tw, s, a, t), t)
end

"""Material acceleration `D_t u = d^2 chi/dt^2` at the label of `x`."""
function twist_acceleration(tw::TwistedExpansion, x, t::Real)
    a = twist_label(tw, t, x)
    return ForwardDiff.derivative(s1 -> ForwardDiff.derivative(s2 -> twist_motion(tw, s2, a, t), s1), t)
end

"""Deformation gradient `F = D_a chi_t` at the label of `x`."""
function twist_deformation(tw::TwistedExpansion, x, t::Real)
    a = twist_label(tw, t, x)
    return ForwardDiff.jacobian(b -> twist_motion(tw, t, b, t), a)
end

_nutrient(tw::TwistedExpansion, t::Real) =
    tw.variant === :uniform_phase ? expansion_state(tw.expansion, t; Re=tw.Re, Ca=tw.Ca).c : 1.0

_growth(tw::TwistedExpansion, phi, c) = tw.Da_g * phi * c / (tw.K_G + c)

function _elastic_stress_vector(tw::TwistedExpansion, x, t::Real)
    a = twist_label(tw, t, x)
    F = ForwardDiff.jacobian(b -> twist_motion(tw, t, b, t), a)
    J = F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1]
    B = F * transpose(F) / J
    k = phi_label(tw, a[1], a[2]) / tw.Ca
    return [k * (B[1, 1] - 1), k * B[2, 1], k * B[1, 2], k * (B[2, 2] - 1)]
end

"""`div(k phi (B - I))` by direct differentiation of the Eulerian field."""
function twist_elastic_divergence(tw::TwistedExpansion, x, t::Real)
    D = ForwardDiff.jacobian(y -> _elastic_stress_vector(tw, y, t), x)   # rows: Sxx, Syx, Sxy, Syy
    return [D[1, 1] + D[3, 2], D[2, 1] + D[4, 2]]
end

raw"""
`k (J^{-1} Div_a(phi_0 F) - grad_x phi)` at the label of `x`, the Piola form
of `div(k phi (B - I))`; an independent check of `twist_elastic_divergence`.
"""
function twist_piola_divergence(tw::TwistedExpansion, x, t::Real)
    a = twist_label(tw, t, x)
    P(b) = phi_label(tw, b[1], b[2]) .* vec(ForwardDiff.jacobian(c -> twist_motion(tw, t, c, t), b))
    DP = ForwardDiff.jacobian(P, a)        # vec(F) = (F11, F21, F12, F22)
    div_a = [DP[1, 1] + DP[3, 2], DP[2, 1] + DP[4, 2]]
    F = ForwardDiff.jacobian(c -> twist_motion(tw, t, c, t), a)
    J = F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1]
    grad_phi = ForwardDiff.gradient(y -> (b = twist_label(tw, t, y); phi_label(tw, b[1], b[2])), x)
    return (div_a ./ J .- grad_phi) ./ tw.Ca
end

raw"""
    twist_fields(tw, x, t) -> NamedTuple

Exact fields at `x`: label `a`, velocity `u`, velocity gradient `grad_u`
(`grad_u[i, j] = d u_i/d x_j`), `F`, `J`, `B`, `phi`, `c`, `G`, `div_u`,
the viscous and elastic stresses and the total extra stress
`tau = nu (grad u + grad u^T - G I) + k phi (B - I)` (`p = 0`).
"""
function twist_fields(tw::TwistedExpansion, x, t::Real)
    a = twist_label(tw, t, x)
    u = twist_velocity(tw, x, t)
    grad_u = ForwardDiff.jacobian(y -> twist_velocity(tw, y, t), x)
    F = ForwardDiff.jacobian(b -> twist_motion(tw, t, b, t), a)
    J = F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1]
    B = F * transpose(F) / J
    phi = phi_label(tw, a[1], a[2])
    c = _nutrient(tw, t)
    G = _growth(tw, phi, c)
    nu = 1 / tw.Re
    viscous = nu .* (grad_u .+ transpose(grad_u) .- G .* [1 0; 0 1])
    elastic = (phi / tw.Ca) .* (B .- [1 0; 0 1])
    return (a=a, u=u, grad_u=grad_u, F=F, J=J, B=B, phi=phi, c=c, G=G, div_u=grad_u[1, 1] + grad_u[2, 2],
            viscous=viscous, elastic=elastic, tau=viscous .+ elastic)
end

raw"""
    twist_force(tw, x, t) -> [f_x, f_y]

`f = d^2 chi/dt^2 - nu Lap u - div(k phi (B - I))` at `x` (with `p = 0`).
The Laplacian is the trace of the second derivatives of the exact velocity.
"""
function twist_force(tw::TwistedExpansion, x, t::Real)
    H = ForwardDiff.jacobian(y -> vec(ForwardDiff.jacobian(z -> twist_velocity(tw, z, t), y)), x)
    # vec(grad u) = (d1 u1, d1 u2, d2 u1, d2 u2); H[k, m] = d_m of entry k.
    lap = [H[1, 1] + H[3, 2], H[2, 1] + H[4, 2]]
    return twist_acceleration(tw, x, t) .- lap ./ tw.Re .- twist_elastic_divergence(tw, x, t)
end

"""Manufactured nutrient source `S_c = C(phi, 1) + G(phi, 1)` (graded phase; zero otherwise)."""
function twist_resource_source(tw::TwistedExpansion, x, t::Real)
    tw.variant === :graded_phase || return 0.0
    a = twist_label(tw, t, x)
    phi = phi_label(tw, a[1], a[2])
    return tw.Da_c * phi / (tw.K_C + 1) + _growth(tw, phi, 1.0)
end

raw"""
    twist_log_tensor(Bxx, Byy, Bxy) -> (p, q)

Trace-free logarithm of a symmetric unimodular tensor, in closed form
independent of the solver: with `m = tr(B)/2 = cosh(l)`,
`log B = (l / sinh(l)) (B - m I)`, using the series of `l/sinh(l)` near
`m = 1`.
"""
function twist_log_tensor(Bxx, Byy, Bxy)
    m = (Bxx + Byy) / 2
    s2 = max(m^2 - 1, 0.0)                                  # sinh(l)^2
    kappa = s2 < 1e-8 ? 1 - s2 / 6 + 3 * s2^2 / 40 : acosh(m) / sqrt(s2)   # asinh(y)/y, y^2 = s2
    return kappa * (Bxx - Byy) / 2, kappa * Bxy
end
