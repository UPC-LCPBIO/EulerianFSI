raw"""
    LogStructureTensor

Traceless logarithmic representation of the unimodular structural tensor,

\sigma = \exp(\Psi),\qquad
\Psi = \begin{pmatrix} p & q \\ q & -p \end{pmatrix},\qquad
\exp(\Psi) = \cosh(r)\,I + \frac{\sinh r}{r}\,\Psi,\quad r = \sqrt{p^2 + q^2}.

For every real pair `(p, q)` the exact exponential is symmetric positive
definite with eigenvalues `e^{\pm r}` and `det(sigma) = 1`.

In floating-point arithmetic the components are of size `cosh(r)` and carry
rounding errors of order `eps cosh(r)`, so `det(sigma) - 1` and the relative
error of the smaller eigenvalue `e^{-r}` are of order `eps e^{2r}`. In Float64
this is about `1e-7` at `r = 10`, and positive definiteness of the computed
components is no longer ensured for `r >~ log(1/eps)/2 ~ 18`. The log
variables `(p, q)` are not subject to this cancellation; the limitation
concerns the reconstruction of the tensor components.

For smooth fields the kinematic equation of `StructureTensor`,
`D_v sigma/Dt = L_e sigma + sigma L_e^T` with `L_e = grad(v) - K_g`, is
equivalent to (Fattal and Kupferman, J. Non-Newton. Fluid Mech. 123 (2004)
281--285)

D_v\Psi/Dt = W\Psi - \Psi W + 2\,h(r)\,D
             + 2\,\frac{1 - h(r)}{r^2}\,(dp + eq)\,\Psi,
\qquad h(r) = r\coth r,

where `D = [d e; e -d]` and `W` are the deviatoric symmetric and skew parts of
`L_e`. Only the deviatoric part of `L_e` enters, so the discrete residual
`tr L_e = D_h v - tr K_g` cannot change `det(sigma)`.

The module provides pointwise kernels, the conversion of structural-tensor
boundary data, and a Koren-limited conservative transport operator for the
log components. The time integration is part of `TimeIntegrationIMEX`.
"""
module LogStructureTensor

using ..BoundaryConditions
using ..MeshGeneration
using ..StructureTensor

export sigma_from_psi,
       sigma_from_psi!,
       psi_from_sigma,
       psi_from_sigma!,
       elastic_strain_from_psi,
       elastic_strain_from_psi!,
       log_kinematic_tendency,
       psi_boundary_conditions,
       log_tensor_advection

# Even analytic functions of r used by the exponential and by the log
# kinematics. `_sinhc` and `_rcoth` have no cancellation in their closed forms
# and only need their Taylor expansions near r = 0, where the quotients are
# undefined.

@inline function _sinhc(r::Float64)
    r < 1e-4 && return 1.0 + r * r / 6.0
    return sinh(r) / r
end

@inline function _rcoth(r::Float64)
    r < 1e-4 && return 1.0 + r * r / 3.0
    return r / tanh(r)
end

# Taylor coefficients 2k/(2k+1)!, k = 1, 2, ..., of the positive series
# S(r) = (r cosh r - sinh r)/r^3 = sum_k 2k r^(2k-2)/(2k+1)!, rounded once
# from exact rationals. For r <= 3 the truncation after 16 terms is below
# 1e-21 relative to S(r).
const _RCOTH_DEFECT_TAYLOR = ntuple(k -> Float64((2k) // factorial(big(2k + 1))), 16)

# g(r) = (1 - r coth r)/r^2. The closed form subtracts two numbers close to
# one for small r and loses about log10(3/r^2) digits. Since
# 1 - r coth r = -r^2 S(r) r/sinh(r), the identity g = -S(r)/sinhc(r) is used
# for r <= 3: S is a sum of positive terms evaluated by Horner's rule, so both
# factors carry only a few rounding errors. For r > 3, r coth r > 3 and the
# closed form is well conditioned. g(0) = -1/3.
@inline function _rcoth_defect(r::Float64)
    r <= 3.0 && return -evalpoly(r * r, _RCOTH_DEFECT_TAYLOR) / _sinhc(r)
    return (1.0 - r / tanh(r)) / (r * r)
end

"""
    sigma_from_psi(p, q) -> (sigma_xx, sigma_yy, sigma_xy)

Closed-form matrix exponential of `Psi = [p q; q -p]`.
"""
@inline function sigma_from_psi(p::Float64, q::Float64)
    r = sqrt(p * p + q * q)
    c = cosh(r)
    s = _sinhc(r)
    return c + s * p, c - s * p, s * q
end

"""
    psi_from_sigma(sigma_xx, sigma_yy, sigma_xy) -> (p, q)

Logarithm of the unimodular part `sigma / sqrt(det sigma)` of a symmetric
positive-definite tensor. Throws a `DomainError` otherwise.
"""
@inline function psi_from_sigma(sxx::Float64, syy::Float64, sxy::Float64)
    determinant = sxx * syy - sxy * sxy
    (determinant > 0.0 && sxx + syy > 0.0 && isfinite(determinant)) || throw(DomainError(
        (sxx, syy, sxy), "psi_from_sigma requires a symmetric positive-definite tensor."
    ))
    scale = sqrt(determinant)
    a = sxx / scale
    d = syy / scale
    b = sxy / scale
    # For a unimodular tensor the deviatoric half-gap equals sinh(r).
    x = 0.5 * (a - d)
    sh = sqrt(x * x + b * b)
    sh == 0.0 && return 0.0, 0.0
    r = asinh(sh)
    f = r / sh
    return f * x, f * b
end

function sigma_from_psi!(sigma_xx, sigma_yy, sigma_xy, p, q)
    @inbounds for k in eachindex(p, q, sigma_xx, sigma_yy, sigma_xy)
        sigma_xx[k], sigma_yy[k], sigma_xy[k] = sigma_from_psi(Float64(p[k]), Float64(q[k]))
    end
    return sigma_xx, sigma_yy, sigma_xy
end

raw"""
    elastic_strain_from_psi(p, q) -> (e_xx, e_yy, e_xy)

Components of `exp(Psi) - I`, evaluated as

\exp(\Psi) - I = 2\sinh^2(r/2)\,I + \frac{\sinh r}{r}\,\Psi .

The spherical part avoids the cancellation in `cosh(r) - 1`, so the result
keeps its relative accuracy as `r -> 0`, where subtracting the identity from
the components of [`sigma_from_psi`](@ref) would leave an absolute error of
order `eps`. For large `r` the components are of size `cosh(r)` and the
floating-point limitations described in the module documentation apply.
"""
@inline function elastic_strain_from_psi(p::Float64, q::Float64)
    r = sqrt(p * p + q * q)
    half = sinh(0.5 * r)
    spherical = 2.0 * half * half
    s = _sinhc(r)
    return spherical + s * p, spherical - s * p, s * q
end

function elastic_strain_from_psi!(e_xx, e_yy, e_xy, p, q)
    @inbounds for k in eachindex(p, q, e_xx, e_yy, e_xy)
        e_xx[k], e_yy[k], e_xy[k] = elastic_strain_from_psi(Float64(p[k]), Float64(q[k]))
    end
    return e_xx, e_yy, e_xy
end

function psi_from_sigma!(p, q, sigma_xx, sigma_yy, sigma_xy)
    @inbounds for k in eachindex(p, q, sigma_xx, sigma_yy, sigma_xy)
        p[k], q[k] = psi_from_sigma(Float64(sigma_xx[k]), Float64(sigma_yy[k]), Float64(sigma_xy[k]))
    end
    return p, q
end

"""
    log_kinematic_tendency(p, q, A11, A12, A21, A22) -> (dp, dq)

Log-variable form of `sigma' = A sigma + sigma A^T` for the velocity-gradient
tensor `A = L_e`; the trace of `A` is discarded.
"""
@inline function log_kinematic_tendency(
    p::Float64, q::Float64,
    A11::Float64, A12::Float64, A21::Float64, A22::Float64,
)
    d = 0.5 * (A11 - A22)
    e = 0.5 * (A12 + A21)
    w = 0.5 * (A21 - A12)
    r = sqrt(p * p + q * q)
    rc = _rcoth(r)
    g = _rcoth_defect(r)
    proj = d * p + e * q
    dp = -2.0 * w * q + 2.0 * (rc * d + g * proj * p)
    dq = 2.0 * w * p + 2.0 * (rc * e + g * proj * q)
    return dp, dq
end

# ==============================================================================
# BOUNDARY DATA
# ==============================================================================

function _psi_side(bxx, byy, bxy, n::Int)
    if bxx isa Periodic
        (byy isa Periodic && bxy isa Periodic) || throw(ArgumentError(
            "Structural-tensor components must share periodicity."
        ))
        return Periodic(), Periodic()
    elseif bxx isa Neumann
        (byy isa Neumann && bxy isa Neumann) || throw(ArgumentError(
            "Mixed Neumann/Dirichlet structural-tensor sides are not supported by the log representation."
        ))
        for k in 1:n, bc in (bxx, byy, bxy)
            abs(Float64(boundary_value(bc, k))) <= 100 * eps(Float64) || throw(ArgumentError(
                "Only homogeneous Neumann structural-tensor sides are supported by the log representation."
            ))
        end
        return Neumann(0.0), Neumann(0.0)
    elseif bxx isa Dirichlet
        (byy isa Dirichlet && bxy isa Dirichlet) || throw(ArgumentError(
            "Mixed Dirichlet/Neumann structural-tensor sides are not supported by the log representation."
        ))
        pv = zeros(Float64, n)
        qv = zeros(Float64, n)
        for k in 1:n
            pv[k], qv[k] = psi_from_sigma(
                Float64(boundary_value(bxx, k)),
                Float64(boundary_value(byy, k)),
                Float64(boundary_value(bxy, k)),
            )
        end
        return Dirichlet(pv), Dirichlet(qv)
    end
    throw(ArgumentError("Unsupported structural-tensor boundary $(typeof(bxx)) for the log representation."))
end

"""
    psi_boundary_conditions(bc_sigma, metrics) -> (bc_p, bc_q)

Boundary setups of the log components. Dirichlet tensor data are converted
pointwise with `psi_from_sigma` and must be SPD; homogeneous Neumann and
periodic sides are inherited.
"""
function psi_boundary_conditions(bc_sigma, metrics::MeshMetrics)
    sides = (:left, :right, :bottom, :top)
    lengths = (metrics.Ny, metrics.Ny, metrics.Nx, metrics.Nx)
    p_sides = Any[]
    q_sides = Any[]
    for (side, n) in zip(sides, lengths)
        bp, bq = _psi_side(
            getproperty(bc_sigma.xx, side),
            getproperty(bc_sigma.yy, side),
            getproperty(bc_sigma.xy, side),
            n,
        )
        push!(p_sides, bp)
        push!(q_sides, bq)
    end
    return BoundaryConditionSetup(p_sides...), BoundaryConditionSetup(q_sides...)
end

# ==============================================================================
# KOREN-LIMITED TRANSPORT
# ==============================================================================

"""
Limited increment of the kappa = 1/3 upwind-biased face value `q_c + increment`
with upwind slope `a = q_c - q_u` and downwind slope `b = q_d - q_c`. Unlimited
it equals `(a + 2b)/6`; the limiter `max(0, min(2r, (1 + 2r)/3, 2))` is that of
Koren (1993).
"""
@inline function _koren_increment(a::Float64, b::Float64)
    a * b <= 0.0 && return 0.0
    m = min(2.0 * abs(b), abs(a + 2.0 * b) / 3.0, 2.0 * abs(a))
    return 0.5 * copysign(m, a)
end

@inline function _koren_face_value(qu::Float64, qc::Float64, qd::Float64, complete::Bool)
    complete || return qc
    return qc + _koren_increment(qc - qu, qd - qc)
end

"""
    log_tensor_advection(field, U, V, metrics, bc)

Conservative advection `-div(v q_f)` of one log-tensor component with Koren
(1993) limited face values `q_f` (B. Koren, in Numerical Methods for
Advection-Diffusion Problems, Notes Numer. Fluid Mech. 45, Vieweg, 1993,
117--138). Faces without a complete three-cell upwind stencil inside a
non-periodic domain use the first-order upwind value, and physical boundary
faces use the boundary states of `StructureTensor`, including inflow data.

The unlimited reconstruction is the third-order upwind-biased `kappa = 1/3`
scheme on uniform meshes. The limiter reduces it to first order at local
extrema and steep gradients, so the observed global convergence order is
lower wherever limiting is active. The reconstruction uses cell differences
without metric weights; on stretched meshes the operator remains
conservative but its formal accuracy is reduced further. The face values
of `p` and `q` are real, so in exact arithmetic they define a unimodular SPD
tensor.
"""
function log_tensor_advection(field, U, V, metrics::MeshMetrics, bc::BoundaryConditionSetup)
    Nx, Ny = metrics.Nx, metrics.Ny
    px, py = metrics.periodic_x, metrics.periodic_y
    fx = zeros(Float64, Nx + 1, Ny)
    fy = zeros(Float64, Nx, Ny + 1)
    inx(i) = px || (1 <= i <= Nx)
    iny(j) = py || (1 <= j <= Ny)
    getx(i, j) = inx(i) ? Float64(field[px ? mod1(i, Nx) : i, j]) : 0.0
    gety(i, j) = iny(j) ? Float64(field[i, py ? mod1(j, Ny) : j]) : 0.0

    @inbounds for j in 1:Ny, i in 1:(Nx + 1)
        u = U[i, j]
        if !px && i == 1
            st = StructureTensor._x_boundary_state(field, u, :left, j, bc)
            fx[i, j] = u * (u >= 0.0 ? st : field[1, j])
            continue
        elseif !px && i == Nx + 1
            st = StructureTensor._x_boundary_state(field, u, :right, j, bc)
            fx[i, j] = u * (u >= 0.0 ? field[Nx, j] : st)
            continue
        end
        c, s = u >= 0.0 ? (i - 1, -1) : (i, 1)
        qf = _koren_face_value(getx(c + s, j), getx(c, j), getx(c - s, j), inx(c - 1) && inx(c + 1))
        fx[i, j] = u * qf
    end

    @inbounds for j in 1:(Ny + 1), i in 1:Nx
        v = V[i, j]
        if !py && j == 1
            st = StructureTensor._y_boundary_state(field, v, :bottom, i, bc)
            fy[i, j] = v * (v >= 0.0 ? st : field[i, 1])
            continue
        elseif !py && j == Ny + 1
            st = StructureTensor._y_boundary_state(field, v, :top, i, bc)
            fy[i, j] = v * (v >= 0.0 ? field[i, Ny] : st)
            continue
        end
        c, s = v >= 0.0 ? (j - 1, -1) : (j, 1)
        qf = _koren_face_value(gety(i, c + s), gety(i, c), gety(i, c - s), iny(c - 1) && iny(c + 1))
        fy[i, j] = v * qf
    end

    px && (fx[Nx + 1, :] .= fx[1, :])
    py && (fy[:, Ny + 1] .= fy[:, 1])

    rhs = zeros(Float64, Nx, Ny)
    @inbounds for j in 1:Ny, i in 1:Nx
        rhs[i, j] = -((fx[i + 1, j] - fx[i, j]) / metrics.dx_c[i] + (fy[i, j + 1] - fy[i, j]) / metrics.dy_c[j])
    end
    return rhs
end

end # module LogStructureTensor
