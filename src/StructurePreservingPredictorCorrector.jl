# Structure-preserving predictor-corrector scheme of an open channel with
# resource-driven growth. Included in the TimeIntegrationIMEX module.

# ==============================================================================
# SCHEME-OWNED BOUNDARY DATA
# ==============================================================================

raw"""
    OpenChannelBoundaryData(; outlet_pressure=0.0, phi_inflow=0.0,
                            sigma_inflow=(xx=1.0, yy=1.0, xy=0.0),
                            resource_inflow=0.0,
                            resource_wall=Neumann(0.0),
                            resource_outlet=Neumann(0.0))

Boundary data of an x-periodic channel with a no-slip wall `Gamma_0` at the
bottom and an open boundary `Gamma` at the top. On `Gamma` the tangential
velocity vanishes and the normal velocity is free.

- `outlet_pressure`: pressure datum `p_Gamma` on `Gamma`.
- `phi_inflow`: indicator `phi_in` carried into the domain where the flow
  enters through `Gamma`; it must lie in `[0, 1]`.
- `sigma_inflow`: structural tensor `sigma_in = exp(Psi_in)` carried in
  through `Gamma`, as a named tuple `(xx, yy, xy)`. It must be symmetric
  positive definite and unimodular to rounding,
  `|det sigma_in - 1| <= 64 eps ||sigma_in||_F^2`; it is converted to the
  trace-free logarithm `Psi_in` in closed form. Inadmissible data are refused,
  never normalized.
- `resource_inflow`: resource concentration `c_in >= 0` carried in through
  `Gamma` (advective inflow datum).
- `resource_wall`, `resource_outlet`: diffusive resource condition on
  `Gamma_0` and on `Gamma`, either zero diffusive flux, `Neumann(0.0)`, or
  `Dirichlet(c_D)` with `c_D >= 0`. They are independent of `c_in`.

Every datum is a number, a vector with one value per cell column, or a
callable `(x, t)` evaluated at the column centres `x_i` (with the origin of
the domain at `x = 0`, as in `generate_grid`) and at the evaluation time.
Static data are validated on construction; callable data are validated at
every evaluation.

The boundary conditions consumed by the rest of the solver are derived from
these data by [`open_channel_boundary_conditions`](@ref), which is the only
configuration accepted by `StructurePreservingPredictorCorrector`.
"""
struct OpenChannelBoundaryData{P,F,S,C,W,O}
    outlet_pressure::P
    phi_inflow::F
    sigma_inflow::S
    resource_inflow::C
    resource_wall::W
    resource_outlet::O

    function OpenChannelBoundaryData(;
        outlet_pressure = 0.0,
        phi_inflow = 0.0,
        sigma_inflow = (xx = 1.0, yy = 1.0, xy = 0.0),
        resource_inflow = 0.0,
        resource_wall = Neumann(0.0),
        resource_outlet = Neumann(0.0),
    )
        (hasproperty(sigma_inflow, :xx) && hasproperty(sigma_inflow, :yy) && hasproperty(sigma_inflow, :xy)) ||
            throw(ArgumentError("sigma_inflow must provide the components xx, yy and xy."))
        sigma = (xx = sigma_inflow.xx, yy = sigma_inflow.yy, xy = sigma_inflow.xy)
        for (name, data) in (
            ("outlet_pressure", outlet_pressure),
            ("phi_inflow", phi_inflow),
            ("sigma_inflow.xx", sigma.xx),
            ("sigma_inflow.yy", sigma.yy),
            ("sigma_inflow.xy", sigma.xy),
            ("resource_inflow", resource_inflow),
        )
            _validate_channel_datum_form(data, name)
        end
        _validate_resource_side(resource_wall, "resource_wall")
        _validate_resource_side(resource_outlet, "resource_outlet")

        # Static data are checked once here; callable data at every evaluation.
        _is_static(phi_inflow) && _check_phi_inflow(_static_values(phi_inflow))
        _is_static(resource_inflow) && _check_nonnegative(_static_values(resource_inflow), "resource_inflow")
        for (bc, name) in ((resource_wall, "resource_wall"), (resource_outlet, "resource_outlet"))
            bc isa Dirichlet && _is_static(bc.value) && _check_nonnegative(_static_values(bc.value), name)
        end
        if all(_is_static, (sigma.xx, sigma.yy, sigma.xy))
            xx, yy, xy = _static_values(sigma.xx), _static_values(sigma.yy), _static_values(sigma.xy)
            n = max(length(xx), length(yy), length(xy))
            for k in 1:n
                _psi_inflow_value(_pick(xx, k), _pick(yy, k), _pick(xy, k))
            end
        end
        return new{typeof(outlet_pressure),typeof(phi_inflow),typeof(sigma),typeof(resource_inflow),
                   typeof(resource_wall),typeof(resource_outlet)}(
            outlet_pressure, phi_inflow, sigma, resource_inflow, resource_wall, resource_outlet,
        )
    end
end

_is_static(data) = data isa Number || data isa AbstractVector
_static_values(data::Number) = [Float64(data)]
_static_values(data::AbstractVector) = Float64.(data)
_pick(values::Vector{Float64}, k::Int) = length(values) == 1 ? values[1] : values[k]

function _validate_channel_datum_form(data, name::AbstractString)
    if data isa Number
        isfinite(data) || throw(ArgumentError("$name must be finite."))
    elseif data isa AbstractVector
        all(x -> x isa Number && isfinite(x), data) || throw(ArgumentError(
            "$name must contain finite numbers."
        ))
    elseif !(data isa Function || applicable(data, 0.0, 0.0))
        throw(ArgumentError("$name must be a number, a vector with one value per column, or a callable (x, t)."))
    end
    return nothing
end

function _validate_resource_side(bc, name::AbstractString)
    if bc isa Neumann
        homogeneous = (bc.value isa Number && iszero(bc.value)) ||
                      (bc.value isa AbstractVector && all(iszero, bc.value))
        homogeneous || throw(ArgumentError(
            "$name: only zero diffusive flux, Neumann(0.0), is supported; prescribe Dirichlet data otherwise."
        ))
    elseif bc isa Dirichlet
        _validate_channel_datum_form(bc.value, "$name value")
    else
        throw(ArgumentError("$name must be Neumann(0.0) (zero diffusive flux) or Dirichlet(c_D)."))
    end
    return nothing
end

function _check_phi_inflow(values)
    all(v -> 0.0 <= v <= 1.0, values) || throw(ArgumentError("phi_inflow must lie in [0, 1]."))
    return values
end

function _check_nonnegative(values, name::AbstractString)
    all(>=(0.0), values) || throw(ArgumentError("$name must be non-negative."))
    return values
end

raw"""
Trace-free logarithm of an admissible inflow tensor. The tensor must be finite,
symmetric positive definite and unimodular to rounding,
`|det sigma - 1| <= 64 eps ||sigma||_F^2`, so that the discarded trace
`log(det sigma)/2` is at rounding level; otherwise an `ArgumentError`
reporting the determinant is thrown.
"""
function _psi_inflow_value(sxx::Float64, syy::Float64, sxy::Float64)
    (isfinite(sxx) && isfinite(syy) && isfinite(sxy)) || throw(ArgumentError(
        "sigma_inflow must be finite."
    ))
    determinant = sxx * syy - sxy * sxy
    (sxx > 0.0 && determinant > 0.0) || throw(ArgumentError(
        "sigma_inflow must be symmetric positive definite; got (xx, yy, xy) = ($sxx, $syy, $sxy)."
    ))
    frobenius2 = sxx * sxx + syy * syy + 2.0 * sxy * sxy
    abs(determinant - 1.0) <= 64 * eps(Float64) * frobenius2 || throw(ArgumentError(
        "sigma_inflow must be unimodular (det = 1); got det = $determinant. " *
        "Inadmissible inflow tensors are not normalized."
    ))
    return psi_from_sigma(sxx, syy, sxy)
end

"""Column centres of the channel, with the origin of the domain at x = 0."""
function _column_centres(metrics::MeshMetrics)
    x = zeros(Float64, metrics.Nx)
    left = 0.0
    for i in 1:metrics.Nx
        x[i] = left + 0.5 * metrics.dx_c[i]
        left += metrics.dx_c[i]
    end
    return x
end

function _evaluate_column_datum(data, x::Vector{Float64}, t::Float64, name::AbstractString)
    n = length(x)
    values = if data isa Number
        fill(Float64(data), n)
    elseif data isa AbstractVector
        length(data) == n || throw(DimensionMismatch("$name must have one value per cell column ($n)."))
        Float64.(data)
    else
        applicable(data, x[1], t) || throw(ArgumentError("$name must be callable as $name(x, t)."))
        [Float64(data(x[i], t)) for i in 1:n]
    end
    all(isfinite, values) || throw(ArgumentError("$name must be finite at t = $t."))
    return values
end

"""
Samples of the boundary data at time `t`, one value per cell column: the
outlet pressure, the inflow indicator, the inflow logarithm `(p, q)`, the
advective resource inflow and the Dirichlet resource data on `Gamma_0` and
`Gamma` (`nothing` for zero diffusive flux).
"""
function _open_channel_samples(boundary::OpenChannelBoundaryData, metrics::MeshMetrics, t::Float64)
    x = _column_centres(metrics)
    pressure = _evaluate_column_datum(boundary.outlet_pressure, x, t, "outlet_pressure")
    phi_in = _check_phi_inflow(_evaluate_column_datum(boundary.phi_inflow, x, t, "phi_inflow"))
    sxx = _evaluate_column_datum(boundary.sigma_inflow.xx, x, t, "sigma_inflow.xx")
    syy = _evaluate_column_datum(boundary.sigma_inflow.yy, x, t, "sigma_inflow.yy")
    sxy = _evaluate_column_datum(boundary.sigma_inflow.xy, x, t, "sigma_inflow.xy")
    psi_p = zeros(Float64, length(x))
    psi_q = zeros(Float64, length(x))
    for i in eachindex(x)
        psi_p[i], psi_q[i] = _psi_inflow_value(sxx[i], syy[i], sxy[i])
    end
    c_in = _check_nonnegative(_evaluate_column_datum(boundary.resource_inflow, x, t, "resource_inflow"), "resource_inflow")
    wall = boundary.resource_wall isa Dirichlet ?
        _check_nonnegative(_evaluate_column_datum(boundary.resource_wall.value, x, t, "resource_wall"), "resource_wall") :
        nothing
    outlet = boundary.resource_outlet isa Dirichlet ?
        _check_nonnegative(_evaluate_column_datum(boundary.resource_outlet.value, x, t, "resource_outlet"), "resource_outlet") :
        nothing
    return (
        outlet_pressure = pressure,
        phi_inflow = phi_in,
        psi_p_inflow = psi_p,
        psi_q_inflow = psi_q,
        resource_inflow = c_in,
        resource_wall = wall,
        resource_outlet = outlet,
    )
end

raw"""
    open_channel_boundary_conditions(boundary::OpenChannelBoundaryData) -> FSIBoundaryConditions

The boundary conditions of the open channel in the form consumed by the
solver, derived from the scheme-owned `boundary` data:

| field        | left, right | bottom (`Gamma_0`)            | top (`Gamma`)              |
|:-------------|:------------|:------------------------------|:---------------------------|
| `U`          | `Periodic`  | `Dirichlet(0.0)`              | `Dirichlet(0.0)`           |
| `V`          | `Periodic`  | `Dirichlet(0.0)`              | `AdvectiveOutflow(nothing)` |
| `correction` | `Periodic`  | `Neumann(0.0)`                | `Dirichlet(0.0)`           |
| `phi`, `sigma` | `Periodic` | `Neumann(0.0)`               | `AdvectiveOutflow(nothing)` |
| `resource`   | `Periodic`  | `Neumann(0.0)` or `Dirichlet(nothing)` | `AdvectiveOutflow(nothing)` |

`U` vanishes on both boundaries and `V` on the wall; the normal velocity on
`Gamma` is an unknown. The `correction` entry states the boundary conditions
of the homogeneous pressure gradient (zero on `Gamma`; the datum `p_Gamma` is
an explicit load). A `nothing` datum marks a value owned by `boundary`: it is
supplied by the scheme at every evaluation, and any other code path that
tries to evaluate it raises an error instead of using a stale or conflicting
value. The resource bottom entry mirrors `boundary.resource_wall`.
"""
function open_channel_boundary_conditions(boundary::OpenChannelBoundaryData)
    px = Periodic()
    open = AdvectiveOutflow(nothing)
    wall = Dirichlet(0.0)
    U = BoundaryConditionSetup(px, px, wall, Dirichlet(0.0))
    V = BoundaryConditionSetup(px, px, wall, open)
    correction = BoundaryConditionSetup(px, px, Neumann(0.0), Dirichlet(0.0))
    phi = BoundaryConditionSetup(px, px, Neumann(0.0), open)
    resource_bottom = boundary.resource_wall isa Dirichlet ? Dirichlet(nothing) : Neumann(0.0)
    resource = BoundaryConditionSetup(px, px, resource_bottom, open)
    sigma = BoundaryConditionSetup(px, px, Neumann(0.0), open)
    return FSIBoundaryConditions(U, V, correction, phi, resource, (xx = sigma, yy = sigma, xy = sigma))
end

"""
Throw an `ArgumentError` naming the first field and side on which `bcs`
differs from `open_channel_boundary_conditions(boundary)`.
"""
function _validate_open_channel_boundary_conditions(bcs::FSIBoundaryConditions, boundary::OpenChannelBoundaryData)
    expected = open_channel_boundary_conditions(boundary)
    for (name, actual, wanted) in (
        ("U", bcs.U, expected.U),
        ("V", bcs.V, expected.V),
        ("correction", bcs.correction, expected.correction),
        ("phi", bcs.phi, expected.phi),
        ("resource", bcs.resource, expected.resource),
        ("sigma.xx", bcs.sigma.xx, expected.sigma.xx),
        ("sigma.yy", bcs.sigma.yy, expected.sigma.yy),
        ("sigma.xy", bcs.sigma.xy, expected.sigma.xy),
    )
        actual isa BoundaryConditionSetup || throw(ArgumentError(
            "Boundary conditions for $name must be a BoundaryConditionSetup."
        ))
        for side in (:left, :right, :bottom, :top)
            a, w = getproperty(actual, side), getproperty(wanted, side)
            a === w || throw(ArgumentError(
                "The $side boundary condition of $name is $a, but the open-channel scheme requires $w. " *
                "Use open_channel_boundary_conditions(boundary), which derives all boundary conditions " *
                "from the scheme's OpenChannelBoundaryData."
            ))
        end
    end
    return nothing
end
