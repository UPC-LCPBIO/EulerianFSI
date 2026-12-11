# Structure-preserving predictor-corrector scheme with resource-driven growth:
# the boundary data of the open channel, and the step shared by all
# configurations, which are assembled from classified boundary faces
# (ClassifiedDomainPredictorCorrector.jl and the files of its configurations;
# the open channel is evaluated as a partially open domain). Included in the
# TimeIntegrationIMEX module.

# ==============================================================================
# SCHEME-OWNED BOUNDARY DATA
# ==============================================================================

"""
Supertype of the boundary data owned by `StructurePreservingPredictorCorrector`:
[`OpenChannelBoundaryData`](@ref), an x-periodic channel with a wall and an
open boundary, and the domains assembled from classified boundary faces
([`ClassifiedDomainBoundaryData`](@ref)): [`ClosedDomainBoundaryData`](@ref),
a domain closed by walls, and [`PartiallyOpenBoundaryData`](@ref), walls with
openings. The type of the data selects the configuration.
"""
abstract type PredictorCorrectorBoundaryData end

raw"""
    OpenChannelBoundaryData(; outlet_pressure=0.0, phi_inflow=0.0,
                            sigma_inflow=(xx=1.0, yy=1.0, xy=0.0),
                            resource_inflow=0.0,
                            resource_wall=Neumann(0.0),
                            resource_outlet=Neumann(0.0),
                            resource_source=0.0)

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

- `resource_source`: prescribed volume source `S_c >= 0` of the resource,
  per unit volume, e.g. the source of a manufactured solution. It is a
  number, a matrix of cell values, a callable `(x, y, t)` sampled at the cell
  centres, or a callable `t -> matrix` returning the cell values (for
  instance exact cell means) at time `t`. The default `0.0` adds nothing.
  Negative or non-finite values are refused, never clipped. See "Resource
  source" in `StructurePreservingPredictorCorrector`.

Every other datum is a number, a vector with one value per cell column, or a
callable `(x, t)` evaluated at the column centres `x_i` (with the origin of
the domain at `x = 0`, as in `generate_grid`) and at the evaluation time.
Static data are validated on construction; callable data are validated at
every evaluation.

The boundary conditions consumed by the rest of the solver are derived from
these data by [`open_channel_boundary_conditions`](@ref), which is the only
configuration accepted by `StructurePreservingPredictorCorrector`.
"""
struct OpenChannelBoundaryData{P,F,S,C,W,O,R} <: PredictorCorrectorBoundaryData
    outlet_pressure::P
    phi_inflow::F
    sigma_inflow::S
    resource_inflow::C
    resource_wall::W
    resource_outlet::O
    resource_source::R

    function OpenChannelBoundaryData(;
        outlet_pressure = 0.0,
        phi_inflow = 0.0,
        sigma_inflow = (xx = 1.0, yy = 1.0, xy = 0.0),
        resource_inflow = 0.0,
        resource_wall = Neumann(0.0),
        resource_outlet = Neumann(0.0),
        resource_source = 0.0,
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
        _validate_resource_source_form(resource_source)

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
                   typeof(resource_wall),typeof(resource_outlet),typeof(resource_source)}(
            outlet_pressure, phi_inflow, sigma, resource_inflow, resource_wall, resource_outlet, resource_source,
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

function _validate_resource_source_form(data)
    if data isa Number || data isa AbstractMatrix
        _check_resource_source(data isa Number ? [Float64(data)] : data, "on construction")
    elseif !(applicable(data, 0.0, 0.0, 0.0) || applicable(data, 0.0))
        throw(ArgumentError(
            "resource_source must be a number, a matrix of cell values, a callable (x, y, t) or a callable t -> matrix."
        ))
    end
    return nothing
end

function _check_resource_source(values, when::AbstractString)
    all(v -> v isa Real && isfinite(v) && v >= 0, values) || throw(ArgumentError(
        "resource_source must be finite and non-negative $when; it is not clipped."
    ))
    return values
end

"""Cell centres `x_k + w_k/2` of cells of widths `w_k`, with `x_1 = 0` and `x_{k+1} = x_k + w_k`."""
function _source_centres(widths)
    centres = zeros(Float64, length(widths))
    left = 0.0
    for k in eachindex(widths)
        centres[k] = left + 0.5 * widths[k]
        left += widths[k]
    end
    return centres
end

"""
Cell values of the resource source at time `t`, or `nothing` for the default
zero source (which then adds nothing to the resource load).
"""
function _evaluate_resource_source(data, metrics::MeshMetrics, t::Float64)
    data isa Number && iszero(data) && return nothing
    Nx, Ny = metrics.Nx, metrics.Ny
    values = if data isa Number
        fill(Float64(data), Nx, Ny)
    elseif data isa AbstractMatrix
        size(data) == (Nx, Ny) || throw(DimensionMismatch("resource_source must have size ($Nx, $Ny)."))
        Float64.(data)
    elseif applicable(data, 0.0, 0.0, 0.0)
        x, y = _source_centres(metrics.dx_c), _source_centres(metrics.dy_c)
        [Float64(data(x[i], y[j], t)) for i in 1:Nx, j in 1:Ny]
    else
        result = data(t)
        size(result) == (Nx, Ny) || throw(DimensionMismatch(
            "resource_source(t) must return a matrix of size ($Nx, $Ny)."
        ))
        Float64.(result)
    end
    return _check_resource_source(values, "at t = $t")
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
Trace-free logarithm of an admissible tensor. The tensor must be finite,
symmetric positive definite and unimodular to rounding,
`|det sigma - 1| <= 64 eps ||sigma||_F^2`, so that the discarded trace
`log(det sigma)/2` is at rounding level; otherwise an `ArgumentError`
naming `name` and reporting the determinant is thrown.
"""
function _unimodular_log(sxx::Float64, syy::Float64, sxy::Float64, name::AbstractString)
    (isfinite(sxx) && isfinite(syy) && isfinite(sxy)) || throw(ArgumentError(
        "$name must be finite."
    ))
    determinant = sxx * syy - sxy * sxy
    (sxx > 0.0 && determinant > 0.0) || throw(ArgumentError(
        "$name must be symmetric positive definite; got (xx, yy, xy) = ($sxx, $syy, $sxy)."
    ))
    frobenius2 = sxx * sxx + syy * syy + 2.0 * sxy * sxy
    abs(determinant - 1.0) <= 64 * eps(Float64) * frobenius2 || throw(ArgumentError(
        "$name must be unimodular (det = 1); got det = $determinant. " *
        "Inadmissible tensors are not normalized."
    ))
    return psi_from_sigma(sxx, syy, sxy)
end

_psi_inflow_value(sxx::Float64, syy::Float64, sxy::Float64) = _unimodular_log(sxx, syy, sxy, "sigma_inflow")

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

# ==============================================================================
# SCHEME
# ==============================================================================

raw"""
    StructurePreservingPredictorCorrector(; boundary=OpenChannelBoundaryData(),
                                          cfl_max=1.0, max_rejections=30,
                                          fluid_only=false, factorization_reuse=:full,
                                          closed_saddle_solver=:bordered)

Linearly implicit predictor-corrector for an x-periodic channel
`[0, Lx] x [0, Ly]` with a no-slip wall `Gamma_0` at `y = 0` and an open
boundary `Gamma` at `y = Ly`, with resource-driven isotropic growth; for
closed domains without growth (`boundary = ClosedDomainBoundaryData(...)`;
see "Closed domains" below); and for partially open domains with growth
(`boundary = PartiallyOpenBoundaryData(...)`; see "Partially open domains"
below). The
discrete state is `Y = (phi, Psi, c, u)`: the indicator `phi`, the
trace-free logarithm `Psi = log B = [p q; q -p]` of the elastic tensor, the
resource `c` (advanced in mass form `m = W c`) and the MAC velocity `u`,
whose unknowns include the normal velocities on `Gamma` (the faces of
`Gamma` are the pressure faces of `ClassifiedBoundaryOperators`). One step
from a compatible state `Y^n`
(`D u^n = G^n`) at `t^n` is:

1. Reject with `InadmissibleTimeStep` (stage 1) if `C_h(u^n, dt) > cfl_max`,
   before any evaluation or solve.
2. Evaluate at `(Y^n, t^n)` the tendencies `R^n`, `J^n`, the resource operator
   `(A^n, s^n)`, `lambda^n = max_K(-A^n_KK)`, the explicit acceleration `E^n`
   and `L^n u^n`.
3. Predictor: `phi~ = phi^n + dt R^n`, `Psi~ = Psi^n + dt J^n`,
   `(I - dt A^n) m~ = m^n + dt s^n`, and the saddle-point system
   `(I - dt L~) u~ + dt H p~ = u^n + dt E^n`, `D u~ = G(phi~, c~)`, with
   `L~ = L(phi~)`.
4. Reject with `InadmissibleTimeStep` (stage 2) if `C_h(u~, dt) > cfl_max`.
5. Evaluate `R~`, `J~`, `(A~, s~)` and `E~` at `(Y~, t^{n+1})`.
6. Corrector: Heun's method for `phi` and `Psi`;
   `(I - dt theta A~) m^{n+1} = (I + dt (1 - theta) A^n) m^n +
   dt [(1 - theta) s^n + theta s~]` with `theta = 1/2` if `dt lambda^n <= 2`
   and `theta = 1 - 1/(dt lambda^n)` otherwise; and
   `(I - dt/2 L~) u^{n+1} + dt H p_bar = u^n + dt/2 (E^n + E~ + L^n u^n)`,
   `D u^{n+1} = G(phi^{n+1}, c^{n+1})`.
7. Commit `Y^{n+1}` atomically. The multipliers `p~` and `p_bar` are local to
   the step and are discarded; no pressure history is kept. The pressure is
   the diagnostic pressure evaluated from the state.

Operators. `R` is the UWCDI flux divergence with the realized-divergence
source `phi (D u)`; `J` is the Koren (`kappa = 1/3`) transport of `Psi` plus
the exact log kinematics with `L_e = grad_h u - G/2 I`; `A` is the resource
operator of `ResourceTransport.assemble_resource_mass_operator`; `L(phi)` is
the homogeneous viscous operator of `ClassifiedBoundaryOperators`; and
`E = -C_h(u) + G_face u + D_h(T) + f(t) + E_Gamma` with the cellwise stress
`T = phi/Ca (exp(Psi) - I) - nu G I`, the conservative convection `C_h` (with
the half-cell row on `Gamma`), the body force `f` and the open-boundary load
`E_Gamma` (`classified_traction_load`), which carries the traction
`2 EX(nu G)` and the pressure datum `p_Gamma` and enters only through `E`.
Inflow data `phi_in`, `Psi_in` and `c_in` enter only through donor and face
values, and the diffusive resource data only through `s`. All linear systems
are solved with sparse direct factorizations; `LinearSolverOptions` and the
projection settings of `IMEXNumerics` are not used.

Factorizations. The factorizations are kept in the `SparseFactorizationCache`
of the workspace, one entry per system (the two saddle-point systems, the
two resource systems and the diagnostic pressure; the factorization of the
initial projection is released after use), and an entry is reused only for
a matrix that equals its stored copy bitwise. A system whose matrix changes
from step to step keeps only its symbolic analysis between solves (see
`SparseFactorizationCache`). With the factorizations, the scheme memoizes the
viscous operators and the scalar differential operators of the phase
boundary conditions of the workspace (`ViscousOperatorMemo`,
`ScalarOperatorMemo`). `factorization_reuse` selects `:full` (the default: reuse, and
refactorization of a matrix with an unchanged sparsity pattern with the
stored symbolic analysis), `:numeric` (reuse of identical matrices only) or
`:none` (a fresh factorization for every solve). The cache holds no state of
the method. A reused factorization is that of the same matrix; that the
refactorization with a stored symbolic analysis gives the factors of a
fresh one is observed, not guaranteed by UMFPACK, and the tests check that
the three modes give bitwise-equal trajectories in every supported
configuration.

Closed domains. `closed_saddle_solver` selects the solution of the gauged
saddle-point systems of a domain without pressure faces: `:bordered` (the
default) factorizes the bordered matrix, whose dense border makes the
factorization grow quickly with the grid; `:pinned` factorizes the matrix
with one pinned pressure and recovers the solution of the bordered system
from it (see `solve_classified_saddle`). The two agree up to rounding, not
bitwise; the divergence constraint is met to rounding by both.

Resource source. A prescribed volume source `S_c >= 0`
(`boundary.resource_source`, zero by default) adds the mass rate `W S_c(t)`
to the affine resource load, `s(t) = s_data(t) + W S_c(t)`, and is evaluated
with `s`: at `t^n` in the predictor and in the explicit part of the
corrector, at `t^{n+1}` in its implicit part.

- Non-negativity. The predictor solves `(I - dt A^n) m~ = m^n + dt s^n` and
  the corrector `(I - dt theta A~) m^{n+1} = (I + dt (1 - theta) A^n) m^n +
  dt ((1 - theta) s^n + theta s~)`. `I - b A` is an M-matrix with a
  non-negative inverse for every `b >= 0`, and `I + dt (1 - theta) A^n` is
  entrywise non-negative by the choice of `theta`. With `S_c >= 0` the loads
  remain non-negative, so the non-negativity argument above holds unchanged.
  A signed source would break it and is refused.
- Balance. The source enters the resource balance with the weights of the
  step, `<c^{n+1}> - <c^n> = dt sum_j w_j (<S_j> - <d_j y_j> - Bnd(Phi_j))`,
  and is reported in the ledger of `PredictorCorrectorStepReport`.
- Accuracy. The source is an affine load of the same form, and sampled at the
  same stage times, as the time-dependent boundary data already in `s`; for
  `S_c` twice continuously differentiable in time the fixed-grid argument for
  those data carries over with the source added to the load. This extension
  is checked numerically against a semi-discrete reference; it is not a
  separately written proof.

With the default zero source no term is added and the results are bitwise
those without a source.

Elastic state. The logarithm `Psi`, held in the workspace, is the
authoritative elastic state; `state.sigma_*` are written as `exp(Psi)` at
each accepted step and are an output. `Psi` is reconstructed from
`state.sigma_*` only for a fresh workspace or when `state.sigma_*` differ from
the tensors last written by the scheme, and only for symmetric positive
definite tensors that are unimodular to rounding.

Passive elastic memory. Where `phi = 0` the logarithm `Psi` is still
transported and stretched by the velocity of the fluid. It carries no stress
there (the elastic stress is proportional to `phi`), but it records the
deformation history of the fluid, which nothing bounds in general: a
sustained stretching history drives `|Psi|` without bound (linearly in time in
a steady extensional flow, like `log t` along the closed streamlines of a
steady recirculation with differential rotation), while other histories, such
as a rigid rotation or a deformation that is later reversed, leave it
bounded. Where a diffuse tail of the indicator (`0 < phi << 1`)
overlaps a region of large `|Psi|` the stress can become large. This is a
property of the model and its discretization, observed in long runs of
lid-driven cavities; the scheme adds no extension, relaxation or other
modification of `Psi` in the fluid.

Closures and dimensionless groups. Each group enters exactly once, through
its closure:

| closure                | model                                                   |
|:-----------------------|:--------------------------------------------------------|
| `viscosity`            | `HarmonicPhaseViscosity(1/Re, Lambda_mu/Re)` or `ConstantViscosity(1/Re)` |
| `diffusivity`          | `HarmonicPhaseDiffusivity(1/Pe, Lambda_D/Pe)` or `ConstantDiffusivity(1/Pe)` |
| `elastic_stress`       | `LinearInternalTensorStress(1/Ca)` or `NoElasticStress()` |
| `growth_source`        | `SaturatingResourceGrowth(Da_g, K_G)`, `Da_g >= 0`, or `NoGrowth()` |
| `resource_consumption` | `SaturatingResourceConsumption(Da_c, K_C)` or `NoResourceConsumption()` |
| `phase_field_method`   | `PirozzoliUWCDIPhaseField(alpha; normal_reconstruction=:standard)` |

with `IsotropicGrowthTensor()`, `NoRelaxation()`, `NoCapillarity()`, any body
force and `structure_extension = NoStructureExtension()`. The compression
parameter `alpha >= 1` is `alpha_h`; `alpha = 1/h` (`N` on the `N x N` unit
square) gives the consistent choice, while the structural properties hold for
every `alpha >= 1`.
Boundary data are owned by `boundary` (see `OpenChannelBoundaryData`), and
the boundary conditions must be `open_channel_boundary_conditions(boundary)`.

Implementation. The open channel is evaluated as the partially open domain
with a wall at `y = 0` and one opening over the whole side `y = Ly` carrying
the outlet data: its operators are those of `ClassifiedBoundaryOperators`
with the bottom faces classified as walls and the top faces as pressure
faces, which coincide entry by entry, and bitwise in floating point, with
those of `OpenChannelOperators`, and its evaluations are those of the
partially open domains below. Only the data type, the derived boundary
conditions and the configuration gate are specific to the open channel.

Closed domains. With `boundary::ClosedDomainBoundaryData` every bounded side
is an impermeable wall with a prescribed tangential velocity: a cavity
`[0, Lx] x [0, Ly]` bounded in both directions, or a channel periodic in `x`
between walls at `y = 0` and `y = Ly`, on the uniform grids of square cells
with `Nx, Ny >= 3` described below. The boundary conditions must be
`closed_domain_boundary_conditions(boundary, metrics)`. The operators are
those of `ClassifiedBoundaryOperators` with all boundary faces classified as
walls: the unknowns are the interior normal velocities, `L(phi)` is the
classified viscous operator, and the wall velocities enter `E` as the affine
viscous load `l(t)` of their tangential traces, in place of `E_Gamma`. Each
evaluation samples the wall data once, at its own time, and the same samples
enter `l`, the convection and the velocity gradient of the log kinematics.
The steps and the properties are those above, with three changes:

- Growth. No fluid crosses the boundary, so the divergence theorem requires
  `<G> = 0` at all times; the scheme requires `NoGrowth`, and the
  constraints read `D u = 0`.
- Pressure gauge. `H 1 = 0`, so the pressure of each stage system is fixed by
  `<1, p>_W = 0` and the systems are solved bordered by that constraint and a
  multiplier `mu` (`ClassifiedBoundaryOperators.solve_classified_saddle`).
  The right-hand side of the constraint must be compatible,
  `<1, D u>_W = 0`, which holds exactly for `NoGrowth`; incompatible data
  raise an `ArgumentError` before the solve and are never absorbed by the
  multiplier. The multipliers of the two stage systems, zero in exact
  arithmetic, are reported in the ledger. The compatible initialization and
  the diagnostic pressure carry the same gauge.
- Time accuracy. The temporal argument requires wall data twice
  continuously differentiable in time and an exactly compatible initial
  velocity; it is checked numerically against a semi-discrete reference with
  a smooth lid. A lid set impulsively into motion does not satisfy these
  assumptions, and no order is claimed for it.

Partially open domains. With `boundary::PartiallyOpenBoundaryData` the domain
is a cavity as above whose sides may contain openings, or an x-periodic
channel whose bottom and top sides may (`BoundaryOpening`): runs of whole
faces on which the tangential velocity vanishes, the normal velocity is free
and a pressure datum and inflow data are prescribed. A side of a cavity, or
the bottom or top side of the channel, may instead contain an inlet
(`BoundaryInlet`), runs of whole faces with a prescribed, possibly
time-dependent normal velocity; at least one opening is then still required.
The boundary conditions must be
`partially_open_boundary_conditions(boundary, metrics)`. The unknowns are the
interior normal velocities and those of the opening faces. `E` carries the
affine viscous load of the wall velocities and, on each opening face, the
half-cell row of the normal momentum flux and `G u`
(`ClassifiedBoundaryOperators.classified_open_face_acceleration`), the stress
divergence and the body force at the face, and the traction load
`s_f (2 EX(nu G) - p_f)/d_f` of the opening (`classified_traction_load`), as
on `Gamma` of the channel with the outward normal of the side. The inflow
data enter only through the donors of the transport and of the resource
operator. The walls of a side with an opening keep zero normal velocity and
carry no flux. The steps and the properties are those above, with these
changes:

- Growth. With at least one opening, `D` has full row rank and `D H` is
  invertible, so every growth field is admissible: the constraints read
  `D u = G`, and by the discrete divergence theorem the net outflow through
  the openings equals `<1, G>_W` at every stage (the mixture balance of the
  report). Inflow through part of an opening is admitted.
- Pressure. No gauge is needed: the stage systems, the compatible
  initialization and the diagnostic pressure are uniquely solvable without a
  multiplier. Shifting the pressure datum by a constant shifts the pressure by
  that constant and leaves the velocity unchanged.
- Wall data. The tangential velocity of a side must vanish at every vertex
  of its openings, junctions with walls included; nonvanishing data are
  refused at the evaluation that samples them. With this, the convection does
  not depend on the tangential wall data.
- Inlets. The face values of an inlet form the vector `b(t)` of the
  prescribed faces. Both stage constraints read
  `D u + D_P b(t^{n+1}) = G`, and the new velocity carries `b(t^{n+1})` on
  the inlet faces. The evaluations read the inlet face values from the
  velocity arrays, so the realized divergence `D u + D_P b` (in the indicator
  and log-tensor tendencies), the donors of the inflow data, the affine
  viscous load of `b`, both Courant tests and the ledgers use the face values
  of the velocity of that evaluation. A step refuses a velocity whose inlet
  values differ from `b(t^n)` by more than the rounding of the time level.
  The diagnostic pressure adds `D_P db/dt`, with `db/dt` from the
  `acceleration` datum of the inlet, never from differences of the velocity
  data.
- Time accuracy. As for closed domains, with the opening and inlet data twice
  continuously differentiable in time. A change of sign of the normal
  velocity of an opening face changes the donors on that face; the tendencies
  remain Lipschitz across it, and the argument admits finitely many such
  events on the trajectory. It is checked numerically against a semi-discrete
  reference with growth, a smooth lid and an aperture, and with a
  time-dependent inlet.

Verified configuration. With `OpenChannelBoundaryData` the scheme is
accepted only on an x-periodic rectangle `[0, Lx] x [0, Ly]`, with `Gamma_0`
at `y = 0` and `Gamma` at `y = Ly`, on a uniform grid of square cells,
`h = Lx/Nx = Ly/Ny`, with
`Nx, Ny >= 3`; the unit square with `N x N` cells is the case `Lx = Ly = 1`.
Every stencil, Courant number and boundary row is then that of the unit
square with the same `h`, and the arguments for the properties below are
cellwise or algebraic: none depends on the number of cells in either
direction. This transfer is checked numerically: a rectangle `[0, k] x [0, 1]`
reproduces `k` copies of the unit square to rounding, and the fixed-grid
temporal ratios on rectangles with `Nx != Ny` are those of the square.
Anisotropic or non-uniform grids and other boundary configurations are
representable by the operators but are not verified and are refused.

Established properties. They hold for the verified configurations (with the
changes listed under "Closed domains" and "Partially open domains") in exact
arithmetic with exact linear
solves, each under its own conditions:

- Elastic admissibility, unconditionally: for finite `Psi^n` and finite
  stage velocities, `Psi~` and `Psi^{n+1}` are finite and trace-free for every
  `dt`, so `exp(Psi)` is symmetric positive definite and unimodular. Neither
  a Courant condition nor `D u = G` is required.
- Unique solvability of the saddle-point systems for every `b >= 0` and
  `gamma > 0`, hence for every `dt`, whenever the indicator of the viscous
  operator lies in `[0, 1]`. The admissibility of the states entering the
  systems relies on the Courant tests.
- Indicator bounds, conditionally: if `phi^n` lies in `[0, 1]`, the first
  Courant test gives `phi~` in `[0, 1]`, and the second test (with a finite
  `u~`) gives `phi^{n+1}` in `[0, 1]`.
- Resource non-negativity, under the assumptions of the analysis: for an
  admissible `Y^n` (`0 <= phi^n <= 1`, `c^n >= 0`) with non-negative data, the
  frozen consumption coefficient is non-negative and `c~ >= 0` for every `dt`;
  if moreover `phi~` lies in `[0, 1]` (first Courant test) and `u~` is finite,
  then `c^{n+1} >= 0`. The weight `theta` exceeds `1/2` only where this is
  needed.
- Discrete balances of the indicator, its complement, the mixture volume and
  the resource for every step whose stage systems are uniquely solvable.
- Fixed-grid second order in time, including the stress and the diagnostic
  pressure, under the regularity assumptions of the analysis and for
  sufficiently small steps, on which `theta = 1/2`. The constants depend on
  the grid. Steps with `theta > 1/2` are first order in the resource.

Admissibility policy and floating point. Externally supplied fields (initial
states, and fields modified since the last committed step) must satisfy
`0 <= phi <= 1` and `c >= 0` exactly; otherwise an `ArgumentError` is raised.
Fields committed by the scheme, recognized by bitwise equality with the
copies kept in the workspace, were checked when they were generated. Stage
and endpoint values may depart from the bounds by rounding: departures up to
`1024 eps` (relative to the resource scale for `c`) are accepted unmodified
and reported, and larger ones raise a `DomainError` without committing the
step. The frozen consumption coefficient must be non-negative up to the
corresponding rounding allowance. External elastic tensors must be symmetric
positive definite and unimodular to rounding. No field is clipped or
normalized. The computed entries of `exp(Psi)` lose relative accuracy as
`|Psi|` grows (see `PredictorCorrectorStepReport`).

Fluid-only configuration. With `fluid_only = true` the scheme advances a
fluid that contains no solid, such as the precursor of a flow into which a
solid is inserted later. It is valid only when the indicator vanishes
identically and no solid enters: the state must have `phi = 0` and
`sigma = I` exactly (refused otherwise, by the step and by
`make_velocity_compatible!`), every evaluation must see `phi = 0`, inflow
indicator `phi_in = 0` on every opening and inlet (static data are checked
when the context is built, callable data at every evaluation), zero growth
rate and zero consumption coefficient; any departure raises an
`ArgumentError` and nothing is committed. The steps, operators and solvers
are those above, with the tendency of `Psi` set to zero: `Psi = 0` and
`B = I` throughout, so the reported `r_max` is zero.

Under these conditions the indicator, resource and velocity are those of the
complete scheme started from the same state, as long as the complete scheme
remains admissible: with `phi = 0` the elastic stress `phi (exp(Psi) - I)/Ca`
of the complete scheme is a zero for every finite `Psi`, and `Psi` enters no
other term of the stages of `phi`, `c` and `u` (the growth rate, the
consumption, the resource operator, the viscosity, the Courant tests and
`theta` do not depend on it). The two trajectories agree bitwise up to the
signs of exact zeros. The complete scheme also carries the passive logarithm
of the fluid (see "Passive elastic memory"), which has no effect on the flow
and is discarded when a solid is inserted with `B = I`; the fluid-only
configuration does not compute it, and its runs cannot stop on the
admissibility of a tensor that carries no stress.
"""
struct StructurePreservingPredictorCorrector{B<:PredictorCorrectorBoundaryData}
    boundary::B
    cfl_max::Float64
    max_rejections::Int
    fluid_only::Bool
    factorization_reuse::Symbol
    closed_saddle_solver::Symbol

    function StructurePreservingPredictorCorrector(;
        boundary::PredictorCorrectorBoundaryData = OpenChannelBoundaryData(),
        cfl_max::Real = 1.0,
        max_rejections::Integer = 30,
        fluid_only::Bool = false,
        factorization_reuse::Symbol = :full,
        closed_saddle_solver::Symbol = :bordered,
    )
        (isfinite(cfl_max) && 0 < cfl_max <= 1) || throw(ArgumentError(
            "cfl_max must be finite and lie in (0, 1]."
        ))
        max_rejections >= 0 || throw(ArgumentError("max_rejections must be non-negative."))
        factorization_reuse in (:none, :numeric, :full) || throw(ArgumentError(
            "factorization_reuse must be :none, :numeric or :full; got :$factorization_reuse."
        ))
        closed_saddle_solver in (:bordered, :pinned) || throw(ArgumentError(
            "closed_saddle_solver must be :bordered or :pinned; got :$closed_saddle_solver."
        ))
        return new{typeof(boundary)}(boundary, Float64(cfl_max), Int(max_rejections), fluid_only,
                                     factorization_reuse, closed_saddle_solver)
    end
end

# The factorization cache of the workspace in the mode selected by the scheme,
# or `nothing` (a fresh factorization for every solve) for `:none`.
function _pc_factorizations(scheme::StructurePreservingPredictorCorrector, pc)
    scheme.factorization_reuse === :none && return nothing
    cache = pc.factorizations
    cache.mode = scheme.factorization_reuse
    return cache
end

"""
    PredictorCorrectorStepReport

Diagnostics of one accepted step of `StructurePreservingPredictorCorrector`.
With `<y> = sum_K |K| y_K`, `Bnd(.)` the integrated outward flux through
`Gamma_0` and `Gamma` (through the walls of a closed domain, through the walls
and openings of a partially open domain), and `j = 0, 1`
the evaluations at `(Y^n, t^n)` and `(Y~, t^{n+1})`:

- `transport_cfl`, `provisional_transport_cfl`: `C_h(u^n, dt)` and `C_h(u~, dt)`;
- `theta`, `dt_lambda`: the resource corrector weight and `dt lambda^n`;
  `theta > 1/2` marks a first-order resource update;
- `minimum_phi`, `maximum_phi`, `minimum_resource`: ranges at `t^{n+1}`;
  `minimum_provisional_phi`, `maximum_provisional_phi`,
  `minimum_provisional_resource`: ranges of the predictor;
- `initial_constraint_linf`, `provisional_constraint_linf`, `constraint_linf`:
  `max |D u - G|` for `u^n`, `u~` and `u^{n+1}`;
- `phase_balance_defect`: `<phi^{n+1}> - <phi^n> - dt/2 sum_j (<phi_j G_j> - Bnd(F_j))`
  with the UWCDI fluxes `F_j`;
- `complement_balance_defect`: the same for `1 - phi` with the fluxes `u_j - F_j`;
- `mixture_balance_defect`: the largest `|Bnd(u) - <G>|` over `u^n`, `u~`, `u^{n+1}`;
- `resource_balance_defect`: `<c^{n+1}> - <c^n> + dt sum_j w_j (<d_j y_j> + Bnd(Phi_j(y_j)) - <S_j>)`
  with `(w_0, w_1) = (1 - theta, theta)`, `(y_0, y_1) = (c^n, c^{n+1})` and the
  resource source `S_j` at `t^n`, `t^{n+1}` (zero by default);
- `maximum_log_tensor_norm`: `r_max = max_K |Psi_K|`, `|Psi| = sqrt(p^2 + q^2)`, at `t^{n+1}`;
- `minimum_sigma_eigenvalue`, `maximum_abs_sigma_determinant_error`,
  `non_spd_cells`: diagnostics of the stored Float64 components of
  `exp(Psi^{n+1})`, whose relative errors in `det` and in the smaller
  eigenvalue are of size `eps exp(2 r_max)`;
- `psi_reconstructed`: whether `Psi^n` was reconstructed from `state.sigma_*`;
- `ledger`: the components of the discrete balances of the step, from which
  the four defects above can be recomposed (see below).

The balance defects vanish in exact arithmetic; in floating point they are at
rounding level. No stage pressure is reported; for a closed domain the ledger
carries the gauge multipliers of the stage systems, which vanish in exact
arithmetic.

`ledger` is a named tuple with `dt`, the resource weights
`weights = (1 - theta, theta)` and, for `j = 0, 1`:

- `phase_integral`, `resource_integral`: `(<phi^n>, <phi^{n+1}>)` and
  `(<c^n>, <c^{n+1}>)`;
- `mixture_outflow`: `Bnd(u)` for `u^n`, `u~`, `u^{n+1}`; `growth_production`:
  `<G>` for the same three states;
- `phase_outflow`: `(Bnd(F_0), Bnd(F_1))`, the UWCDI fluxes;
  `phase_production`: `(<phi_0 G_0>, <phi_1 G_1>)`;
- `consumption`: `(<d_0 c^n>, <d_1 c^{n+1}>)`, with the frozen coefficients;
- `resource_advective_outflow`, `resource_diffusive_wall`,
  `resource_diffusive_outlet`: the outward resource transfers through `Gamma`
  (advective), `Gamma_0` (diffusive) and `Gamma` (diffusive), each
  `(Phi_0(c^n), Phi_1(c^{n+1}))` with the fluxes frozen at evaluation `j`;
- `resource_source`: `(<S_0>, <S_1>)`, the integrated volume sources at
  `t^n` and `t^{n+1}` (zero unless `boundary.resource_source` is prescribed);
- `gauge_multiplier` (closed domains only): the multipliers `mu` of the
  predictor and corrector systems, which vanish in exact arithmetic.

For a closed domain there is no advective transfer through the walls and no
open boundary: `resource_advective_outflow` and `resource_diffusive_outlet`
are zero, and `resource_diffusive_wall` collects the diffusive transfers
through all walls with Dirichlet data.

For a partially open domain `resource_advective_outflow` is the advective
transfer through the openings (the walls carry none), and the diffusive
transfers of the sides with Dirichlet data are split by face class:
`resource_diffusive_wall` through their wall faces and
`resource_diffusive_outlet` through the faces of their openings. There is no
gauge multiplier.

With `<y> = sum_K |K| y_K`, the balances read
`<phi^{n+1}> - <phi^n> = dt/2 sum_j (phase_production_j - phase_outflow_j)`,
the complement uses `growth_production_j - phase_production_j` and
`mixture_outflow_j - phase_outflow_j`, and
`<c^{n+1}> - <c^n> = dt sum_j w_j (resource_source_j - consumption_j - transfers_j)`.
"""
struct PredictorCorrectorStepReport
    transport_cfl::Float64
    provisional_transport_cfl::Float64
    theta::Float64
    dt_lambda::Float64
    minimum_phi::Float64
    maximum_phi::Float64
    minimum_provisional_phi::Float64
    maximum_provisional_phi::Float64
    minimum_resource::Float64
    minimum_provisional_resource::Float64
    initial_constraint_linf::Float64
    provisional_constraint_linf::Float64
    constraint_linf::Float64
    phase_balance_defect::Float64
    complement_balance_defect::Float64
    mixture_balance_defect::Float64
    resource_balance_defect::Float64
    maximum_log_tensor_norm::Float64
    minimum_sigma_eigenvalue::Float64
    maximum_abs_sigma_determinant_error::Float64
    non_spd_cells::Int
    psi_reconstructed::Bool
    ledger::NamedTuple
end

# ==============================================================================
# CONFIGURATION
# ==============================================================================

const _PC_NAME = "StructurePreservingPredictorCorrector"

function _validate_predictor_corrector_geometry(metrics::MeshMetrics)
    refuse(reason) = throw(ArgumentError(
        "$_PC_NAME: $reason The verified configuration is an x-periodic rectangle [0, Lx] x [0, Ly] " *
        "with a wall at y = 0 and an open boundary at y = Ly, on a uniform grid of square cells " *
        "(Lx/Nx = Ly/Ny) with Nx, Ny >= 3; other configurations are not verified."
    ))
    (metrics.periodic_x && !metrics.periodic_y) || refuse("the grid must be periodic in x and bounded in y.")
    Nx, Ny = metrics.Nx, metrics.Ny
    (Nx >= 3 && Ny >= 3) || refuse("the grid has $Nx x $Ny cells.")
    tolerance = 64 * eps(Float64)
    hx = metrics.Lx / Nx
    hy = metrics.Ly / Ny
    uniform(spacings, h) = all(x -> abs(x - h) <= tolerance * h, spacings)
    (uniform(metrics.dx_c, hx) && uniform(metrics.dx_f, hx) && uniform(metrics.dy_c, hy) && uniform(metrics.dy_f, hy)) ||
        refuse("the grid spacing is not uniform.")
    abs(hx - hy) <= tolerance * hx || refuse("the cells are not square ($hx x $hy).")
    return nothing
end

function _validate_predictor_corrector_models(models::FSIModels, numerics::IMEXNumerics)
    refuse(what, received) = throw(ArgumentError(
        "$_PC_NAME requires $what; received $(typeof(received))."
    ))
    pf = models.phase_field_method
    (pf isa PirozzoliUWCDIPhaseField && pf.normal_reconstruction === :standard) ||
        refuse("PirozzoliUWCDIPhaseField with normal_reconstruction = :standard", pf)
    models.growth_tensor isa IsotropicGrowthTensor || refuse("IsotropicGrowthTensor", models.growth_tensor)
    gs = models.growth_source
    gs isa Union{NoGrowth,SaturatingResourceGrowth} || refuse("NoGrowth or SaturatingResourceGrowth", gs)
    (gs isa NoGrowth || gs.rate >= 0) || throw(ArgumentError(
        "$_PC_NAME requires a non-negative growth rate Da_g."
    ))
    models.resource_consumption isa Union{NoResourceConsumption,SaturatingResourceConsumption} ||
        refuse("NoResourceConsumption or SaturatingResourceConsumption", models.resource_consumption)
    models.viscosity isa Union{ConstantViscosity,HarmonicPhaseViscosity} ||
        refuse("ConstantViscosity or HarmonicPhaseViscosity", models.viscosity)
    models.diffusivity isa Union{ConstantDiffusivity,HarmonicPhaseDiffusivity} ||
        refuse("ConstantDiffusivity or HarmonicPhaseDiffusivity", models.diffusivity)
    models.elastic_stress isa Union{NoElasticStress,LinearInternalTensorStress} ||
        refuse("NoElasticStress or LinearInternalTensorStress", models.elastic_stress)
    models.tensor_relaxation isa NoRelaxation || refuse("NoRelaxation", models.tensor_relaxation)
    models.capillarity isa NoCapillarity || refuse("NoCapillarity", models.capillarity)
    numerics.structure_extension isa NoStructureExtension ||
        refuse("NoStructureExtension", numerics.structure_extension)
    return nothing
end

"""
Single gate of `StructurePreservingPredictorCorrector`: geometry, boundary
conditions and closures must form the verified configuration.
"""
_validate_predictor_corrector_configuration(metrics, bcs, models, numerics) =
    _validate_predictor_corrector_configuration(numerics.scheme.boundary, metrics, bcs, models, numerics)

function _validate_predictor_corrector_configuration(boundary::OpenChannelBoundaryData, metrics, bcs, models, numerics)
    _validate_predictor_corrector_geometry(metrics)
    _validate_open_channel_boundary_conditions(bcs, boundary)
    _validate_partially_open_data(_partially_open_channel(boundary, metrics), metrics)
    _validate_predictor_corrector_models(models, numerics)
    return nothing
end

function _build_predictor_corrector_context(metrics, bcs, models, numerics)
    _validate_predictor_corrector_configuration(metrics, bcs, models, numerics)
    boundary = _pc_evaluated_boundary(numerics.scheme.boundary, metrics)
    numerics.scheme.fluid_only && _validate_fluid_only_data(boundary)
    operators = _build_predictor_corrector_operators(boundary, metrics)
    return IMEXContext(metrics, bcs, models, numerics, nothing, nothing, operators)
end

# ------------------------------------------------------------------------------
# Fluid-only configuration
# ------------------------------------------------------------------------------

_fluid_only_refusal(what) = ArgumentError(
    "$_PC_NAME with fluid_only = true: $what. The fluid-only configuration requires phi = 0 and sigma = I in the " *
    "state, phi_in = 0 on every opening and inlet, and vanishing growth and consumption."
)

"""Static inflow indicators of the openings and inlets must vanish; callable ones are checked at every evaluation."""
function _validate_fluid_only_data(boundary)
    for (side, opening) in pairs(_classified_openings(boundary))
        opening === nothing && continue
        data = opening.phi_inflow
        (_is_static(data) && !all(iszero, _static_values(data))) &&
            throw(_fluid_only_refusal("the $side opening carries the inflow indicator $data"))
    end
    return nothing
end

"""The state of a fluid-only step: `phi = 0` and `sigma = I` exactly."""
function _pc_check_fluid_state(state::FSIState)
    all(iszero, state.phi) || throw(_fluid_only_refusal("the state has a nonzero indicator (maximum $(maximum(abs, state.phi)))"))
    (all(==(1.0), state.sigma_xx) && all(==(1.0), state.sigma_yy) && all(iszero, state.sigma_xy)) ||
        throw(_fluid_only_refusal("the structural tensor of the state is not the identity"))
    return nothing
end

"""The quantities of a fluid-only evaluation that must vanish: `phi`, `phi_in`, `G` and the consumption."""
function _pc_check_fluid_evaluation(phi, samples, G, consumption, t::Float64)
    all(iszero, phi) || throw(_fluid_only_refusal("an evaluation at t = $t has a nonzero indicator"))
    if samples.openings !== nothing
        for side in (:bottom, :top, :left, :right)
            opening = getfield(samples.openings, side)
            (opening === nothing || all(iszero, opening.phi)) ||
                throw(_fluid_only_refusal("the inflow indicator of the $side opening is nonzero at t = $t"))
        end
    end
    all(iszero, G) || throw(_fluid_only_refusal("the growth rate is nonzero at t = $t"))
    all(iszero, consumption) || throw(_fluid_only_refusal("the consumption coefficient is nonzero at t = $t"))
    return nothing
end

"""
    _pc_boundary(context) -> PredictorCorrectorBoundaryData

The boundary data through which the scheme evaluates `context`: the data of
the scheme, except that the open channel (`OpenChannelBoundaryData`) is
evaluated as the equivalent partially open domain, a channel periodic in x
with a wall at `y = 0` and one opening over the whole side `y = Ly` that
carries the outlet data (`_partially_open_channel`). Every configuration is
therefore assembled by the classified operators and evaluated by the same
code; the open channel keeps its own data type, boundary conditions and
configuration gate.
"""
_pc_boundary(context::IMEXContext) = _pc_evaluated_boundary(context.numerics.scheme.boundary, context.metrics)
_pc_evaluated_boundary(boundary::PredictorCorrectorBoundaryData, metrics::MeshMetrics) = boundary
_pc_evaluated_boundary(boundary::OpenChannelBoundaryData, metrics::MeshMetrics) =
    _partially_open_channel(boundary, metrics)

_predictor_corrector_boundary_conditions(boundary::OpenChannelBoundaryData, metrics::MeshMetrics) =
    open_channel_boundary_conditions(boundary)

"""
    build_imex_context(metrics, models; numerics)

Context of a scheme that owns its boundary data, such as
`StructurePreservingPredictorCorrector`: the boundary conditions are derived
from the scheme with `open_channel_boundary_conditions`, for a closed domain
`closed_domain_boundary_conditions`, or for a partially open domain
`partially_open_boundary_conditions`.
"""
function build_imex_context(metrics::MeshMetrics, models::FSIModels; numerics::IMEXNumerics)
    numerics.scheme isa StructurePreservingPredictorCorrector || throw(ArgumentError(
        "build_imex_context(metrics, models; numerics) requires a scheme that owns its boundary data, " *
        "such as StructurePreservingPredictorCorrector; pass the boundary conditions otherwise."
    ))
    bcs = _predictor_corrector_boundary_conditions(numerics.scheme.boundary, metrics)
    return build_imex_context(metrics, bcs, models; numerics=numerics)
end

# ==============================================================================
# EVALUATIONS AT A FREEZE
# ==============================================================================

_pc_elastic_coefficient(::NoElasticStress) = 0.0
_pc_elastic_coefficient(model::LinearInternalTensorStress) = Float64(model.coefficient)

"""
Cellwise stress `T = phi c_e (exp(Psi) - I) - nu G I`, with `c_e = 1/Ca` the
coefficient of the elastic-stress closure; `exp(Psi) - I` is evaluated from
`Psi` without cancellation.
"""
function _pc_cell_stress(phi, psi_p, psi_q, G, nu, elastic_stress)
    coefficient = _pc_elastic_coefficient(elastic_stress)
    Txx = similar(G, Float64)
    Tyy = similar(G, Float64)
    Txy = similar(G, Float64)
    @inbounds for k in eachindex(G)
        exx, eyy, exy = elastic_strain_from_psi(Float64(psi_p[k]), Float64(psi_q[k]))
        weight = Float64(phi[k]) * coefficient
        spherical = nu[k] * G[k]
        Txx[k] = weight * exx - spherical
        Tyy[k] = weight * eyy - spherical
        Txy[k] = weight * exy
    end
    return Txx, Tyy, Txy
end

"""
All frozen quantities of one evaluation at the state
`(phi, Psi = (psi_p, psi_q), c, u = (U, V))` and time `t`; see
`StructurePreservingPredictorCorrector`. The boundary data are sampled once,
at `t`.
"""
_pc_freeze(phi, psi_p, psi_q, resource, U, V, t::Float64, context::IMEXContext; viscous = nothing,
           viscous_memo = nothing, scalar_memo = nothing) =
    _pc_freeze(_pc_boundary(context), phi, psi_p, psi_q, resource, U, V, t, context; viscous = viscous,
               viscous_memo = viscous_memo, scalar_memo = scalar_memo)

function _pc_growth(phi, resource, context::IMEXContext)
    G = zeros(Float64, size(phi))
    growth_source!(G, context.models.growth_source, phi, resource)
    return G
end

# Inlets: prescribed-velocity faces with nonzero normal velocity. A
# configuration with inlets returns the vector `b(t)` of the prescribed
# faces and its time derivative (`_pc_inlet_velocity`,
# `_pc_inlet_acceleration`, ClassifiedDomainPredictorCorrector.jl); the
# constraint of a stage at `t` is then `D u + D_P b(t) = G`, the new velocity
# carries `b(t)` on the prescribed faces, and the diagnostic pressure gains
# `D_P db/dt`. Without inlets they return `nothing` and the scheme is unchanged.
_pc_constraint(G, ops, ::Nothing) = G
_pc_velocity_arrays!(U, V, ops, u, ::Nothing) = _pc_velocity_arrays!(U, V, ops, u)

"""
Weights `(theta, 1 - theta)` of the resource corrector: `theta = 1/2` if
`dt lambda <= 2`, otherwise `theta = 1 - 1/(dt lambda)`. The explicit weight
`1 - theta = 1/(dt lambda)` is computed directly, without cancellation, so
that `(1 - theta) dt lambda = 1` holds to rounding.
"""
function _pc_theta(dt_lambda::Float64)
    (isfinite(dt_lambda) && dt_lambda >= 0) || throw(ArgumentError(
        "dt lambda must be finite and non-negative; got $dt_lambda."
    ))
    dt_lambda <= 2.0 && return 0.5, 0.5
    explicit = 1.0 / dt_lambda
    return 1.0 - explicit, explicit
end

function _pc_resource_solve(A, b::Float64, rhs::AbstractVector, factorizations = nothing, role::Symbol = :resource)
    n = length(rhs)
    return cached_sparse_solve(factorizations, role, sparse(1.0I, n, n) - b * A, rhs)
end

# ==============================================================================
# ELASTIC STATE AND INPUT VALIDATION
# ==============================================================================

"""
Rounding allowance of `StructurePreservingPredictorCorrector` for the bounds
`0 <= phi <= 1` and `c >= 0` of internally generated fields: a fixed multiple
of the unit roundoff, absolute for `phi` and relative to the resource scale
for `c`.
"""
const _PC_ROUNDING_ALLOWANCE = 1024 * eps(Float64)

"""
Allowance for the frozen consumption coefficient. The coefficient is linear
in `phi`, and it can be negative only through a departure of `phi` below zero
within the rounding allowance; twice that departure, times the coefficient
at `phi = 1`, bounds the result including the rounding of its evaluation.
"""
function _pc_consumption_allowance(model, resource, metrics::MeshMetrics)
    unit = zeros(Float64, size(resource))
    consumption_coefficient!(unit, model, ones(Float64, size(resource)), resource, metrics)
    return 2 * _PC_ROUNDING_ALLOWANCE * max(0.0, maximum(unit))
end

"""
Admissibility of the incoming indicator and resource. A field that is bitwise
equal to the one last committed by the scheme in this workspace was generated
internally and checked when it was committed. Any other field is supplied
externally and must satisfy the assumptions of the analysis exactly,
`0 <= phi <= 1` and `c >= 0`; both are representable in floating point, so no
allowance is granted, and nothing is clipped.
"""
function _pc_check_incoming_fields(state::FSIState, pc::PredictorCorrectorWorkspace)
    if !(pc.psi_valid && isequal(state.phi, pc.phi_last))
        lo, hi = extrema(state.phi)
        (lo >= 0 && hi <= 1) || throw(ArgumentError(
            "$_PC_NAME: an externally supplied indicator must satisfy 0 <= phi <= 1; " *
            "minimum = $lo, maximum = $hi. It is not clipped."
        ))
    end
    if !(pc.psi_valid && isequal(state.resource, pc.resource_last))
        lo = minimum(state.resource)
        lo >= 0 || throw(ArgumentError(
            "$_PC_NAME: an externally supplied resource must satisfy c >= 0; " *
            "minimum = $lo. It is not clipped."
        ))
    end
    return nothing
end

"""
Bounds of an internally generated indicator and resource (a stage value or
the endpoint). In exact arithmetic they hold under the conditions of the
analysis. Floating-point departures up to the rounding allowance are accepted
unmodified and are reported in `PredictorCorrectorStepReport`; a larger
departure means that the property has been lost beyond rounding, and the step
is refused with a `DomainError` before anything is committed.
"""
function _pc_check_generated_fields(phi, resource, scale::Float64, label::AbstractString, t::Float64, dt::Float64)
    tol_phi = _PC_ROUNDING_ALLOWANCE
    lo, hi = extrema(phi)
    (lo >= -tol_phi && hi <= 1 + tol_phi) || throw(DomainError(dt,
        "$_PC_NAME: the $label indicator leaves [0, 1] beyond the rounding allowance " *
        "$tol_phi (minimum = $lo, maximum = $hi) at t = $t; the step is not committed."
    ))
    tol_c = _PC_ROUNDING_ALLOWANCE * max(scale, maximum(abs, resource))
    c_min = minimum(resource)
    c_min >= -tol_c || throw(DomainError(dt,
        "$_PC_NAME: the $label resource is negative beyond the rounding allowance " *
        "$tol_c (minimum = $c_min) at t = $t; the step is not committed."
    ))
    return nothing
end

"""
`Psi^n` of the step: the cached logarithm if `state.sigma_*` are the tensors
last written by the scheme, otherwise a validated reconstruction (returned
without modifying the cache).
"""
function _pc_current_psi(pc::PredictorCorrectorWorkspace, state::FSIState)
    if pc.psi_valid &&
       isequal(state.sigma_xx, pc.sigma_xx_last) &&
       isequal(state.sigma_yy, pc.sigma_yy_last) &&
       isequal(state.sigma_xy, pc.sigma_xy_last)
        return pc.psi_p, pc.psi_q, false
    end
    p = zeros(Float64, size(state.sigma_xx))
    q = zeros(Float64, size(state.sigma_xx))
    @inbounds for k in eachindex(p)
        p[k], q[k] = _unimodular_log(
            state.sigma_xx[k], state.sigma_yy[k], state.sigma_xy[k],
            "state.sigma at cell $(Tuple(CartesianIndices(p)[k]))",
        )
    end
    return p, q, true
end

_validate_predictor_corrector_state(state::FSIState, context::IMEXContext) =
    _validate_predictor_corrector_state(_pc_boundary(context), state, context)

function _pc_check_compatible(divergence_u, G, context::IMEXContext)
    linf = maximum(abs, divergence_u .- G)
    numerics = context.numerics
    numerics.check_stage1_constraint || return linf
    tolerance = numerics.stage1_constraint_atol + numerics.stage1_constraint_rtol * max(maximum(abs, G), 1.0)
    linf <= tolerance || throw(ArgumentError(
        "The velocity at t^n does not satisfy the constraint D u = G(phi, c): " *
        "maximum |D u - G| = $linf, tolerance = $tolerance. " *
        "Initialize the state with make_velocity_compatible! or provide a compatible velocity."
    ))
    return linf
end

# ==============================================================================
# STEP
# ==============================================================================

function _integrate_step_predictor_corrector!(
    state::FSIState,
    t::Float64,
    dt::Float64,
    context::IMEXContext,
    work::IMEXWorkspace,
)
    metrics = context.metrics
    ops = context.scheme_operators
    scheme = context.numerics.scheme
    boundary = _pc_boundary(context)
    pc = work.predictor_corrector
    factorizations = _pc_factorizations(scheme, pc)
    # The viscous operators are memoized with the factorizations (not with
    # factorization_reuse = :none, the reference path).
    viscous_memo = factorizations === nothing ? nothing : pc.viscous_operators
    scalar_memo = factorizations === nothing ? nothing : pc.scalar_operators
    Nx, Ny = metrics.Nx, metrics.Ny
    volume = ops.cell_volume

    _validate_predictor_corrector_state(state, context)
    scheme.fluid_only && _pc_check_fluid_state(state)
    _pc_check_incoming_fields(state, pc)
    _pc_check_inlet_state(boundary, state.U, state.V, t, context)
    psi_p_n, psi_q_n, reconstructed = _pc_current_psi(pc, state)

    # First Courant test, before any evaluation or solve.
    cfl_n = transport_cfl_number(state.U, state.V, dt, metrics)
    cfl_n <= scheme.cfl_max || throw(InadmissibleTimeStep(
        1, cfl_n, scheme.cfl_max, "the velocity at t^n violates the Courant condition",
    ))

    phi_n = copy(state.phi)
    c_n = copy(state.resource)
    U_n = copy(state.U)
    V_n = copy(state.V)

    # Evaluation at (Y^n, t^n).
    Fn = _pc_freeze(phi_n, psi_p_n, psi_q_n, c_n, U_n, V_n, t, context; viscous_memo = viscous_memo,
                    scalar_memo = scalar_memo)
    initial_constraint = _pc_check_compatible(Fn.divergence, Fn.G, context)

    # Predictor.
    phi_t = phi_n .+ dt .* Fn.R
    psi_p_t = psi_p_n .+ dt .* Fn.Jp
    psi_q_t = psi_q_n .+ dt .* Fn.Jq
    m_n = volume .* vec(c_n)
    m_t = _pc_resource_solve(Fn.A, dt, m_n .+ dt .* Fn.s, factorizations, :resource_predictor)
    c_t = reshape(m_t ./ volume, Nx, Ny)
    all(isfinite, phi_t) && all(isfinite, c_t) || throw(DomainError(
        dt, "$_PC_NAME produced a non-finite provisional indicator or resource at t = $t; the step is not committed."
    ))
    resource_scale = max(maximum(abs, c_n), _pc_resource_data_scale(boundary, Fn.samples))
    _pc_check_generated_fields(phi_t, c_t, resource_scale, "provisional", t, dt)
    G_t = _pc_growth(phi_t, c_t, context)
    nu_t = zeros(Float64, Nx, Ny)
    viscosity_field!(nu_t, context.models.viscosity, phi_t, metrics)
    L_t = _pc_viscous_operator(ops, nu_t, viscous_memo)
    # Inlet velocities at t^{n+1}, for the constraint of both stages.
    b_1 = _pc_inlet_velocity(boundary, context, t + dt)
    u_t, gauge_t = _pc_saddle_solve(ops, L_t, dt, dt, Fn.u .+ dt .* Fn.E, _pc_constraint(G_t, ops, b_1);
                                    factorizations = factorizations, role = :predictor,
                                    closed_solver = scheme.closed_saddle_solver)
    U_t = zeros(Float64, Nx + 1, Ny)
    V_t = zeros(Float64, Nx, Ny + 1)
    _pc_velocity_arrays!(U_t, V_t, ops, u_t, b_1)

    # Second Courant test, after the predictor; nothing has been committed.
    all(isfinite, u_t) || throw(InadmissibleTimeStep(
        2, Inf, scheme.cfl_max, "the provisional velocity is not finite",
    ))
    cfl_t = transport_cfl_number(U_t, V_t, dt, metrics)
    cfl_t <= scheme.cfl_max || throw(InadmissibleTimeStep(
        2, cfl_t, scheme.cfl_max, "the provisional velocity violates the Courant condition",
    ))

    # Evaluation at (Y~, t^{n+1}) with the provisional velocity.
    t1 = t + dt
    # The viscosity and viscous operator of phi~ were evaluated for the
    # predictor; the freeze reuses them instead of evaluating them again.
    Ft = _pc_freeze(phi_t, psi_p_t, psi_q_t, c_t, U_t, V_t, t1, context; viscous = (nu = nu_t, L = L_t),
                    scalar_memo = scalar_memo)

    # Corrector: material part.
    phi_1 = phi_n .+ (0.5 * dt) .* (Fn.R .+ Ft.R)
    psi_p_1 = psi_p_n .+ (0.5 * dt) .* (Fn.Jp .+ Ft.Jp)
    psi_q_1 = psi_q_n .+ (0.5 * dt) .* (Fn.Jq .+ Ft.Jq)
    dt_lambda = dt * max(0.0, maximum(-, diag(Fn.A)))
    theta, explicit_weight = _pc_theta(dt_lambda)
    m_rhs = m_n .+ (dt * explicit_weight) .* (Fn.A * m_n) .+
            dt .* (explicit_weight .* Fn.s .+ theta .* Ft.s)
    m_1 = _pc_resource_solve(Ft.A, dt * theta, m_rhs, factorizations, :resource_corrector)
    c_1 = reshape(m_1 ./ volume, Nx, Ny)

    # Corrector: mechanical part, with the provisional viscous operator.
    G_1 = _pc_growth(phi_1, c_1, context)
    u_1, gauge_1 = _pc_saddle_solve(ops, Ft.L, 0.5 * dt, dt, Fn.u .+ (0.5 * dt) .* (Fn.E .+ Ft.E .+ Fn.Lu),
                                    _pc_constraint(G_1, ops, b_1); factorizations = factorizations, role = :corrector,
                                    closed_solver = scheme.closed_saddle_solver)
    U_1 = zeros(Float64, Nx + 1, Ny)
    V_1 = zeros(Float64, Nx, Ny + 1)
    _pc_velocity_arrays!(U_1, V_1, ops, u_1, b_1)

    for (name, field) in (
        ("phi", phi_1), ("Psi", psi_p_1), ("Psi", psi_q_1), ("resource", c_1), ("velocity", u_1),
    )
        all(isfinite, field) || throw(DomainError(
            dt, "$_PC_NAME produced a non-finite $name at t = $t1; the step is not committed."
        ))
    end
    resource_scale = max(resource_scale, maximum(abs, c_t), _pc_resource_data_scale(boundary, Ft.samples))
    _pc_check_generated_fields(phi_1, c_1, resource_scale, "endpoint", t1, dt)
    sigma_xx = zeros(Float64, Nx, Ny)
    sigma_yy = zeros(Float64, Nx, Ny)
    sigma_xy = zeros(Float64, Nx, Ny)
    sigma_from_psi!(sigma_xx, sigma_yy, sigma_xy, psi_p_1, psi_q_1)

    # Diagnostics of the step.
    divergence_t = divergence(U_t, V_t, metrics)
    divergence_1 = divergence(U_1, V_1, metrics)
    model = context.models.phase_field_method
    flux_n = _phase_boundary_outflow(model, U_n, V_n, phi_n, metrics, Fn.bc_phi)
    flux_t = _phase_boundary_outflow(model, U_t, V_t, phi_t, metrics, Ft.bc_phi)
    outflow_n = _pc_boundary_velocity_flux(boundary, ops, U_n, V_n, metrics)
    outflow_t = _pc_boundary_velocity_flux(boundary, ops, U_t, V_t, metrics)
    outflow_1 = _pc_boundary_velocity_flux(boundary, ops, U_1, V_1, metrics)
    phase_defect = _cell_integral(phi_1, metrics) - _cell_integral(phi_n, metrics) -
        0.5 * dt * (_cell_integral(phi_n .* Fn.G, metrics) - flux_n + _cell_integral(phi_t .* G_t, metrics) - flux_t)
    complement_defect = _cell_integral(1.0 .- phi_1, metrics) - _cell_integral(1.0 .- phi_n, metrics) -
        0.5 * dt * (
            _cell_integral((1.0 .- phi_n) .* Fn.G, metrics) - (outflow_n - flux_n) +
            _cell_integral((1.0 .- phi_t) .* G_t, metrics) - (outflow_t - flux_t)
        )
    mixture_defect = max(
        abs(outflow_n - _cell_integral(Fn.G, metrics)),
        abs(outflow_t - _cell_integral(G_t, metrics)),
        abs(outflow_1 - _cell_integral(G_1, metrics)),
    )
    resource_defect = _cell_integral(c_1, metrics) - _cell_integral(c_n, metrics) + dt * (
        explicit_weight * (_cell_integral(Fn.consumption .* c_n, metrics) +
                           _pc_resource_boundary_outflow(boundary, ops, Fn, U_n, V_n, c_n, metrics)) +
        theta * (_cell_integral(Ft.consumption .* c_1, metrics) +
                 _pc_resource_boundary_outflow(boundary, ops, Ft, U_t, V_t, c_1, metrics))
    ) - dt * (explicit_weight * Fn.source_integral + theta * Ft.source_integral)
    sigma_diagnostics = structure_tensor_diagnostics(sigma_xx, sigma_yy, sigma_xy)
    transfers_n = _pc_resource_boundary_transfers(boundary, ops, Fn, U_n, V_n, c_n, metrics)
    transfers_1 = _pc_resource_boundary_transfers(boundary, ops, Ft, U_t, V_t, c_1, metrics)
    ledger = (
        dt = dt,
        weights = (explicit_weight, theta),
        phase_integral = (_cell_integral(phi_n, metrics), _cell_integral(phi_1, metrics)),
        resource_integral = (_cell_integral(c_n, metrics), _cell_integral(c_1, metrics)),
        mixture_outflow = (outflow_n, outflow_t, outflow_1),
        growth_production = (_cell_integral(Fn.G, metrics), _cell_integral(G_t, metrics), _cell_integral(G_1, metrics)),
        phase_outflow = (flux_n, flux_t),
        phase_production = (_cell_integral(phi_n .* Fn.G, metrics), _cell_integral(phi_t .* G_t, metrics)),
        consumption = (_cell_integral(Fn.consumption .* c_n, metrics), _cell_integral(Ft.consumption .* c_1, metrics)),
        resource_advective_outflow = (transfers_n.advective, transfers_1.advective),
        resource_diffusive_wall = (transfers_n.wall, transfers_1.wall),
        resource_diffusive_outlet = (transfers_n.outlet, transfers_1.outlet),
        resource_source = (Fn.source_integral, Ft.source_integral),
    )
    ledger = merge(ledger, _pc_ledger_extras(boundary, gauge_t, gauge_1))
    report = PredictorCorrectorStepReport(
        cfl_n,
        cfl_t,
        theta,
        dt_lambda,
        minimum(phi_1),
        maximum(phi_1),
        minimum(phi_t),
        maximum(phi_t),
        minimum(c_1),
        minimum(c_t),
        initial_constraint,
        maximum(abs, divergence_t .- G_t),
        maximum(abs, divergence_1 .- G_1),
        phase_defect,
        complement_defect,
        mixture_defect,
        resource_defect,
        maximum(sqrt.(psi_p_1 .^ 2 .+ psi_q_1 .^ 2)),
        sigma_diagnostics.minimum_eigenvalue,
        sigma_diagnostics.maximum_abs_determinant_error,
        sigma_diagnostics.non_spd_count,
        reconstructed,
        ledger,
    )

    # Atomic commit of Y^{n+1} and of the authoritative logarithm.
    copyto!(state.U, U_1)
    copyto!(state.V, V_1)
    copyto!(state.phi, phi_1)
    copyto!(state.resource, c_1)
    copyto!(state.sigma_xx, sigma_xx)
    copyto!(state.sigma_yy, sigma_yy)
    copyto!(state.sigma_xy, sigma_xy)
    copyto!(pc.psi_p, psi_p_1)
    copyto!(pc.psi_q, psi_q_1)
    copyto!(pc.sigma_xx_last, sigma_xx)
    copyto!(pc.sigma_yy_last, sigma_yy)
    copyto!(pc.sigma_xy_last, sigma_xy)
    copyto!(pc.phi_last, phi_1)
    copyto!(pc.resource_last, c_1)
    pc.psi_valid = true
    reconstructed && (pc.psi_reconstructions += 1)
    return report
end

# ==============================================================================
# INITIALIZATION
# ==============================================================================

function _make_velocity_compatible_predictor_corrector!(state::FSIState, context::IMEXContext, work::IMEXWorkspace;
                                                        t::Float64 = 0.0)
    metrics = context.metrics
    ops = context.scheme_operators
    _validate_state(state, metrics)
    all(isfinite, state.V) || throw(ArgumentError("state.V contains non-finite values."))
    context.numerics.scheme.fluid_only && _pc_check_fluid_state(state)
    _pc_check_incoming_fields(state, work.predictor_corrector)
    G = _pc_growth(state.phi, state.resource, context)
    b = _pc_inlet_velocity(_pc_boundary(context), context, t)
    u_init = _pc_velocity_vector(ops, state.U, state.V)
    n = length(u_init)
    zero_operator = spzeros(Float64, n, n)
    factorizations = _pc_factorizations(context.numerics.scheme, work.predictor_corrector)
    u0, _ = _pc_saddle_solve(ops, zero_operator, 0.0, 1.0, u_init, _pc_constraint(G, ops, b);
                             factorizations = factorizations, role = :compatible,
                             closed_solver = context.numerics.scheme.closed_saddle_solver)
    # The projection is done once (at the start and at an insertion of the
    # solid); its factorization is not kept between them.
    release_factorization!(factorizations, :compatible)
    _pc_velocity_arrays!(state.U, state.V, ops, u0, b)
    return (constraint_linf = maximum(abs, divergence(state.U, state.V, metrics) .- G),)
end

# ==============================================================================
# DIAGNOSTIC PRESSURE
# ==============================================================================

"""
Diagnostic pressure at the state `(phi, Psi, c, u = (U, V))` and time `t`,
from one evaluation of the frozen quantities.
"""
function _pc_diagnostic_pressure(phi, psi_p, psi_q, resource, U, V, t::Float64, context::IMEXContext;
                                 factorizations = nothing)
    ops = context.scheme_operators
    metrics = context.metrics
    F = _pc_freeze(phi, psi_p, psi_q, resource, U, V, t, context)
    G_phi = zeros(Float64, metrics.Nx, metrics.Ny)
    G_c = zeros(Float64, metrics.Nx, metrics.Ny)
    growth_source_derivatives!(G_phi, G_c, context.models.growth_source, phi, resource)
    m = ops.cell_volume .* vec(resource)
    resource_rate = (F.A * m .+ F.s) ./ ops.cell_volume
    acceleration = F.E .+ F.Lu
    rhs = ops.D * acceleration .- vec(G_phi) .* vec(F.R) .- vec(G_c) .* resource_rate
    # Inlets: d/dt of the constraint D u + D_P b(t) = G adds D_P db/dt.
    inlet_rate = _pc_inlet_acceleration(_pc_boundary(context), context, t)
    inlet_rate === nothing || (rhs = rhs .+ ops.D_prescribed * inlet_rate)
    pressure = _pc_pressure_solve(ops, rhs, acceleration, (vec(G_phi) .* vec(F.R), vec(G_c) .* resource_rate);
                                  factorizations = factorizations)
    return reshape(pressure, metrics.Nx, metrics.Ny)
end

raw"""
    diagnostic_pressure(state, t, context, workspace) -> Matrix{Float64}

Pressure of `StructurePreservingPredictorCorrector` at the state `state` and
time `t`, i.e. the endpoint kinematic pressure

p = (D H)^{-1}\Big\{ D\big[E(Y, t) + L(\phi) u\big] - G_\phi R(Y)
    - G_c W^{-1}\big(A(Y, t) m + s(Y, t)\big) \Big\},

obtained by differentiating the constraint `D u = G(phi, c)` along the
semi-discrete solution, with `G_phi`, `G_c` the partial derivatives of the
growth rate. The open-boundary datum `p_Gamma` enters through `E_Gamma`, so
that a uniform shift of `p_Gamma` shifts `p` by the same constant. This is the
only pressure reported by the scheme; the stage multipliers are discarded.

On a closed domain (`ClosedDomainBoundaryData`) `D H` is singular, with the
constants as its kernel, and `p` is the solution in the gauge
`<1, p>_W = sum_K |K| p_K = 0`. The right-hand side is compatible in exact
arithmetic; its weighted sum is checked against a rounding bound before the
solve, and an incompatible right-hand side raises an `ArgumentError` instead
of being absorbed by the gauge multiplier (see
`ClassifiedBoundaryOperators.solve_classified_pressure`). On a partially open
domain (`PartiallyOpenBoundaryData`) `D H` is invertible and `p` is unique;
the pressure data of the openings enter through their traction load, so a
uniform shift of the data shifts `p` by the same constant. With inlets the
constraint is `D u + D_P b(t) = G` and the braces gain `+ D_P db/dt`, with
`db/dt` the face means of the `acceleration` datum of each inlet at `t`; the
inlet faces of `state` must carry `b(t)` (to the rounding of the time level).

The log tensor is read from the workspace if `state.sigma_*` are the tensors
last written by the scheme, and is otherwise reconstructed (with the
admissibility checks of the step) without modifying the workspace. The
indicator and the resource are subject to the admissibility policy of the
scheme: fields not committed by it must satisfy `0 <= phi <= 1` and `c >= 0`
exactly. Neither
`state` nor `workspace` is modified. One sparse direct solve with `D H`
(bordered by the gauge on a closed domain) is required.
"""
function diagnostic_pressure(state::FSIState, t::Real, context::IMEXContext, work::IMEXWorkspace)
    context.numerics.scheme isa StructurePreservingPredictorCorrector || throw(ArgumentError(
        "diagnostic_pressure is defined for StructurePreservingPredictorCorrector."
    ))
    isfinite(t) || throw(ArgumentError("t must be finite."))
    _validate_predictor_corrector_state(state, context)
    _pc_check_incoming_fields(state, work.predictor_corrector)
    _pc_check_inlet_state(_pc_boundary(context), state.U, state.V, Float64(t), context)
    psi_p, psi_q, _ = _pc_current_psi(work.predictor_corrector, state)
    return _pc_diagnostic_pressure(
        copy(state.phi), copy(psi_p), copy(psi_q), copy(state.resource),
        copy(state.U), copy(state.V), Float64(t), context;
        factorizations = _pc_factorizations(context.numerics.scheme, work.predictor_corrector),
    )
end

# ==============================================================================
# READ-ONLY EVALUATION AND WORKSPACE TRANSFER
# ==============================================================================

raw"""
    predictor_corrector_tendencies(phi, psi_p, psi_q, resource, U, V, t, context) -> NamedTuple

Right-hand sides of the semi-discrete system of
`StructurePreservingPredictorCorrector` at the state
`Y = (phi, Psi = [psi_p psi_q; psi_q -psi_p], c = resource, u = (U, V))` and
time `t`:

    dphi/dt = R,   dPsi/dt = (Jp, Jq),   dm/dt = A m + s,
    du/dt = E + L u - H p,   D u + D_P b(t) = G(phi, c),

with `m = W c`. The returned named tuple contains `G`, `R`, `Jp`, `Jq`, the
sparse resource operator `A` and load `s` (in mass form), the explicit
acceleration `E`, the homogeneous viscous operator `L` and the velocity vector
`u` (in the layout of `ClassifiedBoundaryOperators`, which for the open
channel is that of `OpenChannelOperators`; `E` includes the affine viscous
load of the wall velocities and, with openings, the rows and traction loads of
their faces), the cell viscosities `nu`, and the static operators `D`, `H`,
`cell_volume` and `velocity_mass`. Boundary data are sampled at `t`; the
normal velocities `b` of inlet faces (`BoundaryInlet`), which enter `E`
through the affine viscous load, are read from `U` and `V`.

This is the evaluation used by each stage of the scheme, exposed so that
reference solutions of the semi-discrete system can be computed by an
independent time integrator. It does not apply the admissibility policy of the
scheme, does not modify its arguments, and does not use the workspace. The
caller supplies the logarithm `Psi` directly.
"""
function predictor_corrector_tendencies(phi, psi_p, psi_q, resource, U, V, t::Real, context::IMEXContext)
    context.numerics.scheme isa StructurePreservingPredictorCorrector || throw(ArgumentError(
        "predictor_corrector_tendencies is defined for StructurePreservingPredictorCorrector."
    ))
    isfinite(t) || throw(ArgumentError("t must be finite."))
    metrics = context.metrics
    Nx, Ny = metrics.Nx, metrics.Ny
    for (name, field, shape) in (
        ("phi", phi, (Nx, Ny)), ("psi_p", psi_p, (Nx, Ny)), ("psi_q", psi_q, (Nx, Ny)),
        ("resource", resource, (Nx, Ny)), ("U", U, (Nx + 1, Ny)), ("V", V, (Nx, Ny + 1)),
    )
        size(field) == shape || throw(DimensionMismatch("$name must have size $shape; received $(size(field))."))
        all(isfinite, field) || throw(ArgumentError("$name contains non-finite values."))
    end
    F = _pc_freeze(
        Float64.(phi), Float64.(psi_p), Float64.(psi_q), Float64.(resource),
        Float64.(U), Float64.(V), Float64(t), context,
    )
    ops = context.scheme_operators
    return (
        G = F.G, R = F.R, Jp = F.Jp, Jq = F.Jq, A = F.A, s = F.s, E = F.E, L = F.L, u = F.u, nu = F.nu,
        D = ops.D, H = ops.H, cell_volume = ops.cell_volume, velocity_mass = ops.velocity_mass,
    )
end

raw"""
    predictor_corrector_cache(workspace) -> NamedTuple

Copy of the state that `StructurePreservingPredictorCorrector` keeps in the
workspace between steps:

- `psi_p`, `psi_q`: the authoritative trace-free logarithm `Psi`;
- `sigma_xx`, `sigma_yy`, `sigma_xy`: the tensors last written to the state,
  `exp(Psi)` in Float64;
- `phi`, `resource`: the indicator and resource last committed by the scheme,
  by which the admissibility policy recognizes generated fields;
- `psi_valid`: whether the cache holds a committed state;
- `psi_reconstructions`: how many steps reconstructed `Psi` from the state.

Together with the state, this is what a checkpoint must store to continue a
computation exactly: restarting from the state alone would reconstruct `Psi`
from `exp(Psi)`, which is refused once the stored tensor is no longer
unimodular to rounding, and would treat committed fields as external.
"""
function predictor_corrector_cache(work::IMEXWorkspace)
    pc = work.predictor_corrector
    return (
        psi_p = copy(pc.psi_p),
        psi_q = copy(pc.psi_q),
        sigma_xx = copy(pc.sigma_xx_last),
        sigma_yy = copy(pc.sigma_yy_last),
        sigma_xy = copy(pc.sigma_xy_last),
        phi = copy(pc.phi_last),
        resource = copy(pc.resource_last),
        psi_valid = pc.psi_valid,
        psi_reconstructions = pc.psi_reconstructions,
    )
end

raw"""
    restore_predictor_corrector_cache!(workspace, cache)

Restore a cache returned by `predictor_corrector_cache`, for instance from a
checkpoint, into a workspace of the same grid. The restored cache must be
consistent:

- every array has the size of the workspace and is finite;
- `sigma_*` equal `exp(Psi)` as computed by `sigma_from_psi!`, bitwise;
- `phi` lies in `[0, 1]` and `resource` is non-negative, each up to the
  rounding allowance with which the scheme accepts generated fields
  (`1024 eps`, relative to the largest resource value for `resource`).

An inconsistent cache raises an `ArgumentError` and leaves the workspace
unchanged. A cache with `psi_valid = false` resets the workspace to its fresh
state. The state itself is not touched; it must be restored separately.
"""
function restore_predictor_corrector_cache!(work::IMEXWorkspace, cache)
    pc = work.predictor_corrector
    shape = size(pc.psi_p)
    if !cache.psi_valid
        fresh = PredictorCorrectorWorkspace(shape...)
        for name in fieldnames(PredictorCorrectorWorkspace)
            setfield!(pc, name, getfield(fresh, name))
        end
        pc.psi_reconstructions = Int(cache.psi_reconstructions)
        return work
    end
    fields = (
        psi_p = cache.psi_p, psi_q = cache.psi_q,
        sigma_xx = cache.sigma_xx, sigma_yy = cache.sigma_yy, sigma_xy = cache.sigma_xy,
        phi = cache.phi, resource = cache.resource,
    )
    for (name, field) in pairs(fields)
        size(field) == shape || throw(ArgumentError(
            "The cached $name has size $(size(field)); the workspace requires $shape."
        ))
        all(isfinite, field) || throw(ArgumentError("The cached $name contains non-finite values."))
    end
    sxx, syy, sxy = zeros(shape), zeros(shape), zeros(shape)
    sigma_from_psi!(sxx, syy, sxy, cache.psi_p, cache.psi_q)
    (isequal(sxx, cache.sigma_xx) && isequal(syy, cache.sigma_yy) && isequal(sxy, cache.sigma_xy)) ||
        throw(ArgumentError("The cached tensors are not exp(Psi) of the cached logarithm."))
    tol = _PC_ROUNDING_ALLOWANCE
    lo, hi = extrema(cache.phi)
    (lo >= -tol && hi <= 1 + tol) || throw(ArgumentError(
        "The cached indicator leaves [0, 1] beyond the rounding allowance (minimum = $lo, maximum = $hi)."
    ))
    c_min = minimum(cache.resource)
    c_min >= -tol * max(1.0, maximum(abs, cache.resource)) || throw(ArgumentError(
        "The cached resource is negative beyond the rounding allowance (minimum = $c_min)."
    ))
    copyto!(pc.psi_p, cache.psi_p)
    copyto!(pc.psi_q, cache.psi_q)
    copyto!(pc.sigma_xx_last, cache.sigma_xx)
    copyto!(pc.sigma_yy_last, cache.sigma_yy)
    copyto!(pc.sigma_xy_last, cache.sigma_xy)
    copyto!(pc.phi_last, cache.phi)
    copyto!(pc.resource_last, cache.resource)
    pc.psi_valid = true
    pc.psi_reconstructions = Int(cache.psi_reconstructions)
    return work
end
