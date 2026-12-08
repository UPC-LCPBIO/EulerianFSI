# Growth with a localized material twist (manufactured solution).

export twisted_expansion_parameters, twisted_expansion_study!, twisted_reference, build_twisted_expansion,
       twisted_expansion_errors

"""
Parameters of the twisted expansion. `phase` is `uniform` or `graded`;
`grids` and `step_counts` list the runs (equal steps over `[0, T]`, no
Courant target, no retries). The quadrature settings apply to the exact face
and cell means.
"""
function twisted_expansion_parameters()
    return CaseParameters("twisted_expansion", 1, [
        "phase" => "uniform",
        "study" => "smoke",
        "Re" => 5.0, "Ca" => 10 / 7, "Pe" => 10.0,
        "Da_g" => 0.6, "Da_c" => 0.2, "K_G" => 1.0, "K_C" => 1.0,
        "T" => 0.05,
        "grids" => [16.0, 32.0],
        "step_counts" => [16.0],
        "delta_normal" => 0.01,
        "cfl_max" => 1.0,
        "quadrature_points" => 8,
        "quadrature_subdivisions" => 2,
        "source_quadrature_points" => 4,
        "source_quadrature_subdivisions" => 2,
        "reference_substeps" => 4096,
        "output_directory" => "outputs/benchmarks/growth/twisted_expansion",
    ])
end

"""
Defaults of each study (applied before the command-line overrides):

- `smoke`: `N = 16, 32` to `T = 0.05` with 16 steps; errors against the
  exact solution;
- `time`: `N = 16`, `T = 1`, 64 to 512 steps (theta = 1/2 for the default
  parameters); errors against the semi-discrete reference on the same grid
  (2048 reference substeps, checked against 1024);
- `stiff`: `Pe = 1e-3` (theta close to 1), `N = 16` to `T = 0.05` with 16
  steps: positivity and the resource balance with the source, no order.

Spatial refinement (`N >= 32` to `T = 1`) is not a default study; it is run
only with explicit `--grids` and `--step_counts`.
"""
function twisted_expansion_study!(p::CaseParameters, study::AbstractString)
    p["study"] = study
    if study == "smoke"
        p["T"] = 0.05; p["grids"] = [16.0, 32.0]; p["step_counts"] = [16.0]
    elseif study == "time"
        p["T"] = 1.0; p["grids"] = [16.0]; p["step_counts"] = [64.0, 128.0, 256.0, 512.0]
        p["reference_substeps"] = 2048
    elseif study == "stiff"
        p["T"] = 0.05; p["Pe"] = 1e-3; p["grids"] = [16.0]; p["step_counts"] = [16.0]
    else
        throw(ArgumentError("Unknown study $study; use smoke, time or stiff."))
    end
    return p
end

"""The exact solution of the parameters (with the homogeneous expansion for the uniform phase)."""
function twisted_reference(p::CaseParameters)
    if p["phase"] == "uniform"
        ref = homogeneous_expansion_reference(Da_g=p["Da_g"], Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"],
                                              c0=1.0, T=max(p["T"], 1.0))
        return TwistedExpansion(:uniform_phase; expansion=ref, Re=p["Re"], Ca=p["Ca"], Da_g=p["Da_g"],
                                Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"])
    elseif p["phase"] == "graded"
        return TwistedExpansion(:graded_phase; Re=p["Re"], Ca=p["Ca"], Da_g=p["Da_g"], Da_c=p["Da_c"],
                                K_G=p["K_G"], K_C=p["K_C"])
    end
    throw(ArgumentError("phase must be uniform or graded."))
end

"""
Exact cell means of a source `f(x, y, t)` at the stage times requested by the
scheme (a callable `t -> matrix`), cached for the last `capacity` times since
consecutive steps share a stage time.
"""
mutable struct CellMeanSource{F,G}
    f::F
    grid::G
    n::Int
    subdivisions::Int
    capacity::Int
    times::Vector{Float64}
    values::Vector{Matrix{Float64}}
    evaluations::Int
end

CellMeanSource(f, grid; n::Integer, subdivisions::Integer, capacity::Integer=4) =
    CellMeanSource(f, grid, Int(n), Int(subdivisions), Int(capacity), Float64[], Matrix{Float64}[], 0)

function (source::CellMeanSource)(t::Real)
    k = findfirst(==(Float64(t)), source.times)
    k === nothing || return source.values[k]
    values = cell_averages((x, y) -> source.f(x, y, t), source.grid; n=source.n, subdivisions=source.subdivisions)
    source.evaluations += 1
    push!(source.times, Float64(t))
    push!(source.values, values)
    if length(source.times) > source.capacity
        popfirst!(source.times)
        popfirst!(source.values)
    end
    return values
end

"""
    build_twisted_expansion(p, tw; N, steps) -> (sim, initialization)

The twisted expansion on an `N x N` grid with `steps` equal steps over
`[0, T]`:

- models: `phi`-independent viscosity `1/Re` and diffusivity `1/Pe` (both
  relative coefficients equal to one), elastic modulus `1/Ca`, the growth and
  consumption laws of the parameters, UWCDI with the configured
  `delta_normal`, and the manufactured body force sampled at the MAC points;
- boundary data on `Gamma`: `p_Gamma = 0`, and the exact `phi`, `B` and `c`
  on `Gamma` as inflow data (unused while the flow leaves everywhere);
- initial data: cell means of `phi_0` and `c = 1`, `B = I` (`Psi = 0`), and
  the exact face means of the velocity at `t = 0`, projected to the
  compatible space (the projection size is reported).

The graded phase also prescribes the manufactured nutrient source
`S_c = C(phi_ref, 1) + G(phi_ref, 1)` of the exact indicator (not of the
computed one), as exact cell means (`source_quadrature_points`,
`source_quadrature_subdivisions`) through the resource source of the scheme.
"""
function build_twisted_expansion(p::CaseParameters, tw::TwistedExpansion; N::Integer, steps::Integer)
    graded = tw.variant === :graded_phase
    grid = generate_grid(1.0, 1.0, N, N; stretch_x=:uniform, stretch_y=:uniform)
    n, m = p["quadrature_points"], p["quadrature_subdivisions"]
    top(x, t) = twist_fields(tw, [x, 1.0], t)
    sigma_in = (xx=(x, t) -> top(x, t).B[1, 1], yy=(x, t) -> top(x, t).B[2, 2], xy=(x, t) -> top(x, t).B[1, 2])
    boundary_kwargs = (outlet_pressure=0.0, phi_inflow=(x, t) -> top(x, t).phi, sigma_inflow=sigma_in,
                       resource_inflow=(x, t) -> top(x, t).c)
    if graded
        source = CellMeanSource((x, y, t) -> twist_resource_source(tw, [x, y], t), grid;
                                n=p["source_quadrature_points"], subdivisions=p["source_quadrature_subdivisions"])
        boundary_kwargs = merge(boundary_kwargs, (resource_source=source,))
    end
    boundary = OpenChannelBoundaryData(; boundary_kwargs...)
    models = FSIModels(
        growth_source=SaturatingResourceGrowth(p["Da_g"], p["K_G"]),
        resource_consumption=SaturatingResourceConsumption(p["Da_c"], p["K_C"]),
        viscosity=ConstantViscosity(1 / p["Re"]),
        diffusivity=ConstantDiffusivity(1 / p["Pe"]),
        elastic_stress=LinearInternalTensorStress(1 / p["Ca"]),
        phase_field_method=PirozzoliUWCDIPhaseField(N; delta_normal=p["delta_normal"]),
        body_force=ManufacturedBodyForce((x, y, t) -> twist_force(tw, [x, y], t)),
    )
    phi = graded ? cell_averages((x, y) -> phi_label(tw, x, y), grid; n=n, subdivisions=m) : ones(N, N)
    U, V = face_mean_velocities((x, y) -> twist_velocity(tw, [x, y], 0.0)[1],
                                (x, y) -> twist_velocity(tw, [x, y], 0.0)[2], grid; n=n, subdivisions=m)
    settings = ControllerSettings(dt_max=p["T"] / steps, cfl_target=Inf, max_rejections=0)
    return build_channel_simulation(p; N=N, boundary=boundary, models=models, phi=phi, resource=ones(N, N),
                                    U=U, V=V, settings=settings, cfl_max=p["cfl_max"])
end

"""
    twisted_expansion_errors(sim, tw, p) -> NamedTuple

Absolute errors at the current time (maximum norms):

- `U`, `V`: against the exact face means of the velocity;
- `phi`, `resource`: against the exact cell means;
- `B`: stored tensor components against the exact `B` at the cell centres
  (pointwise; the scheme's tensor is a cell value of `exp(Psi)`);
- `elastic_stress`: `phi_h/Ca (B_h - I)` against `phi/Ca (B - I)` at the centres;
- `pressure`: the diagnostic pressure (the exact pressure is zero);
- `outlet`: the outlet velocities `V[:, N + 1]` against the exact face means
  on `Gamma`, and `outlet_modes`, the largest error of the amplitudes of the
  horizontal Fourier modes `k = 1, ..., N/2` of that profile.
"""
function twisted_expansion_errors(sim::Simulation, tw::TwistedExpansion, p::CaseParameters)
    t = sim.controller.t
    grid = sim.grid
    N = grid.Nx
    s = sim.state
    n, m = p["quadrature_points"], p["quadrature_subdivisions"]
    Ue, Ve = face_mean_velocities((x, y) -> twist_velocity(tw, [x, y], t)[1],
                                  (x, y) -> twist_velocity(tw, [x, y], t)[2], grid; n=n, subdivisions=m)
    phi_e = tw.variant === :graded_phase ?
        cell_averages((x, y) -> twist_fields(tw, [x, y], t).phi, grid; n=n, subdivisions=m) : ones(N, N)
    c_e = tw.variant === :graded_phase ? ones(N, N) : fill(twist_fields(tw, [0.5, 0.9], t).c, N, N)
    B_err = 0.0
    S_err = 0.0
    for j in 1:N, i in 1:N
        f = twist_fields(tw, [grid.x_p[i], grid.y_p[j]], t)
        Bh = [s.sigma_xx[i, j] s.sigma_xy[i, j]; s.sigma_xy[i, j] s.sigma_yy[i, j]]
        B_err = max(B_err, maximum(abs, Bh .- f.B))
        S_err = max(S_err, maximum(abs, s.phi[i, j] / p["Ca"] .* (Bh .- [1 0; 0 1]) .- f.elastic))
    end
    pressure = diagnostic_pressure(s, t, sim.context, sim.work)
    outlet_error = s.V[:, N + 1] .- Ve[:, N + 1]
    modes = [abs(sum(outlet_error[i] * cis(-2pi * k * grid.x_p[i]) for i in 1:N)) / N for k in 1:(N ÷ 2)]
    errors = (
        U = maximum(abs, s.U .- Ue), V = maximum(abs, s.V .- Ve),
        phi = maximum(abs, s.phi .- phi_e), resource = maximum(abs, s.resource .- c_e),
        B = B_err, elastic_stress = S_err, pressure = maximum(abs, pressure),
        outlet = maximum(abs, outlet_error), outlet_modes = maximum(modes),
    )
    return merge(errors, (state = max(errors.U, errors.V, errors.phi, errors.resource, errors.B),))
end
