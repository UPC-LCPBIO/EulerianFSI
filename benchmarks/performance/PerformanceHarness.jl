# Shared infrastructure of the performance investigation of
# StructurePreservingPredictorCorrector: the case table, warm-up and timed
# stepping, a sampling profile grouped into exclusive categories, process
# memory, provenance, and the state dumps used for A/B comparisons.
#
# The harness loads the benchmark definitions of a source tree given at run
# time (`--tree`, default: this repository), so the same script can time and
# dump the current tree and an archived revision of it. It changes no state
# of the solver and writes only to the output directory it is given.

module PerformanceHarness

using LinearAlgebra
using Printf
using Profile
using SparseArrays

export solver_package, with_scheme_options!, scheme_options, parse_options, harness_tree, load_benchmarks!, case_names, build_case, run_steps!, warm_up!,
       configure_threads!, provenance_row, process_memory, categorized_profile, PROFILE_CATEGORIES,
       dump_state, compare_dumps, write_csv_row, option

# ------------------------------------------------------------------------------
# Options
# ------------------------------------------------------------------------------

"""
    parse_options(args) -> (options::Dict{String,String}, overrides::Vector{String})

`--name=value` options. The names in `harness_names` belong to the harness;
every other `--name=value` is returned in `overrides`, to be applied to the
case parameters with `apply_overrides!`.
"""
function parse_options(args, harness_names)
    options = Dict{String,String}()
    overrides = String[]
    for arg in args
        startswith(arg, "--") || throw(ArgumentError("unexpected argument $arg"))
        name, value = occursin('=', arg) ? split(arg[3:end], '='; limit=2) : (arg[3:end], "true")
        if name in harness_names
            options[String(name)] = String(value)
        else
            push!(overrides, arg)
        end
    end
    return options, overrides
end

option(options, name, default::String) = get(options, name, default)
option(options, name, default::Int) = parse(Int, get(options, name, string(default)))
option(options, name, default::Float64) = parse(Float64, get(options, name, string(default)))
option(options, name, default::Bool) = parse(Bool, get(options, name, string(default)))

"""Root of the source tree whose benchmarks are loaded (`--tree`, default: this repository)."""
harness_tree(options) = abspath(get(options, "tree", joinpath(@__DIR__, "..", "..")))

"""The scheme keywords given as harness options (`--closed_saddle_solver=pinned`)."""
function scheme_options(options)
    solver = get(options, "closed_saddle_solver", "")
    return isempty(string(solver)) ? (;) : (closed_saddle_solver=Symbol(solver),)
end

"""
    configure_threads!(options) -> (julia_threads, blas_threads)

The Julia thread count is fixed at launch (`julia -t n`); the BLAS thread
count is set here from `--blas_threads` (default 1), never from the number of
available processors.
"""
function configure_threads!(options)
    blas = option(options, "blas_threads", 1)
    blas >= 1 || throw(ArgumentError("blas_threads must be positive"))
    BLAS.set_num_threads(blas)
    return Threads.nthreads(), BLAS.get_num_threads()
end

# ------------------------------------------------------------------------------
# Benchmarks and cases
# ------------------------------------------------------------------------------

const BENCHMARK_MODULES = (
    "homogeneous_expansion" => :HomogeneousExpansionBenchmark,
    "twisted_expansion" => :TwistedExpansionBenchmark,
    "lid_driven_cavity" => :LidDrivenCavityBenchmark,
    "open_cavity" => :OpenCavityBenchmark,
    "channel_obstruction" => :ChannelObstructionBenchmark,
    "kolmogorov_flow" => :KolmogorovFlowBenchmark,
)

const LOADED = Dict{Symbol,Module}()

"""Include the benchmark modules of `tree` into `Main` (once per session)."""
function load_benchmarks!(tree::AbstractString)
    for (directory, name) in BENCHMARK_MODULES
        haskey(LOADED, name) && continue
        Base.include(Main, joinpath(tree, "benchmarks", directory, "run.jl"))
        LOADED[name] = Base.invokelatest(getfield, Main, name)
    end
    return LOADED
end

_bm(name) = LOADED[name]

"""The EulerianFSI package loaded by the benchmark modules of the tree."""
solver_package() = Base.invokelatest(getfield, _bm(:HomogeneousExpansionBenchmark), :EulerianFSI)
_utilities() = getfield(Main, :BenchmarkUtilities)

"""
Cases of the investigation. Each returns `(sim, T_end)`: a simulation built
by the benchmark's own builder and the end time of its run. `N` is the grid
parameter of the case (`Ny` for the channel), `total_steps` the number of
equal steps over `[0, T]` of the fixed-step cases.
"""
const CASES = (
    "homogeneous_expansion", "twisted_uniform", "twisted_graded", "lid_driven_cavity", "open_cavity",
    "channel_pressure", "channel_velocity", "kolmogorov_coupled", "kolmogorov_fluid_only",
)
case_names() = CASES

function _apply!(p, overrides)
    isempty(overrides) || _utilities().apply_overrides!(p, overrides)
    return p
end

"""
    build_case(case, N; total_steps=1024, overrides=String[], scheme_options=(;)) -> (sim, T_end)

A fresh simulation of `case` on grid `N`. `scheme_options` (keywords of
`StructurePreservingPredictorCorrector`, for example
`closed_saddle_solver = :pinned`) replace those of the case's scheme after the
case is built: the initial projection of the case is done with its own
scheme.
"""
function build_case(case::AbstractString, N::Integer; total_steps::Integer=1024, overrides=String[],
                    scheme_options=(;))
    sim, T_end = _build_case(case, N; total_steps=total_steps, overrides=overrides)
    isempty(scheme_options) || with_scheme_options!(sim; scheme_options...)
    return sim, T_end
end

"""Replace keywords of the scheme of `sim` (the context is rebuilt; nothing else changes)."""
function with_scheme_options!(sim; kwargs...)
    E = solver_package()
    c = sim.context
    n = c.numerics
    s = n.scheme
    current = (boundary=s.boundary, cfl_max=s.cfl_max, max_rejections=s.max_rejections, fluid_only=s.fluid_only)
    for name in (:factorization_reuse, :closed_saddle_solver)
        hasproperty(s, name) && (current = merge(current, NamedTuple{(name,)}((getproperty(s, name),))))
    end
    scheme = E.TimeIntegrationIMEX.StructurePreservingPredictorCorrector(; merge(current, values(kwargs))...)
    numerics = E.TimeIntegrationIMEX.IMEXNumerics(; scheme=scheme, linear_solvers=n.linear_solvers,
        structure_extension=n.structure_extension, projection_reltol=n.projection_reltol,
        projection_maxiter=n.projection_maxiter, projection_restart=n.projection_restart,
        stage1_constraint_atol=n.stage1_constraint_atol, stage1_constraint_rtol=n.stage1_constraint_rtol,
        check_stage1_constraint=n.check_stage1_constraint)
    sim.context = E.TimeIntegrationIMEX.IMEXContext(c.metrics, c.bcs, c.models, numerics, c.projection_system,
                                                    c.velocity_gradients, c.scheme_operators)
    return sim
end

function _build_case(case::AbstractString, N::Integer; total_steps::Integer=1024, overrides=String[])
    if case == "homogeneous_expansion"
        B = _bm(:HomogeneousExpansionBenchmark)
        p = _apply!(B.homogeneous_expansion_parameters(), overrides)
        ref = B.homogeneous_expansion_reference(Da_g=p["Da_g"], Da_c=p["Da_c"], K_G=p["K_G"], K_C=p["K_C"],
                                                c0=p["c0"], T=p["T"], tolerance=p["reference_tolerance"])
        sim, _ = B.build_homogeneous_expansion(p, ref; N=N, steps=total_steps)
        return sim, p["T"]
    elseif case in ("twisted_uniform", "twisted_graded")
        B = _bm(:TwistedExpansionBenchmark)
        p = B.twisted_expansion_parameters()
        p["phase"] = case == "twisted_uniform" ? "uniform" : "graded"
        _apply!(p, overrides)
        tw = B.twisted_reference(p)
        sim, _ = B.build_twisted_expansion(p, tw; N=N, steps=total_steps)
        return sim, p["T"]
    elseif case == "lid_driven_cavity"
        B = _bm(:LidDrivenCavityBenchmark)
        p = _apply!(B.lid_driven_cavity_parameters(), overrides)
        p["N"] = N
        sim, _ = B.build_lid_driven_cavity(p; N=N)
        return sim, p["T"]
    elseif case == "open_cavity"
        B = _bm(:OpenCavityBenchmark)
        p = _apply!(B.open_cavity_parameters(), overrides)
        p["N"] = N
        sim, _ = B.build_open_cavity(p; N=N)
        return sim, p["T"]
    elseif case in ("channel_pressure", "channel_velocity")
        B = _bm(:ChannelObstructionBenchmark)
        p = B.channel_obstruction_parameters()
        p["drive"] = case == "channel_pressure" ? "pressure" : "velocity"
        _apply!(p, overrides)
        p["Ny"] = N
        sim, _ = B.build_channel_obstruction(p; Ny=N)
        return sim, p["T"]
    elseif case in ("kolmogorov_coupled", "kolmogorov_fluid_only")
        B = _bm(:KolmogorovFlowBenchmark)
        p = B.kolmogorov_parameters()
        p["precursor_model"] = case == "kolmogorov_coupled" ? "coupled" : "fluid_only"
        _apply!(p, overrides)
        p["N"] = N
        sim, _ = B.build_kolmogorov_precursor(p)
        return sim, p["precursor_T"]
    end
    throw(ArgumentError("unknown case $case; cases: $(join(CASES, ", "))"))
end

# ------------------------------------------------------------------------------
# Stepping
# ------------------------------------------------------------------------------

"""
    run_steps!(sim, T_end, steps; on_step) -> NamedTuple

Advance with the benchmark's controller (`advance!`) until `steps` accepted
steps have been taken or `T_end` is reached. Returns the status, the wall
time of each accepted step (including the retries before it), the step sizes,
rejections, and the totals of `@timed` (allocations, GC time).
"""
function run_steps!(sim, T_end::Real, steps::Integer; on_step=(s, r, dt) -> nothing, collect_garbage::Bool=true)
    U = _utilities()
    step_seconds = Float64[]
    dts = Float64[]
    reports = Any[]
    last = Ref(time_ns())
    first_steps = sim.controller.steps
    rejections0 = sim.controller.rejections
    record = function (s, r, dt)
        now = time_ns()
        push!(step_seconds, (now - last[]) / 1e9)
        push!(dts, dt)
        push!(reports, r)
        on_step(s, r, dt)
        last[] = time_ns()
        return nothing
    end
    stop = (s, r) -> s.controller.steps - first_steps >= steps ? "step limit" : nothing
    collect_garbage && GC.gc()
    last[] = time_ns()
    timed = @timed U.advance!(sim, T_end; on_step=record, stop=stop)
    status, message = timed.value
    return (status=status, message=message, step_seconds=step_seconds, dts=dts, reports=reports,
            rejections=sim.controller.rejections - rejections0, seconds=timed.time, bytes=timed.bytes,
            gc_seconds=timed.gctime)
end

"""Compile the code paths of `case` on a small grid (two accepted steps)."""
function warm_up!(case, N_warm; total_steps=1024, overrides=String[], scheme_options=(;))
    t = @elapsed begin
        sim, T_end = build_case(case, N_warm; total_steps=total_steps, overrides=overrides,
                                scheme_options=scheme_options)
        run_steps!(sim, T_end, 2)
    end
    return t
end

# ------------------------------------------------------------------------------
# Memory and provenance
# ------------------------------------------------------------------------------

"""
Resident and peak resident memory of this process in MiB, from
`/proc/self/status` (Linux); `NaN` where unavailable. The peak is also
available portably through `Sys.maxrss()`.
"""
function process_memory()
    rss, hwm = NaN, NaN
    if isfile("/proc/self/status")
        for line in eachline("/proc/self/status")
            startswith(line, "VmRSS:") && (rss = parse(Float64, split(line)[2]) / 1024)
            startswith(line, "VmHWM:") && (hwm = parse(Float64, split(line)[2]) / 1024)
        end
    end
    isnan(hwm) && (hwm = Sys.maxrss() / 2^20)
    return (rss_mib=rss, peak_rss_mib=hwm)
end

"""Provenance of a measurement: revision of the tree, Julia, threads and hardware class."""
function provenance_row(tree)
    commit = try
        strip(read(pipeline(`git -C $tree rev-parse --short HEAD`; stderr=devnull), String))
    catch
        "archive"
    end
    isempty(commit) && (commit = "archive")
    return (
        tree_commit=commit,
        julia_version=string(VERSION),
        julia_threads=Threads.nthreads(),
        blas_threads=BLAS.get_num_threads(),
        blas_vendor=string(BLAS.get_config().loaded_libs[1].libname |> basename),
        cpu_model=strip(Sys.cpu_info()[1].model),
        logical_cpus=Sys.CPU_THREADS,
        total_memory_gib=round(Sys.total_memory() / 2^30; digits=1),
    )
end

# ------------------------------------------------------------------------------
# Sampling profile in exclusive categories
# ------------------------------------------------------------------------------

# Each sample is assigned to exactly one category: the caller class (which
# system or stage the sample belongs to) combined with the kind of work
# (symbolic or numeric factorization, triangular solve, assembly). No sample is
# counted twice.
const _CALLERS = (
    ("saddle", ("_pc_saddle_solve", "solve_classified_saddle")),
    ("pressure", ("_pc_diagnostic_pressure", "solve_classified_pressure", "_pc_pressure_solve")),
    ("resource", ("_pc_resource_solve",)),
    ("initial_projection", ("make_velocity_compatible!",)),
)
const _KINDS = (
    ("lu_symbolic", ("umfpack_symbolic!", "umfpack_dl_symbolic", "umfpack_dl_qsymbolic")),
    ("lu_numeric", ("umfpack_numeric!", "umfpack_dl_numeric")),
    ("lu_solve", ("umfpack_dl_solve", "umfpack_dl_wsolve")),
)
const _ASSEMBLY = (
    ("viscous_assembly", ("build_classified_viscous_operator", "classified_viscous_affine_load",
                          "classified_corner_viscosity")),
    ("resource_assembly", ("assemble_classified_resource_operator",)),
    ("saddle_assembly", ("build_classified_saddle_matrix", "build_classified_gauged_saddle_matrix")),
)
const _MANUFACTURED_FILES = ("reference.jl", "manufactured_forcing.jl", "Quadrature.jl")
const _MANUFACTURED_FUNCS = ("twist_force", "twist_fields", "twist_velocity", "twist_acceleration",
                             "twist_elastic_divergence", "cell_average", "cell_averages")

const PROFILE_CATEGORIES = String[
    "gc",
    [c * ":" * k for (c, _) in _CALLERS for (k, _) in (_KINDS..., ("assembly_other", ()))]...,
    "viscous_assembly", "resource_assembly", "saddle_assembly", "manufactured", "freeze_explicit",
    "step_body", "blas_kernel_unwound", "other",
]

function _classify(frames::Vector{Base.StackTraces.StackFrame})
    funcs = Set{String}()
    files = Set{String}()
    for f in frames
        push!(funcs, String(f.func))
        push!(files, basename(String(f.file)))
    end
    hasany(names) = any(n -> n in funcs, names)
    any(f -> occursin("gc_collect", f) || occursin("gc_mark", f) || occursin("gc_sweep", f), funcs) && return "gc"
    for (caller, names) in _CALLERS
        hasany(names) || continue
        for (kind, knames) in _KINDS
            hasany(knames) && return caller * ":" * kind
        end
        for (kind, knames) in _ASSEMBLY
            hasany(knames) && return kind
        end
        return caller * ":assembly_other"
    end
    for (kind, knames) in _ASSEMBLY
        hasany(knames) && return kind
    end
    (hasany(_MANUFACTURED_FUNCS) || any(f -> f in files, _MANUFACTURED_FILES)) && return "manufactured"
    hasany(("_pc_freeze",)) && return "freeze_explicit"
    hasany(("_integrate_step_predictor_corrector!",)) && return "step_body"
    # OpenBLAS kernels called by UMFPACK cannot always be unwound: the sample
    # then holds only the kernel frame. Such samples are dense kernels of a
    # sparse factorization or solve whose caller is unknown.
    any(f -> occursin("libopenblas", f), files) && return "blas_kernel_unwound"
    return "other"
end

"""
    categorized_profile(f; delay=0.001) -> Dict{String,Int}

Run `f()` under the sampling profiler and count the samples of each category
of `PROFILE_CATEGORIES`.
"""
function categorized_profile(f; delay=0.001)
    Profile.clear()
    Profile.init(n=10^7, delay=delay)
    Profile.@profile f()
    data = Profile.fetch()        # with metadata: ips..., threadid, taskid, clock, sleep state, 0, 0
    cache = Dict{UInt64,Vector{Base.StackTraces.StackFrame}}()
    counts = Dict{String,Int}(c => 0 for c in PROFILE_CATEGORIES)
    frames = Base.StackTraces.StackFrame[]
    start = 1
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        # Only samples of awake threads: the idle interactive thread of
        # Julia >= 1.12 is sampled too, asleep, and is not part of the run.
        awake = data[i - 2] == 1
        if awake
            empty!(frames)
            for k in start:(i - 6)
                ip = data[k]
                ip == 0 && continue
                append!(frames, get!(() -> Profile.lookup(ip), cache, UInt64(ip)))
            end
            isempty(frames) || (counts[_classify(frames)] += 1)
        end
        start = i + 1
    end
    Profile.clear()
    return counts
end

# ------------------------------------------------------------------------------
# CSV
# ------------------------------------------------------------------------------

_csv(x::AbstractFloat) = @sprintf("%.17g", x)
_csv(x) = replace(string(x), ',' => ';')

"""Append one named-tuple row to a CSV file, writing the header for a new file."""
function write_csv_row(path, row::NamedTuple)
    mkpath(dirname(path))
    fresh = !isfile(path)
    open(path, "a") do io
        fresh && println(io, join(string.(keys(row)), ","))
        println(io, join(_csv.(values(row)), ","))
    end
    return path
end

# ------------------------------------------------------------------------------
# State dumps and comparison
# ------------------------------------------------------------------------------

const _STATE_FIELDS = (:U, :V, :phi, :resource, :sigma_xx, :sigma_yy, :sigma_xy)

_report_scalars(r) = [Float64(getfield(r, f)) for f in fieldnames(typeof(r)) if getfield(r, f) isa Real]
_report_names(r) = [String(f) for f in fieldnames(typeof(r)) if getfield(r, f) isa Real]

function _ledger_scalars(r)
    L = r.ledger
    values = Float64[]
    names = String[]
    for k in keys(L)
        v = getfield(L, k)
        if v isa Real
            push!(values, Float64(v)); push!(names, String(k))
        elseif v isa Tuple || v isa AbstractVector
            for (j, x) in enumerate(v)
                x isa Real && (push!(values, Float64(x)); push!(names, "$(k)[$j]"))
            end
        end
    end
    return names, values
end

"""
    dump_state(directory, sim, reports; pressure)

Write the state fields, the scheme's log tensor, the diagnostic pressure and
every scalar of the step reports (one row per accepted step) as raw
little-endian `Float64` files with a plain-text index, so that dumps of two
source trees can be compared without loading either tree.
"""
function dump_state(directory, sim, reports; pressure=nothing)
    mkpath(directory)
    index = String[]
    function put(name, array)
        a = Float64.(collect(array))
        open(joinpath(directory, name * ".f64"), "w") do io
            write(io, htol.(vec(a)))
        end
        push!(index, name * " " * join(size(a), "x"))
    end
    for f in _STATE_FIELDS
        put(String(f), getfield(sim.state, f))
    end
    pc = sim.work.predictor_corrector
    put("psi_p", pc.psi_p)
    put("psi_q", pc.psi_q)
    pressure === nothing || put("pressure", pressure)
    put("time", [sim.controller.t, sim.controller.steps, sim.controller.rejections])
    if !isempty(reports)
        names = _report_names(reports[1])
        lnames, _ = _ledger_scalars(reports[1])
        table = reduce(hcat, [vcat(_report_scalars(r), _ledger_scalars(r)[2]) for r in reports])
        put("reports", permutedims(table))
        write(joinpath(directory, "report_columns.txt"), join(vcat(names, "ledger." .* lnames), "\n"))
    end
    write(joinpath(directory, "index.txt"), join(index, "\n"))
    return directory
end

function _read_dump(directory)
    arrays = Dict{String,Array{Float64}}()
    for line in eachline(joinpath(directory, "index.txt"))
        name, shape = split(line)
        dims = Tuple(parse.(Int, split(shape, "x")))
        data = ltoh.(reinterpret(Float64, read(joinpath(directory, name * ".f64"))))
        arrays[name] = reshape(collect(data), dims)
    end
    return arrays
end

"""
    compare_dumps(a, b) -> Vector{NamedTuple}

For every array in both dumps: `bitwise` (identical bit patterns, so `-0.0`
and `0.0` differ and equal `NaN` payloads agree), the largest absolute
difference and the largest difference relative to the largest magnitude.
"""
function compare_dumps(dir_a, dir_b)
    A, B = _read_dump(dir_a), _read_dump(dir_b)
    rows = NamedTuple[]
    for name in sort(collect(intersect(keys(A), keys(B))))
        a, b = A[name], B[name]
        if size(a) != size(b)
            push!(rows, (field=name, bitwise=false, max_abs=NaN, max_rel=NaN, note="shape $(size(a)) vs $(size(b))"))
            continue
        end
        bitwise = reinterpret(UInt64, vec(a)) == reinterpret(UInt64, vec(b))
        diff = maximum(abs.(a .- b); init=0.0)
        scale = max(maximum(abs, a; init=0.0), maximum(abs, b; init=0.0))
        push!(rows, (field=name, bitwise=bitwise, max_abs=diff, max_rel=scale > 0 ? diff / scale : diff, note=""))
    end
    for name in symdiff(keys(A), keys(B))
        push!(rows, (field=name, bitwise=false, max_abs=NaN, max_rel=NaN, note="missing in one dump"))
    end
    return rows
end

end # module PerformanceHarness
