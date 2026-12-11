# Case parameters: typed defaults, command-line overrides and the versioned
# run manifest.

export configure_blas_threads!
export CaseParameters, parameter, apply_overrides!, parameters_dict, write_run_manifest, parameter_hash,
       option_value, rename_option, note_fixed_options
export SOLVER_OPTION_NAMES, solver_option_parameters, solver_options, solver_scheme_keywords, phase_viscosity_model

"""
    CaseParameters(case, version, defaults::Vector{Pair{String,Any}})

Named parameters of a benchmark case. `case` names the configuration,
`version` the version of its definition (initial and boundary data, reference
and parameter meanings); both are recorded in every manifest and checkpoint.
The type of each default fixes the type of its overrides.
"""
struct CaseParameters
    case::String
    version::Int
    names::Vector{String}
    values::Dict{String,Any}
end

function CaseParameters(case::AbstractString, version::Integer, defaults::Vector{<:Pair})
    names = String[first(p) for p in defaults]
    allunique(names) || throw(ArgumentError("Duplicate parameter names in $case."))
    values = Dict{String,Any}(String(first(p)) => last(p) for p in defaults)
    for (name, value) in values
        value isa Union{Bool,Integer,AbstractFloat,AbstractString,Symbol,Vector{Float64}} || throw(ArgumentError(
            "Parameter $name has the unsupported type $(typeof(value))."
        ))
    end
    return CaseParameters(String(case), Int(version), names, values)
end

parameter(p::CaseParameters, name::AbstractString) = haskey(p.values, name) ? p.values[name] :
    throw(ArgumentError("Unknown parameter $name of case $(p.case)."))
Base.getindex(p::CaseParameters, name::AbstractString) = parameter(p, name)

function Base.setindex!(p::CaseParameters, value, name::AbstractString)
    haskey(p.values, name) || throw(ArgumentError("Unknown parameter $name of case $(p.case)."))
    p.values[name] = _convert_parameter(p.values[name], value, name)
    return p
end

_convert_parameter(::Bool, value::Bool, ::AbstractString) = value
_convert_parameter(::Integer, value::Integer, ::AbstractString) = Int(value)
_convert_parameter(::AbstractFloat, value::Real, ::AbstractString) = Float64(value)
_convert_parameter(::AbstractString, value::AbstractString, ::AbstractString) = String(value)
_convert_parameter(::Symbol, value::Union{Symbol,AbstractString}, ::AbstractString) = Symbol(value)
_convert_parameter(::Vector{Float64}, value::AbstractVector{<:Real}, ::AbstractString) = Float64.(value)
_convert_parameter(default, value, name::AbstractString) = throw(ArgumentError(
    "Parameter $name expects a value of type $(typeof(default)); received $(repr(value))."
))

function _parse_parameter(default, text::AbstractString, name::AbstractString)
    default isa Bool && return parse(Bool, text)
    default isa Integer && return parse(Int, text)
    default isa AbstractFloat && return _parse_real(text)
    default isa Symbol && return Symbol(text)
    default isa Vector{Float64} && return isempty(text) ? Float64[] : [_parse_real(strip(s)) for s in split(text, ",")]
    return String(text)
end

"""Parse a real number, also as a fraction `a/b` (e.g. `10/7`)."""
function _parse_real(text::AbstractString)
    parts = split(text, "/")
    length(parts) == 1 && return parse(Float64, text)
    length(parts) == 2 && return parse(Float64, parts[1]) / parse(Float64, parts[2])
    throw(ArgumentError("Cannot parse $text as a real number."))
end

"""
    apply_overrides!(parameters, args) -> parameters

Apply command-line arguments of the form `--name=value`; a dash in `name` is
read as an underscore. Unknown names and malformed values raise an
`ArgumentError`. Vectors are written as comma-separated lists and reals may be
written as fractions (`--Ca=10/7`).
"""
function apply_overrides!(p::CaseParameters, args)
    for arg in args
        startswith(arg, "--") && occursin("=", arg) || throw(ArgumentError(
            "Options take the form --name=value: $arg"
        ))
        key, text = split(arg[3:end], "=", limit=2)
        name = replace(key, "-" => "_")
        haskey(p.values, name) || throw(ArgumentError(
            "Unknown option --$key for case $(p.case). Known options: " * join(sort(p.names), ", ")
        ))
        p.values[name] = _parse_parameter(p.values[name], text, name)
    end
    return p
end

"""
    configure_blas_threads!(args) -> Vector{String}

Driver option `--blas_threads=n` (or `--blas-threads=n`, `n >= 1`): sets the
number of BLAS threads of the run and returns `args` without it. It is not a
case parameter and does not enter the parameter hash. Without the option the
BLAS library default is kept. In every case the number in use is recorded in
the provenance of the manifest.

The sparse factorizations use BLAS kernels whose sums depend on the number
of threads: one BLAS thread gives results independent of the machine's
default, more threads change the rounding. Julia threads are set when Julia
is started (`julia -t n`).
"""
function configure_blas_threads!(args)
    remaining = String[]
    for a in args
        m = match(r"^--blas[_-]threads=(.*)$", a)
        if m === nothing
            push!(remaining, a)
            continue
        end
        n = tryparse(Int, m.captures[1])
        (n !== nothing && n >= 1) || throw(ArgumentError("--blas_threads must be a positive integer: $a"))
        LinearAlgebra.BLAS.set_num_threads(n)
    end
    return remaining
end

"""
    option_value(args, name, default) -> String

The value of the first command-line option `--name=value` in `args`, or
`default`. Used for the options that select a study (`--mode`) or name an
input file (`--checkpoint`), which are read before the parameter overrides.
"""
function option_value(args, name::AbstractString, default)
    for a in args
        startswith(a, "--$name=") && return String(split(a, "=", limit=2)[2])
    end
    return default
end

"""
    rename_option(args, alias => name) -> Vector{String}

`args` with every `--alias=value` written as `--name=value`. The benchmarks
use it to accept `--mode` as the common study selector where the original
option has another name (`--variant`, `--study`), which is kept. Giving both
spellings is an error.
"""
function rename_option(args, rename::Pair{<:AbstractString,<:AbstractString})
    alias, name = rename
    if any(a -> startswith(a, "--$alias="), args) && any(a -> startswith(a, "--$name="), args)
        throw(ArgumentError("--$alias is an alias of --$name; give only one of them."))
    end
    return [startswith(a, "--$alias=") ? "--$name=" * split(a, "=", limit=2)[2] : String(a) for a in args]
end

"""
    note_fixed_options(args, mode, fixed; hint="")

Print a note for each option of `fixed` (a list of parameter names) given in
`args` that the study `mode` sets itself, so that the command-line value is
not used. Nothing is changed.
"""
function note_fixed_options(args, mode::AbstractString, fixed; hint::AbstractString="")
    for name in fixed
        if any(a -> startswith(replace(a, "-" => "_"), "__$name="), args)
            println("Note: the $mode study sets $name itself, so --$name is not used.", isempty(hint) ? "" : " $hint")
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Solver options
# ------------------------------------------------------------------------------

"""
Names of the solver options: case parameters that select how the discrete
equations are solved, not which equations. They are set like any parameter
(`--closed_saddle_solver=pinned`), but they do not enter the parameter hash,
so a checkpoint can be continued with other solver options, and the manifest
records them in its provenance (`provenance.solver_options`) instead of its
parameters.

- `factorization_reuse`: `full` (default), `numeric` or `none`, the reuse of
  sparse factorizations by the scheme (`none` is the original path, a fresh
  factorization per solve; all three give bitwise-equal results).
- `closed_saddle_solver`: `bordered` (default) or `pinned`, the solution of the
  saddle-point systems of a domain without pressure faces (`pinned` agrees
  with `bordered` up to rounding).
- `equal_viscosity` (cases with two phase viscosities): `harmonic` (default)
  evaluates the harmonic interpolation even when the two phase viscosities
  are equal; `constant` uses the constant viscosity in that case. The
  coefficients agree up to rounding; the trajectories differ at the level
  of rounding, not bitwise (see `performance/CAMPAIGN_LOG.md`).
"""
const SOLVER_OPTION_NAMES = ("factorization_reuse", "closed_saddle_solver", "equal_viscosity")

const _SOLVER_OPTION_VALUES = Dict(
    "factorization_reuse" => (:full, :numeric, :none),
    "closed_saddle_solver" => (:bordered, :pinned),
    "equal_viscosity" => (:harmonic, :constant),
)

"""
    solver_option_parameters(; equal_viscosity=false) -> Vector{Pair}

The default solver options, to be appended to the parameters of a case;
`equal_viscosity = true` adds the option of the cases with two phase
viscosities.
"""
function solver_option_parameters(; equal_viscosity::Bool = false)
    entries = Pair{String,Any}["factorization_reuse" => :full, "closed_saddle_solver" => :bordered]
    equal_viscosity && push!(entries, "equal_viscosity" => :harmonic)
    return entries
end

function _solver_option(p::CaseParameters, name::AbstractString)
    haskey(p.values, name) || return first(_SOLVER_OPTION_VALUES[name])
    value = Symbol(p.values[name])
    value in _SOLVER_OPTION_VALUES[name] || throw(ArgumentError(
        "--$name must be one of $(join(_SOLVER_OPTION_VALUES[name], ", ")); got $value."
    ))
    return value
end

"""The solver options of `p` (defaults for those it does not define), as strings."""
solver_options(p::CaseParameters) =
    Dict{String,Any}(name => String(_solver_option(p, name)) for name in SOLVER_OPTION_NAMES)

"""Keywords of `StructurePreservingPredictorCorrector` selected by the solver options of `p`."""
solver_scheme_keywords(p::CaseParameters) = (factorization_reuse = _solver_option(p, "factorization_reuse"),
                                             closed_saddle_solver = _solver_option(p, "closed_saddle_solver"))

"""
    phase_viscosity_model(p, fluid_value, structure_value)

`HarmonicPhaseViscosity(fluid_value, structure_value)`, or
`ConstantViscosity(fluid_value)` when the two values are equal and the
solver option `equal_viscosity` is `constant`.
"""
function phase_viscosity_model(p::CaseParameters, fluid_value::Real, structure_value::Real)
    if _solver_option(p, "equal_viscosity") === :constant && fluid_value == structure_value
        return ConstantViscosity(fluid_value)
    end
    return HarmonicPhaseViscosity(fluid_value, structure_value)
end

_is_solver_option(name::AbstractString) = name in SOLVER_OPTION_NAMES

"""Parameters as a `Dict` with TOML-compatible values (symbols as strings), without the solver options."""
function parameters_dict(p::CaseParameters)
    d = Dict{String,Any}()
    for name in p.names
        _is_solver_option(name) && continue
        v = p.values[name]
        d[name] = v isa Symbol ? String(v) : v
    end
    return d
end

"""
SHA-256 of the case, its version and its parameters, independent of their
order. The solver options (`SOLVER_OPTION_NAMES`) are not part of it.
"""
function parameter_hash(p::CaseParameters)
    io = IOBuffer()
    print(io, p.case, "\n", p.version, "\n")
    for name in sort(p.names)
        _is_solver_option(name) && continue
        v = p.values[name]
        print(io, name, "=", v isa AbstractFloat ? repr(Float64(v)) : repr(v), "\n")
    end
    return bytes2hex(sha256(take!(io)))
end

"""
    write_run_manifest(path, parameters; extra=Dict()) -> path

Write the run manifest: case, version, parameter hash, parameters, provenance
(with the solver options) and any extra entries (e.g. reference provenance or
derived quantities).
"""
function write_run_manifest(path::AbstractString, p::CaseParameters; extra::AbstractDict=Dict{String,Any}())
    provenance = provenance_record()
    provenance["solver_options"] = solver_options(p)
    manifest = Dict{String,Any}(
        "case" => p.case,
        "case_version" => p.version,
        "parameter_hash" => parameter_hash(p),
        "parameters" => parameters_dict(p),
        "provenance" => provenance,
    )
    for (k, v) in extra
        manifest[String(k)] = v
    end
    mkpath(dirname(path))
    open(io -> TOML.print(io, manifest; sorted=true), path, "w")
    return path
end
