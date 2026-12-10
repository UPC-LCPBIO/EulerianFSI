using Test
using TOML
using EulerianFSI

# Layout of the benchmark directory: each benchmark script loads the shared
# utilities and none of the other benchmarks, the utilities load no
# benchmark, the environment uses the local package, input and output paths
# do not depend on the working directory, and the command-line helpers keep
# the original option names.

_isolated_module(name::Symbol) = Core.eval(Main, Expr(:module, true, name, Expr(:block)))
_modules_in(m::Module) = Set(n for n in names(m; all=true) if isdefined(m, n) && getfield(m, n) isa Module && getfield(m, n) !== m)

# The utilities alone, and each script alone, included into fresh modules (at
# top level, so that the tests below run in a world that sees their bindings).
const _ISOLATED_UTILITIES = _isolated_module(:_IsolatedBenchmarkUtilities)
Base.include(_ISOLATED_UTILITIES, joinpath(BenchmarkUtilities.benchmarks_root(), "common", "BenchmarkUtilities.jl"))
const _ISOLATED_SCRIPTS = Dict{String,Module}()
for (directory, _) in BENCHMARK_SCRIPTS
    _ISOLATED_SCRIPTS[directory] = _isolated_module(Symbol("_Isolated_", directory))
    Base.include(_ISOLATED_SCRIPTS[directory], joinpath(BenchmarkUtilities.benchmarks_root(), directory, "run.jl"))
end

@testset "Benchmark architecture: isolation of the benchmarks" begin
    # The shared utilities define no benchmark.
    @test _modules_in(_ISOLATED_UTILITIES) == Set([:BenchmarkUtilities])
    for (directory, name) in BENCHMARK_SCRIPTS
        path = joinpath(BenchmarkUtilities.benchmarks_root(), directory, "run.jl")
        # A script included alone defines the utilities and its own module only.
        isolated = _ISOLATED_SCRIPTS[directory]
        @test _modules_in(isolated) == Set([:BenchmarkUtilities, name])
        @test isdefined(getfield(isolated, name), :main)
        # It runs a study only when executed as a script.
        @test occursin("\nif abspath(PROGRAM_FILE) == @__FILE__\n", read(path, String))
        # Included after the utilities, it shares them instead of loading a copy.
        benchmark = getfield(Main, name)
        @test getfield(benchmark, :BenchmarkUtilities) === BenchmarkUtilities
        @test benchmark.advance! === BenchmarkUtilities.advance!
    end
    # The twisted expansion loads the exact solution of the homogeneous
    # expansion (its uniform-phase part), not that benchmark.
    twisted = _ISOLATED_SCRIPTS["twisted_expansion"].TwistedExpansionBenchmark
    @test isdefined(twisted, :homogeneous_expansion_reference)
    @test !isdefined(twisted, :build_homogeneous_expansion)
    @test !isdefined(twisted, :homogeneous_expansion_parameters)
    # The open cavity shares the cavity diagnostics through the utilities, not
    # through the lid-driven cavity.
    open = _ISOLATED_SCRIPTS["open_cavity"].OpenCavityBenchmark
    @test isdefined(open, :cavity_series_row) && !isdefined(open, :build_lid_driven_cavity)
end

@testset "Benchmark architecture: environment and paths" begin
    root = BenchmarkUtilities.repository_root()
    benchmarks = BenchmarkUtilities.benchmarks_root()
    @test samefile(benchmarks, joinpath(root, "benchmarks"))
    @test isfile(joinpath(root, "src", "EulerianFSI.jl"))
    # The benchmark environment uses the package of this repository.
    @test samefile(pathof(EulerianFSI), joinpath(root, "src", "EulerianFSI.jl"))
    project = TOML.parsefile(joinpath(benchmarks, "Project.toml"))
    @test project["sources"]["EulerianFSI"]["path"] == ".."
    manifest = TOML.parsefile(joinpath(benchmarks, "Manifest.toml"))
    @test only(manifest["deps"]["EulerianFSI"])["path"] == ".."
    # Provenance finds both environments.
    record = BenchmarkUtilities.provenance_record()
    @test all(!=("missing"), values(record["sha256"]))
    @test record["sha256"]["benchmark_manifest"] == BenchmarkUtilities.file_sha256(joinpath(benchmarks, "Manifest.toml"))
    @test record["git_commit"] != "unavailable"
    # Input paths are found from the working directory or from the repository root.
    mktempdir() do directory
        cd(directory) do
            @test samefile(BenchmarkUtilities.input_path(joinpath("benchmarks", "Project.toml")),
                           joinpath(benchmarks, "Project.toml"))
            write("local.toml", "x = 1\n")
            @test samefile(BenchmarkUtilities.input_path("local.toml"), joinpath(directory, "local.toml"))
            @test isabspath(BenchmarkUtilities.input_path("local.toml"))
            @test_throws ArgumentError BenchmarkUtilities.input_path(joinpath("no", "such", "checkpoint.toml"))
        end
    end
end

@testset "Benchmark architecture: command-line options" begin
    U = BenchmarkUtilities
    @test U.option_value(["--N=8", "--mode=time"], "mode", "smoke") == "time"
    @test U.option_value(["--N=8"], "mode", "smoke") == "smoke"
    # --mode is an alias of the original selectors --variant and --study, which keep working.
    @test U.rename_option(["--mode=time", "--N=8"], "mode" => "variant") == ["--variant=time", "--N=8"]
    @test U.rename_option(["--variant=time", "--N=8"], "mode" => "variant") == ["--variant=time", "--N=8"]
    @test U.rename_option(["--study=stiff"], "mode" => "study") == ["--study=stiff"]
    @test_throws ArgumentError U.rename_option(["--mode=time", "--variant=space"], "mode" => "variant")
    # A study that sets an option itself says so.
    note = mktemp() do path, io
        redirect_stdout(() -> U.note_fixed_options(["--N=64", "--Re=10"], "smoke", ("N", "T")), io)
        flush(io)
        read(path, String)
    end
    @test occursin("--N is not used", note)
    @test !occursin("--T", note) && !occursin("Re", note)
end
