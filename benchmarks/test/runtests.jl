# Tests of the shared benchmark utilities, the exact and manufactured
# references, and the six benchmark definitions. From the repository root:
#
#   julia --project=benchmarks benchmarks/test/runtests.jl
#
# or, from benchmarks/:
#
#   julia --project=. test/runtests.jl
#
# Including a benchmark script defines its module without running a study.

include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))
using .BenchmarkUtilities

"""Benchmark directories and the module each `run.jl` defines."""
const BENCHMARK_SCRIPTS = (
    "homogeneous_expansion" => :HomogeneousExpansionBenchmark,
    "twisted_expansion" => :TwistedExpansionBenchmark,
    "kolmogorov_flow" => :KolmogorovFlowBenchmark,
    "lid_driven_cavity" => :LidDrivenCavityBenchmark,
    "open_cavity" => :OpenCavityBenchmark,
    "channel_obstruction" => :ChannelObstructionBenchmark,
)

for (directory, _) in BENCHMARK_SCRIPTS
    include(joinpath(@__DIR__, "..", directory, "run.jl"))
end

include(joinpath(@__DIR__, "architecture_tests.jl"))
include(joinpath(@__DIR__, "infrastructure_tests.jl"))
include(joinpath(@__DIR__, "homogeneous_expansion_tests.jl"))
include(joinpath(@__DIR__, "twisted_expansion_tests.jl"))
include(joinpath(@__DIR__, "kolmogorov_flow_tests.jl"))
include(joinpath(@__DIR__, "lid_driven_cavity_tests.jl"))
include(joinpath(@__DIR__, "open_cavity_tests.jl"))
include(joinpath(@__DIR__, "channel_obstruction_tests.jl"))
