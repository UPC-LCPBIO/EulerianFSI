# Tests of the growth benchmark infrastructure and references. Run with
#
#   julia --project=scripts/benchmarks/growth scripts/benchmarks/growth/test/runtests.jl
#
# from the repository root.

include(joinpath(@__DIR__, "..", "src", "GrowthBenchmarks.jl"))
using .GrowthBenchmarks

include(joinpath(@__DIR__, "infrastructure_tests.jl"))
include(joinpath(@__DIR__, "homogeneous_expansion_tests.jl"))
include(joinpath(@__DIR__, "twisted_expansion_tests.jl"))
include(joinpath(@__DIR__, "kolmogorov_strip_tests.jl"))
include(joinpath(@__DIR__, "lid_driven_cavity_tests.jl"))
include(joinpath(@__DIR__, "open_cavity_tests.jl"))
include(joinpath(@__DIR__, "channel_obstruction_tests.jl"))
