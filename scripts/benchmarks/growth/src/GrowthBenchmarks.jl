"""
    GrowthBenchmarks

Shared infrastructure for the growth benchmarks of
`StructurePreservingPredictorCorrector`: case parameters and run manifests,
provenance, quadrature, initial conditions, diagnostics, output tables,
checkpoints and the time-step controller.

Independent reference solutions live in `references/` and are included by
the drivers that need them. They implement continuous formulas and scalar
integrators only; they never call the spatial operators of the solver.

The module is loaded with `include` from the drivers and from the tests in
this directory, under the environment `scripts/benchmarks/growth`.
"""
module GrowthBenchmarks

using LinearAlgebra
using Printf
using SparseArrays
using SHA
using ForwardDiff
using TOML

using EulerianFSI
using EulerianFSI.OpenChannelOperators
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.LogStructureTensor
using EulerianFSI.StructureTensor: structure_tensor_diagnostics
using EulerianFSI.GrowthModels: growth_source!, growth_source_derivatives!
using EulerianFSI.TransportConstitutive: AbstractBodyForce, resource_sink!
import EulerianFSI.TransportConstitutive: body_force!

include("Provenance.jl")
include("Parameters.jl")
include("Quadrature.jl")
include("InitialConditions.jl")
include("Diagnostics.jl")
include("Output.jl")
include("Runner.jl")
include("Checkpoint.jl")
include("SemidiscreteReference.jl")
include("references/HomogeneousExpansion.jl")
include("cases/HomogeneousExpansionCase.jl")
include("references/TwistedExpansion.jl")
include("ManufacturedForcing.jl")
include("cases/TwistedExpansionCase.jl")
include("cases/KolmogorovStripCase.jl")
include("cases/LidDrivenCavityCase.jl")
include("cases/OpenCavityCase.jl")
include("cases/ChannelObstructionCase.jl")

end # module GrowthBenchmarks
