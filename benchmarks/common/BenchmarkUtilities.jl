"""
    BenchmarkUtilities

Shared infrastructure of the benchmarks of `StructurePreservingPredictorCorrector`:

- `Parameters.jl`: named parameters, command-line overrides and run manifests;
- `Provenance.jl`: the code revision and the environment of a run;
- `Quadrature.jl`: Gauss-Legendre cell and face averages;
- `InitialConditions.jl`: compact phase profiles, signed distances and exact
  face-mean velocities;
- `Diagnostics.jl`: integrals, norms, energies, structural checks, shape
  metrics and the time-series row of the cavities;
- `Output.jl`: CSV tables and binary field snapshots;
- `Runner.jl`: the time-step controller, the balance ledgers, fixed-step runs
  and the builder of x-periodic channel simulations;
- `Checkpoint.jl`: exact checkpoints and continuation;
- `SemidiscreteReference.jl`: independent temporal integration of the
  semi-discrete system, for fixed-grid temporal studies.

This module contains no benchmark definition, reference solution or driver.
Each benchmark directory defines its own module in `run.jl`, which loads this
one with

    isdefined(@__MODULE__, :BenchmarkUtilities) ||
        include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))

so that the benchmarks loaded in one session share a single copy.
"""
module BenchmarkUtilities

using LinearAlgebra
using Printf
using SparseArrays
using SHA
using TOML

using EulerianFSI
using EulerianFSI.ClassifiedBoundaryOperators
using EulerianFSI.LogStructureTensor
using EulerianFSI.StructureTensor: structure_tensor_diagnostics
using EulerianFSI.GrowthModels: growth_source!, growth_source_derivatives!

include("Provenance.jl")
include("Parameters.jl")
include("Quadrature.jl")
include("InitialConditions.jl")
include("Output.jl")
include("Runner.jl")            # defines Simulation, used in signatures below
include("Diagnostics.jl")
include("Checkpoint.jl")
include("SemidiscreteReference.jl")

end # module BenchmarkUtilities
