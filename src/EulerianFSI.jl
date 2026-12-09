"""
    EulerianFSI

One-domain Eulerian fluid--structure interaction solver with optional growth,
resource transport, diffuse-interface mechanics, and viscoelastic structural
response.

The package is organized in three layers:

- finite-difference infrastructure (`MeshGeneration`, `BoundaryConditions`,
  `Operators`, `Projection`, `OpenChannelOperators` and
  `ClassifiedBoundaryOperators`);
- transport and constitutive models for momentum, resource, interface, growth,
  and structural mechanics;
- `TimeIntegrationIMEX`, which coordinates the coupled one-velocity model.

The formulation uses a single material velocity and a single volumetric
constraint. Growth enters through a scalar source `G` and a growth tensor `K_g`;
there is no auxiliary growth potential or secondary expansion velocity.
"""
module EulerianFSI

# ==============================================================================
# NUMERICAL INFRASTRUCTURE
# ==============================================================================

include("BoundaryConditions.jl")
include("MeshGeneration.jl")
include("Operators.jl")
include("Projection.jl")
include("OpenChannelOperators.jl")
include("ClassifiedBoundaryOperators.jl")

# ==============================================================================
# TRANSPORT AND GEOMETRY
# ==============================================================================

include("MomentumTransport.jl")
include("ResourceTransport.jl")
include("InterfaceInitialization.jl")
include("InterfaceRegularization.jl")
include("InterfaceTransport.jl")
include("PhaseFieldMethods.jl")
include("Capillarity.jl")

# ==============================================================================
# STRUCTURE, GROWTH, AND MATERIAL CLOSURES
# ==============================================================================

include("StructuralConstitutive.jl")
include("StructureTensor.jl")
include("LogStructureTensor.jl")
include("GrowthModels.jl")
include("TransportConstitutive.jl")

# ==============================================================================
# COUPLED TIME INTEGRATION
# ==============================================================================

include("TimeIntegrationIMEX.jl")

using .BoundaryConditions
using .MeshGeneration
using .Operators
using .Projection
using .OpenChannelOperators
using .ClassifiedBoundaryOperators
using .MomentumTransport
using .ResourceTransport
using .InterfaceInitialization
using .InterfaceRegularization
using .InterfaceTransport
using .PhaseFieldMethods
using .Capillarity
using .StructuralConstitutive
using .StructureTensor
using .LogStructureTensor
using .GrowthModels
using .TransportConstitutive
using .TimeIntegrationIMEX

# Module namespaces remain public so advanced users can work explicitly within
# each numerical or constitutive layer.
export BoundaryConditions,
       MeshGeneration,
       Operators,
       Projection,
       OpenChannelOperators,
       ClassifiedBoundaryOperators,
       MomentumTransport,
       ResourceTransport,
       InterfaceInitialization,
       InterfaceRegularization,
       InterfaceTransport,
       PhaseFieldMethods,
       Capillarity,
       StructuralConstitutive,
       StructureTensor,
       LogStructureTensor,
       GrowthModels,
       TransportConstitutive,
       TimeIntegrationIMEX

# Curated top-level API for ordinary solver construction. Low-level finite-
# difference routines remain available through their module namespaces.
export Periodic,
       Dirichlet,
       Neumann,
       MixedBoundary,
       AdvectiveOutflow,
       BoundaryConditionSetup,
       MACGrid,
       MeshMetrics,
       generate_grid,
       build_mesh_metrics,
       NoGrowth,
       ConstantIntrinsicGrowth,
       SaturatingResourceGrowth,
       IsotropicGrowthTensor,
       DirectionalGrowthTensor,
       NoViscosity,
       ConstantViscosity,
       HarmonicPhaseViscosity,
       NoDiffusion,
       ConstantDiffusivity,
       HarmonicPhaseDiffusivity,
       NoResourceConsumption,
       SaturatingResourceConsumption,
       NoBodyForce,
       ConstantBodyForce,
       KolmogorovBodyForce,
       NoRelaxation,
       MaxwellRelaxation,
       NoElasticStress,
       LinearInternalTensorStress,
       NoCapillarity,
       DiffuseAreaCapillarity,
       NoInterfaceFlux,
       ConservativeDiffuseInterfaceFlux,
       AbstractPhaseFieldMethod,
       LegacySplitPhaseFieldMethod,
       NoPhaseFieldRegularization,
       CurrentCDIPhaseField,
       JainACDIPhaseField,
       PirozzoliUWCDIPhaseField,
       phase_field_rhs,
       uwcdi_directional_rhs,
       uwcdi_strang_step,
       phase_field_label,
       jain_equilibrium_initialization_epsilon,
       NoStructureExtension,
       IdentityOutsideStructure,
       GeometricStructureExtension,
       FSIState,
       FSIBoundaryConditions,
       FSIModels,
       LinearSolverOptions,
       FourStageIMEXFractionalStep,
       StructurePreservingSSPIMEX2,
       InadmissibleTimeStep,
       IMEXNumerics,
       IMEXContext,
       IMEXWorkspace,
       StepReport,
       StructurePreservingStepReport,
       build_imex_context,
       allocate_imex_workspace,
       make_velocity_compatible!,
       integrate_step!,
       integrate_step_admissible!,
       transport_cfl_number,
       reset_pressure_history!,
       PredictorCorrectorBoundaryData,
       OpenChannelBoundaryData,
       open_channel_boundary_conditions,
       ClassifiedDomainBoundaryData,
       ClosedDomainBoundaryData,
       closed_domain_boundary_conditions,
       BoundaryOpening,
       BoundaryInlet,
       PartiallyOpenBoundaryData,
       partially_open_boundary_conditions,
       StructurePreservingPredictorCorrector,
       PredictorCorrectorStepReport,
       diagnostic_pressure,
       predictor_corrector_tendencies,
       predictor_corrector_cache,
       restore_predictor_corrector_cache!

end # module EulerianFSI
