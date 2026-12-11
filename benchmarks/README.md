# Benchmarks

This directory holds the benchmarks of `StructurePreservingPredictorCorrector`:
one directory per benchmark, each with a single script `run.jl` that defines
the case and runs its studies, a small set of shared utilities, a test suite,
and the earlier simulation drivers of the repository (`legacy/`). The solver
itself is the package in `../src`; nothing here is part of it.

- [Layout](#layout)
- [Which benchmark for which question](#which-benchmark-for-which-question)
- [Environment](#environment)
- [Running a benchmark](#running-a-benchmark)
- [Studies](#studies)
- [Changing parameters](#changing-parameters)
- [Results](#results)
- [Checkpoints and continuation](#checkpoints-and-continuation)
- [Adding a benchmark](#adding-a-benchmark)
- [Tests](#tests)
- [Legacy drivers](#legacy-drivers)
- [Former locations](#former-locations)

## Layout

```text
benchmarks/
├── Project.toml, Manifest.toml   benchmark environment (uses the package in ..)
├── common/                       utilities shared by the benchmarks
│   ├── BenchmarkUtilities.jl     entry point: the module BenchmarkUtilities
│   ├── Parameters.jl             named parameters, overrides, manifests, option helpers
│   ├── Runner.jl                 simulation record, step controller, ledgers, fixed-step runs
│   ├── Diagnostics.jl            energies, shape, structure-tensor and cavity diagnostics
│   ├── Output.jl                 CSV tables and binary field snapshots
│   ├── Checkpoint.jl             exact checkpoints
│   ├── Quadrature.jl             Gauss-Legendre cell and face means
│   ├── InitialConditions.jl      diffuse indicators, signed distances, stream functions
│   ├── SemidiscreteReference.jl  RK4 reference of the semi-discrete equations
│   └── Provenance.jl             git revision, environment checksums, input paths
├── homogeneous_expansion/        run.jl, reference.jl (exact solution)
├── twisted_expansion/            run.jl, reference.jl, manufactured_forcing.jl
├── kolmogorov_flow/              run.jl
├── lid_driven_cavity/            run.jl
├── open_cavity/                  run.jl
├── channel_obstruction/          run.jl
├── performance/                  profiling, A/B comparison and thread studies of the solver
├── test/                         test suite of this directory
└── legacy/                       earlier drivers, run in the root environment
```

Dependencies point one way: a benchmark script loads `common/` and the
package; `common/` loads only the package and standard libraries; the package
loads nothing from here. A benchmark never loads another benchmark. The only
shared file between two benchmarks is an exact solution:
`twisted_expansion/reference.jl` includes
`homogeneous_expansion/reference.jl`, the uniform-phase expansion it is built
on, and nothing else of that benchmark. The exact and manufactured solutions
are computed from closed forms and scalar ODEs and never call the solver they
verify.

Each `run.jl` defines a module (`HomogeneousExpansionBenchmark`,
`TwistedExpansionBenchmark`, `KolmogorovFlowBenchmark`,
`LidDrivenCavityBenchmark`, `OpenCavityBenchmark`,
`ChannelObstructionBenchmark`) and runs a study only when it is executed as
a script. Including it, from the REPL or a test, only defines the module.

## Which benchmark for which question

| Question | Benchmark | Study |
|:---------|:----------|:------|
| How close is the scheme to the exact solution of a homogeneous growth-driven expansion, in time and in space? | `homogeneous_expansion` | `smoke`, `time`, `space` |
| Does the nutrient transport stay positive and stable when diffusion is stiff (`theta > 1/2`)? | `homogeneous_expansion` | `stiff`, `diffusion` |
| Is a fully two-dimensional growing motion (shear, rotation, graded indicator, volume source) second order in time? | `twisted_expansion` | `time` (`--phase=uniform` or `graded`) |
| How does a growing or elastic body respond to a developed forced flow on an open strip? | `kolmogorov_flow` | `precursor`, then `continue` |
| How does an elastic disk move in a closed lid-driven cavity, and is the closed-domain scheme second order in time? | `lid_driven_cavity` | `run` (impulsive lid), `temporal` (smooth lid) |
| Does the volume produced by growth leave a partially open domain through its opening, and do the balances close? | `open_cavity` | `run`, `temporal` |
| How does growth narrow a channel driven by a pressure drop or by a prescribed inflow? | `channel_obstruction` | `run`, `continue` |

## Environment

The benchmark environment adds ForwardDiff (for the manufactured solution),
SHA, TOML and Test to the package. `Project.toml` takes the package from the
repository itself (`[sources] EulerianFSI = {path = ".."}`), so the
benchmarks always run the solver of the checkout they belong to. The root
`Project.toml` and `Manifest.toml` are not involved. Once, from the
repository root:

```bash
julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
```

## Running a benchmark

From the repository root:

```bash
julia --project=benchmarks benchmarks/open_cavity/run.jl
julia --project=benchmarks benchmarks/open_cavity/run.jl --mode=run --N=64 --T=2
```

or from `benchmarks/`:

```bash
julia --project=. open_cavity/run.jl --mode=run --N=128 --Re=100 --Ca=10
```

Results go to the same place in both cases: paths are resolved from the
location of the scripts, not from the working directory.

There are two ways to change a run:

1. **Edit the script and run it.** The parameters are at the top of each
   `run.jl`, in the sections *1. Physical parameters* and *2. Numerical
   parameters*, one per line with a comment. Change a default there and run
   the script without options.
2. **Override on the command line.** Any parameter of those two sections can
   be given as `--name=value`, which changes it for that run only. Lists are
   comma-separated (`--grids=16,32`, `--output_times=0,0.5,1`), booleans are
   `true` or `false`, and `--output-directory` and `--output_directory` are
   the same option. An unknown name is an error that lists the known ones.

`--mode=<study>` selects the study in every benchmark. The homogeneous
expansion also accepts its original selector `--variant=<study>`, and the
twisted expansion `--study=<study>`; giving both spellings is an error.

Threads are chosen explicitly; nothing selects the number of processors of
the machine. Julia threads are set when Julia starts (`julia -t n`; the
manufactured data of the twisted expansion are sampled on them, with the same
result for any number). `--blas_threads=n` sets the BLAS threads of the
sparse factorizations; it is not a case parameter. Without it the BLAS
library default applies, which depends on the machine. One BLAS thread gives
results independent of the machine; more threads change the rounding of the
factorizations. Both numbers are recorded in the manifest. An absolute
`output_directory` places the outputs outside the repository.

Every benchmark has the same parameter names for the same things: `Re`, `Ca`,
`Pe` (Reynolds, Cauchy and Peclet numbers), `Da_g`, `K_G`, `Da_c`, `K_C`
(growth and consumption rates and their saturation constants),
`Lambda_mu`, `Lambda_D` (solid-to-fluid viscosity and diffusivity ratios),
`N` or `Ny` (cells), `width_cells` (interface width in cells),
`delta_normal` (phase-field normal regularization), `cfl_max`, `cfl_target`,
`dt_max`, `elastic_wave_factor` (step selection), `T` (final time),
`series_interval`, `output_times` or `output_interval`, and
`output_directory`.

Command examples for each benchmark, all small:

```bash
julia --project=benchmarks benchmarks/homogeneous_expansion/run.jl --mode=time --grids=8 --step_counts=8,16 --T=0.25
julia --project=benchmarks benchmarks/twisted_expansion/run.jl --phase=graded --mode=smoke --grids=16
julia --project=benchmarks benchmarks/kolmogorov_flow/run.jl --mode=smoke --N=16 --precursor_T=0.5 --continuation_T=0.2
julia --project=benchmarks benchmarks/lid_driven_cavity/run.jl --mode=run --N=16 --T=0.3 --output_times=0,0.3
julia --project=benchmarks benchmarks/open_cavity/run.jl --mode=run --configuration=faster --N=16 --T=0.6
julia --project=benchmarks benchmarks/channel_obstruction/run.jl --mode=run --drive=velocity --Ny=16 --T=0.1 --output_interval=0.05
```

## Studies

Without `--mode` each benchmark runs its `smoke` study, a small check of the
whole driver. Some studies set parameters themselves; the table says which.
In the homogeneous and twisted expansions a study only changes the defaults,
and command-line values still apply. In the other benchmarks the `smoke`
study fixes the values listed, and prints a note if one of them is given on
the command line.

| Benchmark | Study | What it runs | Sets itself |
|:----------|:------|:-------------|:------------|
| `homogeneous_expansion` | `smoke` | `N = 8, 16`, 64 steps to `T = 1`, against the exact solution | defaults of `grids`, `step_counts` |
| | `space` | `N = 16, 32, 64`, 1024 steps | defaults of `grids`, `step_counts` |
| | `time` | `N = 16`, 64 to 512 steps, against the semi-discrete reference | defaults of `grids`, `step_counts` |
| | `stiff` | `Pe = 1e-3`, `N = 16`, 32 to 256 steps | defaults of `Pe`, `grids`, `step_counts` |
| | `diffusion` | the nutrient alone (`phi = 1`, no growth, `u = 0`), `Pe = 1, 0.01`, to `diffusion_T` | defaults of `grids`, `step_counts`, `Pe_values` |
| `twisted_expansion` | `smoke` | `N = 16, 32`, 16 steps to `T = 0.05`, against the exact solution | defaults of `T`, `grids`, `step_counts` |
| | `time` | `N = 16`, 64 to 512 steps to `T = 1`, against the semi-discrete reference | defaults of `T`, `grids`, `step_counts`, `reference_substeps` |
| | `stiff` | `Pe = 1e-3`, `N = 16`, 16 steps to `T = 0.05` | defaults of `T`, `Pe`, `grids`, `step_counts` |
| `kolmogorov_flow` | `smoke` | the precursor and its checkpoint, then the three controls from it | `control` |
| | `precursor` | the precursor and its checkpoint only | |
| | `continue` | one control from `--checkpoint=path` | |
| | `laminar` | the laminar flow on `laminar_grids` to `laminar_T` | uses `laminar_grids` instead of `N`, which only names the output directory |
| `lid_driven_cavity` | `smoke` | the temporal study on 8 x 8 cells to 0.25, then both lids on 16 x 16 cells to 0.5 | `N`, `T`, `output_times`, `temporal_N`, `temporal_T`, `temporal_steps`, `reference_substeps` |
| | `run` | one configuration on `N x N` cells to `T` | |
| | `temporal` | the smooth lid, `temporal_steps` equal steps to `temporal_T`, against the semi-discrete reference | default of `configuration` (`smooth`) |
| `open_cavity` | `smoke` | the temporal study on 8 x 8 cells to 0.25 with the ramp 0.125, then the three configurations on 16 x 16 cells to 0.5 | `N`, `T`, `output_times`, `temporal_N`, `temporal_T`, `temporal_steps`, `reference_substeps`, and `lid_ramp_time` of the temporal part |
| | `run` | one configuration on `N x N` cells to `T` | |
| | `temporal` | `temporal_steps` equal steps to `temporal_T` against the semi-discrete reference, with the transport joins counted | |
| `channel_obstruction` | `smoke` | the three configurations on 64 x 16 cells to 0.5, then the empty channel on 128 x 32 cells to 0.25 | `configuration`, `Ny`, `T`, `output_interval` |
| | `run` | one configuration on `4 Ny x Ny` cells to `T` or a stop rule | |
| | `continue` | the same from `--checkpoint=path` | |

The default `T` of a `run` (8.2 for the lid-driven cavity, 2 for the open
cavity, 60 for the channel) is the full protocol of that benchmark, not a
quick check; pass a smaller `--T` to try a configuration.

## Changing parameters

Every `run.jl` reads from top to bottom in the same order:

| Section | Contains |
|:--------|:---------|
| Imports | the packages and the shared utilities |
| 1. Physical parameters | dimensionless numbers (`Re`, `Ca`, `Pe`, `Da_g`, `Da_c`, ...), material ratios, solid geometry (radius and centre, colony profile), forcing, boundary data values, configuration selectors |
| 2. Numerical parameters | resolution, interface width, phase-field regularization, Courant numbers, `dt_max`, final times, study grids and step counts, output intervals and directory |
| 3. Computational domain and mesh | the grid built from the resolution |
| 4. Initial conditions | indicator, velocity, nutrient and elastic tensor at `t = 0` |
| 5. Boundary conditions | walls, lid, openings and inlets, nutrient data |
| 6. Physical and constitutive models | viscosity, diffusivity, elastic stress, growth and consumption, body force |
| 7. Numerical method | the scheme and its phase-field method |
| 8. Time integration | step selection (or equal steps), stop rules, and the function that assembles the simulation |
| 9. Diagnostics and output | errors, time-series rows, snapshots |
| 10. Studies and command-line entry point | the studies and `main` |

A value that is a parameter (section 1 or 2) is changed there or on the
command line. A change of model is made in the function of its section: for
example, the growth law in `open_cavity_models` (section 6), the lid profile
in `open_cavity_lid_velocity` (section 5), or the initial indicator in
`open_cavity_initial_state` (section 4). The function that assembles a
simulation (`build_open_cavity`, `build_lid_driven_cavity`, ...) calls the
section functions in order and can be used from the REPL:

```julia
julia> include("benchmarks/open_cavity/run.jl")
julia> using .OpenCavityBenchmark, .BenchmarkUtilities
julia> p = open_cavity_parameters(); p["N"] = 16; p["configuration"] = "faster";
julia> sim, init = build_open_cavity(p);
julia> advance!(sim, 0.1)
```

The parameter names are part of the results: they are recorded in every
manifest and their hash identifies checkpoints. Adding a parameter, or
changing a default, gives a new hash; a checkpoint written before can then
be read only with the parameter check disabled (see below).

### Solver options

Three options select how the discrete equations are solved, not which
equations. They are given like parameters, on the command line of every
driver or in `p[...]`, but they are not part of the parameter hash (a
checkpoint can be continued with other solver options) and the manifest
records them under `provenance.solver_options` instead of `parameters`:

| Option | Values | Effect |
|:-------|:-------|:-------|
| `factorization_reuse` | `full` (default), `numeric`, `none` | reuse of the sparse factorizations of the scheme; `none` is the original path, a fresh factorization per solve. All three give bitwise-equal results. |
| `closed_saddle_solver` | `bordered` (default), `pinned` | solution of the saddle-point systems of a domain without pressure faces (the lid-driven cavity). `pinned` factorizes a matrix without the dense border and recovers the bordered solution from it (`performance/closed_domain_solver.md`); it agrees with `bordered` up to rounding and is much cheaper on fine grids. |
| `equal_viscosity` | `harmonic` (default), `constant` | cases with two phase viscosities (`Lambda_mu`): with `constant`, equal phase viscosities (`Lambda_mu = 1`) give `ConstantViscosity` instead of the harmonic interpolation, whose evaluation varies at the level of rounding. The two agree up to rounding, not bitwise. |

```bash
julia --project=benchmarks benchmarks/lid_driven_cavity/run.jl --mode=run --N=128 \
    --closed_saddle_solver=pinned --equal_viscosity=constant --blas_threads=1
```

## Results

Results are written under `outputs/benchmarks/growth/<case>/` of the
repository (`output_directory`), which is not tracked by git. The case names
are `homogeneous_expansion`, `twisted_expansion`, `kolmogorov_strip`,
`lid_driven_cavity`, `open_cavity` and `channel_obstruction`; the Kolmogorov
benchmark keeps the case name `kolmogorov_strip` of its earlier results and
checkpoints. Below that directory:

| Benchmark | Subdirectory |
|:----------|:-------------|
| `homogeneous_expansion` | `<study>/` |
| `twisted_expansion` | `<phase>-<study>/` |
| `kolmogorov_flow` | `Re<Re>_N<N>[_fluid_only]/`, with `control_<control>/` for each continuation |
| `lid_driven_cavity` | `<study>/<configuration>_<disk or fluid>_N<N>/`, `<study>/temporal_N<N>/` |
| `open_cavity` | `<study>/<configuration>_N<N>/`, `<study>/temporal_<configuration>_N<N>/` |
| `channel_obstruction` | `<study>/<drive>_<configuration>_Ny<Ny>/` |

A run writes:

- `manifest.toml`: the case, the version of its definition, all parameters,
  their hash, the provenance (git commit and whether the tree had local
  changes, SHA-256 of both environments' `Project.toml` and `Manifest.toml`,
  Julia version, BLAS threads, time) and a summary of the run;
- CSV tables with a header row, written row by row so that they are
  complete up to the last step if a run stops: `errors.csv` (convergence
  studies, with the observed ratios computed from the measured errors) or
  `series.csv` (time series; `precursor_series.csv` and `laminar.csv` for the
  Kolmogorov precursor and laminar study, which also have their own
  `precursor_manifest.toml` and `laminar_manifest.toml`);
- field snapshots (`snapshots/` or `fields/`): one little-endian `Float64`
  file per field and an index `<label>.toml` with shapes, SHA-256 checksums
  and the exact time as a bit pattern.

To read them in Julia:

```julia
julia> using TOML
julia> run = "outputs/benchmarks/growth/open_cavity/run/growing_N32";
julia> manifest = TOML.parsefile(joinpath(run, "manifest.toml"));
julia> lines = readlines(joinpath(run, "series.csv")); header = split(lines[1], ",");
julia> volume = [parse(Float64, split(l, ",")[findfirst(==("volume"), header)]) for l in lines[2:end]];
julia> include("benchmarks/common/BenchmarkUtilities.jl");
julia> fields, metadata = BenchmarkUtilities.read_field_snapshot(joinpath(run, "snapshots", "t002.0000.toml"));
```

Any CSV reader works as well. Reals in the tables have 17 significant
digits, which identify a `Float64` exactly, and the indices store times as
exact bit patterns.

## Checkpoints and continuation

A checkpoint (`save_checkpoint`) stores the state, the scheme's cache (the
log tensor), the controller and the ledgers exactly, as a snapshot whose
index also records the case, the grid, the parameter hash, the solver
options and the provenance (code, Julia version, thread counts,
environments). `load_checkpoint!` checks the checksums, the case, the grid
and the parameter hash, and refuses a checkpoint written for other
parameters unless it is called with `check_parameters=false`.

Mathematical compatibility (the same discrete problem: case, grid and
parameter hash) is not bitwise continuation. A continued run is bitwise
identical to an uninterrupted one when it runs with the same solver options,
thread counts, code and environments. `checkpoint_continuation(checkpoint,
sim)` compares them and returns both statements: the bitwise reproduction is
"not expected" when a solver option that changes the rounding
(`closed_saddle_solver`, `equal_viscosity`) or the number of BLAS threads
differs, "not established" when the code, the Julia version, the Julia
threads or the environments differ, or the checkpoint (an older one) does
not record them, and "expected" otherwise. `load_checkpoint!` prints the
differences unless the reproduction is expected, and the `continue` modes of
`kolmogorov_flow` and `channel_obstruction` record the comparison in the
manifest (`continuation`). Checkpoints written before solver options were
recorded load as before.

- `kolmogorov_flow`: the precursor writes `checkpoint/precursor.toml`;
  `--mode=continue --checkpoint=<path>` starts a control from it. Only the
  precursor parameters (`Re`, `n`, `N`, `Pe`, `Lambda_D`, `perturbation`,
  `delta_normal`, `cfl_max`, `cfl_target`, `dt_max`, and `precursor_model`
  when it is `fluid_only`) must match, so one precursor serves every control
  and solid.
- `channel_obstruction`: a run writes `checkpoints/t<time>.toml` every
  `output_interval`; `--mode=continue --checkpoint=<path>` continues from
  one with the same parameters (the same `T` included), for example after an
  interruption. The continued series goes to `series_from_t<time>.csv`.

The path given to `--checkpoint` is taken from the working directory or,
failing that, from the repository root, so the paths printed by the drivers
can be passed back from anywhere:

```bash
julia --project=benchmarks benchmarks/kolmogorov_flow/run.jl --mode=precursor --N=16 --precursor_T=0.5
julia --project=benchmarks benchmarks/kolmogorov_flow/run.jl --mode=continue --control=elastic --N=16 \
      --checkpoint=outputs/benchmarks/growth/kolmogorov_strip/Re500_N16/checkpoint/precursor.toml
```

## Adding a benchmark

1. Create `benchmarks/<name>/run.jl`, starting from the script closest to the
   new case (a periodic channel: `homogeneous_expansion`; a closed or
   partially open cavity: `lid_driven_cavity` or `open_cavity`; inlets and
   outlets: `channel_obstruction`).
2. Keep the structure: the common-load line
   `isdefined(@__MODULE__, :BenchmarkUtilities) || include(joinpath(@__DIR__, "..", "common", "BenchmarkUtilities.jl"))`,
   a module `<Name>Benchmark` with `using ..BenchmarkUtilities`, the
   sections 1 to 10, and at the end
   `if abspath(PROGRAM_FILE) == @__FILE__; <Name>Benchmark.main(ARGS); end`.
3. Give the case a new name in `CaseParameters("<name>", 1, ...)` and write
   its outputs under `outputs/benchmarks/growth/<name>`. Increase the version
   number whenever the meaning of the case changes (initial or boundary
   data, reference, parameter meanings).
4. Put an exact or manufactured solution in its own file next to `run.jl`,
   computed without the solver. Put a utility in `common/` only if a second
   benchmark needs it.
5. Add `<name> => :<Name>Benchmark` to `BENCHMARK_SCRIPTS` in
   `test/runtests.jl` and a test file for the case; the architecture tests
   then check that the script loads nothing but the utilities.

## Tests

The benchmark suite tests the utilities, the references and every case
(short runs, ledgers, restarts and fixed-grid temporal orders); it takes a
few minutes:

```bash
julia --project=benchmarks benchmarks/test/runtests.jl
```

The package suite, from the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Performance

`performance/` holds the scripts that time and profile one step of a case,
compare the trajectories of two source trees bitwise, and study the Julia and
BLAS thread counts on a multi-core machine; its `README.md` lists the
commands, and `CAMPAIGN_LOG.md` records the measurements and the solver
options they led to (`factorization_reuse`, `closed_saddle_solver`).

## Legacy drivers

`legacy/` holds the drivers of the repository that predate these
benchmarks, unchanged except for their location:

| Script | Purpose |
|:-------|:--------|
| `run_sugiyama_lid_driven_cavity.jl` | deformable disk in a lid-driven cavity, compared with a digitized reference trajectory (`data/benchmarks/`) |
| `run_wall_supported_filament_kolmogorov_flow.jl` | wall-supported hyperelastic filament under Kolmogorov forcing |
| `run_biofilm_growth.jl` | biofilm growth in an x-periodic channel with an open upper edge |
| `analyze_convergence.jl` | summary of a completed cavity mesh-refinement study |
| `BenchmarkUtilities.jl` | helpers of these drivers (interface widths, study directories, tensor diagnostics) |

They run in the root environment, as before: the cavity and filament
drivers produce figures with Plots and the post-processor uses Statistics,
which the package environment provides and the benchmark environment does
not. From the repository root:

```bash
julia --project=. benchmarks/legacy/run_sugiyama_lid_driven_cavity.jl --N=128 --T=20 --phase-field=acdi
julia --project=. benchmarks/legacy/run_wall_supported_filament_kolmogorov_flow.jl --N=128 --T=10 --phase-field=uwcdi
julia --project=. benchmarks/legacy/run_biofilm_growth.jl --N=64 --T=4
julia --project=. benchmarks/legacy/analyze_convergence.jl --study-dir=<path>
```

Their options are listed in the argument parser of each script, and their
results go under `outputs/benchmarks/`. `legacy/BenchmarkUtilities.jl` is a
different module from `common/BenchmarkUtilities.jl`; the two are never
loaded together. The package tests use the legacy helpers, the convergence
post-processor and the exit status of the biofilm driver.

## Former locations

| Before | Now |
|:-------|:----|
| `scripts/benchmarks/growth/Project.toml`, `Manifest.toml` | `benchmarks/Project.toml`, `Manifest.toml` |
| `scripts/benchmarks/growth/run_homogeneous_expansion.jl` and `src/cases/HomogeneousExpansionCase.jl` | `benchmarks/homogeneous_expansion/run.jl` |
| `scripts/benchmarks/growth/src/references/HomogeneousExpansion.jl` | `benchmarks/homogeneous_expansion/reference.jl` |
| `scripts/benchmarks/growth/run_twisted_expansion.jl` and `src/cases/TwistedExpansionCase.jl` | `benchmarks/twisted_expansion/run.jl` |
| `scripts/benchmarks/growth/src/references/TwistedExpansion.jl` | `benchmarks/twisted_expansion/reference.jl` |
| `scripts/benchmarks/growth/src/ManufacturedForcing.jl` | `benchmarks/twisted_expansion/manufactured_forcing.jl` |
| `scripts/benchmarks/growth/run_kolmogorov_strip.jl` and `src/cases/KolmogorovStripCase.jl` | `benchmarks/kolmogorov_flow/run.jl` |
| `scripts/benchmarks/growth/run_lid_driven_cavity.jl` and `src/cases/LidDrivenCavityCase.jl` | `benchmarks/lid_driven_cavity/run.jl` |
| `scripts/benchmarks/growth/run_open_cavity.jl` and `src/cases/OpenCavityCase.jl` | `benchmarks/open_cavity/run.jl` |
| `scripts/benchmarks/growth/run_channel_obstruction.jl` and `src/cases/ChannelObstructionCase.jl` | `benchmarks/channel_obstruction/run.jl` |
| `scripts/benchmarks/growth/src/GrowthBenchmarks.jl` | `benchmarks/common/BenchmarkUtilities.jl` |
| `scripts/benchmarks/growth/src/{Parameters,Runner,Diagnostics,Output,Checkpoint,Quadrature,InitialConditions,SemidiscreteReference,Provenance}.jl` | `benchmarks/common/` |
| `scripts/benchmarks/growth/test/` | `benchmarks/test/` (`kolmogorov_strip_tests.jl` is now `kolmogorov_flow_tests.jl`) |
| `scripts/benchmarks/*.jl` | `benchmarks/legacy/` |

The fixed-step runner and the semi-discrete error functions, formerly in the
homogeneous-expansion case, and the cavity diagnostics, formerly in the
lid-driven-cavity case, are used by several benchmarks and are now in
`common/Runner.jl`, `common/SemidiscreteReference.jl` and
`common/Diagnostics.jl`. Code written for the former module
`GrowthBenchmarks` finds the same names in `BenchmarkUtilities` (shared
utilities) or in the module of its benchmark.
