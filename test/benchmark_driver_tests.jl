using Test

@testset "Biofilm growth driver: process exit status" begin
    root = dirname(@__DIR__)
    driver = joinpath(root, "benchmarks", "legacy", "run_biofilm_growth.jl")
    # ignorestatus is applied to the Cmd itself: Julia 1.12 has no method for the
    # CmdRedirect returned by pipeline.
    run_driver(args, output_root) = run(pipeline(
        ignorestatus(`$(Base.julia_cmd()) --project=$root $driver $args --output-root=$output_root`);
        stdout=devnull,
        stderr=devnull,
    )).exitcode

    mktempdir() do output_root
        # A completed run exits with status 0.
        @test run_driver(`--N=8 --T=0.025 --solver=direct`, output_root) == 0

        # An inadmissible step without retries aborts the simulation: the process
        # exits with status 1 and the diagnostics written so far are kept.
        failed_root = joinpath(output_root, "failed")
        @test run_driver(`--N=8 --T=20 --dt=10 --max-rejections=0 --solver=direct`, failed_root) == 1
        run_dir = joinpath(failed_root, "sp_open_outlet_direct_N8")
        @test isfile(joinpath(run_dir, "steps.csv"))
        @test occursin("status = failed", read(joinpath(run_dir, "summary.txt"), String))
    end
end
