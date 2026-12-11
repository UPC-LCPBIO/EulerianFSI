# Provenance of a run: source revision, environment checksums and Julia
# version. Only read-only git commands are used.

export repository_root, benchmarks_root, provenance_record, file_sha256, input_path

"""Root of the EulerianFSI repository (two levels above `benchmarks/common`)."""
repository_root() = normpath(joinpath(@__DIR__, "..", ".."))

"""The benchmark directory `benchmarks/`, which holds the benchmark environment."""
benchmarks_root() = normpath(joinpath(@__DIR__, ".."))

"""SHA-256 of a file as a lowercase hexadecimal string."""
file_sha256(path::AbstractString) = open(io -> bytes2hex(sha256(io)), path)

"""
    input_path(path) -> String

Absolute path of an input file named on the command line (a checkpoint):
`path` itself if it exists (relative paths are taken from the working
directory), otherwise `path` relative to the repository root. The drivers
print the paths they write relative to the repository root, so these can be
passed back from any working directory.
"""
function input_path(path::AbstractString)
    isfile(path) && return abspath(path)
    candidate = joinpath(repository_root(), path)
    isfile(candidate) && return candidate
    throw(ArgumentError("No such file: $path (neither from the working directory nor from the repository root)."))
end

function _git(args::Vector{String}; root=repository_root())
    try
        return strip(read(pipeline(Cmd(vcat(["git", "-C", root], args)); stderr=devnull), String))
    catch
        return "unavailable"
    end
end

"""
    provenance_record(; root=repository_root()) -> Dict

Source and environment provenance of a run:

- `git_commit` and `git_dirty` (tracked files modified; untracked files and
  `outputs/` are ignored);
- SHA-256 checksums of the root and benchmark (`benchmarks/`)
  `Project.toml`/`Manifest.toml`;
- the Julia version and the numbers of Julia and BLAS threads;
- the local time at which the record was made.
"""
function provenance_record(; root=repository_root())
    status = _git(["status", "--porcelain", "--untracked-files=no"]; root=root)
    environment = joinpath(root, "benchmarks")
    checksums = Dict{String,String}()
    for (label, path) in (
        ("root_project", joinpath(root, "Project.toml")),
        ("root_manifest", joinpath(root, "Manifest.toml")),
        ("benchmark_project", joinpath(environment, "Project.toml")),
        ("benchmark_manifest", joinpath(environment, "Manifest.toml")),
    )
        checksums[label] = isfile(path) ? file_sha256(path) : "missing"
    end
    return Dict{String,Any}(
        "git_commit" => _git(["rev-parse", "HEAD"]; root=root),
        "git_dirty" => status == "unavailable" ? "unavailable" : !isempty(status),
        "julia_version" => string(VERSION),
        "blas_threads" => LinearAlgebra.BLAS.get_num_threads(),
        "julia_threads" => Threads.nthreads(),
        "created" => Libc.strftime("%Y-%m-%dT%H:%M:%S%z", time()),
        "sha256" => checksums,
    )
end
