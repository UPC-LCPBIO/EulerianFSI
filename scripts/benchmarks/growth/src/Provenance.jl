# Provenance of a run: source revision, environment checksums and Julia
# version. Only read-only git commands are used.

export repository_root, provenance_record, file_sha256

"""Root of the EulerianFSI repository (three levels above this directory)."""
repository_root() = normpath(joinpath(@__DIR__, "..", "..", "..", ".."))

"""SHA-256 of a file as a lowercase hexadecimal string."""
file_sha256(path::AbstractString) = open(io -> bytes2hex(sha256(io)), path)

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
- SHA-256 checksums of the root and benchmark `Project.toml`/`Manifest.toml`;
- the Julia version and the number of BLAS threads;
- the local time at which the record was made.
"""
function provenance_record(; root=repository_root())
    status = _git(["status", "--porcelain", "--untracked-files=no"]; root=root)
    environment = joinpath(root, "scripts", "benchmarks", "growth")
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
        "created" => Libc.strftime("%Y-%m-%dT%H:%M:%S%z", time()),
        "sha256" => checksums,
    )
end
