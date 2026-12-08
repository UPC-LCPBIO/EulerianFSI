# Machine-readable output: CSV tables written row by row, and binary field
# snapshots with a TOML index.

export CSVTable, write_row!, close_table!, write_field_snapshot, read_field_snapshot,
       float_bits, float_from_bits

"""Exact textual encoding of a Float64 as the hexadecimal bit pattern."""
float_bits(x::Real) = "0x" * string(reinterpret(UInt64, Float64(x)), base=16, pad=16)
float_from_bits(s::AbstractString) = reinterpret(Float64, parse(UInt64, s))

"""
    CSVTable(path, columns)

CSV file with a fixed header. Rows are written with `write_row!` and flushed
immediately, so that a table is complete up to the last accepted step if a
run stops. Reals are written with 17 significant digits.
"""
mutable struct CSVTable
    path::String
    columns::Vector{String}
    io::IOStream
end

function CSVTable(path::AbstractString, columns::Vector{String}; append::Bool=false)
    mkpath(dirname(path))
    exists = append && isfile(path)
    io = open(path, exists ? "a" : "w")
    exists || println(io, join(columns, ","))
    flush(io)
    return CSVTable(String(path), columns, io)
end

_csv(x::AbstractFloat) = @sprintf("%.17g", x)
_csv(x::Integer) = string(x)
_csv(x::Bool) = x ? "true" : "false"
_csv(x::AbstractString) = occursin(r"[,\"\n]", x) ? "\"" * replace(x, "\"" => "\"\"") * "\"" : String(x)
_csv(x::Symbol) = _csv(String(x))
_csv(x) = _csv(string(x))

"""Write one row given as a named tuple or dictionary whose keys are the columns."""
function write_row!(table::CSVTable, row)
    values = [_csv(row[Symbol(c)]) for c in table.columns]
    println(table.io, join(values, ","))
    flush(table.io)
    return table
end

function write_row!(table::CSVTable, row::AbstractDict)
    values = [_csv(row[c]) for c in table.columns]
    println(table.io, join(values, ","))
    flush(table.io)
    return table
end

close_table!(table::CSVTable) = (close(table.io); table)

"""
    write_field_snapshot(directory, label, fields; metadata=Dict()) -> path

Write the arrays of `fields` (name => array of Float64) as little-endian
binary files `label_name.f64`, with an index `label.toml` recording the shape
and SHA-256 of each file and any `metadata` (e.g. the exact time as
`float_bits`).
"""
function write_field_snapshot(directory::AbstractString, label::AbstractString, fields::AbstractDict;
                              metadata::AbstractDict=Dict{String,Any}())
    mkpath(directory)
    index = Dict{String,Any}("metadata" => Dict{String,Any}(String(k) => v for (k, v) in metadata))
    entries = Dict{String,Any}()
    for (name, array) in fields
        file = "$(label)_$(name).f64"
        path = joinpath(directory, file)
        open(path, "w") do io
            write(io, htol.(Float64.(vec(array))))
        end
        entries[String(name)] = Dict{String,Any}(
            "file" => file, "shape" => collect(size(array)), "sha256" => file_sha256(path),
        )
    end
    index["fields"] = entries
    path = joinpath(directory, "$(label).toml")
    open(io -> TOML.print(io, index; sorted=true), path, "w")
    return path
end

"""
    read_field_snapshot(index_path) -> (fields, metadata)

Read a snapshot written by `write_field_snapshot`, verifying every checksum.
"""
function read_field_snapshot(index_path::AbstractString)
    index = TOML.parsefile(index_path)
    directory = dirname(index_path)
    fields = Dict{String,Array{Float64}}()
    for (name, entry) in index["fields"]
        path = joinpath(directory, entry["file"])
        file_sha256(path) == entry["sha256"] || throw(ErrorException(
            "Checksum mismatch for $(entry["file"]); the snapshot is corrupted."
        ))
        shape = Tuple(Int.(entry["shape"]))
        data = Vector{Float64}(undef, prod(shape))
        open(io -> read!(io, data), path)
        fields[name] = reshape(ltoh.(data), shape)
    end
    return fields, index["metadata"]
end
