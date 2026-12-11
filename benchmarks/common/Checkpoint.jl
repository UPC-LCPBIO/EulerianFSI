# Exact checkpoints of predictor-corrector runs.

export save_checkpoint, load_checkpoint!

const _STATE_FIELDS = (:U, :V, :phi, :resource, :sigma_xx, :sigma_yy, :sigma_xy)
const _CACHE_FIELDS = (:psi_p, :psi_q, :sigma_xx, :sigma_yy, :sigma_xy, :phi, :resource)
const CHECKPOINT_FORMAT = 1

"""
    save_checkpoint(directory, sim; label="checkpoint", extra=Dict()) -> index path

Write everything needed to continue `sim` exactly:

- the state arrays;
- the workspace cache of the scheme (`predictor_corrector_cache`): the
  authoritative logarithm `Psi`, the tensors last written and the committed
  indicator and resource that identify generated fields;
- the controller state (time, counters, output index, last step);
- the accumulated ledgers;
- the case, parameter hash and provenance.

Arrays are little-endian Float64 files with SHA-256 checksums; reals in the
index are stored as exact bit patterns.
"""
function save_checkpoint(directory::AbstractString, sim::Simulation; label::AbstractString="checkpoint",
                         extra::AbstractDict=Dict{String,Any}())
    cache = predictor_corrector_cache(sim.work)
    fields = Dict{String,Any}()
    for name in _STATE_FIELDS
        fields["state_$(name)"] = getfield(sim.state, name)
    end
    for name in _CACHE_FIELDS
        fields["cache_$(name)"] = getfield(cache, name)
    end
    ctl = sim.controller
    metadata = Dict{String,Any}(
        "format" => CHECKPOINT_FORMAT,
        "case" => sim.parameters.case,
        "case_version" => sim.parameters.version,
        "parameter_hash" => parameter_hash(sim.parameters),
        "grid" => [sim.metrics.Nx, sim.metrics.Ny],
        "cache_psi_valid" => cache.psi_valid,
        "cache_psi_reconstructions" => cache.psi_reconstructions,
        "controller" => Dict{String,Any}(
            "t" => float_bits(ctl.t), "steps" => ctl.steps, "rejections" => ctl.rejections,
            "output_index" => ctl.output_index, "last_dt" => float_bits(ctl.last_dt),
        ),
        "ledger" => Dict{String,Any}(k => float_bits(v) for (k, v) in sim.ledger),
        "provenance" => provenance_record(),
        "solver_options" => solver_options(sim.parameters),
        "time_readable" => ctl.t,
    )
    for (k, v) in extra
        metadata[String(k)] = v
    end
    return write_field_snapshot(directory, label, fields; metadata=metadata)
end

"""
    load_checkpoint!(sim, index_path; check_parameters=true) -> sim

Restore a checkpoint written by `save_checkpoint` into `sim`, which must have
been built for the same case and grid (normally with the same parameters).
Checksums, the case, the grid and, unless `check_parameters=false`, the
parameter hash are verified; the cache is validated by
`restore_predictor_corrector_cache!`. Nothing is modified if a check fails.
"""
function load_checkpoint!(sim::Simulation, index_path::AbstractString; check_parameters::Bool=true)
    fields, meta = read_field_snapshot(index_path)
    meta["format"] == CHECKPOINT_FORMAT || throw(ArgumentError("Unsupported checkpoint format $(meta["format"])."))
    meta["case"] == sim.parameters.case || throw(ArgumentError(
        "The checkpoint is of case $(meta["case"]); the simulation is of case $(sim.parameters.case)."
    ))
    meta["grid"] == [sim.metrics.Nx, sim.metrics.Ny] || throw(ArgumentError(
        "The checkpoint grid $(meta["grid"]) differs from $([sim.metrics.Nx, sim.metrics.Ny])."
    ))
    if check_parameters
        meta["parameter_hash"] == parameter_hash(sim.parameters) || throw(ArgumentError(
            "The checkpoint parameters differ from those of the simulation (hash mismatch)."
        ))
    end
    for name in _STATE_FIELDS
        size(fields["state_$(name)"]) == size(getfield(sim.state, name)) || throw(ArgumentError(
            "The checkpoint field $(name) has the wrong size."
        ))
    end
    cache = (
        psi_p = fields["cache_psi_p"], psi_q = fields["cache_psi_q"],
        sigma_xx = fields["cache_sigma_xx"], sigma_yy = fields["cache_sigma_yy"], sigma_xy = fields["cache_sigma_xy"],
        phi = fields["cache_phi"], resource = fields["cache_resource"],
        psi_valid = meta["cache_psi_valid"], psi_reconstructions = meta["cache_psi_reconstructions"],
    )
    restore_predictor_corrector_cache!(sim.work, cache)      # validates before modifying
    for name in _STATE_FIELDS
        copyto!(getfield(sim.state, name), fields["state_$(name)"])
    end
    c = meta["controller"]
    sim.controller.t = float_from_bits(c["t"])
    sim.controller.steps = c["steps"]
    sim.controller.rejections = c["rejections"]
    sim.controller.output_index = c["output_index"]
    sim.controller.last_dt = float_from_bits(c["last_dt"])
    empty!(sim.ledger)
    for (k, v) in meta["ledger"]
        sim.ledger[k] = float_from_bits(v)
    end
    return sim
end
