# SPDX-License-Identifier: MPL-2.0
# Axiom.jl Verification Checker
#
# Main entry point for model verification.

"""
    VerificationResult

Result of running verification on a model.

`passed` is kept for compatibility: it is `true` only when at least one
property was checked and every checked property passed. An empty property
list never passes. `outcomes` records how each property was settled, one of
`:proven` (static proof), `:disproven` (static disproof), `:empirical_pass`
or `:empirical_fail` (checked on data), or `:unknown` (not settled, for
example because no data was supplied). Use [`verification_status`](@ref) for
the aggregate verdict; an empirical pass is not a proof.
"""
struct VerificationResult
    passed::Bool
    properties_checked::Vector{Pair{Property, Bool}}
    runtime_seconds::Float64
    counterexamples::Dict{Property, Any}
    warnings::Vector{String}
    outcomes::Vector{Pair{Property, Symbol}}
end

# Compatibility constructor for callers using the original five fields.
# Without outcome information, a recorded pass can only be claimed as
# empirical, never as proven.
function VerificationResult(
    passed::Bool,
    properties_checked::AbstractVector,
    runtime_seconds::Real,
    counterexamples::AbstractDict,
    warnings::AbstractVector,
)
    # Convert, as the generated constructor did before `outcomes` existed:
    # ordinary inferred containers such as `[NoNaN() => true]` or `Dict()`
    # do not match the invariant field types.
    props = Pair{Property, Bool}[
        Pair{Property, Bool}(prop, ok) for (prop, ok) in properties_checked
    ]
    outcomes = Pair{Property, Symbol}[
        prop => (ok ? :empirical_pass : :empirical_fail) for (prop, ok) in props
    ]
    VerificationResult(
        passed,
        props,
        Float64(runtime_seconds),
        Dict{Property, Any}(counterexamples),
        String[String(w) for w in warnings],
        outcomes,
    )
end

"""
    verification_status(result::VerificationResult) -> Symbol

Aggregate three-valued verdict for a verification run:

- `:proven` — every property was settled by static proof.
- `:empirical_pass` — every property passed, but at least one only
  empirically on supplied data. This is not a proof.
- `:disproven` — at least one property was disproven or failed on data.
- `:unknown` — no property was checked, or at least one property could not
  be settled. `:unknown` never aggregates to a pass.
"""
function verification_status(result::VerificationResult)
    outcomes = last.(result.outcomes)
    isempty(outcomes) && return :unknown
    any(o -> o === :disproven || o === :empirical_fail, outcomes) && return :disproven
    any(o -> o === :unknown, outcomes) && return :unknown
    all(o -> o === :proven, outcomes) && return :proven
    :empirical_pass
end

# Structured verification telemetry counters for dashboard/incident workflows.
const _VERIFICATION_TELEMETRY = Dict{String, Any}(
    "runs" => 0,
    "passed" => 0,
    "failed" => 0,
    "warnings" => 0,
    "properties_checked" => 0,
    "property_failures" => 0,
    "counterexamples" => 0,
    "by_property" => Dict{String, Dict{String, Int}}(),
    "last_run" => nothing,
)

_property_name(prop::Property) = string(nameof(typeof(prop)))

function _ensure_property_telemetry_bucket!(name::String)
    buckets = _VERIFICATION_TELEMETRY["by_property"]
    if !haskey(buckets, name)
        buckets[name] = Dict("checked" => 0, "passed" => 0, "failed" => 0)
    end
    buckets[name]
end

"""
    verification_result_telemetry(result::VerificationResult; mode=nothing, source="verify", tags=Dict())

Build a structured telemetry payload for a single verification run.
"""
function verification_result_telemetry(
    result::VerificationResult;
    mode = nothing,
    source::String = "verify",
    tags::Dict{String, Any} = Dict{String, Any}(),
)
    property_results = Vector{Dict{String, Any}}()
    passed_properties = 0
    failed_properties = 0
    for (i, (prop, passed)) in enumerate(result.properties_checked)
        name = _property_name(prop)
        outcome = i <= length(result.outcomes) ? last(result.outcomes[i]) : :unknown
        push!(property_results, Dict(
            "property" => name, "passed" => passed, "outcome" => string(outcome)))
        if passed
            passed_properties += 1
        else
            failed_properties += 1
        end
    end

    counterexample_properties = [_property_name(prop) for prop in keys(result.counterexamples)]

    Dict{String, Any}(
        "format" => "axiom-verification-telemetry.v1",
        "generated_at" => Dates.format(now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS.sssZ"),
        "source" => source,
        "mode" => mode,
        "passed" => result.passed,
        "status" => string(verification_status(result)),
        "runtime_seconds" => result.runtime_seconds,
        "properties_total" => length(result.properties_checked),
        "properties_passed" => passed_properties,
        "properties_failed" => failed_properties,
        "warnings_count" => length(result.warnings),
        "counterexamples_count" => length(result.counterexamples),
        "counterexample_properties" => counterexample_properties,
        "property_results" => property_results,
        "warnings" => copy(result.warnings),
        "tags" => Dict(tags),
    )
end

function _record_verification_telemetry!(
    result::VerificationResult;
    mode = nothing,
    source::String = "verify",
)
    snapshot = verification_result_telemetry(result; mode = mode, source = source)

    _VERIFICATION_TELEMETRY["runs"] += 1
    if result.passed
        _VERIFICATION_TELEMETRY["passed"] += 1
    else
        _VERIFICATION_TELEMETRY["failed"] += 1
    end

    _VERIFICATION_TELEMETRY["warnings"] += length(result.warnings)
    _VERIFICATION_TELEMETRY["properties_checked"] += length(result.properties_checked)
    _VERIFICATION_TELEMETRY["property_failures"] += count(!last(pair) for pair in result.properties_checked)
    _VERIFICATION_TELEMETRY["counterexamples"] += length(result.counterexamples)

    for (prop, passed) in result.properties_checked
        bucket = _ensure_property_telemetry_bucket!(_property_name(prop))
        bucket["checked"] += 1
        if passed
            bucket["passed"] += 1
        else
            bucket["failed"] += 1
        end
    end

    _VERIFICATION_TELEMETRY["last_run"] = snapshot
    snapshot
end

"""
    reset_verification_telemetry!()

Reset in-process verification telemetry counters.
"""
function reset_verification_telemetry!()
    _VERIFICATION_TELEMETRY["runs"] = 0
    _VERIFICATION_TELEMETRY["passed"] = 0
    _VERIFICATION_TELEMETRY["failed"] = 0
    _VERIFICATION_TELEMETRY["warnings"] = 0
    _VERIFICATION_TELEMETRY["properties_checked"] = 0
    _VERIFICATION_TELEMETRY["property_failures"] = 0
    _VERIFICATION_TELEMETRY["counterexamples"] = 0
    _VERIFICATION_TELEMETRY["by_property"] = Dict{String, Dict{String, Int}}()
    _VERIFICATION_TELEMETRY["last_run"] = nothing
    nothing
end

"""
    verification_telemetry_report() -> Dict{String,Any}

Return aggregate structured verification telemetry counters for dashboards.
"""
function verification_telemetry_report()
    runs = _VERIFICATION_TELEMETRY["runs"]
    by_property = Dict{String, Any}()
    for (name, stats) in _VERIFICATION_TELEMETRY["by_property"]
        checked = get(stats, "checked", 0)
        passed = get(stats, "passed", 0)
        failed = get(stats, "failed", 0)
        by_property[name] = Dict(
            "checked" => checked,
            "passed" => passed,
            "failed" => failed,
            "pass_rate" => checked == 0 ? 0.0 : passed / checked,
        )
    end

    Dict(
        "format" => "axiom-verification-telemetry-summary.v1",
        "generated_at" => Dates.format(now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS.sssZ"),
        "runs" => runs,
        "passed" => _VERIFICATION_TELEMETRY["passed"],
        "failed" => _VERIFICATION_TELEMETRY["failed"],
        "warnings" => _VERIFICATION_TELEMETRY["warnings"],
        "properties_checked" => _VERIFICATION_TELEMETRY["properties_checked"],
        "property_failures" => _VERIFICATION_TELEMETRY["property_failures"],
        "counterexamples" => _VERIFICATION_TELEMETRY["counterexamples"],
        "overall_pass_rate" => runs == 0 ? 0.0 : _VERIFICATION_TELEMETRY["passed"] / runs,
        "by_property" => by_property,
        "last_run" => _VERIFICATION_TELEMETRY["last_run"],
    )
end

function Base.show(io::IO, r::VerificationResult)
    status = r.passed ? "✓ PASSED" : "✗ FAILED"
    println(io, "Verification Result: $status")
    println(io, "Verdict: $(verification_status(r))")
    println(io, "Properties checked: $(length(r.properties_checked))")

    for (prop, passed) in r.properties_checked
        symbol = passed ? "✓" : "✗"
        println(io, "  $symbol $(typeof(prop).name.name)")
    end

    if !isempty(r.counterexamples)
        println(io, "\nCounterexamples:")
        for (prop, example) in r.counterexamples
            println(io, "  $(typeof(prop).name.name): $example")
        end
    end

    if !isempty(r.warnings)
        println(io, "\nWarnings:")
        for w in r.warnings
            println(io, "  ⚠ $w")
        end
    end

    println(io, "\nRuntime: $(round(r.runtime_seconds, digits=2))s")
end

"""
    verify(model; properties=default_properties(), data=nothing)

Run verification on a model.

# Arguments
- `model`: Model to verify
- `properties`: List of properties to check
- `data`: Test data for empirical verification

# Returns
`VerificationResult`. Checking no properties is not a pass: the result has
`passed == false`, a warning, and verdict `:unknown` (see
[`verification_status`](@ref)).
"""
function verify(
    model::Union{AbstractLayer, AxiomModel};
    properties::Vector{<:Property} = Property[FiniteOutput()],
    data = nothing,
    telemetry_mode = nothing,
    telemetry_source::String = "verify",
)
    start_time = time()
    results = Pair{Property, Bool}[]
    outcomes = Pair{Property, Symbol}[]
    counterexamples = Dict{Property, Any}()
    warnings = String[]

    if isempty(properties)
        push!(warnings,
            "No properties supplied: nothing was verified, so this is not a pass")
    end

    for prop in properties
        # Try static analysis first
        static_result = try_static_verify(prop, model)

        if static_result === :proven
            push!(results, prop => true)
            push!(outcomes, prop => :proven)
        elseif static_result === :disproven
            push!(results, prop => false)
            push!(outcomes, prop => :disproven)
            counterexamples[prop] = "Disproven by static analysis"
        else
            # Fall back to empirical checking
            if data === nothing
                push!(warnings, "Cannot verify $(typeof(prop).name.name) without test data")
                push!(results, prop => false)
                push!(outcomes, prop => :unknown)
            else
                passed = check(prop, model, data)
                push!(results, prop => passed)
                push!(outcomes, prop => (passed ? :empirical_pass : :empirical_fail))
                if !passed
                    counterexamples[prop] = "Found during empirical testing"
                end
            end
        end
    end

    runtime = time() - start_time
    # `all` over an empty list is vacuously true; verifying nothing must
    # never report a pass.
    passed = !isempty(results) && all(last.(results))

    result = VerificationResult(
        passed, results, runtime, counterexamples, warnings, outcomes)
    _record_verification_telemetry!(result; mode = telemetry_mode, source = telemetry_source)
    result
end

"""
Try to verify a property using static analysis.
Returns :proven, :disproven, or :unknown.
"""
function try_static_verify(prop::Property, model)
    # Check if model structure guarantees the property

    if prop isa ValidProbabilities
        # Check if model ends with Softmax
        if has_softmax_output(model)
            return :proven
        end
    end

    if prop isa BoundedOutput
        # Check if model ends with bounded activation
        if has_bounded_output(model, prop.low, prop.high)
            return :proven
        end
    end

    # NoNaN is intentionally NOT statically proven here. A sound static NoNaN
    # proof needs BOTH structural operation-safety (see `has_safe_operations`)
    # AND a finite-input guarantee, and inputs cannot be constrained statically.
    # Returning :proven from structure alone was a soundness hole (every model
    # was vacuously "proven" NaN-safe), so NoNaN routes to empirical checking.
    # Planned input-range analysis (see ROADMAP.adoc) would enable a sound proof.

    :unknown
end

"""
Check if model ends with Softmax.
"""
function has_softmax_output(model)
    if model isa Pipeline
        last_layer = model.layers[end]
        return last_layer isa Softmax
    elseif model isa AxiomModel
        # Check axiom definition
        # Would inspect the model structure
    end
    false
end

"""
Check if model output is bounded.
"""
function has_bounded_output(model, low, high)
    if model isa Pipeline
        last_layer = model.layers[end]
        if last_layer isa Sigmoid && low <= 0 && high >= 1
            return true
        elseif last_layer isa Tanh && low <= -1 && high >= 1
            return true
        end
    end
    false
end

"""
Whether `model` uses only NaN/Inf-safe operations. This is a NECESSARY but not
SUFFICIENT condition for NaN-freedom (finite inputs are also required and cannot
be established statically), so it must never be used on its own to claim a
NoNaN proof — see `try_static_verify`.

A real structural graph analysis is planned (see ROADMAP.adoc). Until it lands
this makes NO safety claim and returns `false`, so NoNaN is checked empirically
rather than via a vacuous static "proof". (Previously this returned `true`
unconditionally — a soundness hole that reported every model as NaN-safe.)
"""
function has_safe_operations(model)
    false
end

"""
    verify_model(model)

Convenience function to verify model with default properties.
"""
function verify_model(model)
    # Generate some random test data
    # In practice, user would provide real data
    test_data = [(randn(Float32, 1, 10), [1]) for _ in 1:10]

    result = verify(model, data=test_data)

    if !result.passed
        @warn "Model verification failed"
    else
        @info "Model verification passed"
    end

    result
end

# ============================================================================
# Verification Modes
# ============================================================================

"""
    VerificationMode

Specifies how thorough verification should be.
"""
@enum VerificationMode begin
    QUICK      # Fast, basic checks only
    STANDARD   # Default verification
    THOROUGH   # Extensive testing
    EXHAUSTIVE # For safety-critical (slow)
end

"""
    verify(model, mode::VerificationMode; kwargs...)

Verify with specified thoroughness.
"""
function verify(model, mode::VerificationMode; kwargs...)
    properties = if mode == QUICK
        [FiniteOutput()]
    elseif mode == STANDARD
        [FiniteOutput(), NoNaN(), NoInf()]
    elseif mode == THOROUGH
        [FiniteOutput(), NoNaN(), NoInf(), LocalLipschitz(0.01f0, 0.1f0)]
    else  # EXHAUSTIVE
        [
            FiniteOutput(),
            NoNaN(),
            NoInf(),
            LocalLipschitz(0.01f0, 0.1f0),
            LocalLipschitz(0.001f0, 0.01f0),
            AdversarialRobust(0.1f0)
        ]
    end

    verify(model; properties = properties, telemetry_mode = string(mode), kwargs...)
end
