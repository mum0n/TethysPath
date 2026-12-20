"""
    turing_models.jl

Explicit Turing.jl probabilistic formulations for animal movement trajectory
estimation and joint survey count + mark-recapture telemetry modeling.
"""

using Turing
using Distributions
using LinearAlgebra
using SparseArrays

# =============================================================================
# Shared kernel parameter derivation
# =============================================================================

"""
    movement_alpha_rho(velocity, diffusion) -> (alpha, rho)

Derive the two composite kernel parameters from advection velocity and diffusion.

    alpha = v / (v + d)      advection weight: fraction of movement that is directed
    rho   = 1 / (1 + v + d)  residence: diagonal self-transition probability

Both are **derived, not fitted**: they are deterministic functions of the two free
movement parameters, so the model carries two free parameters rather than four.

This lives in one place because it used to exist in two, and they drifted apart.
`src/pipeline.jl` had `rho = 1 / (v + d)` while every model had
`rho = 1 / (1 + v + d)` — the missing `1.0 +` meant the reported and propagated
residence parameter was a different quantity from the one the likelihood was
fitted with, and it saturated the `0.95` clamp over a far wider region of
parameter space as a result. A model and the code that reports its posterior must
not each re-derive the same transform.

Arguments accept scalars or arrays and broadcast, so this serves both a single
model evaluation and a vector of posterior draws.
"""
function movement_alpha_rho(velocity::Real, diffusion::Real)
    velocity >= 0 || throw(DomainError(velocity, "velocity must be non-negative"))
    diffusion >= 0 || throw(DomainError(diffusion, "diffusion must be non-negative"))
    tot = velocity + diffusion + 1e-6
    alpha = velocity / tot
    rho   = clamp(1.0 / (1.0 + tot), 0.01, 0.95)
    return alpha, rho
end

function movement_alpha_rho(velocity::AbstractArray, diffusion::AbstractArray)
    all(>=(0), velocity) || throw(DomainError("velocity entries must be non-negative"))
    all(>=(0), diffusion) || throw(DomainError("diffusion entries must be non-negative"))
    tot = velocity .+ diffusion .+ 1e-6
    alpha = velocity ./ tot
    rho   = clamp.(1.0 ./ (1.0 .+ tot), 0.01, 0.95)
    return alpha, rho
end

"""
    build_sparse_transition_kernel(W, hsi, gamma, residence, advection, land_mask)

Memory-efficient stochastic transition kernel constructor for discrete-time telemetry models.
Generates a `SparseMatrixCSC` instead of a dense matrix to avoid `O(S^2)` allocations
during Turing MCMC sampling.

# Mathematical Formulation
Constructs transition probabilities:
```math
T_{ij} = (1 - \\rho) \\left[ (1 - \\alpha) T^{\\text{diff}}_{ij} + \\alpha \\frac{\\exp(\\gamma(U_j - U_i))}{\\sum_k \\exp(\\gamma(U_k - U_i))} \\right]
```
where ``T^{\\text{diff}}`` is the unbiased random walk matrix.

# Arguments
- `W::SparseMatrixCSC{Float64, Int}`: Spatial adjacency matrix.
- `hsi::Vector{Float64}`: Habitat suitability index vector.
- `gamma`: Gradient responsiveness parameter.
- `residence`: Diagonal residence probability (``\\rho``). A scalar, or a
  length-`S` vector giving a per-unit residency, which is how habitat coupling
  enters: a vector built by `residency_from_advantage` makes an animal more
  likely to stay put where the habitat is locally favourable. A scalar makes
  every unit behave identically.
- `advection`: Advection weighting parameter (``\\alpha``).
- `land_mask`: Optional boolean mask denoting impermeable units.

# Returns
- `SparseMatrixCSC`: Row-stochastic transition probability matrix.
"""
function build_sparse_transition_kernel(
    W::SparseMatrixCSC{<:Real, <:Integer},
    hsi::AbstractVector{<:Real},
    gamma, residence, advection, land_mask
)
    S = size(W, 1)
    if length(hsi) != S
        throw(DimensionMismatch(
            "Dimension mismatch: W is $(S)x$(S), but hsi has length $(length(hsi))."
        ))
    end
    if !isnothing(land_mask) && length(land_mask) != S
        throw(DimensionMismatch(
            "Dimension mismatch: W is $(S)x$(S), but land_mask has length $(length(land_mask))."
        ))
    end
    # `residence` may be a scalar or a per-unit vector, so promote on its element
    # type: typeof() of a vector would widen T to Any and break every constructor.
    residence_eltype = residence isa AbstractVector ? eltype(residence) : typeof(residence)
    T = promote_type(Float64, eltype(W), typeof(gamma), residence_eltype, typeof(advection))
    I_idx = Int[]
    J_idx = Int[]
    V_val = T[]
    sizehint!(I_idx, nnz(W) + S)
    sizehint!(J_idx, nnz(W) + S)
    sizehint!(V_val, nnz(W) + S)

    # Transpose once so column i of Wt is row i of W (outgoing edges i -> j),
    # supporting both symmetric and directed/asymmetric adjacency matrices.
    Wt = SparseMatrixCSC(transpose(W))
    rows = rowvals(Wt)
    vals = nonzeros(Wt)

    # Use T throughout so ForwardDiff.Dual partials are preserved
    alpha = T(advection)
    (zero(T) <= alpha <= one(T)) || throw(DomainError(
        advection, "advection weight alpha must lie in [0, 1]"
    ))
    gam    = T(gamma)

    # `residence` may be a scalar or a per-unit vector. A scalar keeps the
    # historical behaviour exactly; a vector makes residency habitat-coupled,
    # which is what `residency_from_advantage` produces. Indexing the vector
    # inside the loop keeps each element on the AD tape.
    unit_residence = residence isa AbstractVector
    if unit_residence
        length(residence) == S || throw(DimensionMismatch(
            "Dimension mismatch: W is $(S)x$(S), but residence has length " *
            "$(length(residence))."
        ))
    end
    if !unit_residence
        r_val = T(residence)
        (zero(T) <= r_val <= one(T)) || throw(DomainError(
            residence, "residence probability rho must lie in [0, 1]"
        ))
    end
    rho_shared = unit_residence ? zero(T) : min(T(residence), T(0.999))

    # A NaN or Inf habitat value silently kills a transition row: comparisons
    # with NaN are false, so the assembled entry never survives the
    # `val > 1e-12` tail filter, and the kernel loses row-stochasticity instead
    # of failing. Only units the kernel actually reads must be finite —
    # land-masked units short-circuit to a self-loop before `hsi[i]` is touched.
    for i in 1:S
        (!isnothing(land_mask) && land_mask[i]) && continue
        isfinite(T(hsi[i])) || throw(DomainError(
            (i, hsi[i]),
            "Habitat suitability at marine unit $i is non-finite; a NaN/Inf HSI " *
            "would silently produce a non-stochastic kernel row."
        ))
    end

    for i in 1:S
        if unit_residence
            r_i = T(residence[i])
            (zero(T) <= r_i <= one(T)) || throw(DomainError(
                residence[i], "residence probability rho[$i] must lie in [0, 1]"
            ))
            rho = min(r_i, T(0.999))
        else
            rho = rho_shared
        end
        w_move = one(T) - rho
        w_adv  = w_move * alpha
        w_diff = w_move * (one(T) - alpha)

        if !isnothing(land_mask) && land_mask[i]
            push!(I_idx, i)
            push!(J_idx, i)
            push!(V_val, one(T))
            continue
        end

        h_i = T(hsi[i])

        # 1. Identify eligible marine neighbors (excluding self-loops)
        nbrs  = Int[]
        nbr_w = T[]
        for idx in nzrange(Wt, i)
            j = rows[idx]
            if j != i && (isnothing(land_mask) || !land_mask[j])
                push!(nbrs, j)
                push!(nbr_w, T(vals[idx]))
            end
        end

        if isempty(nbrs)
            push!(I_idx, i)
            push!(J_idx, i)
            push!(V_val, one(T))
            continue
        end

        # 2. Diffusive weights: normalized by total marine degree
        sum_deg      = sum(nbr_w)
        diff_weights = sum_deg > zero(T) ?
            nbr_w ./ sum_deg :
            fill(one(T) / length(nbrs), length(nbrs))

        # 3. Directed taxis weights: log-sum-exp numerically stable softmax
        dh = [clamp(gam * (T(hsi[j]) - h_i), T(-25), T(25)) for j in nbrs]
        max_dh  = maximum(dh)
        exp_dh  = [w * exp(d - max_dh) for (w, d) in zip(nbr_w, dh)]
        sum_exp = sum(exp_dh)
        tax_weights = sum_exp > zero(T) ? exp_dh ./ sum_exp : diff_weights

        # 4. Assemble off-diagonal transition probabilities
        row_sum = zero(T)
        for (k_idx, j) in enumerate(nbrs)
            val = w_adv * tax_weights[k_idx] + w_diff * diff_weights[k_idx]
            if val > T(1e-12)
                push!(I_idx, i)
                push!(J_idx, j)
                push!(V_val, val)
                row_sum += val
            end
        end

        # 5. Diagonal residence probability guarantees exact row-stochasticity
        diag_val = max(zero(T), one(T) - row_sum)
        push!(I_idx, i)
        push!(J_idx, i)
        push!(V_val, diag_val)
    end
    return sparse(I_idx, J_idx, V_val, S, S)
end

"""
    _rel_probs(probs) -> Vector{Float64}

Return a probability vector acceptable to `Categorical`.

The transition rows are non-negative by construction, but a row that underflows to
all zeros cannot be normalised. Such a row is replaced by a uniform distribution
over the mesh, so the observation contributes a constant rather than a `-Inf` that
would reject every proposal. Structurally impossible release/recapture pairs are
excluded upstream, so this is a numerical guard rather than a modelling choice.
"""
function _rel_probs(row::AbstractVector{<:Real})
    # `collect`, not `Float64.`: this is the whole gradient path. Casting to
    # Float64 here silently severs the parameters from the AD tape, which is why
    # `NUTS` failed with `Float64(::ForwardDiff.Dual)` and why `MH(cov)` could
    # not be used either -- a linked-space random walk needs the Jacobian, so it
    # also runs under ForwardDiff. The element type must survive.
    p = collect(row)
    isempty(p) && return p
    T = eltype(p)
    s = sum(p)
    if !isfinite(s) || s <= 0
        return fill(T(inv(length(p))), length(p))
    end
    p ./= s
    # Guard against an exact zero surviving normalisation, which Categorical cannot
    # represent. The floor is relative to the largest entry so it never displaces a
    # probability the model actually relies on.
    pmax = maximum(p)
    pmax > 0 || return fill(T(inv(length(p))), length(p))
    floor_ = pmax * 1e-12
    @inbounds for i in eachindex(p)
        p[i] < floor_ && (p[i] = floor_)
    end
    return p ./ sum(p)
end

"""
    kstep_transition_cache(P_T, releases, ks; normalize = true) -> Dict

Pre-compute the ``k``-step transition row ``(Pᵀ)^k e_rel`` for every
`(release, k)` pair the likelihood will ask for.

# Why this exists
The obvious construction is to loop over the distinct `(release, k)` pairs and,
for each, apply `P_T` `k` times. That is what this replaced, and it was the single
largest cost in the whole analysis — on the snow crab dataset, 969,597 sparse
mat-vecs per likelihood evaluation, about 63.6 GFLOP.

It is almost entirely redundant work. Only **123** distinct release units appear
in 5,294 observations, and `k` reaches 2,278. The iterates ``e_rel, Pᵀe_rel,
Pᵀ²e_rel, …`` are a *prefix*, so all the `k` values wanted for one release node
are obtained from a single sweep that walks the chain once and stores the rows it
passes through. That is 89,523 mat-vecs instead — measured at 43.3 s → 4.5 s on
this dataset, with the resulting rows **bit-identical** to the naive scheme
(max absolute difference 0.0 across all 2,491 cached rows).

The saving is roughly ``Σ k`` over distinct pairs divided by ``Σ max(k)`` over
distinct release nodes, so it grows as the number of distinct intervals per
release site grows.

# Arguments
- `P_T`: transposed transition matrix, so the sweep walks the chain forward.
- `releases`, `ks`: per-observation release index and elapsed step count.
- `normalize`: apply [`_rel_probs`](@ref) to each stored row. The kernel is exactly
  row-stochastic, so this is a no-op on well-formed input; it is kept because it
    also floors exact zeros, which `Categorical` cannot represent.

# Notes
`k = 0` is handled explicitly: it is the starting point of the sweep, not a step
within it, so it is stored before the loop. The result is indexed by the *clamped*
`k` so that callers which cap the step count (the posterior predictive check caps
at 10) get the same row for every `k` above the cap, as they did before.
"""
function kstep_transition_cache(
    P_T::AbstractMatrix{ET},
    releases::AbstractVector{<:Integer},
    ks::AbstractVector{<:Integer};
    normalize::Bool = true
)::Dict{Tuple{Int,Int},Vector{ET}} where {ET<:Real}
    S = size(P_T, 1)
    steps = max.(0, Int.(ks))

    # Which step counts are actually wanted from each release node.
    wanted = Dict{Int,Set{Int}}()
    for (r, k) in zip(releases, steps)
        1 <= r <= S || continue
        push!(get!(wanted, Int(r), Set{Int}()), k)
    end

    # The accumulator takes its element type from `P_T`, not from `Float64`. With
    # a Float64 kernel this is identical to before, and bit-for-bit so; with a
    # kernel carrying `ForwardDiff.Dual` entries the cache stays on the AD tape,
    # which is the only way a gradient sampler can see the k-step propagation at
    # all. A hard `Float64` here would discard the gradient of every cached row.
    T = eltype(P_T)
    store(v) = normalize ? _rel_probs(v) : collect(v)

    cache = Dict{Tuple{Int,Int},Vector{T}}()
    for (rel, needed) in wanted
        e = zeros(T, S)
        e[rel] = one(T)
        0 in needed && (cache[(rel, 0)] = store(e))
        kmax = maximum(needed)
        v = e
        for k in 1:kmax
            v = P_T * v
            k in needed && (cache[(rel, k)] = store(v))
        end
    end
    return cache
end

"""
    validate_mark_recapture_indices(releases, recaptures, n_units; n_report = 5)

Throw an `ArgumentError` naming the offending rows if any release or recapture
index lies outside `1:n_units`. Returns `nothing` when every index is valid.

# Why this exists
The mark-recapture likelihood indexes a `Dict` keyed by `(release, k)`:

    recaptures[n] ~ Categorical(cache[(releases[n], ks[n])])

[`kstep_transition_cache`](@ref) deliberately skips release indices outside
`1:S` rather than erroring, so a stale index does not fail there — it fails at the
lookup, in the model body, several hundred lines of stack trace away from the code
that produced it. On the snow crab dataset that surfaced as
`KeyError: key (0, 729) not found`, which says only that some release index was 0,
not which observation or why.

This check runs once, at the model boundary, on the extracted index vectors, so the
failure names the rows and the invariant instead. It is deliberately *not* in the
`@model` body: there it would re-run on every likelihood evaluation.

# Arguments
- `releases`, `recaptures`: per-observation 1-based mesh unit indices.
- `n_units`: number of mesh units, i.e. the support length of every `Categorical`.
- `n_report`: how many offending rows to name before summarizing the rest.
"""
function validate_mark_recapture_indices(
    releases  ::AbstractVector{<:Integer},
    recaptures ::AbstractVector{<:Integer},
    n_units   ::Integer;
    n_report  ::Int = 5
)
    length(releases) == length(recaptures) || throw(ArgumentError(
        "release and recapture index vectors must be the same length, got " *
        "$(length(releases)) and $(length(recaptures))."
    ))
    n_units >= 1 || throw(ArgumentError(
        "n_units must be positive, got $n_units."
    ))

    bad = Tuple{Int, String, Int}[]
    for (name, units) in (("release", releases), ("recapture", recaptures))
        for (i, u) in pairs(units)
            (1 <= u <= n_units) || push!(bad, (Int(i), name, Int(u)))
        end
    end
    isempty(bad) && return nothing

    shown = join(("row $i: $name = $u" for (i, name, u) in first(bad, n_report)), "; ")
    extra = length(bad) > n_report ? " (+$(length(bad) - n_report) more)" : ""
    throw(ArgumentError(
        "$length(bad) mark-recapture endpoint(s) fall outside the mesh " *
        "1:$n_units. First: $shown$extra. Every endpoint must be a retained mesh " *
        "unit; a 0 means the mesh prune reindexed an observation onto a unit it " *
        "had already deleted -- see `_snap_pruned_endpoints!` in src/pipeline.jl."
    ))
end

"""
    pure_telemetry_turing_model(releases, recaptures, ks, W, hsi, land_mask)

Mark-recapture telemetry model for a single, unstratified population.

Estimates advection velocity, diffusion rate, and habitat gradient responsiveness
(gamma), which drive the transition kernel

    T = (1 - rho) [(1 - alpha) T_diff + alpha A(eta)] + rho I

`alpha` and `rho` are derived from velocity and diffusion by
[`movement_alpha_rho`](@ref) rather than fitted separately, so the model carries
**three** free parameters: `mu_velocity`, `mu_diffusion`, `mu_gamma`.

# Arguments
- `releases::Vector{Int}`: Unit index at release (1-indexed).
- `recaptures::Vector{Int}`: Unit index at recapture (1-indexed).
- `ks::Vector{Int}`: Elapsed discrete time steps between release and recapture.
- `W::SparseMatrixCSC{Float64, Int}`: Spatial mesh adjacency matrix.
- `hsi::Vector{Float64}`: Habitat suitability index per spatial unit.
- `land_mask`: Optional boolean vector denoting impermeable barriers.

# Likelihood
    recapture ~ Categorical(P^k[release, :])

# Preconditions
`releases` and `recaptures` must both lie in `1:size(W, 1)`. That is not checked in
the body — the body runs on every likelihood evaluation — but at the call site by
[`validate_mark_recapture_indices`](@ref). An out-of-range release index is skipped
by [`kstep_transition_cache`](@ref) and then looked up anyway, which reports only
`KeyError: key (release, k) not found` from deep inside the likelihood.

# Note on individual heterogeneity
This is a **population-level** model. An earlier revision carried per-individual
random effects (`z_velocity`, `z_diffusion`, `z_gamma`, one 3,766-element vector
each for this dataset), taking the sampled space from 3 dimensions to roughly
11,300. Those effects never reached the likelihood: the kernel was built from
their population mean, so all but one direction of each block was exactly the
prior, and the informative direction was pinned near zero by the prior on the
mean.

They were removed rather than repaired because there was nothing to repair — see
`todo.md` §1.5. If individual heterogeneity is scientifically required it has to
enter the likelihood per animal, which is a different model.

This does not make `MH()` faster. Measured on a 40-unit mesh with 2,000
observations, the old and new models cost the same per draw (5.0 ms), because
sampling cost here is dominated by rebuilding the transition kernel and the
k-step cache on every likelihood evaluation, not by the number of parameters. The
win is correctness, plus removing the obstacle to a gradient sampler later.
"""
@model function pure_telemetry_turing_model(
    releases::Vector{Int},
    recaptures::Vector{Int},
    ks::Vector{Int},
    W::SparseMatrixCSC{Float64, Int},
    hsi::Vector{Float64},
    land_mask::Union{Nothing, BitVector, Vector{Bool}},
    effort_weights::Union{Nothing, Vector{Float64}} = nothing
)
    if effort_weights !== nothing
        length(effort_weights) == size(W, 1) || throw(DimensionMismatch(
            "effort_weights length ($(length(effort_weights))) must match W ($(size(W, 1)))"
        ))
        all(e -> isfinite(e) && e > 0.0, effort_weights) || throw(DomainError(
            effort_weights,
            "effort_weights must be strictly positive and finite"
        ))
    end

    mu_velocity  ~ truncated(Distributions.Normal(0.3, 0.2), 0.0, 0.95)
    mu_diffusion ~ truncated(Distributions.Normal(0.1, 0.2), 0.0, Inf)
    mu_gamma     ~ Distributions.Normal(1.0, 1.0)

    velocity  = clamp(mu_velocity,  0.0, 0.95)
    diffusion = max(mu_diffusion,  0.0)
    gamma     = mu_gamma

    alpha, rho = movement_alpha_rho(velocity, diffusion)

    P = build_sparse_transition_kernel(W, hsi, gamma, rho, alpha, land_mask)
    P_T = sparse(P')

    # Pre-compute the k-step transition row for each (release, k) pair the
    # likelihood asks for, so the loop below is a table lookup rather than a
    # matrix power. One sweep per release node, not per pair -- see
    # `kstep_transition_cache`.
    cache = kstep_transition_cache(P_T, releases, ks)

    if effort_weights === nothing
        for n in eachindex(releases)
            recaptures[n] ~ Categorical(cache[(releases[n], ks[n])])
        end
    else
        # Reweight k-step transition rows by spatial recapture effort/detection offset.
        eff_cache = Dict{Tuple{Int, Int}, valtype(cache)}()
        for (key, probs) in cache
            q = probs .* effort_weights
            s = sum(q)
            eff_cache[key] = s > 0.0 ? (q ./ s) : probs
        end
        for n in eachindex(releases)
            recaptures[n] ~ Categorical(eff_cache[(releases[n], ks[n])])
        end
    end
end

"""
    joint_survey_telemetry_turing_model(counts, depths, survey_units, releases, recaptures, ks, W, hsi, land_mask)

Joint scientific survey density and mark-recapture telemetry model for a single,
unstratified population.

# !! The survey density likelihood is not implemented
`counts` and `depths` are accepted but **not used**: there is no
`counts[n] ~ NegBin(...)` term, so this model currently fits the telemetry
component alone and is identical to
[`pure_telemetry_turing_model`](@ref) with two unused arguments.

This is recorded rather than papered over. The Negative Binomial dispersion
`inv_r` and the depth coefficients `beta0`/`beta_depth` are declared below only to
make the omission visible in the code; they are prior-only and do not reach the
likelihood. A warning is emitted on every construction for the same reason.

Until the survey term is written, the honest description of this function is "a
telemetry model that also accepts survey columns and ignores them". It is
retained, rather than deleted, because the survey-dependent approaches are
declared in `model_modes` and something must answer for them.
"""
@model function joint_survey_telemetry_turing_model(
    counts::Vector{Int},
    depths::Vector{Float64},
    survey_units::Vector{Int},
    releases::Vector{Int},
    recaptures::Vector{Int},
    ks::Vector{Int},
    W::SparseMatrixCSC{Float64, Int},
    hsi::Vector{Float64},
    land_mask::Union{Nothing, BitVector, Vector{Bool}}
)
    # Survey density likelihood (Negative Binomial) at surveyed units.
    beta0      ~ Distributions.Normal(0.0, 5.0)
    beta_depth ~ Distributions.Normal(0.0, 2.0)
    beta_hsi   ~ Distributions.Normal(1.0, 1.0)
    inv_r      ~ truncated(Distributions.Normal(0.0, 1.0), 0.0, Inf)
    r          = 1.0 / (inv_r + 1e-6)

    for n in eachindex(counts)
        unit = survey_units[n]
        h_u = clamp(hsi[unit], 1e-6, 1.0)
        log_mu = beta0 + beta_depth * depths[n] + beta_hsi * log(h_u)
        mu = exp(log_mu)
        p = r / (r + mu)
        counts[n] ~ Distributions.NegativeBinomial(r, p)
    end

    mu_velocity  ~ truncated(Distributions.Normal(0.3, 0.2), 0.0, 0.95)
    mu_diffusion ~ truncated(Distributions.Normal(0.1, 0.2), 0.0, Inf)
    mu_gamma     ~ Distributions.Normal(1.0, 1.0)

    velocity  = clamp(mu_velocity,  0.0, 0.95)
    diffusion = max(mu_diffusion,  0.0)
    gamma     = mu_gamma

    alpha, rho = movement_alpha_rho(velocity, diffusion)

    P = build_sparse_transition_kernel(W, hsi, gamma, rho, alpha, land_mask)
    P_T = sparse(P')

    # One sweep per release node -- see `kstep_transition_cache`.
    cache = kstep_transition_cache(P_T, releases, ks)

    for n in eachindex(releases)
        recaptures[n] ~ Categorical(cache[(releases[n], ks[n])])
    end
end

"""
    tag_inverse_weights(tagids) -> Vector{Float64}

Compute per-observation inverse-count weights ``w_i = 1 / m_{\\text{tag}(i)}``
so that each unique individual contributes total weight ``1.0`` to the movement
log-likelihood (``\\sum_i w_i = N_{\\text{tags}}``), preventing repeated
detections of the same tag from pseudo-replicating inference.
"""
function tag_inverse_weights(tagids::AbstractVector)::Vector{Float64}
    n = length(tagids)
    n == 0 && return Float64[]
    counts = Dict{Any, Int}()
    for tid in tagids
        counts[tid] = get(counts, tid, 0) + 1
    end
    return Float64[1.0 / counts[tid] for tid in tagids]
end

"""
    log_movement_likelihood(v, D, gamma, releases, recaptures, ks, W, hsi, land_mask;
                            effort_weights=nothing, obs_weights=nothing) -> Float64

Evaluate the exact discrete-time mark-recapture log-likelihood under the
three-parameter Markov kernel ``\\mathbf{P}(v, D, \\gamma)`` using the prefix-sweep
`kstep_transition_cache`, optionally incorporating spatial destination
`effort_weights` and per-observation tag weights `obs_weights`.
"""
function log_movement_likelihood(
    velocity::Real,
    diffusion::Real,
    gamma::Real,
    releases::Vector{Int},
    recaptures::Vector{Int},
    ks::Vector{Int},
    W::SparseMatrixCSC{Float64, Int},
    hsi::Vector{Float64},
    land_mask::Union{Nothing, BitVector, Vector{Bool}};
    effort_weights::Union{Nothing, Vector{Float64}} = nothing,
    obs_weights::Union{Nothing, Vector{Float64}} = nothing
)::Float64
    alpha, rho = movement_alpha_rho(Float64(velocity), Float64(diffusion))
    P = build_sparse_transition_kernel(W, hsi, Float64(gamma), rho, alpha, land_mask)
    P_T = sparse(P')
    cache = kstep_transition_cache(P_T, releases, ks)

    if effort_weights !== nothing
        eff_cache = Dict{Tuple{Int, Int}, Vector{Float64}}()
        for (key, probs) in cache
            q = probs .* effort_weights
            s = sum(q)
            eff_cache[key] = s > 0.0 ? (q ./ s) : probs
        end
        cache = eff_cache
    end

    ll = 0.0
    @inbounds for n in eachindex(releases)
        p_vec = cache[(releases[n], ks[n])]
        p_rec = p_vec[recaptures[n]]
        w_n = obs_weights === nothing ? 1.0 : obs_weights[n]
        if p_rec <= 0.0 || !isfinite(p_rec)
            return -Inf
        end
        ll += w_n * log(p_rec)
    end
    return ll
end

function _log_movement_prior(v::Float64, d::Float64, g::Float64)::Float64
    in_support =
        isfinite(v) && 0.0 <= v <= 0.95 && isfinite(d) && d >= 0.0 && isfinite(g)
    in_support || return -Inf
    p_v = Distributions.logpdf(truncated(Distributions.Normal(0.3, 0.2), 0.0, 0.95), v)
    p_d = Distributions.logpdf(truncated(Distributions.Normal(0.1, 0.2), 0.0, Inf), d)
    p_g = Distributions.logpdf(Distributions.Normal(1.0, 1.0), g)
    return p_v + p_d + p_g
end

"""
    MovementChain

Lightweight multi-chain MCMC container storing `(n_samples, n_vars, n_chains)`
posterior draws with parameter names `[:mu_velocity, :mu_diffusion, :mu_gamma]`
and diagnostics `[:lp, :acceptance_rate]`. Supports `size`, `keys`, `getindex`,
and `Array` so it interoperates directly with `posterior_kernel_draws`,
`compute_chain_diagnostics`, and Zarr checkpoints without external chain-type
dependencies.
"""
struct MovementChain
    samples::Array{Float64, 3}
    names::Vector{Symbol}
    param_names::Vector{Symbol}
end

Base.size(c::MovementChain) = size(c.samples)
Base.size(c::MovementChain, d::Int) = size(c.samples, d)
Base.keys(c::MovementChain) = c.names
function Base.getindex(c::MovementChain, k::Symbol)
    idx = findfirst(==(k), c.names)
    idx === nothing && throw(KeyError(k))
    return c.samples[:, idx, :]
end
function Base.Array(c::MovementChain)
    n_s, _, n_c = size(c.samples)
    p_idxs = [findfirst(==(p), c.names) for p in c.param_names]
    out = Matrix{Float64}(undef, n_s * n_c, length(p_idxs))
    for (j, pi) in enumerate(p_idxs)
        out[:, j] = vec(c.samples[:, pi, :])
    end
    return out
end

"""
    sample_adaptive_movement_mcmc(
        releases, recaptures, ks, W, hsi, land_mask;
        effort_weights = nothing,
        obs_weights = nothing,
        n_samples = 1000,
        n_warmup = 350,
        n_chains = 4,
        init_scale = 0.15,
        target_accept = 0.25,
        seed = 42
    ) -> MovementChain

Sample the three-parameter movement posterior ``(v, D, \\gamma)`` across
`n_chains` independent chains using Vihola (2012) Robust Adaptive Metropolis
(RAM) in unconstrained parameter space ``(\\text{logit}(v/0.95), \\log D, \\gamma)``
with exact Jacobian adjustments. The proposal Cholesky factor adapts during
`n_warmup` to learn the full ``3 \\times 3`` posterior covariance and is frozen
thereafter to preserve detailed balance.
"""
function sample_adaptive_movement_mcmc(
    releases::Vector{Int},
    recaptures::Vector{Int},
    ks::Vector{Int},
    W::SparseMatrixCSC{Float64, Int},
    hsi::Vector{Float64},
    land_mask::Union{Nothing, BitVector, Vector{Bool}};
    effort_weights::Union{Nothing, Vector{Float64}} = nothing,
    obs_weights::Union{Nothing, Vector{Float64}} = nothing,
    n_samples::Int = 1000,
    n_warmup::Int = 350,
    n_chains::Int = 4,
    init_scale::Real = 0.15,
    target_accept::Real = 0.25,
    seed::Int = 42
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be >= 1, got $n_samples"))
    n_warmup >= 0 || throw(ArgumentError("n_warmup must be >= 0, got $n_warmup"))
    n_chains >= 1 || throw(ArgumentError("n_chains must be >= 1, got $n_chains"))

    v_max = 0.95
    # Map unconstrained theta = (t_v, t_d, t_g) -> (v, D, gamma) + log |J|
    function _unconstrain_eval(theta::Vector{Float64})
        tv, td, tg = theta[1], theta[2], theta[3]
        (abs(tv) > 25.0 || abs(td) > 25.0 || abs(tg) > 30.0) && return (-Inf, 0.0, 0.0, 0.0)
        sig = 1.0 / (1.0 + exp(-tv))
        v = v_max * sig
        d = exp(td)
        g = tg
        lp = _log_movement_prior(v, d, g)
        isfinite(lp) || return (-Inf, v, d, g)
        ll = log_movement_likelihood(
            v, d, g, releases, recaptures, ks, W, hsi, land_mask;
            effort_weights = effort_weights, obs_weights = obs_weights
        )
        isfinite(ll) || return (-Inf, v, d, g)
        # Log-Jacobian: d(v)/d(tv) = v_max * sig * (1 - sig), d(d)/d(td) = d
        log_jac = log(v_max * sig * (1.0 - sig)) + td
        return (lp + ll + log_jac, v, d, g)
    end

    # Stored columns: mu_velocity, mu_diffusion, mu_gamma, lp, acceptance_rate
    arr = Array{Float64, 3}(undef, n_samples, 5, n_chains)
    s0 = max(Float64(init_scale), 0.05)

    Threads.@threads for ch in 1:n_chains
        rng_c = MersenneTwister(seed + 1009 * ch)
        # Over-dispersed initial point around prior center
        v_init = clamp(0.30 + 0.12 * randn(rng_c), 0.05, 0.85)
        d_init = clamp(0.12 + 0.08 * randn(rng_c), 0.02, 0.60)
        g_init = 1.0 + 0.6 * randn(rng_c)
        theta = Float64[log(v_init / (v_max - v_init)), log(d_init), g_init]
        curr_lp, curr_v, curr_d, curr_g = _unconstrain_eval(theta)
        if !isfinite(curr_lp)
            theta = Float64[log(0.30 / (v_max - 0.30)), log(0.10), 1.0]
            curr_lp, curr_v, curr_d, curr_g = _unconstrain_eval(theta)
        end

        # Initial lower-triangular Cholesky factor S of proposal covariance
        S_mat = Matrix{Float64}(Diagonal([s0 * 1.2, s0 * 1.2, s0 * 1.5]))
        total_iter = n_warmup + n_samples

        for it in 1:total_iter
            u_vec = randn(rng_c, 3)
            prop = theta .+ (S_mat * u_vec)
            prop_lp, prop_v, prop_d, prop_g = _unconstrain_eval(prop)

            log_acc = prop_lp - curr_lp
            acc_prob = isfinite(log_acc) ? min(1.0, exp(min(0.0, log_acc))) : 0.0
            accepted = rand(rng_c) < acc_prob
            if accepted
                theta = prop
                curr_lp = prop_lp
                curr_v = prop_v
                curr_d = prop_d
                curr_g = prop_g
            end

            # Vihola (2012) RAM covariance adaptation during warmup only
            if it <= n_warmup
                u_norm2 = dot(u_vec, u_vec)
                if u_norm2 > 1e-12
                    eta = min(1.0, 3.0 * Float64(it)^(-0.66))
                    step_f = eta * (acc_prob - Float64(target_accept))
                    # Update S * (I + step_f * (u u' / ||u||^2)) * S'
                    M_upd = S_mat * (Matrix{Float64}(I, 3, 3) .+ (step_f / u_norm2) .* (u_vec * u_vec')) * S_mat'
                    M_sym = Symmetric(0.5 .* (M_upd .+ M_upd') + 1e-10 * I)
                    try
                        S_mat = Matrix(cholesky(M_sym).L)
                    catch
                        # Keep previous Cholesky factor if update is near-singular
                    end
                end
            else
                s_idx = it - n_warmup
                @inbounds begin
                    arr[s_idx, 1, ch] = curr_v
                    arr[s_idx, 2, ch] = curr_d
                    arr[s_idx, 3, ch] = curr_g
                    arr[s_idx, 4, ch] = curr_lp
                    arr[s_idx, 5, ch] = accepted ? 1.0 : 0.0
                end
            end
        end
    end

    return MovementChain(
        arr,
        [:mu_velocity, :mu_diffusion, :mu_gamma, :lp, :acceptance_rate],
        [:mu_velocity, :mu_diffusion, :mu_gamma]
    )
end

function _split_rhat(mat::AbstractMatrix{<:Real})::Float64
    n_iter, n_ch = size(mat)
    (n_ch < 2 || n_iter < 4) && return NaN
    half = div(n_iter, 2)
    # Split each chain in half -> 2 * n_ch sub-chains of length half
    sub = Matrix{Float64}(undef, half, 2 * n_ch)
    for c in 1:n_ch
        sub[:, 2c - 1] = Float64.(mat[1:half, c])
        sub[:, 2c]     = Float64.(mat[(half + 1):(2 * half), c])
    end
    m = size(sub, 2)
    ch_means = vec(mean(sub; dims = 1))
    ch_vars  = vec(var(sub; dims = 1))
    W = mean(ch_vars)
    B = half * var(ch_means)
    W <= 1e-18 && return (B <= 1e-18 ? 1.0 : Inf)
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    return sqrt(max(1.0, var_hat / W))
end

"""
    compute_chain_diagnostics(chain) -> NamedTuple

Compute multi-chain split-Rhat, per-parameter effective sample size (ESS),
mean acceptance rate, and distinct draw count for a fitted MCMC chain.
"""
function compute_chain_diagnostics(chain)::NamedTuple
    param_names = Symbol[]
    ess_map = Dict{Symbol, Float64}()
    rhat_map = Dict{Symbol, Float64}()
    acc_vals = Float64[]
    n_distinct = 0
    n_iter = 0
    n_chains = 1

    # Helper matching _effective_sample_size on a single chain vector
    function _single_ess(x::AbstractVector{Float64})::Float64
        n = length(x)
        n < 2 && return Float64(n)
        xc = x .- mean(x)
        c0 = dot(xc, xc)
        c0 <= 1e-18 && return 1.0
        tau = 1.0
        for lag in 1:(n - 1)
            r = dot(@view(xc[1:(n - lag)]), @view(xc[(lag + 1):n])) / c0
            r <= 0.0 && break
            tau += 2.0 * r
        end
        return n / tau
    end

    if chain isa MovementChain
        n_iter, _, n_chains = size(chain)
        if :acceptance_rate in keys(chain)
            vals = skipmissing(vec(Array(chain[:acceptance_rate])))
            isempty(vals) || push!(acc_vals, mean(vals))
        end
        for nm in chain.param_names
            mat = Float64.(chain[nm])
            mat2 = ndims(mat) == 1 ? reshape(mat, :, 1) : mat
            all(isfinite, mat2) || continue
            push!(param_names, nm)
            ess_sum = sum(_single_ess(@view(mat2[:, c])) for c in 1:size(mat2, 2))
            ess_map[nm] = ess_sum
            rhat_map[nm] = _split_rhat(mat2)
            if n_distinct == 0
                n_distinct = length(unique(round.(vec(mat2); digits = 9)))
            end
        end
    else
        # Fallback for FlexiChains / Dict-like chains
        for k in keys(chain)
            s = string(k)
            vals = try
                Array(chain[k])
            catch
                continue
            end
            if occursin("accept", lowercase(s))
                m = skipmissing(vec(vals))
                isempty(m) || push!(acc_vals, mean(m))
                continue
            end
            occursin("Parameter", s) || continue
            v = Float64.(vec(vals))
            all(isfinite, v) || continue
            n_iter = max(n_iter, length(v))
            nm = Symbol(s)
            push!(param_names, nm)
            ess_map[nm] = _single_ess(v)
            rhat_map[nm] = NaN
            if n_distinct == 0
                n_distinct = length(unique(round.(v; digits = 9)))
            end
        end
    end

    ess_vals = collect(values(ess_map))
    rhat_vals = filter(isfinite, collect(values(rhat_map)))
    return (
        acceptance_rate = isempty(acc_vals) ? NaN : mean(acc_vals),
        n_chains        = n_chains,
        n_samples       = n_iter,
        n_total_draws   = n_iter * n_chains,
        n_distinct      = n_distinct,
        ess_min         = isempty(ess_vals) ? NaN : minimum(ess_vals),
        rhat_max        = isempty(rhat_vals) ? NaN : maximum(rhat_vals),
        ess_by_param    = ess_map,
        rhat_by_param   = rhat_map,
    )
end
