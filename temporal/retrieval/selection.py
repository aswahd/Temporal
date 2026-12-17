"""Shared patient-disjoint image-context selection."""

import random

import torch

from temporal.retrieval.features import pointwise_similarity
from temporal.retrieval.mmr import select_mmr


def random_support_indices(sample_ids, group_ids, positive, query_id, query_group, count, rng=random):
    """Positive first; exclude every image belonging to the query patient."""
    if len(sample_ids) != len(group_ids) or len(sample_ids) != len(positive):
        raise ValueError("sample IDs, group IDs, and presence flags must have equal length")
    eligible = [
        i
        for i, (sample_id, group_id) in enumerate(zip(sample_ids, group_ids))
        if sample_id != query_id and group_id != query_group
    ]
    anchors = [i for i in eligible if positive[i]]
    if count < 1 or len(eligible) < count or not anchors:
        raise ValueError("insufficient distinct images or no positive anchor")
    anchor = rng.choice(anchors)
    remaining = [i for i in eligible if i != anchor]
    # Shuffle once, then take prefixes so a shared RNG seed gives nested sets.
    rng.shuffle(remaining)
    return [anchor, *remaining[: count - 1]]


@torch.inference_mode()
def rank_mmr_supports(
    bank,
    query_feature,
    positive_indices,
    eligible,
    count,
    candidate_cap=100,
    relevance_weight=0.7,
    chunk_size=256,
):
    """Return a nested MMR selection ranking and query-relevance scores.

    bank: (N,C,H,W), typically CPU/mmap float16, channel-normalized per pixel.
    query_feature: (C,H,W), on the device used for similarity computation.
    positive_indices: bank indices with target-positive AVAILABLE SUPPORT annotations.
    eligible: bank indices; caller excludes the complete query-patient group.
    At most candidate_cap images enter the iterative MMR loop, INCLUDING the seed.
    """
    if count < 1 or candidate_cap < count or len(eligible) < count or chunk_size < 1:
        raise ValueError("invalid count/cap/chunk size or insufficient support images")
    if len(set(eligible)) != len(eligible) or any(i < 0 or i >= len(bank) for i in positive_indices):
        raise ValueError("duplicate eligible indices or positive support index outside the bank")
    if not 0 <= relevance_weight <= 1:
        raise ValueError("relevance_weight must be in [0,1]")
    anchors = [i for i in eligible if i in positive_indices]
    if not anchors:
        raise ValueError("no target-positive support distinct from the query")
    # Only scalar scores are O(N). Never gather bank[eligible] in one operation.
    scores = torch.full((len(bank),), -torch.inf, device=query_feature.device)
    for start in range(0, len(eligible), chunk_size):
        ids = eligible[start : start + chunk_size]
        chunk = bank[ids].to(query_feature.device)
        scores[ids] = pointwise_similarity(chunk, query_feature, chunk_size)
    return rank_mmr_supports_from_scores(
        bank,
        query_feature,
        positive_indices,
        eligible,
        scores,
        count,
        candidate_cap=candidate_cap,
        relevance_weight=relevance_weight,
    )


@torch.inference_mode()
def rank_mmr_supports_from_scores(
    bank,
    query_feature,
    positive_indices,
    eligible,
    scores,
    count,
    candidate_cap=100,
    relevance_weight=0.7,
):
    """Select supports after the query-to-bank scores have been computed once.

    ``scores`` has one value per row in ``bank``. This avoids rescanning the
    full support bank for every target class and selector.
    """
    if scores.ndim != 1 or scores.shape[0] != len(bank):
        raise ValueError("scores must contain one value per bank row")
    if count < 1 or candidate_cap < count or len(eligible) < count:
        raise ValueError("invalid count/cap or insufficient candidates")
    if not 0 <= relevance_weight <= 1:
        raise ValueError("relevance_weight must be in [0,1]")
    anchors = [i for i in eligible if i in positive_indices]
    if not anchors:
        raise ValueError("no target-positive support distinct from the query")
    # Continuous feature scores do not tie in practice. Top-k avoids sorting
    # the entire support pool for every target while retaining the fixed cap.
    seed = anchors[int(scores[anchors].argmax())]
    shortlist_positions = torch.topk(
        scores[eligible], k=min(candidate_cap, len(eligible)), sorted=True
    ).indices.tolist()
    shortlist = [eligible[p] for p in shortlist_positions]
    if seed not in shortlist:
        # Replace, do not append: total shortlist remains <= candidate_cap.
        shortlist[-1] = seed
    if count == 1:
        return [seed], scores
    remaining = [i for i in shortlist if i != seed]
    if relevance_weight == 1.0:
        return [seed, *remaining[: count - 1]], scores
    positions = select_mmr(
        bank[remaining].to(query_feature.device),
        query_feature,
        count - 1,
        relevance_weight=relevance_weight,
        anchor=bank[seed].to(query_feature.device),
    )
    return [seed, *(remaining[p] for p in positions)], scores


def order_mmr_supports(selected, positive_indices, relevance):
    """Positive presentation anchor first; increasing similarity afterwards.

    Call AFTER taking the K-prefix of the MMR selection ranking.
    Choose the least-similar selected positive as the presentation anchor so the
    most similar support can be last whenever feasible. If the sole positive is
    also the unique most-similar support, positive-first takes precedence; never
    duplicate an image or force extra positive/negative samples to resolve this.
    The MMR seed and the presentation anchor are different concepts.
    """
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("selected must contain distinct support indices")
    anchors = [i for i in selected if i in positive_indices]
    if not anchors:
        raise ValueError("selected set has no positive anchor")
    score = {i: float(relevance[i]) for i in selected}
    anchor = min(anchors, key=lambda i: (score[i], i))
    remaining = sorted((i for i in selected if i != anchor), key=lambda i: (score[i], i))
    return [anchor, *remaining]
