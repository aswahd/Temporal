"""Bounded spatial-feature MMR support selection."""

import torch

from temporal.retrieval.features import pointwise_similarity


def select_mmr(
    features,
    query,
    count,
    relevance_weight=0.7,
    anchor=None,
    candidate_cap=None,
):
    # features: (N,C,H,W), query/anchor: (C,H,W), pointwise channel-normalized.
    if not 0 <= relevance_weight <= 1 or count < 1 or features.shape[0] < count:
        raise ValueError("invalid MMR weight/count or insufficient candidates")
    if candidate_cap is not None and candidate_cap < count:
        raise ValueError("MMR candidate cap must be at least the requested count")

    relevance = pointwise_similarity(features, query)
    candidate_positions = torch.arange(features.shape[0], device=features.device)
    if candidate_cap is not None and candidate_cap < features.shape[0]:
        # Retrieve by query relevance first, then diversify only this bounded bank.
        candidate_positions = torch.argsort(relevance, descending=True, stable=True)[:candidate_cap]
        features = features[candidate_positions]
        relevance = relevance[candidate_positions]

    redundancy = torch.zeros_like(relevance) if anchor is None else pointwise_similarity(features, anchor)
    available = torch.ones(features.shape[0], dtype=torch.bool, device=relevance.device)
    selected = []
    for _ in range(count):
        scores = relevance_weight * relevance - (1 - relevance_weight) * redundancy
        position = int(scores.masked_fill(~available, -torch.inf).argmax())
        available[position] = False
        similarities = pointwise_similarity(features, features[position])
        redundancy = similarities if not selected and anchor is None else torch.maximum(redundancy, similarities)
        selected.append(int(candidate_positions[position]))
    return selected
