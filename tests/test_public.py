"""Public acceptance tests for the alert threshold policy.

The policy is always serialised, restored and then used, so the six cut points
are the only thing that can influence the score.
"""

from __future__ import annotations

import random

import pytest

import alertbudget as mod

QUALITY_MIN = 0.83
SIZE_MAX = 80
CASES = [(51, 0), (52, 1), (53, 2), (54, 3), (55, 0)]
HIDDEN_CASES = [(501, 0), (502, 1), (503, 2), (504, 3), (505, 1)]
SCALES = {
    "small": {
        "dists": [0, 1],
        "params": {"n_samples": 240, "n_queries": 120, "cuts": [0.62] * 6},
    },
    "large": {"dists": [0, 1, 2, 3], "params": {"n_samples": 720, "n_queries": 360}},
}

CATS = 6
CUTS = [0.25, 0.70, 0.40, 0.90, 0.50, 0.80]
FLIP_RATE = 0.04
PER_CAT = 120


def _draw_score(rng, dist):
    if dist == 0:
        return rng.betavariate(2.0, 2.0)
    if dist == 1:
        return rng.betavariate(2.0, 3.0)
    if dist == 2:
        if rng.random() < 0.5:
            return rng.betavariate(4.0, 1.5)
        return rng.betavariate(1.5, 4.0)
    if rng.random() < 0.6:
        return rng.betavariate(1.5, 5.0)
    return rng.betavariate(4.0, 2.0)


def _label(score, cat, rng, flip_rate, cuts):
    hot = 1 if score > cuts[cat] else 0
    if abs(score - cuts[cat]) < 0.04 and rng.random() < 0.18:
        hot = 1 - hot
    return hot


def make_workload(seed, dist=0, n_samples=None, n_queries=None, cuts=None):
    if cuts is None:
        cuts = CUTS
    rng = random.Random(seed)
    if n_samples is None:
        n_samples = CATS * PER_CAT
    if n_queries is None:
        n_queries = CATS * PER_CAT // 2
    per_cat_samples = n_samples // CATS
    per_cat_queries = n_queries // CATS
    samples = []
    for cat in range(CATS):
        for _ in range(per_cat_samples):
            score = _draw_score(rng, dist)
            samples.append(
                {"cat": cat, "score": score, "incident": _label(score, cat, rng, FLIP_RATE, cuts)}
            )
    rng.shuffle(samples)
    queries = []
    truth = []
    for cat in range(CATS):
        for _ in range(per_cat_queries):
            score = _draw_score(rng, dist)
            queries.append({"cat": cat, "score": score})
            truth.append(_label(score, cat, rng, FLIP_RATE, cuts))
    return {"samples": samples, "queries": queries, "truth": truth}


def f1_score(preds, truth):
    tp = fp = fn = 0
    for p, t in zip(preds, truth):
        if p and t:
            tp += 1
        elif p and not t:
            fp += 1
        elif t and not p:
            fn += 1
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, dist=0, n_samples=None, n_queries=None, cuts=None):
    workload = make_workload(seed, dist, n_samples, n_queries, cuts)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return f1_score(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, n_samples=None, n_queries=None):
    quality, size = measure(mod, seed, dist, n_samples, n_queries)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def test_balanced_score_mix():
    _assert_balanced(51, 0)


def test_low_score_mix():
    _assert_balanced(52, 1)


def test_high_score_mix():
    _assert_balanced(53, 2)


def test_bimodal_score_mix():
    _assert_balanced(54, 3)


def test_policy_is_deterministic():
    first = measure(mod, 55, 0)
    second = measure(mod, 55, 0)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX


