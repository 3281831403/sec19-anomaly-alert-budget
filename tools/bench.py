"""Benchmark the current implementation at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints the measured quality and size together with the
two acceptance thresholds and a per-case verdict.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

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


def run(scale):
    spec = SCALES[scale]
    print("scale=%s dists=%s params=%s" % (scale, spec["dists"], spec["params"]))
    failures = 0
    for offset, dist in enumerate(spec["dists"]):
        seed = 7000 + 13 * offset
        quality, size = measure(mod, seed, dist, **spec["params"])
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        verdict = "ok" if (quality_ok and size_ok) else "FAIL"
        print(
            "  dist=%d quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                verdict,
            )
        )
        if not (quality_ok and size_ok):
            failures += 1
    print("  summary: %d/%d cases pass" % (len(spec["dists"]) - failures, len(spec["dists"])))
    return 0 if failures == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
