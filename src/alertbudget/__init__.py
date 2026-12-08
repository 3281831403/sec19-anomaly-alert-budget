"""Anomaly alert thresholds (current build).

One global cut point is applied to every metric family.  That is easy to audit
and works while the families behave alike, but it cannot serve families whose
score distributions sit at different levels.
"""

from __future__ import annotations

_MISS = 0.5


def _best_cut(scores):
    ordered = sorted(scores)
    total = len(ordered)
    total_pos = sum(1 for _, label in ordered if label)
    if total_pos == 0:
        return 1.0
    total_neg = total - total_pos
    best_f1 = -1.0
    best_cut = ordered[-1][0] + 1.0
    below_pos = 0
    below_neg = 0
    for index in range(total):
        if ordered[index][1]:
            below_pos += 1
        else:
            below_neg += 1
        tp = total_pos - below_pos
        fn = below_pos
        fp = total_neg - below_neg
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp) / denom if denom else 0.0
        if f1 > best_f1:
            best_f1 = f1
            if index + 1 < total:
                best_cut = (ordered[index][0] + ordered[index + 1][0]) / 2.0
            else:
                best_cut = ordered[index][0] + 1.0
    return best_cut


def fit(samples):
    scored = [(float(s["score"]), 1 if s["incident"] else 0) for s in samples]
    return {"cut": _best_cut(scored)}


def score(model, queries):
    cut = model["cut"]
    return [1 if float(q["score"]) > cut else 0 for q in queries]


def serialize(model):
    import struct

    return b"AB0" + struct.pack("<f", float(model["cut"]))


def deserialize(data):
    import struct

    if not data.startswith(b"AB0") or len(data) != 7:
        raise ValueError("bad threshold table")
    return {"cut": struct.unpack("<f", data[3:])[0]}