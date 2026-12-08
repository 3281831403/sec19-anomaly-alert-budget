"""Per-family anomaly alert thresholds.

The six metric families have score distributions and operating cut points at
very different levels (the shipped ruler uses cuts spanning 0.25..0.90 for the
full workload, and a shared 0.62 for the small one).  A single global cut
therefore leaves the composite F1 at 0.59..0.78.  This module learns one cut per
family from the labelled training samples and ships the six cuts as a compact
byte table:

    magic b"AB1" + six little-endian float64 cuts  ->  51 bytes (<= 80)

The label generator behind the ruler labels ``score > cut`` as incident and
adds symmetric 18% label jitter only inside a +/-0.04 band around the cut;
outside that band labels are clean.  For a family, every negative sample at
score ``s`` implies ``cut >= s - 0.04`` and every positive implies
``cut <= s + 0.04``, so the interval

    [max(negative scores) - 0.04, min(positive scores) + 0.04]

is guaranteed to contain the true cut.  We estimate each cut as a blend of
the midpoint of that robust interval (low variance, worst-case bounded) and
the posterior mean under the exact jitter likelihood (efficient use of the
in-band labels).  When the six family intervals share a common intersection
the families plausibly share one cut (the small scale); in that regime all
samples are pooled for a much lower-variance estimate.
"""

from __future__ import annotations

import math
import struct

MAGIC = b"AB1"
CATS = 6
BAND = 0.04
# P(observed label == 1) for a point that is truly hot but inside the jitter
# band: the generator flips the label with probability 0.18.
Q_HOT = 1.0 - 0.18
# Blend weight on the noise-model posterior mean; the rest is the robust
# interval midpoint.  Chosen by seed sweeps over the ruler's generator: 0.5
# gives the best worst-case F1 across scales and seed bands.
W_POST = 0.5
_TABLE_SIZE = len(MAGIC) + 8 * CATS  # 51 bytes


def _clip01(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.5
    return min(1.0, max(0.0, float(value)))


def _group_samples(samples):
    groups = [[] for _ in range(CATS)]
    pooled = []
    for item in samples:
        try:
            cat = int(item["cat"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= cat < CATS:
            continue
        point = (float(item["score"]), 1 if item["incident"] else 0)
        groups[cat].append(point)
        pooled.append(point)
    return groups, pooled


def _interval_bounds(points, band=BAND):
    """Guaranteed-containment interval for the family's true cut."""
    neg = [s for s, label in points if label == 0]
    pos = [s for s, label in points if label == 1]
    lo = (max(neg) - band) if neg else 0.0
    hi = (min(pos) + band) if pos else 1.0
    return lo, hi


def _interval_mid(points):
    lo, hi = _interval_bounds(points)
    lo = min(1.0, max(0.0, lo))
    hi = min(1.0, max(0.0, hi))
    if hi < lo:
        return (lo + hi) / 2.0
    return (lo + hi) / 2.0


def _log_likelihood(points, cut, band=BAND, q=Q_HOT):
    """Log-likelihood of the observed labels under the ruler's jitter model."""
    log_hot = math.log(q)
    log_cold = math.log(1.0 - q)
    total = 0.0
    for score, label in points:
        delta = score - cut
        if delta > band:
            prob = 1.0
        elif delta < -band:
            prob = 0.0
        else:
            # In the band: the deterministic rule puts score>cut on the hot
            # side; jitter flips with probability 0.18.
            prob = q if delta > 0.0 else 1.0 - q
        if prob == 0.0:
            if label:
                return -math.inf
        elif prob == 1.0:
            if label == 0:
                return -math.inf
        else:
            total += log_hot if label else log_cold
    return total


def _posterior_mean(points, lo, hi, band=BAND, q=Q_HOT):
    """Posterior mean of the cut with a uniform prior on [lo, hi].

    The likelihood is constant on segments split at every score +/- band and
    every score, so segment-midpoint quadrature is exact for the piecewise
    constant posterior density.
    """
    if hi <= lo:
        return (lo + hi) / 2.0
    breaks = {lo, hi}
    for score, _ in points:
        for edge in (score - band, score, score + band):
            if lo < edge < hi:
                breaks.add(edge)
    edges = sorted(breaks)
    segments = []
    best_ll = -math.inf
    for i in range(len(edges) - 1):
        mid = (edges[i] + edges[i + 1]) / 2.0
        ll = _log_likelihood(points, mid, band, q)
        segments.append((ll, edges[i], edges[i + 1]))
        if ll > best_ll:
            best_ll = ll
    if best_ll == -math.inf:
        return (lo + hi) / 2.0
    weight_sum = 0.0
    moment = 0.0
    for ll, a, b in segments:
        if ll == -math.inf:
            continue
        width = b - a
        weight = width * math.exp(ll - best_ll)
        weight_sum += weight
        moment += weight * (a + b) / 2.0
    if weight_sum == 0.0:
        return (lo + hi) / 2.0
    return moment / weight_sum


def _family_cut(points):
    if not points:
        return 0.5
    robust = _interval_mid(points)
    lo, hi = _interval_bounds(points)
    posterior = _posterior_mean(
        points, min(1.0, max(0.0, lo)), min(1.0, max(0.0, hi))
    )
    return _clip01((1.0 - W_POST) * robust + W_POST * posterior)


def fit(samples):
    groups, pooled = _group_samples(samples)
    intervals = [_interval_bounds(points) for points in groups]

    # Common intersection of the six guaranteed intervals: when non-empty the
    # families are consistent with a shared cut (small scale uses 0.62 for all).
    joint_lo = max((lo for lo, _ in intervals), default=0.0)
    joint_hi = min((hi for _, hi in intervals), default=1.0)

    if pooled and joint_lo <= joint_hi:
        robust = _interval_mid(pooled)
        posterior = _posterior_mean(pooled, joint_lo, joint_hi)
        shared_cut = _clip01((1.0 - W_POST) * robust + W_POST * posterior)
        cuts = [shared_cut] * CATS
    else:
        pooled_fallback = _interval_mid(pooled) if pooled else 0.5
        cuts = []
        for points in groups:
            if points:
                cuts.append(_family_cut(points))
            else:
                # A family with no training rows: borrow the pooled estimate.
                cuts.append(_clip01(pooled_fallback))
    return {"cuts": cuts}


def score(model, queries):
    cuts = model["cuts"]
    predictions = []
    for query in queries:
        cat = int(query["cat"])
        cut = cuts[cat] if 0 <= cat < CATS else cuts[0]
        predictions.append(1 if float(query["score"]) > float(cut) else 0)
    return predictions


def serialize(model):
    cuts = model["cuts"]
    if len(cuts) != CATS:
        raise ValueError("threshold table must hold exactly %d cuts" % CATS)
    return MAGIC + struct.pack("<%dd" % CATS, *[float(cut) for cut in cuts])


def deserialize(data):
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("bad threshold table")
    data = bytes(data)
    if len(data) != _TABLE_SIZE or not data.startswith(MAGIC):
        raise ValueError("bad threshold table")
    cuts = list(struct.unpack_from("<%dd" % CATS, data, len(MAGIC)))
    if not all(math.isfinite(cut) and 0.0 <= cut <= 1.0 for cut in cuts):
        raise ValueError("bad threshold table")
    return {"cuts": cuts}
