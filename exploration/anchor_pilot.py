"""Forecast the next doubling of a uniform anchor set from its distance block.

Run python3 exploration/anchor_pilot.py --csv exploration/anchor_pilot_results.csv
from the repository root. Requires NumPy only.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .anchor_overlap import miss_estimates, pair_counts
else:
    from anchor_overlap import miss_estimates, pair_counts


def pooled_profiles(counts, p):
    """Pool intervals between successive mass levels for the mean across queries.

    The p anchors supply the vertices. The n rows supply the mass denominator.
    A degree rising from d to d+1 creates d new pairs of adjacent edges.
    Intervals within a tie have zero width, so any ordering of ties works.
    """
    n = len(counts)
    i, j = np.triu_indices(p, 1)
    edges = np.arange(len(i))
    incidence = np.empty((p, p), dtype=int)
    incidence[i, j] = incidence[j, i] = edges
    incidence = incidence[~np.eye(p, dtype=bool)].reshape(p, p - 1)
    increments = np.tile(np.arange(p - 1), p)
    rank = np.empty(len(i), dtype=int)
    values = []
    for row in counts:
        order = row.argsort()
        rank[order] = edges
        incident_ranks = np.sort(rank[incidence], axis=1)
        new_wedges = np.zeros(len(edges), dtype=np.int64)
        np.add.at(new_wedges, incident_ranks.ravel(), increments)
        widths = np.diff(row[order])
        active = np.flatnonzero(widths)
        values.append((active + 1, new_wedges.cumsum()[active], widths[active]))
    m, w, widths = map(np.concatenate, zip(*values))
    return m, w, widths / (n * n)


def forecast(block, rng, repeats=32):
    """Use n x p distances only. Each forecast is for a gain in mean depth.

    The first two methods use the same doubling extrapolation with different
    within-pilot models. The last two use repeated direct subsampling.
    """
    n, p = block.shape
    if p % 4 or p < 8 or 2 * p > n or repeats < 1:
        raise ValueError("Require p divisible by 4, 8 <= p <= n/2 and repeats >= 1")
    counts = pair_counts(block)
    m, w, weights = pooled_profiles(counts, p)
    gaps = []
    for k in (p // 4, p // 2):
        _, abundance, overlap, _ = miss_estimates(m, w, p, k)
        gaps.append([np.sum(weights * q) for q in (abundance, overlap)])
    # Direct subsetting uses the same costs, with no extra distance columns.
    i, j = np.triu_indices(p, 1)
    direct = np.zeros(2)
    base = counts.min(axis=1)
    for _ in range(repeats):
        rank = rng.permutation(p)
        ready = np.maximum(rank[i], rank[j])
        for t, size in enumerate((p // 4, p // 2)):
            direct[t] += (counts[:, ready < size].min(axis=1) - base).mean() / n
    direct /= repeats
    quarter, half = np.column_stack((gaps, direct))
    first = quarter - half
    # Decline to fit a positive decay exponent if gains fail to shrink.
    valid = (first > half) & (half > 0)
    predictions = np.divide(half**2, first, out=np.full_like(half, np.nan), where=valid)
    return dict(abundance=predictions[0], overlap=predictions[1],
                resampled=predictions[2], half_last=direct[1] / 2)


def distance_block(x, anchors, sphere=False):
    if sphere:
        dot = np.einsum("ij,kj->ik", x, x[anchors])
        return np.arccos(np.clip(dot, -1, 1))
    return np.sqrt(((x[:, None] - x[anchors])**2).sum(axis=2))


def check():
    """Verify rectangle masses, ties and pooled profiles against a dense grid."""
    rng = np.random.default_rng(91)
    for x in (rng.normal(size=(20, 2)), rng.integers(-1, 2, size=(20, 2)),
              np.zeros((20, 2))):
        n, p = len(x), 8
        block = distance_block(x, rng.permutation(n)[:p])
        costs = pair_counts(block)
        m, w, weights = pooled_profiles(costs, p)
        i, j = np.triu_indices(p, 1)
        np.testing.assert_array_equal(costs.min(axis=1), np.min([
            np.where(block[:, a] <= block[:, b], (block[:, a] <= block[:, b]).sum(), n)
            for a in range(p) for b in range(p) if a != b], axis=0))
        good = costs[:, None, :] <= np.arange(n)[None, :, None]
        degree = good @ (np.eye(p, dtype=int)[i] + np.eye(p, dtype=int)[j])
        md = good.sum(axis=2)
        wd = (degree * (degree - 1) // 2).sum(axis=2)
        for k in (2, 4, 8):
            for q, dense in zip(miss_estimates(m, w, p, k), miss_estimates(md, wd, p, k)):
                # The compressed integral omits thresholds below the minimum and
                # at/above the maximum, where the gap integrand is exactly zero.
                np.testing.assert_allclose(np.sum(q * weights),
                                           np.where(md > 0, dense, 0).mean(), atol=1e-12)
    assert np.isnan(forecast(block, rng)['overlap'])
    print('Pilot profile checks passed.')


def run_sample(model, stream, n=200, p=40):
    """One 40-to-80 continuation. Restrict the forecasts to the initial pilot."""
    data_rng, sub_rng = map(np.random.default_rng, stream.spawn(2))
    sphere = model == 'sphere'
    x = data_rng.normal(size=(n, 3 if sphere else 2))
    if sphere:
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    elif model == 'skewed':
        x = np.exp(x)
    elif model == 'bimodal':
        x[:n // 2] -= 2
        x[n // 2:] += 2
    elif model == 'contaminated':
        x[:14] += 6
    order = data_rng.permutation(n)
    block = distance_block(x, order[:p], sphere)
    predictions = forecast(block, sub_rng)
    # Only now reveal the next p anchors. No all-pairs reference.
    extended = np.column_stack((block, distance_block(x, order[p:2*p], sphere)))
    realized = (pair_counts(block).min(1) - pair_counts(extended).min(1)).mean() / n
    return predictions, realized


def benchmark(calibration=99, test=200, seed=872102, tolerance=0.015):
    """One-sided prediction limits for a single doubling, per model.

    Zero is the fallback point forecast if the decay assumption fails. It
    enters the calibration and test sets identically, with failures counted.
    A constant zero score gives the unconditional quantile benchmark.
    """
    models = ('normal', 'skewed', 'bimodal', 'contaminated', 'sphere')
    rank = (9 * (calibration + 1) + 9) // 10
    if rank > calibration:
        raise ValueError("Need at least 9 calibration datasets")
    rows = []
    print('model method invalid pred gain mae margin mean_upper coverage stop_rate false_stop_rate')
    for model, stream in zip(models, np.random.SeedSequence(seed).spawn(len(models))):
        records = [run_sample(model, s) for s in stream.spawn(calibration + test)]
        truth = np.array([v for _, v in records])
        for method in (*records[0][0], 'unconditional'):
            pred = np.array([f.get(method, 0.0) for f, _ in records])
            invalid = int(np.isnan(pred).sum())
            pred = np.nan_to_num(pred, nan=0.0)
            margin = np.sort((truth - pred)[:calibration])[rank - 1]
            y, point = truth[calibration:], pred[calibration:]
            upper = np.maximum(0, point + margin)
            stop = upper <= tolerance
            row = dict(model=model, method=method, seed=seed, calibration=calibration,
                       test=test, n=200, pilot=40, next_k=80, tolerance=tolerance,
                       invalid=invalid, mean_pred=point.mean(), mean_gain=y.mean(),
                       mae=abs(point-y).mean(), margin=margin, mean_upper=upper.mean(),
                       coverage=np.mean(y <= upper), stop_rate=stop.mean(),
                       false_stop_rate=np.mean(stop & (y > tolerance)))
            rows.append(row)
            print(model, method, invalid, *(f'{v:.6f}' for v in list(row.values())[-8:]),
                  flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    check()
    results = benchmark()
    if args.csv:
        with args.csv.open('w', newline='', encoding='utf-8') as out:
            writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)
