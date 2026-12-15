"""Finite k-of-n depth error from abundance and overlap. NumPy only.

Run python3 exploration/anchor_overlap.py --csv exploration/anchor_overlap_results.csv
from the repository root. The experiment uses full profiles for validation.
"""

import argparse
import csv
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np


def pair_counts(dist):
    """Integer masses for all n queries, using only the supplied anchor columns."""
    n, p = dist.shape
    i, j = np.triu_indices(p, 1)
    left = dist[:, i] <= dist[:, j]
    right = dist[:, i] >= dist[:, j]
    return np.minimum(np.where(left, left.sum(0), n),
                      np.where(right, right.sum(0), n))


def profiles(counts, n):
    """Edge counts and unordered pairs of adjacent edges at levels 0,...,n-1."""
    i, j = np.triu_indices(n, 1)
    edges = np.empty((len(counts), n), dtype=np.int64)
    wedges = np.empty_like(edges)
    for q, costs in enumerate(counts):
        # Histogram each vertex's incident costs, then increase the threshold.
        labels = np.concatenate((i * (n + 1) + costs, j * (n + 1) + costs))
        hist = np.bincount(labels, minlength=n * (n + 1)).reshape(n, n + 1)
        degree = hist[:, :n].cumsum(axis=1)
        edges[q] = degree.sum(axis=0) // 2
        wedges[q] = (degree * (degree - 1)).sum(axis=0) // 2
    return edges, wedges


def moments(m, w, n, k):
    """First and second factorial moments of the induced edge count."""
    def inclusion(r):
        return comb(k, r) / comb(n, r) if min(k, n) >= r else 0.0

    mu = m * inclusion(2)
    nu = 2 * w * inclusion(3) + (m * (m - 1) - 2 * w) * inclusion(4)
    return mu, nu


def miss_bounds(m, w, n, k):
    """Extremal zero probabilities given the moments and count range."""
    mu, nu = moments(m, w, n, k)
    cap = np.maximum(1, np.minimum(m, comb(k, 2)))
    r = np.floor(1 + np.divide(nu, mu, out=np.zeros_like(mu), where=mu > 0))
    lower = np.maximum(0, 1 - mu + nu / cap)
    upper = 1 - 2 * mu / (r + 1) + nu / (r * (r + 1))
    return np.clip(lower, 0, 1), np.clip(upper, 0, 1)


def miss_estimates(m, w, n, k):
    """Return bounds and model probabilities at the supplied thresholds."""
    if not 2 <= k <= n:
        raise ValueError("Require 2 <= k <= n")
    mu, nu = moments(m, w, n, k)
    lo, hi = miss_bounds(m, w, n, k)
    # Multiple independent random j-subsets can be embedded in one k-subset.
    for blocks in range(2, k // 2 + 1):
        _, bound = miss_bounds(m, w, n, k // blocks)
        hi = np.minimum(hi, bound**blocks)
    hi = np.maximum(lo, hi)
    # Approximate (variance - mean) / mean**2 as constant under tilting.
    eta = np.divide(nu, mu, out=np.zeros_like(mu), where=mu > 0) - mu
    scale = np.ones_like(mu)
    live = (eta > -1) & (np.abs(eta) > 1e-10)
    scale[live] = np.log1p(eta[live]) / eta[live]
    scale[eta <= -1] = np.inf
    pred = np.clip(np.exp(-mu * scale), lo, hi)
    # Reference model: randomly permute all pair costs among the edges.
    total = comb(n, 2)
    draws = comb(k, 2)
    null = np.ones(total + 1)
    idx = np.arange(total)
    null[1:] = np.cumprod(np.maximum(0, 1 - draws / (total - idx)))
    return lo, null[m], pred, hi


def estimate(m, w, n, k):
    """Return per-query mean gaps. Input is a pair of full count profiles."""
    # m=0 corresponds to thresholds BELOW the all-pairs depth.
    return np.stack([np.where(m > 0, a, 0).mean(axis=1)
                     for a in miss_estimates(m, w, n, k)], axis=1)


def exact_check():
    """Check the counterexample and compare bounds against exhaustive subsets."""
    x = np.array([0, 3, 7, 12, 13])
    counts = pair_counts(abs(x[:, None] - x))
    m, w = profiles(counts, len(x))
    assert np.array_equal(m[0], m[-1]) and np.array_equal(w[0], w[-1])
    for n in range(2, 11):
        rng = np.random.default_rng(2000 + n)
        dist = abs(x[:, None] - x) if n == 5 else rng.integers(1, 3, (n, n))
        dist = np.triu(dist, 1) + np.triu(dist, 1).T
        costs = pair_counts(dist)
        m, w = profiles(costs, n)
        i, j = np.triu_indices(n, 1)
        for k in range(2, n + 1):
            subsets = np.array(list(combinations(range(n), k)))
            selected = np.zeros((len(subsets), n), dtype=int)
            np.put_along_axis(selected, subsets, 1, axis=1)
            inside = selected[:, i] * selected[:, j]
            good = costs.T[:, :, None] <= np.arange(n)
            hits = inside @ good.reshape(len(i), -1)
            hits = hits.reshape(len(subsets), n, n)
            mu, nu = moments(m, w, n, k)
            np.testing.assert_allclose(hits.mean(0), mu, atol=1e-12)
            np.testing.assert_allclose((hits * (hits - 1)).mean(0), nu, atol=1e-12)
            gap = ((hits == 0).mean(0) * (m > 0)).mean(1)
            lo, _, pred, hi = estimate(m, w, n, k).T
            assert np.all((lo <= gap + 1e-12) & (gap <= hi + 1e-12))
            if n <= 6:
                np.testing.assert_allclose(simulate(costs, n, k, k * (1 - selected)),
                                           gap, atol=1e-12)
            if n == 5 and k == 3:
                print('Endpoints: lower, exact, estimate, upper')
                print(np.stack([lo, gap, pred, hi], axis=1)[[0, -1]])
                np.testing.assert_allclose(gap[[0, -1]], [.18, .16])
    print('Subset checks passed.')


def simulate(counts, n, k, ranks, sorted_edges=None):
    """Evaluate many uniform subsets in parallel with one bit per replicate."""
    i, j = np.triu_indices(n, 1)
    selected = ranks.T < k
    bits = np.packbits(selected, axis=1, bitorder='little')
    masks = [int.from_bytes(row, 'little') for row in bits[i] & bits[j]]
    result = []
    if sorted_edges is None:
        sorted_edges = counts.argsort(axis=1, kind='stable')
    for row, order in zip(counts, sorted_edges):
        unresolved = (1 << len(ranks)) - 1
        value = 0
        for edge in order:
            new = masks[edge] & unresolved
            if new:
                value += int(row[edge]) * new.bit_count()
                unresolved ^= new
                if not unresolved:
                    break
        result.append((value / len(ranks) - row.min()) / n)
    return np.array(result)


def benchmark(reps=8, draws=1024):
    """Mean errors conditional on each data set and query. No fitted parameters."""
    n = 200
    ks = (10, 20, 40, 80)
    seed = 238
    rng = np.random.default_rng(seed)
    metrics = ('lower_bound', 'gap_abundance', 'gap_overlap', 'gap_simulated',
               'upper_bound', 'mae_abundance', 'mae_overlap')
    rows = []
    print('model', 'k', *metrics)
    for model in ('normal', 'skewed', 'bimodal', 'contaminated'):
        results = {k: [] for k in ks}
        for _ in range(reps):
            x = rng.normal(size=(n, 2))
            if model == 'skewed':
                x = np.exp(x)
            elif model == 'bimodal':
                x[:100] -= 2
                x[100:] += 2
            elif model == 'contaminated':
                x[:14] += 6
            dist = ((x[:, None] - x)**2).sum(axis=2)
            counts = pair_counts(dist)
            m, w = profiles(counts, n)
            sorted_edges = counts.argsort(axis=1, kind='stable')
            ranks = rng.random((draws, n)).argsort(axis=1)
            for k in ks:
                lo, null, pred, hi = estimate(m, w, n, k).T
                obs = simulate(counts, n, k, ranks, sorted_edges)
                results[k].append([lo, null, pred, obs, hi, abs(null-obs), abs(pred-obs)])
        for k in ks:
            avg = np.mean(results[k], axis=(0, 2))
            print(model, k, *(f'{v:.5f}' for v in avg), flush=True)
            row = dict(model=model, k=k, n=n, datasets=reps, subsets=draws, seed=seed)
            row.update({name: f'{v:.10f}' for name, v in zip(metrics, avg)})
            rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help='Save one row per model and budget')
    args = parser.parse_args()
    exact_check()
    results = benchmark()
    if args.csv:
        with args.csv.open('w', newline='', encoding='utf-8') as out:
            writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)
