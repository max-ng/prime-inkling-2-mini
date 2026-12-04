#!/usr/bin/env python3
"""Fit fixed loop gates from the statistics written by gate_stats.

At every merge site and channel, solve min sum (y - a*x - b*m)^2 in closed form, where x is the
current pass, m the message from the previous pass and y the output of the original gate controller.

    python fit_gates.py stats -o gates.npy
    python fit_gates.py stats-short stats-long -o gates.npy    # several runs are added together

The output has shape (later passes, looped layers, 4 sites, 2, channels): the sites are the Q, K, V
and MoE inputs, and the pair is (a, b). tools/embed_gates.py writes it into a GGUF.
"""
import argparse
import json
from pathlib import Path

import numpy as np

MOMENTS = ("xx", "mm", "xm", "xy", "my", "yy")
SITES = ("Q", "K", "V", "MoE")
CUTOFF = 1e-8  # relative eigenvalue below which a direction is left at the identity merge


def read_stats(prefix):
    meta = json.loads(Path(f"{prefix}.json").read_text())
    if tuple(meta["moments"]) != MOMENTS:
        raise SystemExit(f"{prefix}.json: unexpected moments {meta['moments']}")
    n = meta["n_embd"]
    sites = [tuple(s) for s in meta["sites"]]
    sums = np.fromfile(f"{prefix}.bin", dtype="<f8")
    if sums.size != len(sites) * len(MOMENTS) * n:
        raise SystemExit(f"{prefix}.bin: size does not match {prefix}.json")
    return meta, sites, sums.reshape(len(sites), len(MOMENTS), n)


def solve(stats):
    """Least squares for (a, b) per channel, with the identity merge (a = 1, b = 0) as the prior."""
    xx, mm, xm, xy, my, _ = np.moveaxis(stats, -2, 0)
    sx, sm = np.sqrt(xx), np.sqrt(mm)
    active_x, active_m = sx > 0, sm > 0
    sx = np.where(active_x, sx, 1.0)
    sm = np.where(active_m, sm, 1.0)
    # equilibrated 2x2 normal equations, solved for the change from the identity merge
    gram = np.empty((*xx.shape, 2, 2))
    gram[..., 0, 0] = active_x
    gram[..., 1, 1] = active_m
    gram[..., 0, 1] = gram[..., 1, 0] = np.clip(xm / sx / sm, -1, 1)
    eig, vec = np.linalg.eigh(gram)
    keep = eig > CUTOFF * eig[..., 1:2]
    rhs = np.stack(((xy - xx) / sx, (my - xm) / sm), axis=-1)
    proj = np.einsum("...ji,...j->...i", vec, rhs)
    inv = np.divide(proj, eig, out=np.zeros_like(proj), where=keep)
    delta = np.einsum("...ij,...j->...i", vec, inv)
    gates = np.stack((1 + delta[..., 0] / sx, delta[..., 1] / sm), axis=-2)
    return gates, int((~keep[..., 0]).sum())


def residual(stats, gates):
    xx, mm, xm, xy, my, yy = np.moveaxis(stats, -2, 0)
    a, b = np.moveaxis(gates, -2, 0)
    sse = yy + a * a * xx + b * b * mm + 2 * a * b * xm - 2 * a * xy - 2 * b * my
    return np.maximum(sse, 0), yy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stats", nargs="+", help="output prefix of one or more gate_stats runs")
    parser.add_argument("-o", "--output", type=Path, required=True, help="gate vectors to write (.npy)")
    args = parser.parse_args()

    total, sites, tokens = None, None, 0
    for prefix in args.stats:
        meta, run_sites, sums = read_stats(prefix)
        if sites is None:
            sites, total = run_sites, sums.copy()
        elif run_sites != sites or sums.shape != total.shape:
            raise SystemExit(f"{prefix}: gate sites differ from {args.stats[0]}")
        else:
            total += sums
        tokens += meta["tokens"]
        print(f"{prefix}: {meta['rows']} rows, {meta['tokens']} tokens")

    passes = sorted({s[0] for s in sites})
    layers = sorted({s[1] for s in sites})
    ctrls = sorted({s[2] for s in sites})
    if ctrls != list(range(len(SITES))) or len(sites) != len(passes) * len(layers) * len(ctrls):
        raise SystemExit("incomplete set of gate sites")
    stats = np.empty((len(passes), len(layers), len(SITES), len(MOMENTS), total.shape[-1]))
    for i, (p, layer, c) in enumerate(sites):
        stats[passes.index(p), layers.index(layer), c] = total[i]

    gates, fallback = solve(stats)
    if not np.isfinite(gates).all():
        raise SystemExit("non-finite gate values")
    np.save(args.output, gates.astype("<f4"))

    sse, energy = residual(stats, gates)
    print(f"{tokens} tokens, physical layers {layers[0]}..{layers[-1]}, {fallback} channels kept at the identity merge")
    print("relative fit error (RMS of y - a*x - b*m over RMS of y):")
    for p in range(len(passes)):
        row = "  ".join(f"{name} {np.sqrt(sse[p, :, s].sum() / energy[p, :, s].sum()):.4f}" for s, name in enumerate(SITES))
        print(f"  pass {p + 2}: {row}")
    print(f"wrote {args.output}, shape {gates.shape}")


if __name__ == "__main__":
    main()
