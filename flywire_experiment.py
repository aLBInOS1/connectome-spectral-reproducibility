"""Evaluate the fixed-budget undercount experiment on the adult FlyWire graph."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

from sparse_modes import ROOT, Laplacian, multigrid, solve

import numpy as np
from scipy import sparse

DOSES = (0.10, 0.90)
RANDOM_SEED = 81027
EPS = 5e-7


def bounds(A, degrees, v, lam, budget):
    """Sparse calculation of the same bounds as study.spectral_bounds."""
    n = len(v)
    r = budget / degrees
    energy = np.empty(n)
    minimum = np.minimum(degrees.min(), degrees - budget)
    for begin in range(0, n, 4096):
        end = min(begin + 4096, n)
        offsets = A.indptr[begin:end] - A.indptr[begin]
        children = slice(A.indptr[begin], A.indptr[end])
        j = A.indices[children]
        row = np.repeat(np.arange(begin, end), np.diff(A.indptr[begin:end + 1]))
        weights = A.data[children]
        energy[begin:end] = np.add.reduceat(weights * (v[row] - v[j]) ** 2, offsets)
        reduced_neighbours = degrees[j] - r[row] * weights
        minimum[begin:end] = np.minimum(
            minimum[begin:end], np.minimum.reduceat(reduced_neighbours, offsets)
        )
    if not np.isclose(energy.sum(), 2 * lam, atol=1e-8, rtol=1e-8):
        raise ArithmeticError("Fiedler energy disagrees with the reference eigenvalue")

    b1 = r * energy / lam
    alpha = lam * (1 - b1)
    offdiag = (1 - r) * lam * v
    diag = degrees - budget
    norm = 1 - 1 / n - v**2
    valid = norm > np.finfo(float).eps
    cross = (offdiag[valid] - v[valid] * alpha[valid]) / np.sqrt(norm[valid])
    diagonal = (diag[valid] - 2 * v[valid] * offdiag[valid] + v[valid]**2 * alpha[valid]) / norm[valid]
    a = alpha[valid]
    minimum_ritz = (a + diagonal - np.hypot(a - diagonal, 2 * cross)) / 2
    b2 = b1.copy()
    b2[valid] = np.maximum(b1[valid], 1 - minimum_ritz / lam)
    bd = np.maximum(0, 1 - (n / (n - 1)) * minimum / lam)
    combined = np.maximum(b2, bd)
    upper = r.copy()
    leaves = np.diff(A.indptr) == 1
    w = degrees[leaves]
    term = budget * lam * (1 - 1 / n)
    upper[leaves] = np.minimum(upper[leaves], term / (w * (w - budget) + term))
    if np.any(combined > upper + EPS):
        raise ArithmeticError("The interval endpoints are inconsistent")
    return {"B1": b1, "B2": b2, "Bdegree": bd, "Bcombined": combined, "upper": upper}


def selected_cases(values, degrees, masses):
    combined, one = values["Bcombined"], values["B1"]
    output = {}

    def add(indices, group):
        for i in np.atleast_1d(indices):
            output.setdefault(int(i), set()).add(group)

    add(np.argsort(-combined, kind="stable")[:2], "top_combined")
    add(np.argmax(one), "top_one_mode")
    add(np.argmax(values["B2"] - one), "largest_two_mode_gain")
    add(np.argmax(masses), "base_mode_peak")
    # Include two unprioritized vertices for which the analytic upper bound is small.
    rng = np.random.default_rng(RANDOM_SEED)
    common = np.flatnonzero(degrees >= np.median(degrees))
    add(rng.choice(common, 2, replace=False), "high_strength_sample")
    return output


def evaluate(op, A, v, lam, tau, labels, output_dir):
    n = len(v)
    start = time.perf_counter()
    d = op.degree
    b = tau * d.min()
    numbers = bounds(A, d, v[:, 0], lam, b)
    tested = selected_cases(numbers, d, v[:, 0]**2)
    result = []
    bc, upper_bound = numbers["Bcombined"], numbers["upper"]
    for i, groups in sorted(tested.items(), key=lambda row: -bc[row[0]]):
        atten = b / d[i]
        Lp = Laplacian(A, d, vertex=i, attenuation=atten)
        Lp.preconditioner = op.preconditioner
        warm = v[:, :1].copy()
        if atten >= 0.1:
            warm[i, 0] += 0.05
        ans = solve(Lp, block=1, want=1, seed=8151, warm=warm, tol=4e-9, maximum_iterations=130)
        value, res = float(ans["values"][0]), float(ans["residuals"][0])
        if res > 2e-7:
            raise ArithmeticError(f"Unconverged replacement eigenpair for {labels[i]} at {tau}: {res:g}")
        ve = ans["vectors"][:, 0]
        loss = 1 - value / lam
        if not bc[i] - EPS <= loss <= upper_bound[i] + EPS:
            raise ArithmeticError(f"Spectral bound violation for {labels[i]} at {tau}: {loss}")
        record = {
            "tau": tau, "vertex": str(labels[i]), "strength": float(d[i]),
            "validation_groups": "|".join(sorted(groups)), "D": float(loss),
            "lambda2": value, "residual": res, "iterations": ans["iterations"],
            "reference_mode_mass": float(v[i, 0] ** 2),
            "perturbed_mode_mass": float(ve[i] ** 2),
            "perturbed_peak_id": str(labels[np.argmax(ve**2)]),
        }
        record.update({k: float(a[i]) for k, a in numbers.items()})
        if not result:
            # Switch the independent starting direction for the high-ranked case.
            alt = v[:, :1].copy()
            alt[:, 0] += 0.01 * np.random.default_rng(6019).normal(size=n) / np.sqrt(d)
            verify = solve(Lp, block=1, want=1, seed=19733, warm=alt, tol=4e-9, maximum_iterations=130)
            discrepancy = abs(verify["values"][0] - value)
            record["repeat_eigenvalue_difference"] = float(discrepancy)
            record["repeat_residual"] = float(verify["residuals"][0])
            if discrepancy > 2e-7 or verify["residuals"][0] > 2e-7:
                raise ArithmeticError("Independent perturbation solve did not agree")
        result.append(record)
        print(f"tau={tau} root={labels[i]} g={record['validation_groups']} "
              f"D={loss:.10g} b={bc[i]:.10g} U={upper_bound[i]:.10g} residual={res:.2g} "
              f"iter={ans['iterations']}", flush=True)

    unresolved = np.ones(n, dtype=bool)
    unresolved[list(tested)] = False
    maximum = max(result, key=lambda x: x["D"])
    all_lower = max(maximum["D"], float(bc.max()))
    all_upper = max(maximum["D"], float(upper_bound[unresolved].max(initial=0)))
    lower = bc.copy()
    upper = upper_bound.copy()
    indices_by_id = {str(labels[i]): i for i in tested}
    for record in result:
        i = indices_by_id[record["vertex"]]
        lower[i] = upper[i] = record["D"]
    unif = b / (d.sum() / 2)
    print(f"tau={tau:g}: max bracket [{all_lower:.9g}, {all_upper:.9g}], "
          f"{len(result)} direct calculations in {time.perf_counter() - start:.1f} s", flush=True)
    name = f"flywire_t1_tau_{int(round(100*tau)):02d}_bounds.csv.gz"
    with gzip.open(output_dir / name, "wt", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["root_id", "strength", "reference_mode_mass", *numbers])
        writer.writerows(zip(labels, d, v[:, 0]**2, *numbers.values()))
    return {
        "tau": tau, "budget": float(b), "uniform_loss": float(unif),
        "n_bound": n, "n_direct": len(result),
        "maximum": maximum, "whole_graph_maximum_interval": [all_lower, all_upper],
        "median_interval": [float(np.median(lower)), float(np.median(upper))],
        "upper_at_or_above_10_percent": int(np.count_nonzero(upper_bound >= .1)),
        "upper_at_or_above_50_percent": int(np.count_nonzero(upper_bound >= .5)),
        "most_unaccounted_by_reference": max(result, key=lambda x: x["D"] - x["B1"]),
        "cases": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--spectra", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cutoff = 1
    A = sparse.load_npz(args.data_dir / f"flywire_t{cutoff}.npz").tocsr().astype(np.float64)
    labels = np.load(args.data_dir / f"flywire_t{cutoff}_labels.npy")
    with np.load(args.spectra / f"flywire_t{cutoff}_modes.npz") as source:
        v = source["vectors"]
        lam = float(source["values"][0])
    op = Laplacian(A)
    op.preconditioner = multigrid(A, op.degree)
    print("Built reusable FlyWire preconditioner", flush=True)
    report = {"graph": "FlyWire v783, threshold 1, largest component", "conditions": []}
    for tau in DOSES:
        records = evaluate(op, A, v, lam, tau, labels, args.output_dir)
        report["conditions"].append(records)
        path = args.output_dir / "flywire_experiment.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
