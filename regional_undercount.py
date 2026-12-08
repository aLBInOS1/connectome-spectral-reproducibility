"""Regional edge-weight undercount and matched random controls on FlyWire v783."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from sparse_modes import ROOT, Laplacian, multigrid, solve

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator

CSV_NAME = "connections_princeton_no_threshold.csv.gz"
COLS = ("pre_root_id", "post_root_id", "neuropil", "syn_count")
BUDGETS = (10_000, 25_000, 50_000)
MIN_REGION_WEIGHT = 10 * BUDGETS[-1]
REGIONAL_CHECKS = ("LA_L", "LA_R", "LOP_R")
NO_REGION = "__unassigned__"
RANDOM_SEED = 410832
N_CONTROLS = 128
NUMERIC_MARGIN = 1e-8


def load_contacts(path, roots):
    region_ids = {}
    chunks = [[], [], [], []]
    for frame in pd.read_csv(
        path, usecols=COLS, chunksize=500_000, low_memory=False,
        dtype={"pre_root_id": "int64", "post_root_id": "int64", "syn_count": "int32"},
    ):
        pre = frame["pre_root_id"].to_numpy()
        post = frame["post_root_id"].to_numpy()
        i = roots.searchsorted(pre).clip(max=len(roots) - 1)
        j = roots.searchsorted(post).clip(max=len(roots) - 1)
        keep = (roots[i] == pre) & (roots[j] == post) & (i != j)
        weights = frame["syn_count"].to_numpy()[keep]
        if (weights <= 0).any():
            raise ValueError("FlyWire contact counts must be positive")
        code, labels = pd.factorize(frame["neuropil"].fillna(NO_REGION).to_numpy()[keep])
        mapped = np.array([region_ids.setdefault(str(tag), len(region_ids)) for tag in labels],
                          dtype=np.int16)
        parts = (i[keep].astype(np.int32), j[keep].astype(np.int32), weights, mapped[code])
        for collection, part in zip(chunks, parts):
            collection.append(part)
    i, j, weights, region = [np.concatenate(seq) for seq in chunks]
    return i, j, weights, region, region_ids


def action_on_vector(i, j, w, v):
    edge = w * (v[i] - v[j])
    return np.bincount(i, weights=edge, minlength=len(v)) - np.bincount(
        j, weights=edge, minlength=len(v)
    )


def bounds_from_action(support_action, mass, v, lam, next_lam, residual, kind, name):
    energy = float(v @ support_action)
    mix = support_action - energy * v
    results = []
    for budget in BUDGETS:
        fraction = budget / mass
        lower = fraction * energy / lam
        current = lam * (1 - lower)
        gap = (1 - fraction) * next_lam - current
        if gap <= 1e-4:
            raise ArithmeticError(f"The Temple bound lacks a separated eigenvalue: {name}")
        # Use the computed residual of the baseline to evaluate L'v - (v^T L'v)v.
        residual_size = float(np.linalg.norm(residual - fraction * mix))
        upper = min(fraction, lower + (residual_size**2 / gap) / lam)
        if lower < -NUMERIC_MARGIN or upper < lower - NUMERIC_MARGIN:
            raise ArithmeticError(f"Inconsistent range for {name}")
        results.append({
            "kind": kind, "support_id": name, "support_weight": mass,
            "budget": budget, "attenuation": fraction, "fiedler_energy": energy,
            "lower": max(0.0, lower), "upper": max(0.0, upper),
            "projected_gap": gap,
        })
    return results


def random_support(cumulative, total, mass, seed):
    rng = np.random.default_rng(seed)
    individual_contacts = rng.choice(total, size=mass, replace=False, shuffle=False)
    contacts = np.searchsorted(cumulative, individual_contacts, side="right")
    rows, counts = np.unique(contacts, return_counts=True)
    if counts.sum() != mass:
        raise ArithmeticError("The sampled support has the wrong weight")
    return rows, counts.astype(np.int32)


def support_matrix(i, j, w, shape):
    directed = sparse.coo_matrix((w, (i, j)), shape=shape).tocsr()
    return (directed + directed.T).astype(np.float64).tocsr()


class ClusterOperator:
    def __init__(self, base, support, fraction):
        self.base = base
        self.degree = base.degree
        self.support = support
        self.support_degree = np.asarray(support.sum(axis=1)).ravel()
        self.fraction = fraction
        self.diagonal = self.degree - fraction * self.support_degree
        self.preconditioner = base.preconditioner
        self.operator = LinearOperator(support.shape, self.apply, dtype="float64")

    def apply(self, x):
        X = x.reshape(len(self.degree), -1)
        delta = self.support_degree[:, None] * X - self.support @ X
        return (self.base.apply(X) - self.fraction * delta).reshape(x.shape)


def validate_cases(base, C, cases, v, lam):
    for case in cases:
        then = time.perf_counter()
        model = ClusterOperator(base, C, case["attenuation"])
        answer = solve(model, block=1, want=1, seed=9182, warm=v[:, None], tol=4e-9, maximum_iterations=130)
        value = float(answer["values"][0])
        res = float(answer["residuals"][0])
        loss = 1 - value / lam
        if (
            res > 2e-8
            or loss < case["lower"] - NUMERIC_MARGIN
            or loss > case["upper"] + NUMERIC_MARGIN
        ):
            raise ArithmeticError(f"Direct check disagrees with interval: {case}")
        case.update(direct_loss=loss, lambda2=value, eigenpair_residual=res,
                    seconds=time.perf_counter() - then)
        print(f'{case["support_id"]:>8s} b={case["budget"]:>5d} '
              f'D={100*loss:.8g}%, residual={res:.3g}, {case["seconds"]:.1f} s', flush=True)


def quantiles(rows, budget):
    group = [r for r in rows if r["budget"] == budget]
    return {
        label: [
            float(np.quantile([r["lower"] for r in group], q)),
            float(np.quantile([r["upper"] for r in group], q)),
        ]
        for label, q in (("minimum", 0), ("q05", .05), ("median", .5), ("q95", .95), ("maximum", 1))
    }


def graph_diagnostics(A, ids, filtered_ids, v, lam, i, j, w, region, codes):
    top = np.argsort(-(v*v), kind="stable")[:15]
    top_adj = A[top, :].tocoo()
    external = ~np.isin(top_adj.col, top)
    x, y = top[top_adj.row[external]], top_adj.col[external]
    cross_energy = float(np.sum(top_adj.data[external] * (v[x] - v[y])**2)) / lam
    bridge_regions = []
    if len(x) == 1:
        mask = ((i == x[0]) & (j == y[0])) | ((i == y[0]) & (j == x[0]))
        invert = {value: key for key, value in codes.items()}
        bridge_regions = [[invert[int(region[r])], int(w[r])] for r in np.flatnonzero(mask)]
    return {
        "top_vertex_count": len(top), "top_squared_norm_mass": float(np.sum(v[top]**2)),
        "components_among_top": int(connected_components(A[top, :][:, top], directed=False)[0]),
        "cut_weight": float(top_adj.data[external].sum()), "cut_edges": int(len(x)),
        "cut_energy_share": cross_energy,
        "cut_endpoints": [[str(ids[a]), str(ids[b])] for a,b in zip(x,y)],
        "bridge_regions": bridge_regions,
        "top_vertices_remaining_after_threshold": int(np.isin(ids[top], filtered_ids).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--spectra", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    arg = parser.parse_args()
    arg.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    A = sparse.load_npz(arg.data_dir / "flywire_t1.npz").tocsr().astype(np.float64)
    ids = np.load(arg.data_dir / "flywire_t1_labels.npy", allow_pickle=False)
    filtered = np.load(arg.data_dir / "flywire_t5_labels.npy", allow_pickle=False)
    with np.load(arg.spectra / "flywire_t1_modes.npz", allow_pickle=False) as modes:
        lam, next_lam = map(float, modes["values"][:2])
        v = modes["vectors"][:, 0]
    base = Laplacian(A)
    residual = base.apply(v) - lam * v
    if np.linalg.norm(residual) > 1e-8:
        raise ArithmeticError("FlyWire reference vector failed the residual check")
    i, j, w, region, codes = load_contacts(arg.data_dir / CSV_NAME, ids)
    total = int(w.sum(dtype=np.int64))
    if total != int(base.degree.sum() / 2):
        raise ArithmeticError("The regional table does not reconstruct the total v5 weight")
    cut = graph_diagnostics(A, ids, filtered, v, lam, i, j, w, region, codes)

    regional_rows, random_rows = [], []
    weights = np.bincount(region, weights=w).astype(np.int64)
    for name in sorted(codes):
        key = codes[name]
        mass = int(weights[key])
        if name == NO_REGION or mass < MIN_REGION_WEIGHT:
            continue
        take = region == key
        act = action_on_vector(i[take], j[take], w[take], v)
        regional_rows.extend(bounds_from_action(act, mass, v, lam, next_lam, residual, "neuropil", name))
    print(f"Evaluated {len(regional_rows)//len(BUDGETS)} neuropils and three doses "
          f"in {time.perf_counter()-start:.1f} s", flush=True)

    match_weight = int(weights[codes["LA_L"]])
    cumulative = np.cumsum(w, dtype=np.int64)
    selected_seeds = []
    for seed in range(RANDOM_SEED, RANDOM_SEED + N_CONTROLS):
        rows, counts = random_support(cumulative, total, match_weight, seed)
        act = action_on_vector(i[rows], j[rows], counts, v)
        random_rows.extend(bounds_from_action(act, match_weight, v, lam, next_lam, residual, "scattered", str(seed)))
    largest = sorted((q for q in random_rows if q["budget"] == BUDGETS[-1]),
                     key=lambda q:(q["upper"], q["support_id"]))
    for index in (0, len(largest)//2, round(.95 * (len(largest)-1)), len(largest)-1):
        selected_seeds.append(int(largest[index]["support_id"]))
    print(f"Evaluated {N_CONTROLS} scattered controls by {time.perf_counter()-start:.1f} s", flush=True)

    base.preconditioner = multigrid(A, base.degree)
    for name in REGIONAL_CHECKS:
        take = region == codes[name]
        C = support_matrix(i[take], j[take], w[take], A.shape)
        subset = [q for q in regional_rows if q["support_id"] == name]
        validate_cases(base, C, subset, v, lam)
    for seed in selected_seeds:
        rows, counts = random_support(cumulative, total, match_weight, seed)
        C = support_matrix(i[rows], j[rows], counts, A.shape)
        subset = [q for q in largest if int(q["support_id"]) == seed]
        validate_cases(base, C, subset, v, lam)

    all_rows = regional_rows + random_rows
    for q in all_rows:
        for column in ("direct_loss","lambda2","eigenpair_residual","seconds"):
            q.setdefault(column,None)
    report = {
        "budget": BUDGETS, "total_weight": total, "n_neuropils": len(regional_rows)//len(BUDGETS),
        "n_random": N_CONTROLS, "random_seed": RANDOM_SEED, "matched_region": "LA_L",
        "matched_weight": match_weight, "minimum_neuropil_weight": MIN_REGION_WEIGHT,
        "lambda2": lam,"lambda3": next_lam,"reference_residual":float(np.linalg.norm(residual)),
        "regional_max": [max((r for r in regional_rows if r["budget"]==b),
                             key=lambda r:r["lower"]) for b in BUDGETS],
        "random_quantiles": {str(b): quantiles(random_rows,b) for b in BUDGETS},
        "direct": [q for q in all_rows if q["direct_loss"] is not None],
        "cut": cut, "seconds": time.perf_counter()-start,
    }
    doc = arg.output_dir / "regional_undercount.json"
    doc.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    with (arg.output_dir / "regional_undercount.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Finished {len(all_rows)} intervals and {len(report['direct'])} direct calculations "
          f"in {report['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
