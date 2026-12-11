"""Measure regional sensitivity to FlyWire's choice of synapse detector."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import platform
import time

from flywire_compare_data import induced, load_cached_contacts, prepare, project_contacts
from regional_undercount import BUDGETS, ClusterOperator, action_on_vector, support_matrix
from sparse_modes import ROOT, Laplacian, multigrid, solve

import numpy as np
from scipy import sparse
import scipy

SEEDS = (8151, 19733)
SAFETY_FACTOR = 100
ROUNDING = 2e-12
SOLVER_TOL = 4e-9
MAX_RESIDUAL = 2e-8
PRACTICAL_PP = 0.01
MATCHED_REGIONAL_FRACTION = 0.08


@dataclass
class Spectrum:
    v: np.ndarray
    values: np.ndarray
    all_values: np.ndarray
    all_residuals: np.ndarray
    seeds: tuple

    def window(self, multiplier):
        padding = multiplier * self.all_residuals.max(axis=0) + ROUNDING
        return self.all_values.min(axis=0) - padding, self.all_values.max(axis=0) + padding

    def summary(self):
        return {
            "values": self.values.tolist(),
            "eigenvalue_ordering": "Three smallest nonzero modes in two independent LOBPCG starts",
            "runs": [
                {"seed": seed, "values": val.tolist(), "residuals": res.tolist()}
                for seed, val, res in zip(self.seeds, self.all_values, self.all_residuals, strict=True)
            ],
            "windows": {
                str(k): [lo.tolist(), hi.tolist()]
                for k in (1, SAFETY_FACTOR) for lo, hi in (self.window(k),)
            },
        }


def reference(base, original_dir=None):
    if original_dir is None:
        responses = [
            solve(base, block=4, want=3, seed=seed, tol=SOLVER_TOL)
            for seed in SEEDS
        ]
        best = min(responses, key=lambda a: max(a["residuals"]))
        trials = [dict(r, seed=seed) for seed, r in zip(SEEDS, responses, strict=True)]
        values, v = best["values"], best["vectors"][:, 0]
    else:
        with np.load(original_dir / "flywire_t1_modes.npz", allow_pickle=False) as modes:
            values, v = modes["values"], modes["vectors"][:, 0]
        report = json.loads((original_dir / "flywire_t1_baseline.json").read_text(encoding="utf-8"))
        trials = report["independent_runs"]
    vals = np.array([a["values"] for a in trials])
    errs = np.array([a["residuals"] for a in trials])
    if max(errs.flat) > MAX_RESIDUAL or max(np.ptp(vals, axis=0)) > MAX_RESIDUAL:
        raise ArithmeticError(f"Unresolved reference spectrum: {vals}, {errs}")
    v = v - v.mean()
    v /= np.linalg.norm(v)
    check = float(np.linalg.norm(base.apply(v) - v * values[0]))
    if check > MAX_RESIDUAL:
        raise ArithmeticError(f"Reference does not fit the assembled Laplacian ({check:.2g})")
    spec = Spectrum(v, values, vals, errs, tuple(a["seed"] for a in trials))
    lo, hi = spec.window(SAFETY_FACTOR)
    if lo[0] <= 0 or lo[1] <= hi[0] or lo[2] <= hi[1]:
        raise ArithmeticError(f"Reference eigenvalue windows overlap: {lo}, {hi}")
    print(f"Reference spectrum: {values}; residuals {errs.max(axis=0)}", flush=True)
    return spec


def temple(a, e, fraction, low2, high2, low3, padding=0.0):
    """Bounds conditional on the supplied reference spectral windows."""
    largest_rayleigh = a + padding
    smallest_rayleigh = a - padding
    projected_gap = (1 - fraction) * low3 - largest_rayleigh
    lower = max(0.0, 1 - largest_rayleigh / low2)
    if projected_gap <= 0:
        return float(lower), float(fraction), float(projected_gap)
    lower_perturbed = max(0.0, smallest_rayleigh - (e + padding)**2 / projected_gap)
    upper = min(fraction, 1 - lower_perturbed / high2)
    if upper < lower - 1e-10:
        raise ArithmeticError(f"An inconsistent loss range [{lower}, {upper}]")
    return float(lower), float(max(upper, lower)), float(projected_gap)


def interval_rows(spec, a0, r0, action, mass, budgets, total, dataset, region):
    energy = float(spec.v @ action)
    mix = action - energy * spec.v
    low, high = spec.window(SAFETY_FACTOR)
    one_low, one_high = spec.window(1)
    lam2, lam3 = spec.values[:2]
    for label, budget in budgets.items():
        rho = budget / mass
        if not 0 < rho < 1:
            raise ValueError(f"{region}: budget must be positive and smaller than its support")
        a = a0 - rho * energy
        e = float(np.linalg.norm(r0 - rho * mix))
        lower, upper, gap = temple(a, e, rho, lam2, lam2, lam3)
        lower_one, upper_one, _ = temple(
            a, e, rho, one_low[0], one_high[0], one_low[1], ROUNDING,
        )
        lower_wide, upper_wide, gap_wide = temple(
            a, e, rho, low[0], high[0], low[1], ROUNDING,
        )
        yield {
            "graph": dataset, "region": region, "level": label, "budget": budget,
            "uniform_loss": budget / total, "support_weight": mass, "attenuation": rho,
            "fiedler_energy": energy, "rayleigh": a, "residual_norm": e,
            "lower": lower, "upper": upper, "gap": gap,
            "lower_1x": lower_one, "upper_1x": upper_one,
            "lower_100x": lower_wide, "upper_100x": upper_wide, "gap_100x": gap_wide,
            "decision_lower": lower_wide, "decision_upper": upper_wide,
            "direct_loss": None, "direct_lambda2": None, "direct_residual": None, "seconds": None,
        }


def direct(base, support, spec, row):
    t = time.perf_counter()
    model = ClusterOperator(base, support, row["attenuation"])
    # The Temple separation identifies the first mode if it still applies.
    # Otherwise use a block with additional starting directions.
    block = 1 if row["gap_100x"] > 0 else 3
    ans = solve(model, block=block, want=min(block, 2), seed=9182,
                warm=spec.v[:, None], tol=SOLVER_TOL)
    val, residual = float(ans["values"][0]), float(ans["residuals"][0])
    loss = float(1 - val / spec.values[0])
    if residual > MAX_RESIDUAL or not row["lower_100x"]-1e-9 <= loss <= row["upper_100x"]+1e-9:
        raise ArithmeticError(f"Direct loss {loss:.12g}, residual {residual:.3g} disagrees with {row}")
    lo, hi = spec.window(SAFETY_FACTOR)
    radius = SAFETY_FACTOR*residual + ROUNDING
    lower = max(row["lower_100x"], 1 - (val + radius)/lo[0])
    upper = min(row["upper_100x"], 1 - (val - radius)/hi[0])
    if lower > upper + 1e-9:
        raise ArithmeticError(f"Direct uncertainty interval misses the analytical bounds: {row}")
    row.update(
        direct_loss=loss, direct_lambda2=val, direct_residual=residual,
        decision_lower=float(lower), decision_upper=float(max(lower, upper)),
        seconds=time.perf_counter() - t,
    )
    print(f"{row['graph']}, {row['region']}, {row['level']}: {100*loss:.8g}%, "
          f"residual={residual:.3g}, {row['seconds']:.1f} s", flush=True)


def mask_for_region(region, codes, name):
    return region == codes[name]


def all_intervals(base, spec, data, names, masses, budgets, graph, total):
    i, j, weights, region, codes = data
    lv = base.apply(spec.v)
    a0 = float(spec.v @ lv)
    r0 = lv - a0 * spec.v
    rows = []
    for name in names:
        take = mask_for_region(region, codes, name)
        act = action_on_vector(i[take], j[take], weights[take], spec.v)
        rows.extend(interval_rows(spec, a0, r0, act, masses[name], budgets, total, graph, name))
    return rows, a0, r0


def rank_range(target, group, lower, upper):
    others = [row for row in group if row is not target]
    return [
        1 + sum(row[lower] > target[upper] for row in others),
        1 + sum(row[upper] >= target[lower] for row in others),
    ]


def candidates(group, lower, upper):
    best = max(row[lower] for row in group)
    return sorted(row["region"] for row in group if row[upper] >= best)


def compare_rows(rows):
    summaries = []
    for label in BUDGETS:
        group = [r for r in rows if r["level"] == label]
        left = next(r for r in group if r["region"] == "LA_L")
        others = [r for r in group if r is not left]
        max_lower = max(r["lower"] for r in group)
        max_wide = max(r["lower_100x"] for r in group)
        best = max(group, key=lambda r: r["decision_lower"])
        finalists = [r["region"] for r in group if r["decision_upper"] >= best["decision_lower"]]
        summaries.append({
            "level": label, "n_regions": len(group),
            "excluded_by_attenuation": sum(r["attenuation"] < max_lower for r in group),
            "excluded_by_temple": sum(r["upper"] < max_lower for r in group),
            "excluded_by_temple_100x": sum(r["upper_100x"] < max_wide for r in group),
            "n_direct": sum(r["direct_loss"] is not None for r in group),
            "max_baseline_uncertainty_shift": max(
                max(r["lower"] - r["lower_100x"], r["upper_100x"] - r["upper"]) for r in group
            ),
            "largest_other_upper": max(r["upper"] for r in others),
            "largest_other_upper_100x": max(r["upper_100x"] for r in others),
            "left_lamina": left,
            "left_lamina_rank_range": rank_range(left, group, "decision_lower", "decision_upper"),
            "left_lamina_rank_range_nominal": rank_range(left, group, "lower", "upper"),
            "left_lamina_rank_range_100x": rank_range(left, group, "lower_100x", "upper_100x"),
            "candidates_nominal": candidates(group, "lower", "upper"),
            "candidates_100x": candidates(group, "lower_100x", "upper_100x"),
            "best_lower_region": best["region"],
            "best_lower": best,
            "remaining_maximizer_candidates": sorted(finalists),
        })
    return summaries


def recount_necessary(base, spec, rows, data):
    i, j, weights, region, codes = data
    cached = {}
    for label in BUDGETS:
        group = [r for r in rows if r["level"] == label]
        order = sorted(group, key=lambda r: (-r["lower_100x"], r["region"]))
        for row in order:
            name = row["region"]
            highest = max(r["decision_lower"] for r in group)
            mandatory = name == "LA_L" or name == "LA_R" and label == BUDGETS[-1]
            if not mandatory and row["decision_upper"] < highest:
                continue
            if name not in cached:
                take = mask_for_region(region, codes, name)
                cached[name] = support_matrix(i[take], j[take], weights[take], base.adjacency.shape)
            direct(base, cached[name], spec, row)


def original_bridge(base, spec, data, rows, budgets, total, a0, r0, ids, group):
    i, j, weights, regions, codes = data
    edges = group["external_edges"]
    if len(edges) != 1 or edges[0]["weight"] != 1:
        raise ArithmeticError("The published Princeton group is not attached by one contact")
    u, w = (int(ids.searchsorted(int(edges[0][key]))) for key in ("inside", "outside"))
    if (str(ids[u]), str(ids[w])) != (edges[0]["inside"], edges[0]["outside"]):
        raise ArithmeticError("Bridge endpoints are outside the Princeton largest component")
    lamina = mask_for_region(regions, codes, "LA_L")
    bridge = ((i == u) & (j == w)) | ((i == w) & (j == u))
    if weights[bridge].sum(dtype=np.int64) != 1 or np.any(bridge & ~lamina):
        raise ArithmeticError("The sole bridge must be one contact in LA_L")
    support = lamina & ~bridge
    mass = int(weights[support].sum(dtype=np.int64))
    matrix = support_matrix(i[support], j[support], weights[support], base.adjacency.shape)
    act = action_on_vector(i[support], j[support], weights[support], spec.v)
    held = list(interval_rows(spec, a0, r0, act, mass, budgets, total,
                              "princeton_native_bridge_fixed", "LA_L"))
    for row in held:
        direct(base, matrix, spec, row)
    # Recompute the published large-budget case through the same solver path.
    original = next(row for row in rows if row["region"] == "LA_L" and row["level"] == BUDGETS[-1])
    matrix = support_matrix(i[lamina], j[lamina], weights[lamina], base.adjacency.shape)
    direct(base, matrix, spec, original)
    return held


def analyse_variant(detector, subset, roots, cache, manifest, original_dir, names, relative):
    tag = detector + ("_native" if original_dir else "_common")
    print(f"Analysing {tag}", flush=True)
    graph = sparse.load_npz(cache / f"{detector}_full.npz").tocsr()
    a = induced(graph, subset).astype(np.float64)
    del graph
    i, j, weights, region, codes = load_cached_contacts(cache, detector)
    local = project_contacts(i, j, weights, region, subset, len(roots))
    del i, j, weights, region
    total = int(local[2].sum(dtype=np.int64))
    if total != int(a.data.sum(dtype=np.float64) / 2):
        raise ArithmeticError("Regional weights do not reconstruct the graph weight")
    key = "native_region_weights" if original_dir else "common_region_weights"
    masses = manifest["detectors"][detector][key]
    budgets = {b: float(b if original_dir else relative[b] * total) for b in BUDGETS}
    base = Laplacian(a)
    base.preconditioner = multigrid(a, base.degree)
    spec = reference(base, original_dir=original_dir)
    data = (*local, codes)
    rows, a0, r0 = all_intervals(base, spec, data, names, masses, budgets, tag, total)
    if original_dir:
        prior = json.loads((original_dir / "regional_undercount.json").read_text(encoding="utf-8"))
        if a.shape[0] != 138988 or total != prior["total_weight"] or len(names) != prior["n_neuropils"]:
            raise ArithmeticError("The assembled Princeton graph does not match the published experiment")
        held = original_bridge(base, spec, data, rows, budgets, total, a0, r0, roots[subset],
                               manifest["detectors"][detector]["group"])
        recomputed = [r["direct_loss"] for r in rows if r["direct_loss"] is not None]
        if len(recomputed) != 1 or abs(recomputed[0] - prior["regional_max"][-1]["direct_loss"]) > 1e-8:
            raise ArithmeticError("The recalculated Princeton loss did not reproduce the published result")
    else:
        recount_necessary(base, spec, rows, data)
        held = []
    diag = {
        "n": int(len(subset)), "m": int(a.nnz // 2), "total_weight": total,
        "reference_spectrum": spec.summary(), "budgets": budgets,
        "screening": compare_rows(rows), "fixed_bridge": held,
    }
    return diag, rows + held


def audit_group(graph, amplitude, rows):
    original = np.array([max(float(row["B1"]), float(row["Bdegree"])) for row in rows])
    combined = np.array([float(row["Bcombined"]) for row in rows])
    degree = np.array([float(row["Bdegree"]) for row in rows])
    upper = np.array([float(row["upper"]) for row in rows])
    improvement = combined - original
    if np.min(improvement) < -1e-12 or np.max(combined - upper) > 1e-9:
        raise ArithmeticError("Single-neuron intervals are numerically inconsistent")
    width_threshold = PRACTICAL_PP / 100
    return {
        "graph": graph, "tau": amplitude, "scenarios": len(rows),
        "tightened_at_least_0_01_pp": int(np.count_nonzero(improvement >= width_threshold-1e-12)),
        "largest_tightening_pp": float(100*improvement.max()),
        "degree_dominates_both_ritz_bounds": int(np.count_nonzero(degree >= combined - 1e-12)),
        "candidates_for_max_before": int(np.count_nonzero(upper >= original.max()-1e-12)),
        "candidates_for_max_after": int(np.count_nonzero(upper >= combined.max()-1e-12)),
        "direct_if_width_over_0_01_pp_before": int(np.count_nonzero(upper-original > width_threshold)),
        "direct_if_width_over_0_01_pp_after": int(np.count_nonzero(upper-combined > width_threshold)),
    }


def audit_single_neuron(saved):
    with (saved / "vertex_results.csv").open(newline="", encoding="utf-8") as f:
        small = list(csv.DictReader(f))
    out = []
    for graph in ("celegans", "drosophila", "FlyWire"):
        for tau in (0.1, 0.9):
            if graph == "FlyWire":
                suffix = round(100*tau)
                with gzip.open(saved / f"flywire_t1_tau_{suffix}_bounds.csv.gz", "rt",
                               newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
            else:
                rows = [r for r in small if r["graph"] == graph
                        and float(r["fraction_of_min_strength"]) == tau]
            out.append(audit_group(graph, tau, rows))
    return out


def matched_local_attenuation(report):
    """Test equal fractional attenuation within LA_L using the Rayleigh bounds."""
    rho = MATCHED_REGIONAL_FRACTION
    out = {}
    for graph in ("princeton_common", "buhmann_common"):
        variant = report["variants"][graph]
        left = variant["screening"][-1]["left_lamina"]
        spectrum = variant["reference_spectrum"]
        lam = spectrum["values"][0]
        low2 = spectrum["windows"][str(SAFETY_FACTOR)][0][0]
        energy = left["fiedler_energy"]
        a0 = left["rayleigh"] + left["attenuation"] * energy
        support_mass = left["support_weight"]
        lower = max(0.0, 1 - (a0 - rho * energy + ROUNDING) / low2)
        out[graph] = {
            "attenuation": rho, "support_weight": support_mass,
            "budget": rho * support_mass, "lower_100x": lower, "upper": rho,
            "fiedler_energy_fraction_in_region": energy / lam,
        }
    return out


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare(cache, old, output):
    t = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((cache / "inputs.json").read_text(encoding="utf-8"))
    with np.load(cache / "sets.npz", allow_pickle=False) as sets:
        roots, native, common = (sets[key] for key in ("roots", "princeton", "common"))
    orig_names = manifest["original_regions"]
    original_total = manifest["detectors"]["princeton"]["native_lcc"]["total_weight"]
    relative = {b: b / original_total for b in BUDGETS}
    eligible = [
        name for name in orig_names
        if all(d["common_region_weights"].get(name, 0) > relative[BUDGETS[-1]]*d["common"]["total_weight"]
               for d in manifest["detectors"].values())
    ]
    report = {
        "selection_rule": "Intersection of the native largest components, then repeatedly "
                          "intersect the largest induced components until both graphs are connected.",
        "same_relative_loss_on_common_set": relative,
        "matched_region_rule": "Originally studied Princeton regions which can support the "
                               "largest relative weight budget in both induced graphs.",
        "matched_regions": eligible,
        "data": manifest,
        "single_neuron_ablation": audit_single_neuron(old),
        "numerical_margin": {
            "residual_multipliers": [1, SAFETY_FACTOR], "arithmetic_pad": ROUNDING,
            "interpretation": "Sensitivity to conservative windows about the ordered numerical "
                              "eigenvalues; not interval-arithmetic certificates of their ordering.",
        },
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "variants": {},
    }
    all_rows = []
    for detector, subset, original_dir, names in (
        ("princeton", native, old, orig_names),
        ("princeton", common, None, eligible),
        ("buhmann", common, None, eligible),
    ):
        tag = detector + ("_native" if original_dir else "_common")
        diag, rows = analyse_variant(detector, subset, roots, cache, manifest, original_dir,
                                     names, relative)
        report["variants"][tag] = diag
        all_rows.extend(rows)
        write_json(output / "flywire_detector_comparison.partial.json", report)
    report["matched_local_attenuation"] = matched_local_attenuation(report)
    report["seconds"] = time.perf_counter() - t
    write_json(output / "flywire_detector_comparison.json", report)
    with (output / "flywire_detector_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    np.save(output / "flywire_common_roots.npy", roots[common], allow_pickle=False)
    (output / "flywire_detector_comparison.partial.json").unlink(missing_ok=True)
    print(f"Compared {len(all_rows)} interval scenarios in {report['seconds']:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--prior-results", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--stage", choices=("all", "prepare", "compare"), default="all")
    args = parser.parse_args()
    cache = args.cache_dir or args.data_dir / "detector_comparison"
    if args.stage in ("prepare", "all"):
        prepare(args.data_dir, cache, args.prior_results)
    if args.stage in ("compare", "all"):
        compare(cache, args.prior_results, args.output_dir)


if __name__ == "__main__":
    main()
