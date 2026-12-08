"""Reproduce the v4 analysis of weight underestimation in reference connectomes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import scipy
from scipy import linalg, sparse
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "ConnOrdered_040903.mat": (
        "https://raw.githubusercontent.com/openworm/VarshneyEtAl2011/"
        "3c684013b636d356b133a9bda09fbe27b79b7cbb/ConnOrdered_040903.mat",
        "bd05af64c7d8c14ff44988e0f009b45d1ebe7db0b7194fff341fc4885cc91d38",
    ),
    "Supplementary-Data-S1.zip": (
        "https://raw.githubusercontent.com/brain-networks/larval-drosophila-connectome/"
        "15e065f5c29f08c96ccd64ea8fe0f51510629009/Supplementary-Data-S1.zip",
        "8c1f43809ed5d527ba61b154e377cc21da26383a75eda8aab85ce05607a72a4c",
    ),
}
DOSES = (0.10, 0.90)
RANDOM_SEED = 81027
RANDOM_SIZE = 96
TOP_COUNT = 12
CHECK_TOL = 1e-8
_WORK_L = None
_WORK_A = None


def source_file(name, data_dir):
    url, expected_hash = SOURCES[name]
    file = data_dir / name
    if not file.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected_hash:
            raise ValueError(f"Unexpected download checksum: {name}")
        data_dir.mkdir(parents=True, exist_ok=True)
        file.write_bytes(payload)
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected checksum in data directory: {file}")
    return file


def inputs(data_dir):
    ce_file = source_file("ConnOrdered_040903.mat", data_dir)
    mat = loadmat(ce_file, simplify_cells=True, spmatrix=True)
    chem = mat["A_init_t_ordered"].toarray()
    gap = mat["Ag_t_ordered"].toarray()
    if not np.array_equal(gap, gap.T):
        raise ValueError("The gap-junction matrix is not symmetric")
    labels = np.asarray(mat["Neuron_ordered"], dtype=str)
    yield "celegans", labels, chem + chem.T + gap

    archive_file = source_file("Supplementary-Data-S1.zip", data_dir)
    with zipfile.ZipFile(archive_file) as archive:
        with archive.open("Supplementary-Data-S1/all-all_connectivity_matrix.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig", newline=""))
            columns = np.asarray(next(reader)[1:])
            rows = [(row[0], row[1:]) for row in reader]
    if not np.array_equal(columns, [row[0] for row in rows]):
        raise ValueError("The neuronal labels are not aligned in the fly matrix")
    adjacency = np.array([row[1] for row in rows], dtype=float)
    yield "drosophila", columns, adjacency + adjacency.T


def prepare(A, labels):
    np.fill_diagonal(A, 0)
    if not (
        len(A) == len(set(labels)) == len(labels)
        and np.isfinite(A).all()
        and (A >= 0).all()
        and np.array_equal(A, A.T)
        and connected_components(sparse.csr_matrix(A), directed=False)[0] == 1
    ):
        raise ValueError("The reference must be a connected, nonnegative, symmetric graph")
    degrees = A.sum(axis=1)
    L = np.diag(degrees) - A
    values, vectors = linalg.eigh(L, subset_by_index=[1, 2], check_finite=False)
    v = vectors[:, 0]
    v = v - v.mean()
    v /= np.linalg.norm(v)
    meta = {
        "n": int(len(A)),
        "m": int(np.count_nonzero(A) // 2),
        "total_weight": float(degrees.sum() / 2),
        "min_strength": float(degrees.min()),
        "lambda2": float(values[0]),
        "lambda3": float(values[1]),
        "inverse_ipr": float(1 / np.sum(v**4)),
        "max_mass": float(np.max(v**2)),
        "max_mass_id": str(labels[np.argmax(v**2)]),
        "reference_residual": float(np.linalg.norm(L @ v - values[0] * v)),
    }
    return L, degrees, v, meta


def spectral_bounds(A, degrees, v, lambda2, budget):
    """Spectral loss bounds from the input eigenpair and each edited star."""
    n = len(v)
    A = sparse.csr_matrix(A)
    ratio = budget / degrees
    source_rows = np.repeat(np.arange(n), np.diff(A.indptr))
    differences = v[source_rows] - v[A.indices]
    energy = np.bincount(source_rows, A.data * differences**2, minlength=n)
    if not np.isclose(energy.sum(), 2 * lambda2, rtol=CHECK_TOL, atol=CHECK_TOL):
        raise ArithmeticError("Fiedler energy disagrees with the reference eigenvalue")

    one_mode = ratio * energy / lambda2
    rayleigh_v = lambda2 * (1 - one_mode)
    rayleigh_vz = (1 - ratio) * lambda2 * v
    rayleigh_z = degrees - budget
    z_norm2 = 1 - 1 / n - v**2
    valid = z_norm2 > np.finfo(float).eps
    two_mode = one_mode.copy()
    # Orthogonalize the centered coordinate vector against v before Rayleigh–Ritz.
    cross = (rayleigh_vz[valid] - v[valid] * rayleigh_v[valid]) / np.sqrt(z_norm2[valid])
    diagonal = (
        rayleigh_z[valid]
        - 2 * v[valid] * rayleigh_vz[valid]
        + v[valid] ** 2 * rayleigh_v[valid]
    ) / z_norm2[valid]
    v_part = rayleigh_v[valid]
    projected_min = (v_part + diagonal - np.hypot(v_part - diagonal, 2 * cross)) / 2
    two_mode[valid] = np.maximum(one_mode[valid], 1 - projected_min / lambda2)

    min_degree_after = np.minimum(degrees.min(), degrees - budget)
    neighbour_degree = degrees[A.indices] - ratio[source_rows] * A.data
    np.minimum.at(min_degree_after, source_rows, neighbour_degree)
    degree_bound = np.maximum(0, 1 - (n / (n - 1)) * min_degree_after / lambda2)
    combined = np.maximum(two_mode, degree_bound)
    if (combined - ratio > CHECK_TOL).any():
        raise ArithmeticError("The lower and upper spectral loss bounds are inconsistent")
    return one_mode, two_mode, degree_bound, combined, ratio


def validation_groups(degrees, one_mode, combined, upper, whole_graph):
    n = len(degrees)
    groups = {}
    if whole_graph:
        return {i: {"full"} for i in range(n)}

    def mark(indices, name):
        for i in indices:
            groups.setdefault(int(i), set()).add(name)

    rng = np.random.default_rng(RANDOM_SEED)
    mark(rng.choice(n, min(n, RANDOM_SIZE), replace=False), "random")
    mark(np.flatnonzero(degrees <= 2 * degrees.min()), "low_strength")
    mark(np.argsort(-one_mode, kind="stable")[:TOP_COUNT], "top_one_mode")
    mark(np.argsort(-combined, kind="stable")[:TOP_COUNT], "top_combined")
    # Any vertex outside this set is certified not to exceed the best evaluated case.
    mark(np.flatnonzero(upper >= combined.max() - CHECK_TOL), "max_candidate")
    return groups


def init_worker(n, indices, indptr, data):
    global _WORK_A, _WORK_L
    _WORK_A = sparse.csr_matrix((data, indices, indptr), shape=(n, n))
    _WORK_L = np.diag(np.asarray(_WORK_A.sum(axis=1)).ravel()) - _WORK_A.toarray()


def reference_solve(task):
    i, r = task
    pos = slice(_WORK_A.indptr[i], _WORK_A.indptr[i + 1])
    neighbours = _WORK_A.indices[pos]
    removed = r * _WORK_A.data[pos]
    Lp = _WORK_L.copy()
    Lp[i, i] -= removed.sum()
    Lp[neighbours, neighbours] -= removed
    Lp[i, neighbours] += removed
    Lp[neighbours, i] += removed
    values, modes = linalg.eigh(Lp, subset_by_index=[1, 1], check_finite=False)
    v = modes[:, 0]
    lm = float(values[0])
    residual = float(np.linalg.norm(Lp @ v - lm * v))
    return lm, residual, float(v[i] ** 2), int(np.argmax(v**2))


def make_rows(name, A, labels, workers):
    L, degrees, v, meta = prepare(A, labels)
    lam = meta["lambda2"]
    if meta["reference_residual"] > CHECK_TOL:
        raise ArithmeticError("Reference eigenpair residual exceeds tolerance")
    n = len(labels)
    conditions = []
    job_inputs = []
    sparse_A = sparse.csr_matrix(A)
    for fraction in DOSES:
        budget = fraction * degrees.min()
        b1, b2, bd, bc, upper = spectral_bounds(sparse_A, degrees, v, lam, budget)
        groups = validation_groups(degrees, b1, bc, upper, name == "celegans")
        indices = sorted(groups)
        job_inputs.extend((i, float(upper[i])) for i in indices)
        conditions.append((fraction, budget, b1, b2, bd, bc, upper, groups, indices))
    init_args = (n, sparse_A.indices, sparse_A.indptr, sparse_A.data)
    if workers == 1 or name == "celegans":
        init_worker(*init_args)
        numerical = list(map(reference_solve, job_inputs))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=init_args) as pool:
            numerical = list(pool.map(reference_solve, job_inputs, chunksize=4))

    output = []
    meta["reference_graph_name"] = name
    meta["conditions"] = []
    solutions = iter(numerical)
    for fraction, budget, b1, b2, bd, bc, upper, groups, indices in conditions:
        solved = dict(zip(indices, (next(solutions) for _ in indices)))
        group_rows = []
        uniform = budget / meta["total_weight"]
        uniform_lam = float(linalg.eigvalsh((1 - uniform) * L, subset_by_index=[1, 1])[0])
        if abs(1 - uniform_lam / lam - uniform) > CHECK_TOL:
            raise ArithmeticError("Uniform attenuation control failed")
        for i in range(n):
            lm, residual, mass, mass_i = solved.get(i, (None, None, None, None))
            loss = None if lm is None else 1 - lm / lam
            if lm is not None and (
                loss < bc[i] - CHECK_TOL or loss > upper[i] + CHECK_TOL
                or residual > CHECK_TOL or loss < -CHECK_TOL
            ):
                raise ArithmeticError(f"Spectral bound or residual check failed: {name} row {i}")
            group_rows.append({
                "graph": name,
                "fraction_of_min_strength": float(fraction),
                "budget": float(budget),
                "uniform_loss": float(uniform),
                "neuron": str(labels[i]),
                "strength": float(degrees[i]),
                "reference_mode_mass": float(v[i] ** 2),
                "B1": float(b1[i]),
                "B2": float(b2[i]),
                "Bdegree": float(bd[i]),
                "Bcombined": float(bc[i]),
                "upper": float(upper[i]),
                "D": loss,
                "perturbed_lambda2": lm,
                "residual": residual,
                "perturbed_mode_mass_at_vertex": mass,
                "perturbed_max_mode_neuron": None if mass_i is None else str(labels[mass_i]),
                "validation_groups": "|".join(sorted(groups[i])) if i in groups else "",
            })
        exact = [group_rows[i] for i in indices]
        sample = exact if name == "celegans" else [
            r for r in exact if "random" in r["validation_groups"].split("|")
        ]
        maximum = max(exact, key=lambda x: x["D"])
        if any(group_rows[i]["upper"] > maximum["D"] + CHECK_TOL for i in range(n) if i not in groups):
            raise ArithmeticError("A vertex was skipped that could exceed the reported maximum")
        def samples_stats(key):
            err = np.array([r["D"] - r[key] for r in sample])
            data = [r[key] for r in sample]
            return {
                "median_abs_gap": float(np.median(np.maximum(err, 0))),
                "maximum_gap": float(err.max()),
                "rho": float(spearmanr([r["D"] for r in sample], data).statistic),
            }

        meta["conditions"].append({
            "dose": fraction, "budget": float(budget), "uniform_loss": float(uniform),
            "n_solved": len(indices), "n_sample": len(sample),
            "sample_loss_percentiles": [
                float(x) for x in np.percentile([r["D"] for r in sample], (0, 25, 50, 75, 100))
            ],
            "max_case": maximum,
            "max_residual": max(r["residual"] for r in exact),
            "score_stats": {key: samples_stats(key) for key in ("B1", "B2", "Bcombined")},
            "example_largest_improvement": max(exact, key=lambda x: x["B2"] - x["B1"]),
            "largest_Bcombined": float(bc.max()),
            "count_improved_over_point01": int(np.sum(bc - b1 >= 0.01)),
        })
        output.extend(group_rows)
        print(f"{name}: budget={budget:.3g}, n_exact={len(exact)}, max D={maximum['D']:.8f}",
              flush=True)
    return meta, output


def analytic_control():
    """On a complete unweighted graph, star attenuation by r gives D=r exactly."""
    n = 8
    A = np.ones((n, n)) - np.eye(n)
    labels = list(map(str, range(n)))
    _, d, v, meta = prepare(A, labels)
    lam = meta["lambda2"]
    csr = sparse.csr_matrix(A)
    init_worker(n, csr.indices, csr.indptr, csr.data)
    for r in DOSES:
        b1, b2, _, bc, upper = spectral_bounds(A, d, v, lam, r * d.min())
        for i in range(n):
            lm, residual, _, _ = reference_solve((i, r))
            if not (
                abs(1 - lm / lam - r) <= CHECK_TOL and residual <= CHECK_TOL
                and abs(b2[i] - r) <= CHECK_TOL and abs(bc[i] - r) <= CHECK_TOL
                and b1[i] <= r + CHECK_TOL and abs(upper[i] - r) <= CHECK_TOL
            ):
                raise ArithmeticError("The complete-graph analytical control failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    analytic_control()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
        },
        "sources": {name: {"url": url, "sha256": sha} for name, (url, sha) in SOURCES.items()},
        "random_seed": RANDOM_SEED, "random_sample_size": RANDOM_SIZE,
        "error_tolerance": CHECK_TOL, "analytic_control": "passed",
        "graphs": {},
    }
    tables = []
    for name, labels, A in inputs(args.data_dir):
        meta, rows = make_rows(name, A, labels, args.workers)
        summary["graphs"][name] = meta
        tables.extend(rows)
    with (args.output_dir / "vertex_results.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, tables[0])
        writer.writeheader()
        writer.writerows(tables)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as out:
        json.dump(summary, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
