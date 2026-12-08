"""Sparse symmetric Laplacian eigensolver for the adult fly graphs."""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, lobpcg
import pyamg

ROOT = Path(__file__).resolve().parent
TOL = 4e-9
MAXITER = 180


class Laplacian:
    def __init__(self, adjacency, degree=None, vertex=None, attenuation=0.0):
        self.adjacency = adjacency
        self.degree = (
            np.asarray(adjacency.sum(axis=1)).ravel() if degree is None else degree
        )
        self.vertex = vertex
        self.diagonal = self.degree.copy()
        if vertex is not None:
            start, end = adjacency.indptr[vertex:vertex + 2]
            self.neighbours = adjacency.indices[start:end]
            self.losses = attenuation * adjacency.data[start:end]
            self.diagonal[vertex] -= self.losses.sum()
            self.diagonal[self.neighbours] -= self.losses
        if not (self.diagonal > 0).all():
            raise ValueError("This solver requires positive weighted degrees")
        self.operator = LinearOperator(adjacency.shape, self.apply, dtype="float64")
        self.inverse_diagonal = 1 / self.diagonal
        self.preconditioner = LinearOperator(
            adjacency.shape, self.precondition, dtype="float64"
        )

    def apply(self, x):
        X = x.reshape(len(self.degree), -1)
        result = self.degree[:, None] * X - self.adjacency @ X
        if self.vertex is not None:
            deltas = self.losses[:, None] * (X[self.vertex] - X[self.neighbours])
            result[self.vertex] -= deltas.sum(axis=0)
            result[self.neighbours] += deltas
        return result.reshape(x.shape)

    def precondition(self, x):
        output = self.inverse_diagonal[:, None] * x.reshape(len(self.degree), -1)
        return output.reshape(x.shape)


def multigrid(adjacency, degree):
    # The shift stabilizes the preconditioner only. The operator being solved is L.
    shifted = -adjacency
    shifted.setdiag(degree + 0.02)
    shifted.sort_indices()
    return pyamg.smoothed_aggregation_solver(
        shifted, B=np.ones((len(degree), 1)), symmetry="symmetric",
        strength=("symmetric", {"theta": 0.015}),
        smooth=("jacobi", {"filter_entries": True}), max_coarse=40,
    ).aspreconditioner()


def solve(laplacian, *, block, want, seed, warm=None, tol=TOL, maximum_iterations=MAXITER):
    if not 0 < want <= block:
        raise ValueError("Invalid eigensolver block sizes")
    n = len(laplacian.degree)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, block)) / np.sqrt(laplacian.diagonal[:, None])
    if warm is not None:
        columns = min(warm.shape[1], block)
        X[:, :columns] = warm[:, :columns]
    X -= X.mean(axis=0)
    with warnings.catch_warnings(record=True) as convergence_warnings:
        warnings.simplefilter("always", UserWarning)
        values, modes, history = lobpcg(
            laplacian.operator, X, Y=np.full((n, 1), n**-0.5),
            M=laplacian.preconditioner, tol=tol, maxiter=maximum_iterations,
            largest=False, retResidualNormsHistory=True,
        )
    order = np.argsort(values)[:want]
    vals, vecs = values[order], modes[:, order]
    vecs -= vecs.mean(axis=0)
    vecs /= np.linalg.norm(vecs, axis=0)
    residual = np.linalg.norm(laplacian.apply(vecs) - vecs * vals, axis=0)
    return {
        "values": vals, "vectors": vecs, "residuals": residual,
        "iterations": len(history) - 2,
        "warnings": len(convergence_warnings),
    }


def baseline(path, cutoff, out):
    A = sparse.load_npz(path / f"flywire_t{cutoff}.npz").tocsr().astype(np.float64)
    op = Laplacian(A)
    op.preconditioner = multigrid(A, op.degree)
    solutions = []
    seeds = (8151, 19733)
    for seed in seeds:
        start = time.perf_counter()
        ans = solve(op, block=4, want=3, seed=seed)
        solutions.append((seed, ans))
        print(f"t={cutoff}: seed={seed}, eigenvalues={ans['values']}, "
              f"residuals={ans['residuals']}, {ans['iterations']} iterations, "
              f"{time.perf_counter() - start:.1f} s", flush=True)
    save_reference(path, cutoff, out, op.degree, solutions)


def save_reference(path, cutoff, out, degree, solutions):
    diagnostics = [
        {"seed": seed, "values": ans["values"].tolist(),
         "residuals": ans["residuals"].tolist(),
         "iterations": ans.get("iterations"), "warnings": ans.get("warnings")}
        for seed, ans in solutions
    ]
    best = min((ans for _, ans in solutions), key=lambda a: max(a["residuals"]))
    leeway = 2e-7
    if any(max(ans["residuals"]) > leeway for _, ans in solutions):
        raise ArithmeticError(f"Unconverged FlyWire baseline for threshold {cutoff}")
    if any(max(abs(best["values"] - r["values"])) > leeway for r in diagnostics):
        raise ArithmeticError("Independent starting blocks found different eigenvalues")

    v = best["vectors"][:, 0]
    labels = np.load(path / f"flywire_t{cutoff}_labels.npy", allow_pickle=False)
    peak = int(np.argmax(v**2))
    report = {
        "threshold": cutoff, "lambda2": float(best["values"][0]), "lambda3": float(best["values"][1]),
        "lambda4": float(best["values"][2]) if len(best["values"]) > 2 else None, "min_strength": float(degree.min()),
        "inverse_ipr": float(1 / np.sum(v**4)), "max_mass": float(v[peak]**2),
        "max_mass_id": str(labels[peak]), "max_mass_strength": float(degree[peak]),
        "independent_runs": diagnostics,
        "iterations_best": best["iterations"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"flywire_t{cutoff}_baseline.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez(out / f"flywire_t{cutoff}_modes.npz", vectors=best["vectors"],
             values=best["values"], residuals=best["residuals"])
    print(f"Saved spectral reference (threshold {cutoff})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--threshold", type=int, choices=[0, 1, 5], action="append")
    args = parser.parse_args()
    for cutoff in args.threshold or [1, 5, 0]:
        baseline(args.data_dir, cutoff, args.output_dir)


if __name__ == "__main__":
    main()
