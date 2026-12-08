"""Resolve the empirical scattered-contact distribution at the largest budget."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from regional_undercount import (
    BUDGETS, CSV_NAME, RANDOM_SEED, ClusterOperator, load_contacts, random_support, support_matrix,
)
from sparse_modes import ROOT, Laplacian, multigrid, solve

import numpy as np
from scipy import sparse

N_DIRECT_RANDOM = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard < args.shard_count:
        parser.error("Choose a shard index between zero and shard-count minus one")
    results = args.output_dir
    start=time.perf_counter()
    meta = json.loads((results / "regional_undercount.json").read_text(encoding="utf-8"))
    budget = BUDGETS[-1]
    mass = meta["matched_weight"]
    total = meta["total_weight"]
    with (results / "regional_undercount.csv").open(encoding="utf-8",newline="") as src:
        bounds = {int(r["support_id"]):(float(r["lower"]), float(r["upper"])) for r in csv.DictReader(src)
                  if r["kind"]=="scattered" and int(r["budget"])==budget}
    A = sparse.load_npz(args.data_dir / "flywire_t1.npz").tocsr().astype(np.float64)
    ids = np.load(args.data_dir / "flywire_t1_labels.npy", allow_pickle=False)
    with np.load(results / "flywire_t1_modes.npz", allow_pickle=False) as eig:
        lam, next_lam = map(float,eig["values"][:2])
        v=eig["vectors"][:,0]
    base = Laplacian(A)
    i,j,w,region,codes = load_contacts(args.data_dir / CSV_NAME, ids)
    del region,codes
    cumulative = np.cumsum(w,dtype=np.int64)
    if cumulative[-1]!=total:
        raise ArithmeticError("Contact population differs from the original experiment")
    del w
    base.preconditioner = multigrid(A,base.degree)
    rho = budget / mass
    seeds = list(range(RANDOM_SEED,RANDOM_SEED+N_DIRECT_RANDOM))[args.shard::args.shard_count]
    output = []
    for k,seed in enumerate(seeds,1):
        chosen,count = random_support(cumulative,total,mass,seed)
        C = support_matrix(i[chosen],j[chosen],count,A.shape)
        op = ClusterOperator(base,C,rho)
        ans = solve(op,block=1,want=1,seed=9781,warm=v[:,None],tol=5e-7,maximum_iterations=90)
        val = float(ans["values"][0])
        residual = float(ans["residuals"][0])
        gap = (1-rho)*next_lam-val
        if gap <= 1e-4 or residual > 7e-7:
            raise ArithmeticError(f"Unresolved perturbation from seed {seed}")
        loss = 1 - val/lam
        precision = residual**2/gap/lam
        lower,upper = bounds[seed]
        if loss < lower-1e-8 or loss > upper+1e-8 or precision > 1e-7:
            raise ArithmeticError(f"Direct precision or interval check failed at seed {seed}")
        output.append({
            "seed": seed, "budget": budget, "direct_loss": loss,
            "upper_numerical_error": precision, "residual": residual,
        })
        if k%4==0 or k==len(seeds):
            print(f"Shard {args.shard}: {k}/{len(seeds)} in {time.perf_counter()-start:.1f} s",flush=True)
    name = "scattered_direct_all.json" if args.shard_count == 1 else f"scattered_direct_{args.shard}.json"
    file = results / name
    file.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
