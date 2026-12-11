"""Assemble sparse FlyWire v783 graphs from published data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent
RELEASE = "FlyWire FAFB v783"
SOURCES = {
    "connections_princeton_no_threshold.csv.gz": (
        "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/"
        "connections_princeton_no_threshold.csv.gz?generation=1751983882423412",
        "694f7e5bd018b83c71eeb0ba55b50e7e",
    ),
    "proofread_root_ids_783.npy": (
        "https://zenodo.org/records/10676866/files/proofread_root_ids_783.npy?download=1",
        "e0e6c19732fd8c7a4e39a2d170105421",
    ),
}
CSV_COLS = ["pre_root_id", "post_root_id", "syn_count"]
CSV_BYTES = 275_679_780
THRESHOLDS = (1, 5)



def download_csv(url, path, byte_count=CSV_BYTES):
    # Bounded parallel range requests avoid reading the complete object into RAM.
    block = 4 * (1 << 20)

    def fetch(offset):
        end = min(offset + block, byte_count) - 1
        wanted = f"bytes {offset}-{end}/{byte_count}"
        last_error = None
        for retry in range(4):
            separator = "&" if "?" in url else "?"
            request = urllib.request.Request(f"{url}{separator}part={offset}", headers={"Range": f"bytes={offset}-{end}"})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != wanted:
                        raise ValueError(f"Unexpected response for {wanted}")
                    blob = response.read()
                if len(blob) != end - offset + 1:
                    raise ValueError(f"Truncated FlyWire segment at {offset}")
                return blob
            except (OSError, ValueError) as err:
                last_error = err
                time.sleep(2**retry)
        raise RuntimeError(f"Cannot download FlyWire segment at {offset}") from last_error

    offsets = list(range(0, byte_count, block))
    with path.open("wb") as file, ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(offsets), 12):
            for blob in pool.map(fetch, offsets[start:start + 12]):
                file.write(blob)
            print(f"Downloaded {file.tell() / 1e6:.0f} MB / {byte_count / 1e6:.0f} MB", flush=True)


def checked_input(data_dir, name):
    url, expected = SOURCES[name]
    dest = data_dir / name
    pending = dest.with_name(name + ".partial")
    if not dest.exists():
        print(f"Downloading {name}", flush=True)
        if name.startswith("connections_"):
            download_csv(url, pending)
        else:
            with urllib.request.urlopen(url, timeout=90) as response, pending.open("wb") as file:
                shutil.copyfileobj(response, file, length=1 << 20)
        verify = pending
    else:
        verify = dest
    with verify.open("rb") as file:
        md5 = hashlib.file_digest(file, "md5").hexdigest()
    if md5 != expected:
        raise ValueError(f"{name} checksum mismatch ({md5}); published data required")
    with verify.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    if verify == pending:
        pending.replace(dest)
    return dest, {"name": name, "url": url, "md5": md5, "sha256": sha256, "bytes": dest.stat().st_size}


def load_directed(path, roots):
    # Reindex int64 root IDs without conversion through floating point.
    n = len(roots)
    coded, counts = [], []
    total = excluded_rows = excluded_weight = self_rows = self_weight = 0
    for part in pd.read_csv(path, usecols=CSV_COLS, dtype={
        "pre_root_id": "int64", "post_root_id": "int64", "syn_count": "int32"
    }, chunksize=500_000):
        pre = part["pre_root_id"].to_numpy()
        post = part["post_root_id"].to_numpy()
        raw_count = part["syn_count"].to_numpy()
        if (raw_count <= 0).any():
            raise ValueError("Nonpositive synapse count in input")
        total += len(part)
        i = roots.searchsorted(pre).clip(max=n - 1)
        j = roots.searchsorted(post).clip(max=n - 1)
        matched = (roots[i] == pre) & (roots[j] == post)
        nonroots = ~matched
        excluded_rows += np.count_nonzero(nonroots)
        excluded_weight += raw_count[nonroots].sum(dtype=np.int64)
        self_mask = matched & (i == j)
        self_rows += np.count_nonzero(self_mask)
        self_weight += raw_count[self_mask].sum(dtype=np.int64)
        keep = matched & ~self_mask
        coded.append(i[keep].astype(np.int32) * np.int64(n) + j[keep])
        counts.append(raw_count[keep])
    idx = np.concatenate(coded)
    w = np.concatenate(counts)
    del coded, counts, part
    row = (idx // n).astype(np.int32)
    col = (idx % n).astype(np.int32)
    del idx
    C = sparse.coo_matrix((w, (row, col)), shape=(n, n)).tocsr()
    C.sort_indices()
    return C, {
        "csv_rows": int(total), "rows_with_nonroot": int(excluded_rows),
        "weight_with_nonroot": int(excluded_weight), "autapse_rows": int(self_rows),
        "autapse_weight": int(self_weight), "directed_pairs_unthresholded": int(C.nnz),
        "total_weight_unthresholded": int(C.data.sum(dtype=np.int64)),
    }


def graph_at_threshold(C, roots, minimum):
    if minimum == 1:
        selected = C
    else:
        selected = C.copy()
        selected.data[selected.data < minimum] = 0
        selected.eliminate_zeros()
    cardinality = selected.nnz
    retained_weight = int(selected.data.sum(dtype=np.int64))
    A = (selected + selected.T).tocsr()
    if minimum > 1:
        del selected
    n_components, comp_labels = connected_components(A, directed=False, return_labels=True)
    sizes = np.bincount(comp_labels)
    keep = np.flatnonzero(comp_labels == sizes.argmax())
    whole_m = A.nnz // 2
    if len(keep) != len(roots):
        A = A[keep, :][:, keep].tocsr()
    A.sort_indices()
    weights = np.asarray(A.sum(axis=1)).ravel()
    info = {
        "threshold_directed_pairs": minimum,
        "directed_pairs": int(cardinality),
        "released_vertices": int(len(roots)),
        "original_components": int(n_components),
        "isolates_before_lcc": int(np.count_nonzero(sizes == 1)),
        "n": int(len(keep)), "m": int(A.nnz // 2),
        "weight_all_retained_pairs": retained_weight,
        "total_weight": int(A.data.sum(dtype=np.int64) // 2),
        "removed_edges_outside_lcc": int(whole_m - A.nnz // 2),
        "min_strength": int(weights.min()),
        "count_min_strength": int(np.count_nonzero(weights == weights.min())),
        "smallest_strength_counts": [
            [i, int(np.count_nonzero(weights == i))] for i in range(1, 11)
        ],
    }
    return A, roots[keep], info


def build(data_dir, report_path):
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path, csv_src = checked_input(data_dir, "connections_princeton_no_threshold.csv.gz")
    root_path, root_src = checked_input(data_dir, "proofread_root_ids_783.npy")
    roots = np.unique(np.load(root_path, allow_pickle=False).astype(np.int64))
    if len(roots) != 139255:
        raise ValueError("Unexpected count of FlyWire v783 proofread root IDs")
    C, parsing = load_directed(csv_path, roots)
    print(f"Read {parsing['csv_rows']:,} CSV rows; {C.nnz:,} directed pairs", flush=True)
    report = {"release": RELEASE, "sources": [csv_src, root_src], "parsing": parsing, "graphs": {}}
    for cutoff in THRESHOLDS:
        A, ids, meta = graph_at_threshold(C, roots, cutoff)
        print(f"Threshold {cutoff}: {meta}", flush=True)
        np.save(data_dir / f"flywire_t{cutoff}_labels.npy", ids)
        sparse.save_npz(data_dir / f"flywire_t{cutoff}.npz", A, compressed=False)
        report["graphs"][str(cutoff)] = meta
        del A, ids
    # Threshold 0 is an internal filename index for the unthresholded graph
    # induced on the threshold-5 component, not a third filtering rule.
    matched_labels = np.load(data_dir / "flywire_t5_labels.npy", allow_pickle=False)
    matched_ids = roots.searchsorted(matched_labels)
    sub = C[matched_ids, :][:, matched_ids]
    matched, kept_labels, meta = graph_at_threshold(sub, matched_labels, 1)
    if not np.array_equal(kept_labels, matched_labels):
        raise ArithmeticError("The matched unthresholded graph must stay connected")
    filtered = sparse.load_npz(data_dir / "flywire_t5.npz").tocsr()
    if ((matched - filtered).data < 0).any():
        raise ArithmeticError("Thresholded weights exceed original weights on the common vertex set")
    np.save(data_dir / "flywire_t0_labels.npy", matched_labels)
    sparse.save_npz(data_dir / "flywire_t0.npz", matched, compressed=False)
    report["graphs"]["0"] = meta
    print(f"Common vertex set, no additional threshold: {meta}", flush=True)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "flywire_graphs.json")
    args = parser.parse_args()
    build(args.data_dir, args.report)


if __name__ == "__main__":
    main()
