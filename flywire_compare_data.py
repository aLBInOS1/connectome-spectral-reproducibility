"""Assemble the two FlyWire contact graphs on the proofread v783 roots."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from flywire_data import checked_input
from regional_undercount import NO_REGION, MIN_REGION_WEIGHT, load_contacts

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

PRINCETON_NAME = "connections_princeton_no_threshold.csv.gz"
BUHMANN_NAME = "connections_buhmann_no_threshold.csv.gz"
BUHMANN_URL = (
    "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/"
    f"{BUHMANN_NAME}?generation=1751983864540480"
)
BUHMANN_BYTES = 212_093_967
BUHMANN_SHA256 = "e40e028b47f9bfc9b6b5a8da534be307eaded1f716b9a39e2c4a586c9f7fc67e"


def buhmann_input(data_dir):
    path = data_dir / BUHMANN_NAME
    if not path.exists():
        from flywire_data import download_csv
        pending = path.with_suffix(".gz.partial")
        download_csv(BUHMANN_URL, pending, BUHMANN_BYTES)
        verify = pending
    else:
        verify = path
    with verify.open("rb") as f:
        sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    if verify.stat().st_size != BUHMANN_BYTES or sha256 != BUHMANN_SHA256:
        raise ValueError(f"{BUHMANN_NAME} differs from the pinned input ({sha256})")
    if verify != path:
        verify.replace(path)
    return path, {
        "name": path.name, "url": BUHMANN_URL, "bytes": path.stat().st_size,
        "sha256": sha256, "md5": "8332c0f03acd2419f56f9bbc002a1554", "object_generation": "1751983864540480",
    }


def induced(a, subset):
    return a[subset, :][:, subset].tocsr()


def largest_component(a):
    count, membership = connected_components(a, directed=False, return_labels=True)
    sizes = np.bincount(membership)
    # Ties are settled by the first label, in increasing root-ID order.
    return np.flatnonzero(membership == sizes.argmax()), int(count)


def common_component(graphs, cores):
    common = np.intersect1d(*cores, assume_unique=True)
    steps = [int(len(common))]
    while common.size:
        keep = [largest_component(induced(a, common))[0] for a in graphs]
        local = np.intersect1d(*keep, assume_unique=True)
        if len(local) == len(common):
            return common, steps
        common = common[local]
        steps.append(int(len(common)))
    raise ArithmeticError("No common connected vertex set")


def project_contacts(i, j, weights, region, subset, n):
    position = np.full(n, -1, dtype=np.int32)
    position[subset] = np.arange(len(subset), dtype=np.int32)
    left, right = position[i], position[j]
    mask = (left >= 0) & (right >= 0)
    return left[mask], right[mask], weights[mask], region[mask]


def region_masses(weights, region, codes):
    totals = np.bincount(region, weights=weights, minlength=len(codes)).astype(np.int64)
    return {name: int(totals[key]) for name, key in sorted(codes.items())}


def graph_counts(a):
    return {"n": int(a.shape[0]), "m": int(a.nnz // 2),
            "total_weight": int(a.data.sum(dtype=np.int64) // 2)}


def group_summary(a, roots, group, core, common):
    induced_group = induced(a, group)
    _, labels = connected_components(induced_group, directed=False, return_labels=True)
    rows = a[group, :].tocoo()
    outside = ~np.isin(rows.col, group)
    edges = [
        {"inside": str(roots[group[i]]), "outside": str(roots[j]), "weight": int(w)}
        for i, j, w in zip(rows.row[outside], rows.col[outside], rows.data[outside])
    ]
    return {
        "internal_component_sizes": sorted(np.bincount(labels).tolist(), reverse=True),
        "internal_pairs": int(induced_group.nnz // 2),
        "internal_weight": int(induced_group.data.sum(dtype=np.int64) // 2),
        "external_pairs": len(edges), "external_weight": sum(e["weight"] for e in edges),
        "external_edges": edges,
        "vertices_in_native_lcc": int(np.isin(group, core).sum()),
        "vertices_in_common_set": int(np.isin(group, common).sum()),
    }


def load_cached_contacts(cache, detector):
    with np.load(cache / f"{detector}_contacts.npz", allow_pickle=False) as data:
        i, j, weights, region = (data[key] for key in ("i", "j", "weights", "region"))
    codes = json.loads((cache / f"{detector}_regions.json").read_text(encoding="utf-8"))
    return i, j, weights, region, codes


def prepare_detector(path, roots, name, cache):
    i, j, weights, region, codes = load_contacts(path, roots)
    np.savez(cache / f"{name}_contacts.npz", i=i, j=j, weights=weights, region=region)
    (cache / f"{name}_regions.json").write_text(json.dumps(codes) + "\n", encoding="utf-8")
    n = len(roots)
    directed = sparse.coo_matrix((weights, (i, j)), shape=(n, n)).tocsr()
    a = (directed + directed.T).tocsr()
    a.sort_indices()
    core, count = largest_component(a)
    report = {
        "retained_csv_rows": int(len(weights)), "components_on_all_proofread_roots": count,
        "native_lcc": graph_counts(induced(a, core)),
    }
    sparse.save_npz(cache / f"{name}_full.npz", a, compressed=False)
    print(f"{name}: {report}", flush=True)
    return a, core, report


def prepare(data_dir, cache, spectra):
    cache.mkdir(parents=True, exist_ok=True)
    root_path, root_meta = checked_input(data_dir, "proofread_root_ids_783.npy")
    roots = np.unique(np.load(root_path, allow_pickle=False).astype(np.int64))
    if len(roots) != 139255:
        raise ArithmeticError("Unexpected count of proofread v783 roots")
    path_p, meta_p = checked_input(data_dir, PRINCETON_NAME)
    a, core_a, diag_a = prepare_detector(path_p, roots, "princeton", cache)
    path_b, meta_b = buhmann_input(data_dir)
    b, core_b, diag_b = prepare_detector(path_b, roots, "buhmann", cache)
    common, sizes = common_component((a, b), (core_a, core_b))

    # The published modes are ordered by the sorted roots of the Princeton LCC.
    with np.load(spectra / "flywire_t1_modes.npz", allow_pickle=False) as modes:
        v = modes["vectors"][:, 0]
    if len(core_a) != len(v):
        raise ArithmeticError("Princeton largest component differs from the published modes")
    local_top = np.argsort(-(v*v), kind="stable")[:15]
    group = core_a[local_top]
    p_group = group_summary(a, roots, group, core_a, common)
    b_group = group_summary(b, roots, group, core_b, common)
    p_group["original_mode_mass"] = float(np.sum(v[local_top]**2))
    manifest = {
        "dataset": "FlyWire FAFB v783",
        "inputs": [meta_p, meta_b, root_meta],
        "n_proofread_roots": len(roots),
        "matched_vertex_counts": sizes,
        "detectors": {
            name: diag | {"common": graph_counts(induced(graph, common)), "group": group_diag}
            for name, diag, graph, group_diag in
            (("princeton", diag_a, a, p_group), ("buhmann", diag_b, b, b_group))
        },
        "top15_princeton_root_ids": [str(roots[i]) for i in group],
    }
    np.savez(cache / "sets.npz", roots=roots, princeton=core_a, buhmann=core_b, common=common)
    del a, b

    eligible = None
    for name in ("princeton", "buhmann"):
        i, j, weights, region, codes = load_cached_contacts(cache, name)
        matched = project_contacts(i, j, weights, region, common, len(roots))
        matched_masses = region_masses(matched[2], matched[3], codes)
        manifest["detectors"][name]["common_region_weights"] = matched_masses
        if name == "princeton":
            full = project_contacts(i, j, weights, region, core_a, len(roots))
            original = region_masses(full[2], full[3], codes)
            eligible = [r for r, mass in original.items() if r != NO_REGION and mass >= MIN_REGION_WEIGHT]
            manifest["detectors"][name]["native_region_weights"] = original
            del full
        del i, j, weights, region, matched
    manifest["original_regions"] = eligible
    (cache / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Common vertex set: {sizes}. Princeton group: {p_group}; Buhmann group: {b_group}", flush=True)
    return manifest
