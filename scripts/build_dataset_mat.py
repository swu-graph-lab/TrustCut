#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build unified .mat graph datasets.

Main improvements over the original script:
1. Does not force args.dataset = "pubmed".
2. Supports more PyG homogeneous datasets: Cora/CiteSeer, WebKB,
   Chameleon/Squirrel, Amazon Photo/Computers, Coauthor CS/Physics,
   and the newer heterophilous benchmark datasets when installed.
3. Supports PyG heterogeneous datasets such as DBLP and HGBDataset ACM/DBLP/IMDB
   by projecting them to a homogeneous graph over a target node type.
4. Supports local .mat/.npz/.npy-folder/.pt/.pth/.pkl files, which is the most reliable
   way to convert AMAP, BAT, EAT, UAT and many graph-clustering benchmark files.

Output fields:
    name, feature, adj, label, edge_index, n_classes, n_samples, n_edges,
    feature_shape, adj_shape, label_shape, Note
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch

from torch_geometric.data import Data, HeteroData
from torch_geometric.datasets import Planetoid, WebKB, WikipediaNetwork
from torch_geometric.utils import to_scipy_sparse_matrix, to_undirected


# Optional PyG datasets are imported lazily to keep the script compatible with
# older PyG versions.
def _optional_import_dataset(class_name: str):
    import torch_geometric.datasets as pyg_datasets

    if not hasattr(pyg_datasets, class_name):
        return None
    return getattr(pyg_datasets, class_name)


PYG_NAME_ALIASES = {
    "cora": "Cora",
    "citeseer": "CiteSeer",
    "cite": "CiteSeer",
    "pubmed": "PubMed",
    "texas": "Texas",
    "cornell": "Cornell",
    "wisconsin": "Wisconsin",
    "chameleon": "chameleon",
    "squirrel": "squirrel",
    "amap": "Photo",          # common graph-clustering alias for Amazon Photo
    "amazon_photo": "Photo",
    "photo": "Photo",
    "amazon_computers": "Computers",
    "computers": "Computers",
    "coauthor_cs": "CS",
    "coauthor_physics": "Physics",
}

# Default target node type used when converting heterogeneous graphs to a single
# homogeneous graph for node classification/clustering.
DEFAULT_TARGET_NODE_TYPE = {
    "dblp": "author",
    "acm": "paper",
    "imdb": "movie",
    "freebase": "book",
}


COMMON_FEATURE_KEYS = (
    "feature", "features", "x", "X", "attr", "attrs", "attribute", "attributes",
    "node_features", "feat", "feats", "Attributes",
)
COMMON_LABEL_KEYS = (
    "label", "labels", "y", "Y", "gnd", "target", "targets", "class", "group",
    "truth", "Label", "labels_all",
)
COMMON_ADJ_KEYS = (
    "adj", "A", "network", "graph", "W", "G", "adjacency", "edge", "edges",
    "edge_index",
)


def _to_numpy(value: Any) -> np.ndarray:
    """Convert tensors/lists/matlab arrays to numpy arrays."""
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if sp.issparse(value):
        return value
    arr = np.asarray(value)
    # MATLAB sometimes stores object arrays/cell arrays around actual arrays.
    while arr.dtype == object and arr.size == 1:
        arr = np.asarray(arr.item())
    return arr


def _squeeze_label(label: Any) -> np.ndarray:
    y = _to_numpy(label)
    if sp.issparse(y):
        y = y.toarray()
    y = np.asarray(y)
    # One-hot labels are common in MATLAB files.
    if y.ndim == 2 and min(y.shape) > 1:
        if y.shape[0] < y.shape[1] and y.shape[0] <= 100:
            # Class x node -> transpose-like argmax over classes.
            y = y.argmax(axis=0)
        else:
            # Node x class.
            y = y.argmax(axis=1)
    y = y.reshape(-1).astype(np.int64)
    # Convert 1-based MATLAB labels to 0-based labels when safe.
    uniq = np.unique(y)
    if uniq.size > 0 and uniq.min() == 1 and 0 not in uniq:
        y = y - 1
    return y


def _as_csr_adj(adj_or_edges: Any, num_nodes: Optional[int] = None) -> sp.csr_matrix:
    """Accept scipy sparse/dense adjacency or 2xE / Ex2 edge list."""
    if sp.issparse(adj_or_edges):
        adj = adj_or_edges.tocsr()
    elif torch.is_tensor(adj_or_edges):
        arr = adj_or_edges.detach().cpu().numpy()
        adj = _array_to_adj(arr, num_nodes)
    else:
        arr = np.asarray(adj_or_edges)
        # Unwrap MATLAB object arrays if needed.
        while arr.dtype == object and arr.size == 1:
            arr = np.asarray(arr.item())
        adj = _array_to_adj(arr, num_nodes)

    if num_nodes is not None and adj.shape != (num_nodes, num_nodes):
        raise ValueError(f"adj shape {adj.shape} does not match num_nodes={num_nodes}")
    adj.data = np.ones_like(adj.data, dtype=np.float32)
    return adj.astype(np.float32).tocsr()


def _array_to_adj(arr: np.ndarray, num_nodes: Optional[int] = None) -> sp.csr_matrix:
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"Cannot parse adjacency/edges with shape {arr.shape}")

    # Dense square adjacency.
    if arr.shape[0] == arr.shape[1] and (num_nodes is None or arr.shape[0] == num_nodes):
        return sp.csr_matrix(arr.astype(np.float32))

    # Edge index: 2 x E or E x 2.
    if arr.shape[0] == 2 and arr.shape[1] != 2:
        row, col = arr[0], arr[1]
    elif arr.shape[1] == 2:
        row, col = arr[:, 0], arr[:, 1]
    else:
        raise ValueError(f"Cannot parse edge list/adjaency with shape {arr.shape}")

    row = row.astype(np.int64)
    col = col.astype(np.int64)
    if row.size == 0:
        n = int(num_nodes or 0)
    else:
        # Convert common 1-based MATLAB edge ids to 0-based ids.
        if min(row.min(), col.min()) == 1 and 0 not in row and 0 not in col:
            row = row - 1
            col = col - 1
        n = int(num_nodes or (max(row.max(), col.max()) + 1))
    data = np.ones(row.shape[0], dtype=np.float32)
    return sp.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()


def _first_existing(mapping: Mapping[str, Any], keys: Sequence[str]) -> Tuple[Optional[str], Optional[Any]]:
    for k in keys:
        if k in mapping:
            return k, mapping[k]
    # Also allow case-insensitive lookup.
    lower_to_key = {str(k).lower(): k for k in mapping.keys()}
    for k in keys:
        real = lower_to_key.get(k.lower())
        if real is not None:
            return str(real), mapping[real]
    return None, None


def _dict_from_file(path: str | os.PathLike[str]) -> Dict[str, Any]:
    path = str(path)
    suffix = Path(path).suffix.lower()
    if suffix == ".mat":
        return {k: v for k, v in sio.loadmat(path).items() if not k.startswith("__")}
    if suffix == ".npz":
        loaded = np.load(path, allow_pickle=True)
        return {k: loaded[k] for k in loaded.files}
    if suffix in {".pt", ".pth"}:
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, Data) or isinstance(obj, HeteroData):
            return {"pyg_data": obj}
        if isinstance(obj, dict):
            return obj
        raise ValueError(f"Unsupported torch object type: {type(obj)}")
    if suffix in {".pkl", ".pickle"}:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, Data) or isinstance(obj, HeteroData):
            return {"pyg_data": obj}
        raise ValueError(f"Unsupported pickle object type: {type(obj)}")
    raise ValueError(f"Unsupported file suffix: {suffix}. Use .mat/.npz/.pt/.pth/.pkl or a directory containing *_adj.npy/*_feat.npy/*_label.npy")



def _load_npy_value(path: Path) -> Any:
    """Load a .npy file; supports normal ndarray and pickled scipy sparse/object."""
    obj = np.load(str(path), allow_pickle=True)
    # np.save(scipy_sparse) often comes back as 0-d object array.
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
        obj = obj.item()
    return obj


def _find_file_by_candidates(folder: Path, dataset_name: str, role: str) -> Path:
    """Find adj/feat/label npy files in a folder such as dblp/dblp_adj.npy."""
    name = dataset_name.lower()
    role_aliases = {
        "adj": ["adj", "adjacency", "a", "graph", "network", "edge_index", "edges"],
        "feat": ["feat", "feats", "feature", "features", "x", "attr", "attributes"],
        "label": ["label", "labels", "y", "gnd", "target", "group", "class"],
    }[role]

    # Highest priority: dataset_role.npy, role.npy, dataset-role.npy, dataset.role.npy
    exact_patterns = []
    for a in role_aliases:
        exact_patterns += [f"{name}_{a}.npy", f"{name}-{a}.npy", f"{name}.{a}.npy", f"{a}.npy"]
    for pat in exact_patterns:
        q = folder / pat
        if q.exists():
            return q

    # Flexible fallback: contains one alias and maybe the dataset name.
    files = sorted(folder.glob("*.npy"))
    scored = []
    for f in files:
        low = f.stem.lower()
        score = 0
        if name in low:
            score += 2
        if any(a == low or low.endswith("_" + a) or low.endswith("-" + a) or a in low.split("_") or a in low.split("-") for a in role_aliases):
            score += 5
        elif any(a in low for a in role_aliases):
            score += 1
        if score > 0:
            scored.append((score, f))
    if scored:
        scored.sort(key=lambda x: (-x[0], len(x[1].name), x[1].name))
        return scored[0][1]

    raise FileNotFoundError(
        f"Cannot find {role} .npy in folder {folder}. Expected examples: "
        f"{name}_{role_aliases[0]}.npy or {role_aliases[0]}.npy. Existing npy files: {[x.name for x in files]}"
    )


def load_local_npy_folder(folder: str | os.PathLike[str], dataset_name: str) -> Data:
    """Load folders like:
        dblp/dblp_adj.npy
        dblp/dblp_feat.npy
        dblp/dblp_label.npy

    It also accepts feat.npy/label.npy/adj.npy and common aliases.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    feat_path = _find_file_by_candidates(folder, dataset_name, "feat")
    label_path = _find_file_by_candidates(folder, dataset_name, "label")
    adj_path = _find_file_by_candidates(folder, dataset_name, "adj")

    print(f"[INFO] load feature: {feat_path}")
    print(f"[INFO] load label  : {label_path}")
    print(f"[INFO] load adj    : {adj_path}")

    feature = _load_npy_value(feat_path)
    label = _load_npy_value(label_path)
    adj_value = _load_npy_value(adj_path)

    x = _to_numpy(feature)
    if sp.issparse(x):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float32)

    y = _squeeze_label(label)
    if x.ndim != 2:
        raise ValueError(f"feature should be 2-D, got shape={x.shape} from {feat_path}")
    if x.shape[0] != y.shape[0] and x.shape[1] == y.shape[0]:
        print("[INFO] feature seems to be F x N, transposing to N x F")
        x = x.T
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"feature/label node mismatch: feature={x.shape}, label={y.shape}")

    adj = _as_csr_adj(adj_value, num_nodes=x.shape[0])
    edge_index_np = np.vstack(adj.nonzero()).astype(np.int64)
    edge_index = torch.from_numpy(edge_index_np).long()
    return Data(x=torch.from_numpy(x).float(), y=torch.from_numpy(y).long(), edge_index=edge_index)

def load_local_file(path: str | os.PathLike[str], dataset_name: str, target_node_type: Optional[str] = None,
                    hetero_mode: str = "projection") -> Data:
    """Load common local graph-clustering files and return PyG Data.

    `path` can be a file (.mat/.npz/.pt/.pth/.pkl) or a directory containing
    files such as dblp_adj.npy, dblp_feat.npy, dblp_label.npy.
    """
    path_obj = Path(path)
    if path_obj.is_dir():
        return load_local_npy_folder(path_obj, dataset_name)
    obj = _dict_from_file(path)
    if "pyg_data" in obj:
        pyg_obj = obj["pyg_data"]
        if isinstance(pyg_obj, HeteroData):
            return hetero_to_homo_target(pyg_obj, dataset_name, target_node_type, hetero_mode)
        return pyg_obj

    feature_key, feature = _first_existing(obj, COMMON_FEATURE_KEYS)
    label_key, label = _first_existing(obj, COMMON_LABEL_KEYS)
    adj_key, adj_value = _first_existing(obj, COMMON_ADJ_KEYS)

    if feature is None:
        raise KeyError(f"No feature key found in {path}. Available keys: {list(obj.keys())}")
    if label is None:
        raise KeyError(f"No label key found in {path}. Available keys: {list(obj.keys())}")
    if adj_value is None:
        raise KeyError(f"No adjacency/edge key found in {path}. Available keys: {list(obj.keys())}")

    x = _to_numpy(feature)
    if sp.issparse(x):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float32)
    # Some MATLAB files store feature as F x N.
    y = _squeeze_label(label)
    if x.shape[0] != y.shape[0] and x.shape[1] == y.shape[0]:
        x = x.T
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"feature/label node mismatch: feature key={feature_key}, shape={x.shape}; "
            f"label key={label_key}, shape={y.shape}"
        )

    adj = _as_csr_adj(adj_value, num_nodes=x.shape[0])
    edge_index_np = np.vstack(adj.nonzero()).astype(np.int64)
    edge_index = torch.from_numpy(edge_index_np).long()
    return Data(x=torch.from_numpy(x).float(), y=torch.from_numpy(y).long(), edge_index=edge_index)


def get_pyg_data(dataset_name: str, root: str = "./pyg_data",
                 target_node_type: Optional[str] = None, hetero_mode: str = "projection") -> Data:
    name = dataset_name.lower()

    if name in {"cora", "citeseer", "cite", "pubmed"}:
        dataset = Planetoid(root=root, name=PYG_NAME_ALIASES[name])
        return dataset[0]

    if name in {"texas", "cornell", "wisconsin"}:
        dataset = WebKB(root=root, name=PYG_NAME_ALIASES[name])
        return dataset[0]

    if name in {"chameleon", "squirrel"}:
        dataset = WikipediaNetwork(root=root, name=PYG_NAME_ALIASES[name], geom_gcn_preprocess=True)
        return dataset[0]

    if name in {"amap", "amazon_photo", "photo", "amazon_computers", "computers"}:
        Amazon = _optional_import_dataset("Amazon")
        if Amazon is None:
            raise ImportError("Your PyG version has no torch_geometric.datasets.Amazon. Upgrade PyG or use --input_path.")
        dataset = Amazon(root=root, name=PYG_NAME_ALIASES[name])
        return dataset[0]

    if name in {"coauthor_cs", "coauthor_physics"}:
        Coauthor = _optional_import_dataset("Coauthor")
        if Coauthor is None:
            raise ImportError("Your PyG version has no torch_geometric.datasets.Coauthor. Upgrade PyG or use --input_path.")
        dataset = Coauthor(root=root, name=PYG_NAME_ALIASES[name])
        return dataset[0]

    if name in {"roman_empire", "roman-empire", "amazon_ratings", "amazon-ratings", "minesweeper", "tolokers", "questions"}:
        HeterophilousGraphDataset = _optional_import_dataset("HeterophilousGraphDataset")
        if HeterophilousGraphDataset is None:
            raise ImportError("Your PyG version has no HeterophilousGraphDataset. Upgrade PyG or use --input_path.")
        hetero_name = {
            "roman_empire": "Roman-empire",
            "roman-empire": "Roman-empire",
            "amazon_ratings": "Amazon-ratings",
            "amazon-ratings": "Amazon-ratings",
            "minesweeper": "Minesweeper",
            "tolokers": "Tolokers",
            "questions": "Questions",
        }[name]
        dataset = HeterophilousGraphDataset(root=root, name=hetero_name)
        return dataset[0]

    # Native PyG DBLP from MAGNN.
    if name == "dblp":
        DBLP = _optional_import_dataset("DBLP")
        if DBLP is None:
            raise ImportError("Your PyG version has no torch_geometric.datasets.DBLP. Upgrade PyG or use --input_path.")
        # Conference nodes often have no x in DBLP; this transform fills missing x.
        try:
            import torch_geometric.transforms as T
            dataset = DBLP(root=root, transform=T.Constant(node_types="conference"))
        except Exception:
            dataset = DBLP(root=root)
        return hetero_to_homo_target(dataset[0], dataset_name, target_node_type, hetero_mode)

    # HGB heterogeneous datasets: ACM/DBLP/IMDB/Freebase.
    if name in {"acm", "hgb_acm", "hgb_dblp", "hgb_imdb", "imdb", "freebase", "hgb_freebase"}:
        HGBDataset = _optional_import_dataset("HGBDataset")
        if HGBDataset is None:
            raise ImportError("Your PyG version has no HGBDataset. Upgrade PyG or use --input_path.")
        hgb_name = name.replace("hgb_", "").upper()
        dataset = HGBDataset(root=root, name=hgb_name)
        return hetero_to_homo_target(dataset[0], dataset_name, target_node_type, hetero_mode)

    raise ValueError(
        f"Unsupported PyG dataset: {dataset_name}. For BAT/EAT/UAT or custom ACM/DBLP files, use --input_path."
    )


def _edge_index_to_csr(edge_index: torch.Tensor, shape: Tuple[int, int]) -> sp.csr_matrix:
    if edge_index.numel() == 0:
        return sp.csr_matrix(shape, dtype=np.float32)
    ei = edge_index.detach().cpu().numpy().astype(np.int64)
    data = np.ones(ei.shape[1], dtype=np.float32)
    return sp.coo_matrix((data, (ei[0], ei[1])), shape=shape).tocsr()


def _node_feature(data: HeteroData, node_type: str) -> torch.Tensor:
    store = data[node_type]
    if "x" in store and store.x is not None:
        x = store.x
        if x.dtype == torch.bool:
            x = x.float()
        return x.float()
    n = store.num_nodes
    # Avoid huge one-hot features for missing feature types. Constant feature is enough
    # because this node type is usually not the target type.
    return torch.ones((n, 1), dtype=torch.float32)


def _node_label(data: HeteroData, node_type: str) -> torch.Tensor:
    store = data[node_type]
    for key in ["y", "label", "labels"]:
        if key in store and store[key] is not None:
            y = store[key]
            if y.dim() > 1 and y.size(-1) > 1:
                y = y.argmax(dim=-1)
            return y.view(-1).long()
    raise ValueError(f"No label/y found for target node type {node_type!r}.")


def hetero_to_homo_target(data: HeteroData, dataset_name: str,
                          target_node_type: Optional[str] = None,
                          hetero_mode: str = "projection") -> Data:
    """Convert HeteroData to a homogeneous Data object over target_node_type.

    projection mode builds target-target edges by multiplying target->middle and
    middle->target relations, which is the usual way to obtain a homogeneous
    graph from ACM/DBLP-like heterogeneous benchmarks.
    """
    name = dataset_name.lower().replace("hgb_", "")
    target = target_node_type or DEFAULT_TARGET_NODE_TYPE.get(name)
    if target is None or target not in data.node_types:
        # Prefer the node type that owns labels.
        labeled_types = [nt for nt in data.node_types if any(k in data[nt] for k in ["y", "label", "labels"])]
        if labeled_types:
            target = labeled_types[0]
        else:
            raise ValueError(f"Cannot infer target_node_type. node_types={data.node_types}")

    x = _node_feature(data, target)
    y = _node_label(data, target)
    n_target = x.size(0)

    adj = sp.csr_matrix((n_target, n_target), dtype=np.float32)

    # Direct target-target edges.
    for edge_type in data.edge_types:
        src, rel, dst = edge_type
        ei = data[edge_type].edge_index
        if src == target and dst == target:
            adj = adj + _edge_index_to_csr(ei, (n_target, n_target))

    if hetero_mode in {"projection", "both"}:
        # Build target -> middle and middle -> target relation matrices, then project.
        out_by_mid = []
        in_by_mid = []
        for edge_type in data.edge_types:
            src, rel, dst = edge_type
            ei = data[edge_type].edge_index
            if src == target and dst != target:
                out_by_mid.append((dst, _edge_index_to_csr(ei, (n_target, data[dst].num_nodes))))
            if src != target and dst == target:
                in_by_mid.append((src, _edge_index_to_csr(ei, (data[src].num_nodes, n_target))))

        for mid1, mat_out in out_by_mid:
            for mid2, mat_in in in_by_mid:
                if mid1 == mid2:
                    adj = adj + (mat_out @ mat_in)

        # If only target<-middle edges exist, still project via transpose.
        for mid, mat_in in in_by_mid:
            adj = adj + (mat_in.T @ mat_in)
        # If only target->middle edges exist, still project via transpose.
        for mid, mat_out in out_by_mid:
            adj = adj + (mat_out @ mat_out.T)

    adj.data = np.ones_like(adj.data, dtype=np.float32)
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj = adj.maximum(adj.T).tocsr()

    row, col = adj.nonzero()
    edge_index = torch.from_numpy(np.vstack([row, col]).astype(np.int64)).long()
    return Data(x=x.float(), y=y.long(), edge_index=edge_index)


def validate_data(dataset_name: str, data: Data):
    if data.x is None or data.y is None or data.edge_index is None:
        raise RuntimeError(f"{dataset_name}: x/y/edge_index contains None.")
    if data.x.numel() == 0 or data.y.numel() == 0:
        raise RuntimeError(f"{dataset_name}: empty x or y. x={tuple(data.x.shape)}, y={tuple(data.y.shape)}")
    if data.edge_index.numel() == 0:
        print(f"[WARN] {dataset_name}: edge_index is empty.")

    n_from_x = data.x.size(0)
    n_from_y = data.y.view(-1).size(0)
    if n_from_x != n_from_y:
        raise RuntimeError(f"{dataset_name}: x/y node mismatch: x_nodes={n_from_x}, y_nodes={n_from_y}")
    if data.edge_index.numel() > 0:
        n_from_edge = int(data.edge_index.max()) + 1
        if n_from_edge > n_from_x:
            raise RuntimeError(f"{dataset_name}: edge_index has out-of-range node ids: x_nodes={n_from_x}, edge_nodes={n_from_edge}")


def save_mat(dataset_name: str, data: Data, out_root: str = "./datasets", make_undirected: bool = True,
             remove_self_loops: bool = True):
    validate_data(dataset_name, data)

    feature = data.x.detach().cpu().numpy().astype(np.float32)
    label_1d = data.y.detach().cpu().numpy().reshape(-1).astype(np.int64)
    label = label_1d.reshape(1, -1)

    num_nodes = feature.shape[0]
    edge_index = data.edge_index.detach().cpu().long()
    if make_undirected and edge_index.numel() > 0:
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)

    adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes).astype(np.float32).tocsc()
    adj.data = np.ones_like(adj.data, dtype=np.float32)

    if remove_self_loops:
        adj = adj.tolil()
        adj.setdiag(0)
        adj = adj.tocsc()
        adj.eliminate_zeros()

    row, col = adj.nonzero()
    edge_index_np = np.vstack([row, col]).astype(np.int64)

    n_classes = int(len(np.unique(label_1d)))
    n_samples = int(feature.shape[0])
    # For undirected adjacency stored as two directed entries.
    n_edges_undirected = int(edge_index_np.shape[1] // 2 if make_undirected else edge_index_np.shape[1])

    os.makedirs(out_root, exist_ok=True)
    out_path = os.path.join(out_root, f"{dataset_name.lower()}.mat")

    mat_dict = {
        "name": np.array([dataset_name.lower()], dtype=object),
        "feature": feature,
        "adj": adj,
        "label": label,
        "edge_index": edge_index_np,
        "n_classes": np.array([[n_classes]], dtype=np.int64),
        "n_samples": np.array([[n_samples]], dtype=np.int64),
        "n_edges": np.array([[n_edges_undirected]], dtype=np.int64),
        "feature_shape": np.array([feature.shape], dtype=np.int64),
        "adj_shape": np.array([adj.shape], dtype=np.int64),
        "label_shape": np.array([[label.shape[1]]], dtype=np.int64),
        "Note": np.array(["All edges have weights of 1. Self-loops removed by default."], dtype=object),
    }
    sio.savemat(out_path, mat_dict)

    print(f"Saved to {out_path}")
    print(f"feature shape: {feature.shape}")
    print(f"adj shape: {adj.shape}")
    print(f"label shape: {label.shape}")
    print(f"n_classes: {n_classes}")
    print(f"n_edges(undirected if --undirected): {n_edges_undirected}")
    return out_path


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert PyG/local graph datasets to unified .mat format.")
    parser.add_argument("--dataset", type=str, default="cora", help="Dataset name, e.g., cora/citeseer/acm/photo/computers/texas/cornell/wisconsin/chameleon/squirrel")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "pyg", "local"],
                        help="auto: prefer local npy folder/file if found, otherwise PyG")
    parser.add_argument("--input_path", type=str, default=None,
                        help="Local file or folder. Folder can contain files like dblp_adj.npy, dblp_feat.npy, dblp_label.npy.")
    parser.add_argument("--input_dir", type=str, default=None,
                        help="Alias of --input_path for folders containing *_adj.npy/*_feat.npy/*_label.npy.")
    parser.add_argument("--pyg_root", type=str, default="./pyg_data")
    parser.add_argument("--out_root", type=str, default="./data")
    parser.add_argument("--target_node_type", type=str, default=None,
                        help="For heterogeneous graphs. Defaults: DBLP=author, ACM=paper, IMDB=movie.")
    parser.add_argument("--hetero_mode", type=str, default="projection", choices=["projection", "direct", "both"],
                        help="How to convert HeteroData to a target-node homogeneous graph.")
    parser.add_argument("--directed", action="store_true", help="Do not force adjacency to be undirected.")
    parser.add_argument("--keep_self_loops", action="store_true", help="Keep self loops in adj.")
    return parser


def main():
    args = build_argparser().parse_args()

    # Priority:
    # 1) Explicit --input_path / --input_dir
    # 2) A local folder named by --dataset, e.g. ./dblp/dblp_adj.npy
    # 3) A local folder under ./data, ./raw, ./datasets, or ./pyg_data
    # 4) PyG download/load only as the last fallback
    local_path = args.input_path or args.input_dir
    dataset_lower = args.dataset.lower()

    if local_path is None:
        candidate_dirs = [
            Path(dataset_lower),
            Path(args.dataset),
            Path("data") / dataset_lower,
            Path("raw") / dataset_lower,
            Path("datasets") / dataset_lower,
            Path(args.pyg_root) / dataset_lower,
        ]
        for cand in candidate_dirs:
            if cand.is_dir():
                npy_files = {x.name.lower() for x in cand.glob("*.npy")}
                has_adj = any("adj" in x or "graph" in x or "edge" in x or "network" in x for x in npy_files)
                has_feat = any("feat" in x or "feature" in x or x in {"x.npy"} for x in npy_files)
                has_label = any("label" in x or x in {"y.npy", "gnd.npy"} or "target" in x for x in npy_files)
                if has_adj and has_feat and has_label:
                    local_path = str(cand)
                    print(f"[INFO] Auto-detected local npy folder: {local_path}")
                    break

    source = args.source
    if source == "auto":
        source = "local" if local_path else "pyg"

    if source == "local":
        if not local_path:
            raise ValueError(
                "source=local requires --input_path/--input_dir, or place a folder named like "
                "./dblp containing dblp_adj.npy, dblp_feat.npy, dblp_label.npy"
            )
        data = load_local_file(local_path, args.dataset, args.target_node_type, args.hetero_mode)
    else:
        data = get_pyg_data(args.dataset, root=args.pyg_root,
                            target_node_type=args.target_node_type,
                            hetero_mode=args.hetero_mode)

    save_mat(args.dataset, data, out_root=args.out_root,
             make_undirected=not args.directed,
             remove_self_loops=not args.keep_self_loops)


if __name__ == "__main__":
    main()
