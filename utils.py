import os
import math
import time
import torch
import random
import logging
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch.nn.functional as F


def min_max_normlize(x):
    if isinstance(x, torch.Tensor):
        s_max, _ = torch.max(x, dim=-1, keepdim=True)
        s_min, _ = torch.min(x, dim=-1, keepdim=True)
    elif isinstance(x, np.ndarray):
        s_max, _ = np.max(x, axis=-1, keepdims=True)
        s_min, _ = np.min(x, axis=-1, keepdims=True)
    x = (x - s_min) / (s_max - s_min)
    return x


def add_self_loops(A, value=1.0):
    """Set the diagonal for sparse adjacency matrix."""
    A = A.tolil()
    A.setdiag(value)
    A = A.tocsr()
    if value == 0:
        A.eliminate_zeros()
    return A


def eliminate_self_loops(A):
    """Remove self-loops from the sparse adjacency matrix."""
    A = A.tolil()
    A.setdiag(0)
    A = A.tocsr()
    A.eliminate_zeros()
    return A


def load_graph_dataset(root='./data', data_name='cora', remove_self_loop=True, add_self_loop=False, filter_times=None):
    data = sio.loadmat(os.path.join(root, f'{data_name}.mat'))

    if remove_self_loop:
        data['adj'] = eliminate_self_loops(data['adj'])
        edge_index = data['adj'].nonzero()
        data['edge_index'] = np.concatenate((np.expand_dims(edge_index[0], axis=0), np.expand_dims(edge_index[1], axis=0)), axis=0)
        data['n_edges'] = round(data['edge_index'].shape[1] / 2)
        data['Note'] = 'All edges have weights of 1.'

    if add_self_loop:
        data['adj'] = add_self_loops(data['adj'])
        edge_index = data['adj'].nonzero()
        data['edge_index'] = np.concatenate((np.expand_dims(edge_index[0], axis=0), np.expand_dims(edge_index[1], axis=0)), axis=0)
        data['n_edges'] = round(data['edge_index'].shape[1] / 2)
        data['Note'] = 'All edges have weights of 1. And there are some nodes with self loops.'

    data['label'] = data['label'][0]
    data['n_classes'] = len(np.unique(data['label']))
    data['label_shape'] = data['label'].shape
    data['n_samples'] = data['feature'].shape[0]

    if filter_times is not None:
        t = int(filter_times)
    elif data_name in ["cora", "citeseer", "acm", "photo", "computers"]:
        t = 3
    else:
        t = 0
    feature_ = filter_noise(data['feature'], data['adj'], t, renorm=True)
    data['feature_'] = feature_

    return data


def filter_noise(feature, adj, times, renorm=True):
    X = feature
    if times > 0:
        adj = sp.coo_matrix(adj)
        I = sp.eye(adj.shape[0])
        A = adj if not renorm else adj + I
        row_sum = np.array(A.sum(1))

        D_inv_sqrt = sp.diags(np.power(row_sum, -0.5).flatten())
        A_norm = D_inv_sqrt.dot(A).dot(D_inv_sqrt).tocoo()
        L = I - A_norm

        for _ in range(times):
            H = I - L
            X = H.dot(X)

        X = sp.csr_matrix(X).toarray()

    return X


def get_fusion(z1, z2, fusion_mode=1):
    if fusion_mode == 1:
        fusion = torch.concat((z1, z2), dim=-1)
    elif fusion_mode == 2:
        fusion = (z1 + z2) / 2
    elif fusion_mode == 4:
        fusion = z1
    elif fusion_mode == 5:
        fusion = z2
    else:
        fusion = z1 + z2
    return fusion


def euclidean_distance(data1, data2, device=torch.device('cuda')):
    data1 = data1.to(device)
    data2 = data2.to(device)
    A = data1.unsqueeze(dim=1)
    B = data2.unsqueeze(dim=0)
    dis = ((A - B) ** 2.0).sum(dim=-1).squeeze()
    return dis


def cosine_sim(data1, data2, device=torch.device('cuda')):
    A, B = data1.to(device), data2.to(device)

    nume_A = torch.norm(A, dim=1, keepdim=True)
    idxs_a = torch.where(nume_A == 0)
    if len(idxs_a[0]) > 0:
        nume_A[idxs_a[0]] += 1
    nume_B = torch.norm(B, dim=1, keepdim=True)
    idxs_b = torch.where(nume_B == 0)
    if len(idxs_b[0]) > 0:
        nume_B[idxs_b[0]] += 1

    A_norm = A / nume_A
    B_norm = B / nume_B
    return torch.mm(A_norm, B_norm.t())


def cosine_distance(data1, data2, device=torch.device('cuda')):
    return 1 - cosine_sim(data1, data2, device)


def view_distribution(data, temperature=0.1):
    p_view = torch.exp(data / temperature)
    p_view = p_view / torch.sum(p_view)
    return p_view


def node_distribution(data, temperature=0.1):
    return F.softmax(data / temperature, dim=-1)


def get_logger(root='./logs', filename=None):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(fmt='%(message)s')

    if filename is not None:
        os.makedirs(root, exist_ok=True)
        fh = logging.FileHandler(os.path.join(root, filename), "a")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _trusted_graph_stats(W, eps=1e-8):
    finite = torch.isfinite(W)
    nnz = int((W.abs() > eps).sum().item())
    rows = int(W.size(0))
    return {
        'trusted_graph_nnz': nnz,
        'trusted_graph_avg_row_nnz': float(nnz) / float(rows) if rows > 0 else 0.0,
        'trusted_graph_has_nan_or_inf': not bool(finite.all().item()),
    }


def build_ppr_from_weighted_adj(
        Wa,
        alpha=0.2,
        topk=20,
        symmetrize=True,
        eps=1e-8,
        sparsify='topk',
        compute_mode='sparse_iter',
        ppr_steps=None,
        eps_ppr=1e-3,
        return_stats=False):
    """
    Build PPR-based trusted affinity graph from a weighted adjacency matrix.

    Transition probability:
        P_ij = Wa_ij / sum_j Wa_ij (self-loops removed; empty rows use unit self-loop)

    compute_mode='sparse_iter' runs L sparse fixed-point iterations:
        T^(l+1) = alpha * I + (1 - alpha) * P @ T^(l)
    compute_mode='exact' computes alpha * (I - (1 - alpha) * P)^(-1).
    """
    device = Wa.device
    Wa = Wa.float()
    Wa = torch.nan_to_num(Wa, nan=0.0, posinf=1.0, neginf=0.0)
    Wa = torch.clamp(Wa, min=0.0)

    N = Wa.size(0)
    Wa = Wa.clone()
    Wa.fill_diagonal_(0.0)

    row_sum = Wa.sum(dim=1, keepdim=True)
    zero_rows = row_sum.squeeze(1) <= eps
    if zero_rows.any():
        Wa[zero_rows, zero_rows] = 1.0
        row_sum = Wa.sum(dim=1, keepdim=True)

    P = Wa / row_sum.clamp(min=eps)
    sparsify = str(sparsify or 'topk').lower()
    if sparsify not in {'topk', 'dense'}:
        raise ValueError(f"Unsupported ppr_sparsify: {sparsify}")

    compute_mode = str(compute_mode or 'sparse_iter').lower()
    if compute_mode not in {'exact', 'sparse_iter'}:
        raise ValueError(f"Unsupported ppr_compute_mode: {compute_mode}")

    ppr_steps_used = None
    ppr_sparse_format = None
    if compute_mode == 'sparse_iter':
        if ppr_steps is not None and int(ppr_steps) > 0:
            L = int(ppr_steps)
        else:
            if not (0.0 < float(alpha) < 1.0):
                raise ValueError("alpha must be in (0, 1) when ppr_steps is not given")
            if not (0.0 < float(eps_ppr) < 1.0):
                raise ValueError("eps_ppr must be in (0, 1)")
            L = max(1, math.ceil(math.log(float(eps_ppr)) / math.log(1.0 - float(alpha))) - 1)
        T = alpha * torch.eye(N, device=device, dtype=P.dtype)
        diag = torch.arange(N, device=device)
        try:
            P_sparse = P.to_sparse_csr()
            ppr_sparse_format = 'csr'
            T = (1.0 - alpha) * torch.sparse.mm(P_sparse, T)
            T[diag, diag] += alpha
            start_step = 1
        except (RuntimeError, NotImplementedError, TypeError):
            P_sparse = P.to_sparse().coalesce()
            ppr_sparse_format = 'coo'
            T = alpha * torch.eye(N, device=device, dtype=P.dtype)
            start_step = 0
        for _ in range(start_step, L):
            T = (1.0 - alpha) * torch.sparse.mm(P_sparse, T)
            T[diag, diag] += alpha
        W = T
        ppr_steps_used = L
    else:
        I = torch.eye(N, device=device)
        M = I - (1.0 - alpha) * P
        W = alpha * torch.inverse(M)

    W = torch.nan_to_num(W, nan=0.0, posinf=1.0, neginf=0.0)
    W = torch.clamp(W, min=0.0)

    if sparsify == 'topk' and topk is not None and topk > 0 and topk < N:
        vals, idx = torch.topk(W, k=topk, dim=1)
        W_sparse = torch.zeros_like(W)
        W_sparse.scatter_(1, idx, vals)
        W = W_sparse

    row_sum = W.sum(dim=1, keepdim=True)
    W = W / row_sum.clamp(min=eps)

    if symmetrize:
        W = 0.5 * (W + W.t())

    W = torch.nan_to_num(W, nan=0.0, posinf=1.0, neginf=0.0)
    W = torch.clamp(W, min=0.0, max=1.0)

    stats = {
        'ppr_sparsify': sparsify,
        'ppr_alpha': float(alpha),
        'ppr_topk': topk if sparsify == 'topk' else None,
        'ppr_compute_mode': compute_mode,
        'ppr_steps_used': ppr_steps_used,
        'ppr_eps': float(eps_ppr),
        'ppr_sparse_format': ppr_sparse_format,
    }
    stats.update(_trusted_graph_stats(W, eps=eps))
    return (W, stats) if return_stats else W
