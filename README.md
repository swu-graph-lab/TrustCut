# TrustCut

Code for **TrustCut: Heterophily-Aware Trusted NCut for Attributed Graph Clustering**.

Longlong Lin, Xuanwei He, Zeli Wang, Tao Jia. **AAAI 2027 · Accepted.**

[Publication record](https://longlonglin.github.io/publications/#2027) · [SWU Graph Lab](https://swu-graph-lab.github.io/)

![TrustCut framework](assets/framework.png)

## Directory Structure

```text
TrustCut/
├── README.md
├── requirements.txt
├── run.sh
├── train.py
├── model.py
├── utils.py
├── clustering.py
├── evaluation.py
├── configs/
│   └── datasets.json
├── scripts/
│   └── build_dataset_mat.py
└── data/
    └── <dataset>.mat
```

## Installation

Use Python 3.10+ and a compatible PyTorch installation. CUDA is recommended for the larger datasets. The ten datasets are included in `data/`.

```bash
git clone https://github.com/swu-graph-lab/TrustCut.git
cd TrustCut
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start & Reproduction

All dataset hyperparameters (`epochs`, `lr`, `r`, `alpha`, `k_w`, `lambda_tncut`, `lambda_tpa`, `lambda_adc`, and fixed constants `ppr_compute_mode="sparse_iter"`, `eps_ppr=1e-3`, `tau_adc=0.1`, `seeds=[5,6,7,8,9]`) are stored in `configs/datasets.json`.

Run a single dataset (uses `./data/<dataset>.mat` and `./configs/datasets.json` by default):

```bash
python train.py --dataset cora
```

Run a single dataset on a specific GPU via `run.sh`:

```bash
GPU=0 bash run.sh texas
```

Reproduce all 10 datasets sequentially:

```bash
GPU=0 bash run.sh
```

Override hyperparameters from CLI if needed (for example, `--save_on_cpu 1` on lower-VRAM GPUs):

```bash
python train.py --dataset computers --save_on_cpu 1
```

The default run evaluates seeds **5, 6, 7, 8, 9** and writes per-seed metrics and their mean ± standard deviation to `logs/<dataset>/`. The supplied evaluation selects the epoch with the highest clustering ACC in each seed and reports NMI, ARI, and F1 from that same epoch. Ground-truth labels are used for this evaluation and epoch selection.

## `.mat` Data Format & Preprocessing

Each file in `data/<dataset>.mat` is a MATLAB `.mat` archive loaded via `scipy.io.loadmat` in `utils.load_graph_dataset`.

### Internal `.mat` Keys

| Key | Used by Training? | Type & Shape | Description |
| :--- | :---: | :--- | :--- |
| `feature` | Yes | Dense `np.ndarray` (`float32`), `[N, D]` | Raw unnormalized node attribute matrix $\mathbf{X}$ |
| `adj` | Yes | Sparse `scipy.sparse.csc_matrix` (`float32`), `[N, N]` | Binary `{0, 1}` adjacency matrix $\mathbf{A}$ with diagonal set to `0` |
| `label` | Yes | `np.ndarray` (`int64`), `[1, N]` | 0-indexed ground-truth cluster labels |
| `edge_index` | No (metadata) | `np.ndarray` (`int64`), `[2, E_dir]` | Nonzero coordinates of `adj` |
| `n_samples`, `n_edges`, `n_classes` | No (metadata) | `int64`, `[1, 1]` | Node count, undirected edge count, and cluster count |
| `feature_shape`, `adj_shape`, `label_shape` | No (metadata) | `int64` | Array shapes for quick inspection |
| `name`, `Note` | No (metadata) | `object` | Dataset name and preprocessing note |

### Preprocessing Rules

1. **Attributes (`feature`)**: Stored unnormalized in `.mat`. At load time (`utils.load_graph_dataset`), `filter_noise` computes the graph-filtered view $\mathbf{X}^{(2)} = \widehat{\mathbf{A}}^{r}\mathbf{X}$ using symmetrically renormalized adjacency $\widehat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}(\mathbf{A} + \mathbf{I})\tilde{\mathbf{D}}^{-1/2}$ whenever $r > 0$ (`r = 0` uses $\mathbf{X}^{(2)} = \mathbf{X}$).
2. **Self-loops (`adj`)**: Self-loops are removed in `.mat` (`diag = 0`) and explicitly cleared again at load time (`eliminate_self_loops`). In PPR diffusion (`utils.build_ppr_from_weighted_adj`), diagonals are cleared before row-normalization, with unit self-loop fallback inserted only for zero-degree rows.
3. **Symmetry**: `cora`, `citeseer`, `acm`, `photo`, `computers`, `wisconsin`, and `squirrel` are undirected/symmetric in `adj`; `texas`, `cornell`, and `chameleon` preserve their directed WebKB / Geom-GCN edges in `adj`, while the learned trusted graph $\mathbf{W}$ is symmetrized via $(\mathbf{M} + \mathbf{M}^\top)/2$ after Top-$k_w$ and row-normalization.

### Regenerating `.mat` Files

All bundled `.mat` files can be reproduced from PyTorch Geometric / standard raw files using `scripts/build_dataset_mat.py` (`torch-geometric` required):

```bash
# Example: Planetoid / Amazon / WebKB / WikipediaNetwork (geom_gcn_preprocess=True)
python scripts/build_dataset_mat.py --dataset cora --out_root ./data
```

- `cora`, `citeseer`: PyG `Planetoid`
- `photo`, `computers`: PyG `Amazon`
- `texas`, `cornell`, `wisconsin`: PyG `WebKB`
- `chameleon`, `squirrel`: PyG `WikipediaNetwork(geom_gcn_preprocess=True)`
- `acm`: Target-node (`paper`) projection from `HGBDataset` or standard ACM `.npy`/`.mat` benchmark files via `--source local --input_path <path>`
