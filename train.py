import argparse
import json
import os
import warnings
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch import optim
from tqdm import tqdm

from clustering import clustering
from evaluation import evaluate
from model import Model
from utils import (
    build_ppr_from_weighted_adj,
    get_fusion,
    get_logger,
    load_graph_dataset,
    set_random_seed,
)

warnings.simplefilter("ignore")


def _rowwise_minmax(x, eps=1e-8):
    s_max, _ = torch.max(x, dim=-1, keepdim=True)
    s_min, _ = torch.min(x, dim=-1, keepdim=True)
    return (x - s_min) / (s_max - s_min + eps)


def _build_embedding_adj_mask_graph(emb_1, emb_2, adj, eps=1e-8):
    z = torch.cat([emb_1, emb_2], dim=1)
    h = F.normalize(z.float(), dim=1, p=2)
    sim = _rowwise_minmax(h @ h.t(), eps=eps)
    sim = torch.nan_to_num(sim, nan=0.0, posinf=1.0, neginf=0.0)
    sim = torch.clamp(sim, min=0.0).clone()
    sim.fill_diagonal_(0.0)

    adj = adj.to(sim.device)
    local_graph = torch.where(adj > 0, sim, torch.zeros_like(sim))
    local_graph = torch.nan_to_num(local_graph, nan=0.0, posinf=1.0, neginf=0.0)
    local_graph = torch.clamp(local_graph, min=0.0)
    return local_graph


def _cluster_with_kmeans(
        emb_fusion,
        n_classes,
        device,
        backend='torch',
        n_init=50,
        seed=0,
        torch_n_init=20,
        torch_distance='cosine'):
    if backend in {'sklearn', 'sklearn_cosine'}:
        features = emb_fusion.detach().cpu().numpy()
        if backend == 'sklearn_cosine':
            norm = np.linalg.norm(features, axis=1, keepdims=True)
            features = features / np.maximum(norm, 1e-12)
        return KMeans(
            n_clusters=n_classes,
            random_state=seed,
            n_init=int(n_init),
        ).fit_predict(features)

    cluster_out = clustering(
        feature=emb_fusion,
        cluster_num=n_classes,
        device=device,
        torch_n_init=torch_n_init,
        torch_distance=torch_distance,
    )
    if isinstance(cluster_out, tuple):
        return cluster_out[0]
    return cluster_out


def train(config, logger, seeds):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    logger.info("Loading dataset...")
    data = load_graph_dataset(
        root=config.get('data_dir', './data'),
        data_name=config['dataset'],
        remove_self_loop=True,
        filter_times=config.get('r', config.get('filter_times', 0)),
    )

    config['n_samples'] = data['n_samples']
    config['n_classes'] = data['n_classes']
    config['n_edges'] = data['n_edges']
    config['in_dim'] = data['feature'].shape[-1]

    input_feature_1 = torch.FloatTensor(data['feature_']).to(device)
    input_feature_2 = torch.FloatTensor(data['feature']).to(device)
    adj = torch.FloatTensor(data['adj'].toarray()).to(device)
    label_true = data['label']

    logger.info('Show Config:')
    for k, v in config.items():
        logger.info(f'{k:>20} : {v}')

    best_result = {'acc': [], 'nmi': [], 'ari': [], 'f1': []}

    for seed in seeds:
        set_random_seed(seed)
        logger.info(f'====================== SEED {seed} ======================')

        model = Model(
            in_dim=config['in_dim'],
            out_dim=config['out_dim'],
            n_clusters=config['n_classes'],
            dropout=config['dropout'],
            device=device,
            encoder_layers=config.get('encoder_layers', 1),
            encoder_hidden_dim=config.get('encoder_hidden_dim', config['out_dim']),
        ).to(device)

        optimizer = optim.Adam(
            params=model.parameters(),
            lr=float(config['lr']),
            weight_decay=float(config['weight_decay']),
        )

        acc_best, nmi_best, ari_best, f1_best = 0.0, 0.0, 0.0, 0.0
        trusted_graph = None

        ppr_update_interval = max(1, int(config.get('ppr_update_interval', 20)))
        ppr_warmup_epochs = max(0, int(config.get('ppr_warmup_epochs', 0)))
        ppr_ema = min(max(float(config.get('ppr_ema', 0.0)), 0.0), 0.999)
        alpha = float(config.get('alpha', config.get('ppr_alpha', 0.2)))
        k_w = int(config.get('k_w', config.get('ppr_topk', 20)))
        tau_c = float(config.get('tau_c', config.get('align_temperature', 0.2)))
        tau_adc = float(config.get('tau_adc', 0.1))
        tau_q = float(config.get('tau_q', config.get('q_temperature', 1.0)))
        lambda_tncut = float(config.get('lambda_tncut', config.get('lambda_ncut', 100.0)))
        lambda_tpa = float(config.get('lambda_tpa', config.get('lambda1', 0.1)))
        lambda_adc = float(config.get('lambda_adc', config.get('lambda2', 1.0)))

        cluster_backend = config.get('cluster_backend', 'torch')
        cluster_n_init = int(config.get('cluster_n_init', 50))
        torch_cluster_n_init = int(config.get('torch_cluster_n_init', 20))
        torch_cluster_distance = config.get('torch_cluster_distance', 'cosine')

        printed_ppr_mode = False
        for epoch in tqdm(range(int(config['epochs']))):
            model.train()
            emb_1, emb_2 = model(input_feature_1, input_feature_2)

            if trusted_graph is None or epoch % ppr_update_interval == 0:
                with torch.no_grad():
                    if epoch < ppr_warmup_epochs:
                        local_graph = adj
                    else:
                        local_graph = _build_embedding_adj_mask_graph(
                            emb_1.detach(), emb_2.detach(), adj
                        )
                    updated_graph, ppr_stats = build_ppr_from_weighted_adj(
                        Wa=local_graph,
                        alpha=alpha,
                        topk=k_w,
                        symmetrize=True,
                        sparsify='topk',
                        compute_mode=config.get('ppr_compute_mode', 'sparse_iter'),
                        ppr_steps=config.get('ppr_steps'),
                        eps_ppr=config.get('eps_ppr', 1e-3),
                        return_stats=True,
                    )
                    updated_graph = updated_graph.to(device).detach()
                    if ppr_stats and not printed_ppr_mode:
                        print(
                            'PPR',
                            ppr_stats.get('ppr_compute_mode'),
                            'L=',
                            ppr_stats.get('ppr_steps_used'),
                            'format=',
                            ppr_stats.get('ppr_sparse_format'),
                        )
                        printed_ppr_mode = True
                    if trusted_graph is not None and ppr_ema > 0.0 and epoch >= ppr_warmup_epochs:
                        trusted_graph = ppr_ema * trusted_graph + (1.0 - ppr_ema) * updated_graph
                    else:
                        trusted_graph = updated_graph

            loss_adc = model.ADC_loss(emb_1, emb_2, temperature=tau_adc)
            loss_align = model.align_loss(emb_1, emb_2, trusted_graph, temperature=tau_c)
            q = model.get_soft_assign(emb_1, emb_2, temperature=tau_q)
            loss_ncut = model.ncut_loss(q, trusted_graph)

            loss = lambda_tpa * loss_align + lambda_adc * loss_adc + lambda_tncut * loss_ncut

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                emb_1, emb_2 = model(input_feature_1, input_feature_2)
                emb_fusion = get_fusion(
                    z1=emb_1.detach(),
                    z2=emb_2.detach(),
                    fusion_mode=config.get('fusion_mode', 1),
                )

            label_kmeans = _cluster_with_kmeans(
                emb_fusion,
                config['n_classes'],
                device,
                backend=cluster_backend,
                n_init=cluster_n_init,
                seed=seed,
                torch_n_init=torch_cluster_n_init,
                torch_distance=torch_cluster_distance,
            )
            acc, nmi, ari, f1 = evaluate(label_true, label_kmeans)
            if acc >= acc_best:
                acc_best, nmi_best, ari_best, f1_best = acc, nmi, ari, f1

        logger.info(f'ACC {acc_best:.4f}, NMI {nmi_best:.4f}, ARI {ari_best:.4f}, F1 {f1_best:.4f}')
        best_result['acc'].append(acc_best)
        best_result['nmi'].append(nmi_best)
        best_result['ari'].append(ari_best)
        best_result['f1'].append(f1_best)

    return best_result


def load_dataset_config(config_path, dataset):
    with Path(config_path).open('r', encoding='utf-8') as f:
        raw = json.load(f)
    defaults = dict(raw.get('defaults', {}))
    datasets = raw.get('datasets', {})
    if dataset not in datasets:
        supported = ', '.join(sorted(datasets))
        raise ValueError(f"Unsupported dataset: {dataset}. Supported: {supported}")
    cfg = dict(defaults)
    cfg.update(datasets[dataset])
    cfg['dataset'] = dataset
    return cfg


def main():
    parser = argparse.ArgumentParser(description='Train TrustCut on a graph clustering dataset.')
    parser.add_argument(
        '--dataset',
        type=str,
        default='cora',
        help='Dataset name (cora, citeseer, acm, photo, computers, texas, cornell, wisconsin, chameleon, squirrel).',
    )
    parser.add_argument('--config', type=str, default='./configs/datasets.json', help='Path to dataset config JSON.')
    parser.add_argument('--data_dir', type=str, default='./data', help='Directory containing <dataset>.mat files.')
    parser.add_argument('--log_root', type=str, default='./logs', help='Root directory for logs.')
    parser.add_argument('--log_name', type=str, default=None, help='Log filename.')
    parser.add_argument('--deviceid', type=str, default=None, help='CUDA device index.')
    parser.add_argument('--seeds', type=str, default=None, help='Comma-separated random seeds.')

    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--r', '--filter_times', dest='r', type=int, default=None)
    parser.add_argument('--alpha', '--ppr_alpha', dest='alpha', type=float, default=None)
    parser.add_argument('--k_w', '--ppr_topk', dest='k_w', type=int, default=None)
    parser.add_argument('--lambda_tncut', '--lambda_ncut', dest='lambda_tncut', type=float, default=None)
    parser.add_argument('--lambda_tpa', '--lambda1', dest='lambda_tpa', type=float, default=None)
    parser.add_argument('--lambda_adc', '--lambda2', dest='lambda_adc', type=float, default=None)
    parser.add_argument('--tau_c', '--align_temperature', dest='tau_c', type=float, default=None)
    parser.add_argument('--tau_adc', type=float, default=None)
    parser.add_argument('--tau_q', '--q_temperature', dest='tau_q', type=float, default=None)
    parser.add_argument('--ppr_compute_mode', type=str, default=None, choices=['sparse_iter', 'exact'])
    parser.add_argument('--eps_ppr', type=float, default=None)
    parser.add_argument('--ppr_steps', type=int, default=None)
    parser.add_argument('--save_on_cpu', type=int, default=0, choices=[0, 1],
                        help='Offload backward saved tensors to pinned CPU RAM.')

    args = parser.parse_args()
    dataset = args.dataset.strip().lower()

    env_cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
    if env_cvd is not None and env_cvd.strip() != '' and str(args.deviceid) == '0':
        pass
    else:
        if args.deviceid is None:
            args.deviceid = env_cvd if env_cvd else '0'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.deviceid)

    config = load_dataset_config(args.config, dataset)
    config['data_dir'] = args.data_dir
    config['log_root'] = args.log_root
    config['save_on_cpu'] = int(args.save_on_cpu)

    for key in (
        'epochs', 'lr', 'r', 'alpha', 'k_w',
        'lambda_tncut', 'lambda_tpa', 'lambda_adc',
        'tau_c', 'tau_adc', 'tau_q',
        'ppr_compute_mode', 'eps_ppr', 'ppr_steps',
    ):
        val = getattr(args, key)
        if val is not None:
            config[key] = val

    if args.seeds is not None:
        config['seeds'] = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]

    log_name = args.log_name or f'{dataset}_trustcut.log'
    logger = get_logger(root=os.path.join(config['log_root'], dataset), filename=log_name)
    logger.info(f"Run started at: {datetime.now().astimezone().isoformat(timespec='seconds')}")

    seeds = config.get('seeds', [5, 6, 7, 8, 9])
    ctx = torch.autograd.graph.save_on_cpu(pin_memory=True) if config.get('save_on_cpu') else nullcontext()
    with ctx:
        best_result = train(config, logger, seeds)

    logger.info(f"Dataset: {dataset}")
    logger.info(f"- ACC: {np.mean(best_result['acc']) * 100:.2f} ± {np.std(best_result['acc']) * 100:.2f}")
    logger.info(f"- NMI: {np.mean(best_result['nmi']) * 100:.2f} ± {np.std(best_result['nmi']) * 100:.2f}")
    logger.info(f"- ARI: {np.mean(best_result['ari']) * 100:.2f} ± {np.std(best_result['ari']) * 100:.2f}")
    logger.info(f"- F1 : {np.mean(best_result['f1']) * 100:.2f} ± {np.std(best_result['f1']) * 100:.2f}")
    logger.info("========== Training Over ==========")


if __name__ == '__main__':
    main()
