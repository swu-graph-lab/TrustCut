import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import node_distribution, view_distribution


class Encoder(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0, activate='leakyrelu', n_layers=1, hidden_dim=None):
        super(Encoder, self).__init__()
        n_layers = max(1, int(n_layers))
        hidden_dim = int(hidden_dim or out_dim)
        dims = [in_dim]
        if n_layers > 1:
            dims.extend([hidden_dim] * (n_layers - 1))
        dims.append(out_dim)
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1])
            for i in range(len(dims) - 1)
        )
        self.dropout = dropout
        self.activate = activate

    def forward(self, x):
        for layer in self.layers:
            x = F.dropout(x, self.dropout, training=self.training)
            x = layer(x)
            if self.activate == 'leakyrelu':
                x = F.leaky_relu(x, inplace=True)
        return x


class Model(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        n_clusters=5,
        dropout=0.0,
        device=torch.device('cuda'),
        encoder_layers=1,
        encoder_hidden_dim=None,
    ):
        super(Model, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_clusters = n_clusters
        self.dropout = dropout
        self.device = device

        self.encoder1 = Encoder(
            self.in_dim,
            self.out_dim,
            self.dropout,
            n_layers=encoder_layers,
            hidden_dim=encoder_hidden_dim,
        )
        self.encoder2 = Encoder(
            self.in_dim,
            self.out_dim,
            self.dropout,
            n_layers=encoder_layers,
            hidden_dim=encoder_hidden_dim,
        )
        self.cluster_head = nn.Linear(self.out_dim * 2, self.n_clusters)

    def forward(self, x_1, x_2):
        z_1 = self.encoder1(x_1)
        z_2 = self.encoder2(x_2)

        emb_1 = F.normalize(z_1, dim=1, p=2)
        emb_2 = F.normalize(z_2, dim=1, p=2)
        return emb_1, emb_2

    def ADC_loss(self, x_1, x_2, temperature=0.1):
        p_x_1_view = view_distribution(x_1, temperature=temperature)
        p_x_2_view = view_distribution(x_2, temperature=temperature)

        kl_view = torch.sum(p_x_1_view * (torch.log(p_x_1_view) - torch.log(p_x_2_view)))
        kl_view += torch.sum(p_x_2_view * (torch.log(p_x_2_view) - torch.log(p_x_1_view)))

        p_x_1_node = node_distribution(x_1, temperature=temperature)
        p_x_2_node = node_distribution(x_2, temperature=temperature)

        kl_node = torch.sum(p_x_1_node * (torch.log(p_x_1_node) - torch.log(p_x_2_node))) / p_x_1_node.size(0)
        kl_node += torch.sum(p_x_2_node * (torch.log(p_x_2_node) - torch.log(p_x_1_node))) / p_x_2_node.size(0)

        return kl_view + kl_node / 2

    def align_loss(self, emb_1, emb_2, trusted_graph, temperature=0.2):
        trusted_graph = trusted_graph.float().to(emb_1.device)
        trusted_graph = 0.5 * (trusted_graph + trusted_graph.t())
        trusted_graph = trusted_graph.clone()
        trusted_graph.fill_diagonal_(1.0)

        return self._weighted_cross_view_contrast(emb_1, emb_2, trusted_graph, temperature)

    def get_soft_assign(self, emb_1, emb_2, temperature=1.0):
        z = torch.cat([emb_1, emb_2], dim=1)
        temperature = max(float(temperature), 1e-6)
        return F.softmax(self.cluster_head(z) / temperature, dim=1)

    def ncut_loss(self, q, W, eps=1e-9):
        W = W.float().to(q.device)
        W = 0.5 * (W + W.t())

        degree = W.sum(dim=1)
        assoc = torch.diag(q.t() @ W @ q)
        volume = (q.pow(2) * degree.view(-1, 1)).sum(dim=0).clamp(min=eps)

        return self.n_clusters - torch.sum(assoc / volume)

    def _weighted_cross_view_contrast(self, emb_1, emb_2, pos_weight, temperature=0.2, eps=1e-9):
        pos_weight = pos_weight.float().to(emb_1.device)
        pos_weight = pos_weight / pos_weight.sum(dim=1, keepdim=True).clamp(min=eps)

        logits_12 = (emb_1 @ emb_2.t()) / temperature
        logits_21 = logits_12.t()

        loss_12 = -(pos_weight * F.log_softmax(logits_12, dim=1)).sum(dim=1).mean()
        loss_21 = -(pos_weight * F.log_softmax(logits_21, dim=1)).sum(dim=1).mean()

        return 0.5 * (loss_12 + loss_21)
