"""State conditioning, competitive residual messages and implicit relation inference."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import softmax

from .state_encoder import PairedStateFusion
from .tcr import TCRResidual
from .implicit import normalize_factors, implicit_solve


def attention_messages(layer, h, edge_index, edge_attr):
    """Reuse the native GAT projections and recover attention before dropout."""
    projections = {}

    def node_projection(module, args, output):
        projections['node'] = output

    def edge_projection(module, args, output):
        projections['edge'] = output

    handles = [layer.lin.register_forward_hook(node_projection)]
    recover = layer.training and layer.dropout > 0.0
    try:
        if recover and edge_attr is not None and edge_index.size(1):
            handles.append(layer.lin_edge.register_forward_hook(edge_projection))
        output, (edge_order, alpha) = layer(
            h, edge_index, edge_attr, return_attention_weights=True
        )
    finally:
        for handle in handles:
            handle.remove()
    if edge_order is not edge_index:
        raise RuntimeError('The GAT must preserve the supplied graph and edge order')
    projected = projections['node'].reshape(-1, layer.heads, layer.out_channels)
    if not recover or not edge_index.size(1):
        return output, projected, alpha
    source, target = edge_index.unbind(0)
    logits = (projected * layer.att_src).sum(-1)[source]
    logits = logits + (projected * layer.att_dst).sum(-1)[target]
    if edge_attr is not None:
        edge_values = projections['edge'].reshape(-1, layer.heads, layer.out_channels)
        logits = logits + (edge_values * layer.att_edge).sum(-1)
    alpha = softmax(F.leaky_relu(logits, layer.negative_slope), target, num_nodes=h.size(0))
    return output, projected, alpha


class SUREGRN(nn.Module):
    def __init__(self, data, config):
        super().__init__()
        self.config = dict(config)
        hidden, heads = config['hidden_dim'], config['heads']
        if hidden % heads or config['layers'] != 3:
            raise ValueError('Use three layers and a hidden dimension divisible by the head count')
        if config['spectral_bound'] <= 0 or config['energy_kappa'] < 0:
            raise ValueError('Invalid energy parameters')
        if config['spectral_bound'] + config['energy_kappa'] >= 4:
            raise ValueError('The spectral bound plus kappa must be smaller than 4')
        self.dropout = config['dropout']
        self.features = PairedStateFusion(data.n, config)
        self.layers = nn.ModuleList([
            GATConv(hidden, hidden // heads, heads=heads, concat=True,
                    dropout=self.dropout, add_self_loops=False, edge_dim=9)
            for _ in range(3)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        self.tcr_layers = nn.ModuleList([TCRResidual(hidden, config) for _ in range(3)])
        self.decoder = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(self.dropout), nn.Linear(hidden, 1)
        )
        self.state_evidence_decoder = nn.Linear(config['state_num_prototypes'], hidden, bias=False)
        rank = config['rank_r']
        self.source = nn.Linear(hidden, rank)
        self.target = nn.Linear(hidden, rank)
        self.coefficients = nn.Parameter(torch.full((rank,), config['coefficient_initial_value']))
        self.register_buffer('kappa', torch.tensor(config['energy_kappa'], dtype=torch.float64))

    def encode(self, data):
        h = self.features(data)
        for gat, norm, tcr in zip(self.layers, self.norms, self.tcr_layers):
            message, projected, attention = attention_messages(gat, h, data.union_edges, data.union_attrs)
            h_gat = norm(h + F.dropout(F.elu(message), p=self.dropout, training=self.training))
            h = h_gat + tcr(h, projected, data.union_edges, attention)
        return h

    def field(self, data):
        h = self.encode(data)
        edges = data.all_pairs
        pair = torch.cat((h[edges[0]], h[edges[1]]), dim=1)
        evidence = self.features.relation_evidence(data)
        hidden = self.decoder[0](pair) + self.state_evidence_decoder(evidence)
        z = self.decoder[3](self.decoder[2](self.decoder[1](hidden))).squeeze(-1).double()
        u_node = torch.tanh(self.source(h))
        v_node = torch.tanh(self.target(h))
        raw = (u_node[edges[0]] * v_node[edges[1]]).double()
        u, c, scale, certificate = normalize_factors(
            raw, self.coefficients.double(), self.config['spectral_bound']
        )
        q, info = implicit_solve(
            z, u, c, data.energy_mask, self.kappa,
            self.config['solver_tolerance'], self.config['solver_max_iterations'],
            self.config['solver_damping']
        )
        diagnostics = {'iterations': info[0], 'residual': info[1],
                       'certificate': certificate.detach(), 'scale': scale.detach()}
        return q, diagnostics, (u, c, z)

    def forward(self, data):
        return self.field(data)[0]

    def training_loss(self, data):
        labels = data.splits['train'][1].double()
        positive_weight = (labels == 0).sum() / (labels == 1).sum()
        logits, diagnostics, _ = self.field(data)
        loss = F.binary_cross_entropy_with_logits(
            logits[data.split_ids['train']], labels, pos_weight=positive_weight
        )
        return loss, diagnostics
