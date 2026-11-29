"""Paired-cell state encoding and gated fusion of fixed input features.

No parameter is indexed by cell position. Inputs are the existing [gene,cell]
log1p CP10K matrices. Gene order is fixed; cells are an unordered paired set.
"""
import math
import torch
from torch import nn
def projection(inputs, hidden, dropout):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))

class PairedStateFusion(nn.Module):

    def __init__(self, n_genes, config):
        super().__init__()
        self.config = config
        k = config['state_num_prototypes']
        d = config['state_embedding_dim']
        width = config['state_hidden_dim']
        f = config['state_nonlinear_dim']
        self.k = k
        self.f = f
        self.state_encoder = nn.Sequential(nn.Linear(2 * n_genes, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, d), nn.LayerNorm(d))
        self.prototypes = nn.Parameter(torch.randn(k, d) * 0.2)
        self.rna_phi = nn.Sequential(nn.Linear(1, f), nn.Tanh())
        self.atac_phi = nn.Sequential(nn.Linear(1, f), nn.Tanh())
        self.joint_phi = nn.Sequential(nn.Linear(2, 2 * f), nn.GELU(), nn.Linear(2 * f, f), nn.Tanh())
        hidden = config['hidden_dim']
        drop = config['dropout']
        self.rna = projection(k * (2 + f), hidden, drop)
        self.atac = projection(k * (2 + f), hidden, drop)
        self.joint = projection(k * (1 + f), hidden, drop)
        self.llm = projection(1152, hidden, drop)
        self.gate = nn.Sequential(nn.Linear(3 * hidden, config['gate_hidden_dim']), nn.GELU(), nn.Linear(config['gate_hidden_dim'], 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.GELU())
        alpha = config['state_joint_alpha']
        assert alpha >= 0
        if alpha > 0 and config['state_joint_alpha_learnable']:
            self.alpha_raw = nn.Parameter(torch.tensor(math.log(math.expm1(alpha))))
        else:
            self.register_buffer('alpha_fixed', torch.tensor(float(alpha)))

    def alpha(self):
        return torch.nn.functional.softplus(self.alpha_raw) if hasattr(self, 'alpha_raw') else self.alpha_fixed

    def assignments(self, rna, atac):
        state = self.state_encoder(torch.cat([rna.T, atac.T], dim=1))
        score = state @ self.prototypes.T / (math.sqrt(state.shape[1]) * self.config['state_assignment_temperature'])
        return score.softmax(dim=1)

    def aggregate(self, rna, atac):
        assert rna.shape == atac.shape and rna.ndim == 2
        q = self.assignments(rna, atac)
        mass = q.sum(dim=0)
        w = q / mass.clamp_min(torch.finfo(q.dtype).tiny)[None, :]
        mr = rna @ w
        ma = atac @ w
        vr = (rna.square() @ w - mr.square()).clamp_min(0)
        va = (atac.square() @ w - ma.square()).clamp_min(0)
        cov = rna * atac @ w - mr * ma
        pr = torch.einsum('ncf,ck->nkf', self.rna_phi(rna[:, :, None]), w)
        pa = torch.einsum('ncf,ck->nkf', self.atac_phi(atac[:, :, None]), w)
        pj = torch.einsum('ncf,ck->nkf', self.joint_phi(torch.stack([rna, atac], dim=-1)), w)
        return {'q': q, 'w': w, 'mass': mass, 'mean_rna': mr, 'mean_atac': ma, 'variance_rna': vr, 'variance_atac': va, 'covariance': cov, 'nonlinear_joint': pj, 'rna_input': torch.cat([mr[:, :, None], vr[:, :, None], pr], dim=-1).flatten(1), 'atac_input': torch.cat([ma[:, :, None], va[:, :, None], pa], dim=-1).flatten(1), 'joint_input': torch.cat([cov[:, :, None], pj], dim=-1).flatten(1)}

    def project_and_fuse(self, data, statistics):
        r = self.rna(statistics['rna_input'])
        a = self.atac(statistics['atac_input'])
        j = self.joint(statistics['joint_input'])
        valid = data.llm_context_mask
        g = self.llm(data.llm).masked_fill(~valid[:, None], 0)
        logits = self.gate(torch.cat([r, a, g], dim=1))
        available = torch.stack([torch.ones_like(valid), torch.ones_like(valid), valid], dim=1)
        weights = logits.masked_fill(~available, torch.finfo(logits.dtype).min).softmax(dim=1)
        h = (torch.stack([r, a, g], dim=1) * weights[:, :, None]).sum(dim=1)
        h = h + self.alpha() * j
        return (self.output(h), weights)

    def fuse_and_weights(self, data):
        return self.project_and_fuse(data, self.aggregate(data.rna, data.atac))

    def forward(self, data):
        return self.fuse_and_weights(data)[0]

    def relation_evidence(self, data):
        stat = self.aggregate(data.rna, data.atac)
        sources = torch.tensor(sorted(data.assayed_indices), device=data.rna.device)
        cross = torch.einsum('tc,cg,ck->ktg', data.rna[sources], data.atac.T, stat['w'])
        cross = cross - stat['mean_rna'][sources].T[:, :, None] * stat['mean_atac'].T[:, None, :]
        pos = torch.searchsorted(sources, data.all_pairs[0])
        return cross[:, pos, data.all_pairs[1]].T

