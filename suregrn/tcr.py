"""GPU-local task-weighted subspace selection and budgeted residual compensation.

For multi-head GAT we factor its concatenated, pre-dropout weighted mean into a
single distribution on the original incoming message records. The mean of the
head attentions is the scalar edge mass. Multiplying each head's projected
message by its attention divided by that mass preserves *each* head's mean.
There is one subspace and one capacity per receiving node.
"""
import math
from collections import OrderedDict
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class _Bucket:
    nodes: torch.Tensor
    edges: torch.Tensor
    valid: torch.Tensor

def _pack_graph(edge_index, num_nodes):
    """Build power-of-two neighborhood buckets once per frozen graph view."""
    target = edge_index[1]
    device = target.device
    degree = torch.bincount(target, minlength=num_nodes)
    counts = degree.detach().cpu()
    offsets = counts.cumsum(0) - counts
    order = torch.argsort(target, stable=True)
    widths = {}
    for i, size in enumerate(counts.tolist()):
        if size > 1:
            widths.setdefault(1 << (size - 1).bit_length(), []).append(i)
    buckets = []
    for width, members in sorted(widths.items()):
        nodes = torch.tensor(members, dtype=torch.long)
        position = torch.arange(width)[None, :]
        valid = position < counts[nodes, None]
        slots = (offsets[nodes, None] + position).masked_fill(~valid, 0)
        buckets.append(_Bucket(nodes.to(device), order[slots.to(device)], valid.to(device)))
    return (degree, buckets)

def _scatter_rows(template, nodes, values, num_nodes, shape):
    base = template.new_zeros((num_nodes, *shape))
    if not nodes:
        return base
    return base.index_copy(0, torch.cat(nodes), torch.cat(values))

def _residuals(projected_nodes, edge_index, attention, bucket):
    source = edge_index[0, bucket.edges]
    heads = attention[bucket.edges] * bucket.valid[..., None]
    mass = heads.mean(-1)
    total = mass.sum(1, keepdim=True)
    probability = mass / torch.where(total > 0, total, torch.ones_like(total))
    safe_mass = torch.where(mass > 0, mass, torch.ones_like(mass))
    ratio = heads / safe_mass[..., None]
    messages = (projected_nodes[source] * ratio[..., None]).flatten(-2)
    mean = (probability[..., None] * messages).sum(1, keepdim=True)
    safe_probability = torch.where(probability > 0, probability, torch.ones_like(probability))
    root_mass = torch.where(probability > 0, safe_probability.sqrt(), torch.zeros_like(probability))
    return (root_mass[..., None] * (messages - mean), root_mass)

class _SelectedVariance(torch.autograd.Function):
    """diag(Hᵀ f(A) H), using the derivative of the *spectral operator*.

    With feature-space Gram A=YᵀY, H=YᵀX and f(λ)=keep/λ this equals
    diag(Zᵀ Z). With neighbor Gram A=YYᵀ, H=X and f(λ)=keep it is the same
    statistic. Repeated eigenvalues within either selected or discarded
    subspaces are safe because the derivative of f does not resolve a basis
    inside a degenerate space. The discrete allocation is piecewise constant.
    """

    @staticmethod
    def forward(ctx, gram, cross, eigenvalues, vectors, selected, inverse, gap_rtol, atol):
        safe_values = torch.where(selected, eigenvalues, torch.ones_like(eigenvalues))
        weights = selected.to(gram.dtype)
        if inverse:
            weights = weights / safe_values
        rotated = torch.bmm(vectors.transpose(1, 2), cross)
        ctx.save_for_backward(eigenvalues, vectors, selected, weights, rotated)
        ctx.inverse, ctx.gap_rtol, ctx.atol = (inverse, gap_rtol, atol)
        return (rotated.square() * weights[..., None]).sum(1)

    @staticmethod
    def backward(ctx, grad_output):
        values, vectors, selected, weights, rotated = ctx.saved_tensors
        weighted_response = rotated * grad_output[:, None, :]
        grad_cross = 2 * torch.bmm(vectors, weights[..., None] * weighted_response)
        difference = values[:, :, None] - values[:, None, :]
        floor = (ctx.gap_rtol * values[:, :1].abs() + ctx.atol)[..., None]
        sign = torch.where(difference >= 0, 1.0, -1.0)
        safe_gap = sign * torch.maximum(difference.abs(), floor)
        divided = (weights[:, :, None] - weights[:, None, :]) / safe_gap
        both_selected = selected[:, :, None] & selected[:, None, :]
        same_status = selected[:, :, None] == selected[:, None, :]
        within = -weights[:, :, None] * weights[:, None, :] if ctx.inverse else torch.zeros_like(divided)
        divided = torch.where(same_status, torch.where(both_selected, within, 0.0), divided)
        in_basis = torch.bmm(weighted_response, rotated.transpose(1, 2))
        symmetric = 0.5 * (in_basis + in_basis.transpose(1, 2))
        grad_gram = torch.bmm(torch.bmm(vectors, divided * symmetric), vectors.transpose(1, 2))
        return (grad_gram, grad_cross, None, None, None, None, None, None)

@dataclass
class _Spectrum:
    nodes: torch.Tensor
    gram: torch.Tensor
    cross: torch.Tensor
    values: torch.Tensor
    vectors: torch.Tensor
    inverse: bool
    mean_correlation: torch.Tensor

def _diagonalize(nodes, gram, cross, inverse, mean_correlation):
    with torch.no_grad():
        symmetric = (gram.detach() + gram.detach().transpose(1, 2)) * 0.5
        values, vectors = torch.linalg.eigh(symmetric)
        values = values.flip(-1).clamp_min(0)
        vectors = vectors.flip(-1)
    return _Spectrum(nodes, gram, cross, values, vectors, inverse, mean_correlation)

class TCRResidual(nn.Module):
    """Returns the additional node update. The caller owns the original GAT."""

    def __init__(self, hidden_dim, config):
        super().__init__()
        self.width = int(hidden_dim)
        self.q_max = int(config.get('tcr_q_max', 8))
        self.budget_ratio = float(config.get('tcr_budget_ratio', 0.25))
        self.metric_rank = min(int(config.get('tcr_metric_rank', 12)), self.width)
        self.rank_rtol = float(config.get('tcr_rank_rtol', 1e-05))
        self.gap_rtol = float(config.get('tcr_gap_rtol', 1e-05))
        self.atol = float(config.get('tcr_spectral_atol', 1e-10))
        if not (self.q_max >= 0 and 0 <= self.budget_ratio <= 1 and (self.metric_rank >= 1)):
            raise ValueError('Invalid residual budget or metric rank')
        if min(self.rank_rtol, self.gap_rtol, self.atol) <= 0:
            raise ValueError('Spectral tolerances must be positive')
        self.metric_basis = nn.Parameter(torch.empty(self.width, self.metric_rank))
        nn.init.orthogonal_(self.metric_basis)
        self.metric_logits = nn.Linear(self.width, self.metric_rank)
        nn.init.normal_(self.metric_logits.weight, std=0.02)
        nn.init.zeros_(self.metric_logits.bias)
        bottleneck = int(config.get('tcr_delta_hidden', 32))
        self.delta = nn.Sequential(nn.Linear(self.width, bottleneck, bias=False), nn.GELU(), nn.Linear(bottleneck, self.width, bias=False))
        self.beta_raw = nn.Parameter(torch.zeros(()))
        self.set_beta(config.get('tcr_beta_init', 0.01))
        self.collect_diagnostics = False
        self.last_diagnostics = {}
        self._layouts = OrderedDict()

    @torch.no_grad()
    def set_beta(self, value):
        if not -1 < value < 1:
            raise ValueError('The finite tanh parameterization requires |beta| < 1')
        self.beta_raw.fill_(math.atanh(float(value)))

    def metric_factor(self, center):
        """Return L_i with G_i=L_i L_iᵀ and fixed trace r for fair competition."""
        weights = F.softmax(self.metric_logits(center), dim=-1) * self.metric_rank
        basis = F.normalize(self.metric_basis, dim=0)
        return basis[None, :, :] * weights.sqrt()[:, None, :]

    def _layout(self, edge_index, num_nodes):
        key = (edge_index.device, edge_index.data_ptr(), edge_index._version, edge_index.shape[1], num_nodes)
        if key not in self._layouts:
            self._layouts[key] = (edge_index, *_pack_graph(edge_index, num_nodes))
            if len(self._layouts) > 4:
                self._layouts.popitem(last=False)
        return self._layouts[key][1:]

    def _eligible(self, block, degree, limit):
        values = block.values
        positions = torch.arange(values.shape[1], device=values.device)
        mask = (values > self.atol + self.rank_rtol * values[:, :1]) & (positions < (degree[block.nodes] - 1)[:, None]) & (positions < limit)
        if 0 < limit < values.shape[1]:
            after_cut = values[:, limit:limit + 1]
            tolerance = self.atol + self.gap_rtol * torch.maximum(values[:, :1], after_cut)
            mask = mask & (values - after_cut > tolerance)
        return mask

    def _allocate(self, spectrum, valid, budget):
        if budget <= 0:
            return torch.zeros_like(valid)
        if budget >= spectrum.numel():
            return valid
        scores = spectrum.masked_fill(~valid, -torch.inf)
        ranked = scores.flatten().sort(descending=True).values
        cutoff, runner_up = (ranked[budget - 1], ranked[budget])
        tolerance = self.atol + self.gap_rtol * cutoff.abs()
        boundary_tie = torch.isfinite(cutoff) & torch.isfinite(runner_up) & (cutoff - runner_up <= tolerance)
        return valid & torch.where(boundary_tie, scores > cutoff + tolerance, scores >= cutoff)

    def forward(self, center, projected_nodes, edge_index, attention, *, diagnostics=False):
        num_nodes = center.shape[0]
        degree, buckets = self._layout(edge_index, num_nodes)
        report = bool(diagnostics or self.collect_diagnostics)
        factor = self.metric_factor(center)
        nodes, grams, crosses, correlations = ([], [], [], [])
        blocks = []
        for bucket in buckets:
            x, root_mass = _residuals(projected_nodes, edge_index, attention, bucket)
            nodes.append(bucket.nodes)
            y = torch.bmm(x, factor[bucket.nodes])
            yt = y.transpose(1, 2)
            grams.append(torch.bmm(yt, y))
            crosses.append(torch.bmm(yt, x))
            if report:
                correlations.append(torch.bmm(yt, root_mass[..., None]).squeeze(-1))
        if nodes:
            blocks.append(_diagonalize(torch.cat(nodes), torch.cat(grams), torch.cat(crosses), True, torch.cat(correlations) if report else None))
        per_node_energy = center.new_zeros(num_nodes)
        orth_error = center.new_zeros(num_nodes) if report else None
        effective_rank = torch.zeros_like(degree) if report else None
        spec = center.new_zeros((num_nodes, self.q_max))
        eligible = torch.zeros_like(spec, dtype=torch.bool)
        capacity = self.q_max
        for block in blocks:
            limit = min(self.q_max, block.values.shape[1])
            spec[block.nodes, :limit] = block.values[:, :limit]
            eligible[block.nodes, :limit] = self._eligible(block, degree, capacity)[:, :limit]
            if report:
                per_node_energy[block.nodes] = block.values.sum(1)
                numerical_rank = (block.values > self.atol + self.rank_rtol * block.values[:, :1]).sum(1)
                effective_rank[block.nodes] = torch.minimum(numerical_rank, degree[block.nodes] - 1)
        budget = math.floor(self.budget_ratio * self.q_max * num_nodes)
        kept = self._allocate(spec, eligible, budget)
        destinations, variances = ([], [])
        for block in blocks:
            selected = torch.zeros_like(block.values, dtype=torch.bool)
            width = min(self.q_max, selected.shape[1])
            selected[:, :width] = kept[block.nodes, :width]
            value = _SelectedVariance.apply(block.gram, block.cross, block.values, block.vectors, selected, block.inverse, self.gap_rtol, self.atol)
            destinations.append(block.nodes)
            variances.append(value)
            if report:
                with torch.no_grad():
                    correlation = torch.bmm(block.vectors.transpose(1, 2), block.mean_correlation[..., None]).squeeze(-1)
                    if block.inverse:
                        correlation = correlation / block.values.clamp_min(self.atol).sqrt()
                    orth_error[block.nodes] = (correlation.abs() * selected).amax(1)
        variance = _scatter_rows(center, destinations, variances, num_nodes, (self.width,))
        if report:
            preserved = (spec * kept).sum(1)
            projection_error = (per_node_energy - preserved).clamp_min(0)
            self.last_diagnostics = {'q': kept.sum(1).detach(), 'degree': degree.detach(), 'budget': budget, 'spectrum': spec.detach(), 'variance': variance.detach(), 'weighted_energy': per_node_energy.detach(), 'effective_rank': effective_rank.detach(), 'retained_energy': preserved.detach(), 'projection_error': projection_error.detach(), 'subspace_applicable': True, 'relative_projection_error': (projection_error / per_node_energy.clamp_min(self.atol)).detach(), 'mean_orthogonality_error': orth_error.detach(), 'beta': self.beta_raw.tanh().detach()}
        return self.beta_raw.tanh() * self.delta(variance)
