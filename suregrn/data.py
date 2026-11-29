"""Load the fixed SKNSH inputs without loading test labels during training."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def message_graph(pairs, n, attrs=None):
    """Append reverse copies and self loops, preserving parallel evidence records."""
    loops = torch.arange(n, device=pairs.device).repeat(2, 1)
    edges = torch.cat([pairs, pairs.flip(0), loops], dim=1)
    if attrs is None:
        return edges, None
    count, width = attrs.shape
    forward = torch.cat([attrs, attrs.new_zeros(count, 2)], dim=1)
    reverse = forward.clone()
    reverse[:, width] = 1
    self_attrs = attrs.new_zeros(n, width + 2)
    self_attrs[:, -1] = 1
    return edges, torch.cat([forward, reverse, self_attrs])


def candidate_pairs(assayed, n, device):
    source = torch.tensor(sorted(assayed), dtype=torch.long, device=device).repeat_interleave(n)
    target = torch.arange(n, device=device).repeat(len(assayed))
    keep = source != target
    return torch.stack([source[keep], target[keep]])


class SKNSHData:
    """Frozen features, training graph, and training/validation candidate splits.

    Test labels are read only by an explicit call to ``load_test_split``.
    Embeddings are fixed node features; no pretrained encoder is loaded.
    """

    def __init__(self, path, device="cpu", verify_hashes=True):
        self.path = Path(path)
        self.device = torch.device(device)
        self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("dataset") != "SKNSH":
            raise ValueError("This release supports the fixed SKNSH dataset")
        self.verify_hashes = verify_hashes
        self.manifest_sha256 = sha256(self.path / "manifest.json")
        for name in ("features.npz", "gene_order.tsv", "cell_order.tsv", "train.npz", "validation.npz"):
            self._verify_file(name)
        with (self.path / "gene_order.tsv").open(encoding="utf-8", newline="") as stream:
            self.genes = list(csv.DictReader(stream, delimiter="\t"))
        with (self.path / "cell_order.tsv").open(encoding="utf-8", newline="") as stream:
            self.cells = list(csv.DictReader(stream, delimiter="\t"))
        self.names = [row["gene"] for row in self.genes]
        self.n = len(self.names)
        if [int(row["gene_index"]) for row in self.genes] != list(range(self.n)):
            raise ValueError("Gene indices do not match the stored node order")
        with np.load(self.path / "features.npz", allow_pickle=False) as source:
            arrays = {key: source[key].copy() for key in source.files}

        def tensor(key, dtype):
            return torch.as_tensor(arrays[key], dtype=dtype, device=self.device)

        self.rna = tensor("rna", torch.float32)
        self.atac = tensor("atac", torch.float32)
        self.llm = tensor("gene_embeddings", torch.float32).detach()
        self.llm_context_mask = tensor("embedding_mask", torch.bool)
        self.llm_counts = tensor("embedding_counts", torch.long)
        self.llm_file_sha256 = self.manifest["files"]["features.npz"]["sha256"]
        if self.rna.shape != self.atac.shape or tuple(self.rna.shape) != (self.n, len(self.cells)):
            raise ValueError("Paired RNA and ATAC axes do not agree")
        if tuple(self.llm.shape) != (self.n, 1152):
            raise ValueError("Unexpected frozen gene-feature shape")
        for value in (self.rna, self.atac, self.llm):
            if not torch.isfinite(value).all():
                raise ValueError("Input features contain non-finite values")
        if not torch.equal(self.llm_context_mask, self.llm_counts > 0):
            raise ValueError("Embedding availability disagrees with context counts")
        if torch.count_nonzero(self.llm[~self.llm_context_mask]):
            raise ValueError("Unavailable gene embeddings must have zero rows")

        self.assayed_indices = arrays["assayed_indices"].astype(np.int64).tolist()
        if not self.llm_context_mask[self.assayed_indices].all():
            raise ValueError("An assayed TF is missing its frozen embedding")
        self.tf_has_motif = tensor("tf_has_motif", torch.bool)
        self.peak_available = tensor("peak_available", torch.bool)
        self.motif_pairs = tensor("motif_pairs", torch.long)
        self.motif_values = torch.zeros((self.n, self.n, 3), dtype=torch.float32, device=self.device)
        self.motif_values[self.motif_pairs[0], self.motif_pairs[1]] = tensor("motif_values", torch.float32)
        self.chip_pairs = tensor("train_positive_pairs", torch.long)
        self.union_pairs = tensor("union_pairs", torch.long)
        raw_attributes = tensor("union_attributes", torch.float32)
        self.union_edges, self.union_attrs = message_graph(self.union_pairs, self.n, raw_attributes)
        self.chip_edges, _ = message_graph(self.chip_pairs, self.n)
        self.motif_edges, _ = message_graph(self.motif_pairs, self.n)
        reference_mask = tensor("reference_tf_mask", torch.bool)
        self.profile_tf_indices = torch.where(reference_mask | self.tf_has_motif)[0]
        selected = self.profile_tf_indices
        self.motif_profile = torch.cat([
            self.motif_values[selected, :, 0].T,
            self.motif_values[selected, :, 1].T,
            self.tf_has_motif[selected].float().unsqueeze(0).expand(self.n, -1),
            self.peak_available.float().unsqueeze(1),
        ], dim=1)

        self.atac_cell_permutation = torch.arange(self.rna.shape[1], device=self.device)
        self.all_pairs = candidate_pairs(self.assayed_indices, self.n, self.device)
        self.all_keys = self.all_pairs[0] * self.n + self.all_pairs[1]
        self.m = self.all_pairs.shape[1]
        if self.m != self.manifest["candidates"]:
            raise ValueError("Candidate count differs from the fixed protocol")
        self.splits = {name: self._read_split(name) for name in ("train", "validation")}
        self.split_ids = {name: self.ids(pairs) for name, (pairs, _) in self.splits.items()}
        combined = torch.cat(list(self.split_ids.values()))
        if torch.unique(combined).numel() != combined.numel():
            raise ValueError("Training and validation candidates overlap")
        self.energy_mask = torch.zeros(self.m, dtype=torch.float64, device=self.device)
        train_pairs, train_labels = self.splits["train"]
        self.energy_mask[self.split_ids["train"][train_labels.bool()]] = 1
        positive_keys = train_pairs[:, train_labels.bool()]
        positive_keys = (positive_keys[0] * self.n + positive_keys[1]).sort().values
        chip_keys = (self.chip_pairs[0] * self.n + self.chip_pairs[1]).sort().values
        union_chip = self.union_pairs[:, raw_attributes[:, 0].bool()]
        union_chip_keys = (union_chip[0] * self.n + union_chip[1]).sort().values
        if not torch.equal(positive_keys, chip_keys) or not torch.equal(positive_keys, union_chip_keys):
            raise ValueError("The ChIP graph must contain exactly the training positives")
        if self.energy_mask[self.split_ids["validation"]].sum() != 0:
            raise ValueError("Validation candidates cannot be energy anchors")
        self.candidate_features = {name: self.edge_features(pairs) for name, (pairs, _) in self.splits.items()}

    def _verify_file(self, name):
        if self.verify_hashes and sha256(self.path / name) != self.manifest["files"][name]["sha256"]:
            raise ValueError("Data checksum mismatch: " + name)

    def _read_split(self, name):
        with np.load(self.path / (name + ".npz"), allow_pickle=False) as source:
            pairs = torch.tensor(source["edge_index"].copy(), dtype=torch.long, device=self.device)
            labels = torch.tensor(source["labels"].copy(), dtype=torch.float32, device=self.device)
        if pairs.shape != (2, labels.numel()) or not torch.all((labels == 0) | (labels == 1)):
            raise ValueError("Invalid candidate split: " + name)
        ids = self.ids(pairs)
        if torch.unique(ids).numel() != ids.numel():
            raise ValueError("Duplicate candidates in " + name)
        return pairs, labels

    def ids(self, pairs):
        keys = pairs[0] * self.n + pairs[1]
        indices = torch.searchsorted(self.all_keys, keys)
        if torch.any(indices >= self.m) or not torch.equal(self.all_keys[indices], keys):
            raise ValueError("Unknown TF-target candidate")
        return indices

    def edge_features(self, pairs):
        source, target = pairs
        values = self.motif_values[source, target]
        return torch.stack([
            values[:, 0], values[:, 1], self.tf_has_motif[source].float(),
            self.peak_available[target].float(), values[:, 2],
        ], dim=1)

    def load_test_split(self):
        """Read the held-out labels after model selection is complete."""
        self._verify_file("test.npz")
        pairs, labels = self._read_split("test")
        ids = self.ids(pairs)
        all_ids = torch.cat([self.split_ids["train"], self.split_ids["validation"], ids])
        if torch.unique(all_ids).numel() != self.m or all_ids.numel() != self.m:
            raise ValueError("The three splits do not partition the candidate universe")
        if self.energy_mask[ids].sum() != 0:
            raise ValueError("Test candidates cannot be energy anchors")
        return pairs, labels
