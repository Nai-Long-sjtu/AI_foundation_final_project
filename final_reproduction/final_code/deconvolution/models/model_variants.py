"""Attention variants for the shared compact Transformer."""

import importlib.util
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import linear, one_hot


BASE_PATH = Path(__file__).with_name("model.py")
_spec = importlib.util.spec_from_file_location("course_transformer_base", BASE_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


class MultiheadAttention(nn.Module):
    def __init__(self, original, heads, rng):
        super().__init__()
        self.heads = heads
        self.query = nn.Parameter(torch.empty_like(original.query))
        self.key = nn.Parameter(torch.empty_like(original.key))
        self.value = nn.Parameter(torch.zeros_like(original.value))
        for weight in (self.query, self.key):
            for head in weight.chunk(heads, dim=0):
                nn.init.xavier_uniform_(head, generator=rng)

    def forward(self, tokens, sources, bias=None):
        q = tokens / tokens.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k = sources / sources.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q = linear(q, self.query).reshape(len(q), self.heads, -1).transpose(0, 1)
        k = linear(k, self.key).reshape(len(k), self.heads, -1).transpose(0, 1)
        v = linear(sources, self.value).reshape(len(sources), self.heads, -1).transpose(0, 1)
        scores = 4 * self.heads * (q @ k.transpose(1, 2))
        if bias is not None:
            scores = scores + bias
        return tokens + (scores.softmax(dim=-1) @ v).transpose(0, 1).reshape_as(tokens)


class CellEncoder(nn.Module):
    def __init__(self, original, type_bits=2):
        super().__init__()
        self.type_bits = type_bits
        self.attention = base.ResidualAttention(base.GENES + 2 + base.MAX_COMPONENTS)
        with torch.no_grad():
            for name in ("query", "key", "value"):
                getattr(self.attention, name)[:base.GENES, :base.GENES].copy_(getattr(original, name))

    def forward(self, profiles, references, pairs, cells, valid):
        k, r = pairs.shape
        identity = one_hot(torch.arange(k, device=profiles.device), base.MAX_COMPONENTS).to(profiles)
        if self.type_bits == 3:
            identity = identity[:, :base.MAX_COMPONENTS - 1].contiguous()
            if k == base.MAX_COMPONENTS:
                # Reserve a distinct two-hot code for component 14 and zero for unmatched tokens.
                identity[-1, :2] = 1
            kind_codes = torch.eye(3, device=profiles.device, dtype=profiles.dtype)
        else:
            kind_codes = profiles.new_tensor(((1, 0), (0, 1), (1, 1)))
        reference_ids = (pairs.T.to(profiles) @ identity).clamp_max(1)
        profile_kind = kind_codes[0].expand(k, -1)
        reference_kind = kind_codes[1].expand(r, -1)
        cell_kind = kind_codes[2].expand(r, -1)
        rows, columns = pairs.nonzero(as_tuple=True)
        profile_tokens = torch.cat((profiles, profile_kind, identity), dim=1)
        ref_tokens = torch.cat((references, reference_kind, reference_ids), dim=1)[columns]
        cell_codes = torch.cat((cell_kind, reference_ids), dim=1).repeat_interleave(cells.shape[1], dim=0)
        cell_tokens = torch.cat((cells.flatten(0, 1), cell_codes), dim=1)
        tokens = torch.cat((profile_tokens, ref_tokens, cell_tokens[valid.flatten()]))
        bias = profiles.new_zeros((k, len(tokens)))
        if len(rows):
            bias[:, k:k + len(rows)] = -torch.inf
            bias[rows, k + torch.arange(len(rows), device=profiles.device)] = 2.0
        cell_bias = bias[:, k + len(rows):]
        access = (pairs.bool() | ~pairs.bool().any(dim=0, keepdim=True)).repeat_interleave(cells.shape[1], dim=1)
        cell_bias.masked_fill_(~access[:, valid.flatten()], -torch.inf)
        cell_bias.sub_(2.302585092994046)
        normalized = torch.cat((
            tokens[:, :base.GENES] / tokens[:, :base.GENES].norm(dim=1, keepdim=True).clamp_min(1e-6),
            tokens[:, base.GENES:] * 0.25,
        ), dim=1)
        a = self.attention
        # Move the projections onto the k expression queries; the longer source list stays in gene space.
        scores = 4 * ((linear(normalized[:k], a.query) @ a.key) @ normalized.T) + bias
        return (profiles + linear(scores.softmax(dim=-1) @ tokens, a.value[:base.GENES])).clamp_min(0)


class CellModel(base.DeconvolutionTransformer):
    def forward(self, profiles, references, pairs, bulk, *, cells, valid, generator=None):
        order = torch.arange(len(profiles), device=profiles.device)
        if self.training:
            order = torch.randperm(len(profiles), device=profiles.device, generator=generator)
        inverse = order.argsort()
        refined = profiles[order]
        reordered_pairs = pairs[order]
        for layer in self.encoder:
            refined = layer(refined, references, reordered_pairs, cells, valid)
        if self.bulk_attention is not None:
            bulk = self.bulk_attention(bulk, bulk)
        spectra, mixtures = self.orthogonalizer(refined, bulk)
        n = len(profiles)
        scores = linear(mixtures, self.cross_query[:n, :n]) @ linear(spectra, self.cross_key[:n, :n]).T
        proportions = self.normalize_proportions(scores)
        gram_error = (spectra @ spectra.T - torch.eye(n, device=profiles.device, dtype=profiles.dtype)).square().mean()
        return base.Output(refined[inverse], proportions[:, inverse], scores[:, inverse],
                           spectra[inverse][:, inverse], mixtures[:, inverse], gram_error)


def build_model(kind, seed, heads=(2, 4), *, encoder_layers=1, initial_checkpoint=base.INITIAL_CHECKPOINT):
    rng = torch.Generator().manual_seed(seed)
    if kind in {"cells", "cells_3bit"}:
        model = CellModel(**base.BASE_CONFIG)
        initialized = base.load_base_model(initial_checkpoint)
        model.load_state_dict(initialized.state_dict())
        type_bits = 3 if kind == "cells_3bit" else 2
        model.encoder[0] = CellEncoder(model.encoder[0], type_bits=type_bits)
        for _ in range(1, encoder_layers):
            model.encoder.append(CellEncoder(base.ResidualAttention(base.GENES), type_bits=type_bits))
        model.set_stage(2)
        return model
    model = base.load_base_model(initial_checkpoint)
    with torch.no_grad():
        identity = torch.eye(base.MAX_COMPONENTS, dtype=model.cross_query.dtype,
                             device=model.cross_query.device)
        if not (torch.equal(model.cross_query, identity) and torch.equal(model.cross_key, identity)):
            raise ValueError("The phase-two starting checkpoint must have identity cross-attention Q and K.")
        if kind == "encoder2":
            model.encoder.append(base.ResidualAttention(base.GENES))
            model.bulk_attention = None
        elif kind == "single":
            for layer in (model.encoder[0], model.bulk_attention):
                for qk in (layer.query, layer.key):
                    nn.init.xavier_uniform_(qk, generator=rng)
        elif kind == "multi":
            model.encoder[0] = MultiheadAttention(model.encoder[0], heads[0], rng)
            model.bulk_attention = MultiheadAttention(model.bulk_attention, heads[1], rng)
        else:
            raise ValueError(f"Unknown variant: {kind}")
    model.set_stage(2)
    return model
