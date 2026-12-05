"""Single-head deconvolution with bulk attention before reference-based projection."""

import importlib.util
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import linear


BASE_MODEL = Path(__file__).resolve().parents[2] / "code" / "Transformer" / "model.py"
_base_spec = importlib.util.spec_from_file_location("_course_transformer_base", BASE_MODEL)
base = importlib.util.module_from_spec(_base_spec)
_base_spec.loader.exec_module(base)


class Projection(NamedTuple):
    profiles: Tensor
    bulk: Tensor
    ridge: Tensor


class Output(NamedTuple):
    refined_profiles: Tensor
    proportions: Tensor
    scores: Tensor
    projected_profiles: Tensor
    projected_bulk: Tensor
    orthogonal_error: Tensor


class OutputBatch(NamedTuple):
    refined_profiles: Tensor
    proportions: Tensor
    scores: Tensor
    projected_profiles: Tensor
    projected_bulk: Tensor
    orthogonal_error: Tensor


def attention_batch(tokens, sources, bias, query, key, value):
    """Batched single-head residual attention over the last (gene) dimension."""
    q_input = tokens / tokens.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    k_input = sources / sources.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scores = 4 * (linear(q_input, query) @ linear(k_input, key).transpose(-2, -1))
    if bias is not None:
        scores = scores + bias
    return tokens + scores.softmax(dim=-1) @ linear(sources, value)


class SpectrumProjection(nn.Module):
    """Learn gene weights and a ridge using spectra alone."""

    def __init__(self, width=32):
        super().__init__()
        self.reliability = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, 1))
        self.ridge = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, 1))
        for network in (self.reliability, self.ridge):
            nn.init.zeros_(network[-1].weight)
            nn.init.zeros_(network[-1].bias)

    def forward(self, profiles, bulk, *, expand=False):
        profiles_unit = profiles / profiles.norm(dim=1, keepdim=True).clamp_min(1e-6)
        scale = profiles.mean().clamp_min(1e-6)
        features = torch.stack((
            (profiles.mean(dim=0) / scale).log1p(),
            (profiles.amax(dim=0) / scale).log1p(),
            profiles_unit.amax(dim=0) / profiles_unit.sum(dim=0).clamp_min(1e-6),
        ), dim=1)
        sqrt_weights = (0.75 * self.reliability(features).squeeze(-1).tanh()).exp()
        weighted = profiles * sqrt_weights
        lengths = weighted.norm(dim=1).clamp_min(1e-6)
        unit = weighted / lengths[:, None]
        gram = unit @ unit.T
        identity = torch.eye(len(profiles), device=gram.device, dtype=gram.dtype)
        overlap = (gram - identity).abs()
        ridge_features = torch.stack((overlap.mean(), overlap.amax(), lengths.log().std(unbiased=False)))
        ridge = 2e-4 * (4 * self.ridge(ridge_features).squeeze().tanh()).exp() + 2e-6
        factor = torch.linalg.cholesky(gram + ridge * identity)
        weighted_bulk = bulk * sqrt_weights
        if expand:
            basis, triangular = torch.linalg.qr(unit.T, mode="reduced")
            # Use the forward QR basis, but avoid its undefined gradient at a rank drop.
            if triangular.diagonal().abs().min() <= 32 * torch.finfo(unit.dtype).eps:
                basis = basis.detach()
                triangular = basis.T @ unit.T

            dual_in_basis = torch.cholesky_solve(triangular.T, factor).T / lengths
            metric = dual_in_basis @ dual_in_basis.T
            local, status = torch.linalg.cholesky_ex(metric)
            if status.item():
                jitter = metric.diagonal().amax().clamp_min(1e-20) * 1e-6
                local = torch.linalg.cholesky(metric + jitter * identity)

            # Change the metric in the spectrum span and keep the perpendicular space.
            # The operator acts directly on whole weighted 800-dimensional rows.
            ambient_identity = torch.eye(profiles.shape[1], device=profiles.device, dtype=profiles.dtype)
            ambient = ambient_identity + (basis @ (local - identity)) @ basis.T
            projected = torch.cat((weighted, weighted_bulk)) @ ambient
            return Projection(projected[:len(profiles)], projected[len(profiles):], ridge)

        dual = torch.cholesky_solve(unit, factor).T / lengths
        return Projection(weighted @ dual, weighted_bulk @ dual, ridge)

    def forward_batch(self, profiles, bulk):
        """Compact batched projection: profiles [B,K,800], bulk [B,100,800]."""
        if profiles.dim() != 3 or bulk.dim() != 3:
            raise ValueError("Expected [B,K,800] profiles and [B,100,800] bulk.")
        profiles_unit = profiles / profiles.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = profiles.mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        features = torch.stack((
            (profiles.mean(dim=1) / scale.squeeze(-1)).log1p(),
            (profiles.amax(dim=1) / scale.squeeze(-1)).log1p(),
            profiles_unit.amax(dim=1) / profiles_unit.sum(dim=1).clamp_min(1e-6),
        ), dim=-1)
        sqrt_weights = (0.75 * self.reliability(features).squeeze(-1).tanh()).exp()
        weighted = profiles * sqrt_weights.unsqueeze(1)
        lengths = weighted.norm(dim=-1).clamp_min(1e-6)
        unit = weighted / lengths.unsqueeze(-1)
        gram = unit @ unit.transpose(1, 2)
        identity = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype).expand_as(gram)
        overlap = (gram - identity).abs()
        ridge_features = torch.stack((
            overlap.mean(dim=(1, 2)),
            overlap.amax(dim=(1, 2)),
            lengths.log().std(dim=1, unbiased=False),
        ), dim=1)
        ridge = 2e-4 * (4 * self.ridge(ridge_features).squeeze(-1).tanh()).exp() + 2e-6
        factor = torch.linalg.cholesky(gram + ridge[:, None, None] * identity)
        dual = torch.cholesky_solve(unit, factor).transpose(1, 2) / lengths[:, None, :]
        weighted_bulk = bulk * sqrt_weights.unsqueeze(1)
        return weighted @ dual, weighted_bulk @ dual, ridge


class ProjectionAttention(base.DeconvolutionTransformer):
    """Apply one 800-dimensional bulk self-attention layer before projection."""

    def __init__(self, space="compact"):
        if space not in {"compact", "wide"}:
            raise ValueError("Projection space must be compact or wide.")
        super().__init__(encoder_layers=1, bulk_attention=True)
        self.space = space
        self.orthogonalizer = SpectrumProjection()
        self.bulk_attention = base.ResidualAttention(base.GENES)
        width = base.GENES if space == "wide" else base.MAX_COMPONENTS
        self.cross_query = nn.Parameter(torch.eye(width))
        self.cross_key = nn.Parameter(torch.eye(width))
        self.set_stage(1)

    def forward(self, profiles, references, pairs, bulk, *, shuffle_components=True, generator=None):
        n = len(profiles)
        if profiles.shape != (n, base.GENES) or not 1 <= n <= base.MAX_COMPONENTS:
            raise ValueError("Expected one to fourteen spectra across 800 aligned genes.")
        if bulk.shape != (base.BULKS, base.GENES) or pairs.shape != (n, len(references)):
            raise ValueError("Expected 100 bulk rows and one pairing row per NMF component.")

        restore_order = None
        if self.training and self.stage == 2 and shuffle_components and n > 1:
            order = torch.randperm(n, device=profiles.device, generator=generator)
            profiles = profiles.index_select(0, order)
            pairs = pairs.index_select(0, order)
            restore_order = order.argsort()

        refined = self.encode(profiles, references, pairs)
        if self.stage == 2:
            bulk = self.bulk_attention(bulk, bulk)
        projection = self.orthogonalizer(refined, bulk, expand=self.space == "wide")
        projected_profiles, projected_bulk, _ = projection
        identity = torch.eye(n, device=profiles.device, dtype=profiles.dtype)
        orthogonal_error = (projected_profiles @ projected_profiles.T - identity).square().mean()

        if self.stage == 1:
            # Frozen identity Q/K give this score in either projection space.
            scores = projected_bulk @ projected_profiles.T
        elif self.space == "compact":
            query = linear(projected_bulk, self.cross_query[:n, :n])
            key = linear(projected_profiles, self.cross_key[:n, :n])
            scores = query @ key.T
        else:
            query = linear(projected_bulk, self.cross_query)
            key = linear(projected_profiles, self.cross_key)
            scores = query @ key.T

        proportions = base.project_simplex(scores)
        if restore_order is not None:
            refined = refined[restore_order]
            projected_profiles = projected_profiles[restore_order]
            scores = scores[:, restore_order]
            proportions = proportions[:, restore_order]
            if self.space == "compact":
                projected_profiles = projected_profiles[:, restore_order]
                projected_bulk = projected_bulk[:, restore_order]
        return Output(refined, proportions, scores, projected_profiles, projected_bulk, orthogonal_error)

    def bulk_layers(self):
        if self.bulk_attention is None:
            return []
        if isinstance(self.bulk_attention, nn.ModuleList):
            return list(self.bulk_attention)
        return [self.bulk_attention]

    def forward_batch(self, profiles, references, pairs, bulk, *, shuffle_components=True, generator=None):
        """Batched stage training: profiles [B,K,800], references [B,R,800], pairs [B,K,R], bulk [B,100,800]."""
        if self.space != "compact":
            raise NotImplementedError("Batched training currently supports compact space only.")
        batch, n = profiles.shape[:2]
        if profiles.shape[-1] != base.GENES or not 1 <= n <= base.MAX_COMPONENTS:
            raise ValueError("Expected one to fourteen spectra across 800 aligned genes.")
        if bulk.shape != (batch, base.BULKS, base.GENES) or pairs.shape[:2] != (batch, n) or references.shape[:2] != (batch, pairs.shape[-1]):
            raise ValueError("Expected 100 bulk rows and one pairing row per NMF spectrum.")

        restore = None
        if self.training and self.stage == 2 and shuffle_components and n > 1:
            orders = torch.argsort(torch.rand(batch, n, device=profiles.device, generator=generator), dim=1)
            profiles = torch.gather(profiles, 1, orders.unsqueeze(-1).expand(batch, n, base.GENES))
            pairs = torch.gather(pairs, 1, orders.unsqueeze(-1).expand(batch, n, pairs.shape[-1]))
            restore = orders.argsort(dim=1)

        if self.stage == 1:
            refined = profiles
        else:
            ref_bias = torch.full(
                (batch, n, references.shape[1]), float("-inf"),
                device=profiles.device, dtype=profiles.dtype,
            )
            ref_bias = torch.where(pairs > 0, torch.full_like(ref_bias, 2.0), ref_bias)
            bias = torch.cat((
                torch.zeros(batch, n, n, device=profiles.device, dtype=profiles.dtype),
                ref_bias,
            ), dim=-1)
            refined = profiles
            for block in self.encoder:
                refined = attention_batch(
                    refined, torch.cat((refined, references), dim=1), bias,
                    block.query, block.key, block.value,
                ).clamp_min(0)
            for layer in self.bulk_layers():
                bulk = attention_batch(bulk, bulk, None, layer.query, layer.key, layer.value)

        projected_profiles, projected_bulk, _ = self.orthogonalizer.forward_batch(refined, bulk)
        identity = torch.eye(n, device=profiles.device, dtype=profiles.dtype).expand(batch, n, n)
        orthogonal_error = (projected_profiles @ projected_profiles.transpose(1, 2) - identity).square().mean(dim=(1, 2))
        if self.stage == 1:
            scores = projected_bulk @ projected_profiles.transpose(1, 2)
        else:
            scores = (
                linear(projected_bulk, self.cross_query[:n, :n])
                @ linear(projected_profiles, self.cross_key[:n, :n]).transpose(1, 2)
            )
        proportions = base.project_simplex(scores)

        if restore is not None:
            refined = torch.gather(refined, 1, restore.unsqueeze(-1).expand(batch, n, base.GENES))
            indexed = torch.gather(projected_profiles, 1, restore.unsqueeze(-1).expand(batch, n, n))
            projected_profiles = torch.gather(indexed, 2, restore.unsqueeze(1).expand(batch, n, n))
            projected_bulk = torch.gather(projected_bulk, 2, restore.unsqueeze(1).expand(batch, base.BULKS, n))
            scores = torch.gather(scores, 2, restore.unsqueeze(1).expand(batch, base.BULKS, n))
            proportions = torch.gather(proportions, 2, restore.unsqueeze(1).expand(batch, base.BULKS, n))
        return OutputBatch(refined, proportions, scores, projected_profiles, projected_bulk, orthogonal_error)


def load_model(checkpoint_path, *, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = ProjectionAttention(checkpoint["space"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.set_stage(checkpoint["stage"])
    return model.eval()
