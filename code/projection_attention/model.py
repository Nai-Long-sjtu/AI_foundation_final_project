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


def load_model(checkpoint_path, *, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = ProjectionAttention(checkpoint["space"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.set_stage(checkpoint["stage"])
    return model.eval()
