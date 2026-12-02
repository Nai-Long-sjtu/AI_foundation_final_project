"""Sample-conditioned orthogonal projection and single-head attention deconvolution."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import linear, mse_loss, pad


GENES = 800
BULKS = 100
MAX_COMPONENTS = 14
EXPRESSION_WEIGHT = 0.01
BASE_CONFIG = {"encoder_layers": 1, "bulk_attention": True}
BASE_CHECKPOINT = Path(__file__).resolve().with_name("base_model.pt")
INITIAL_CHECKPOINT = BASE_CHECKPOINT.with_name("initialized_model.pt")


def project_simplex(scores: Tensor) -> Tensor:
    """Euclidean projection of each row onto nonnegative proportions summing to one."""
    ordered = scores.sort(dim=-1, descending=True).values
    counts = torch.arange(1, scores.shape[-1] + 1, device=scores.device, dtype=scores.dtype)
    thresholds = (ordered.cumsum(dim=-1) - 1) / counts
    active = (ordered > thresholds).sum(dim=-1, keepdim=True).clamp_min(1)
    offset = thresholds.gather(-1, active - 1)
    positive = (scores - offset).clamp_min(0)
    return positive / positive.sum(dim=-1, keepdim=True)


class Output(NamedTuple):
    refined_profiles: Tensor
    proportions: Tensor
    scores: Tensor
    projected_profiles: Tensor
    ridge: Tensor


def deconvolution_loss(output, expression, proportions, *, expression_weight=EXPRESSION_WEIGHT):
    k = expression.shape[0]
    return mse_loss(output.proportions[:, :k], proportions[:, :k]) + expression_weight * mse_loss(
        output.refined_profiles, expression,
    )


class ResidualAttention(nn.Module):
    """Single-head residual attention, initialized as an exact identity."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.query = nn.Parameter(torch.eye(width))
        self.key = nn.Parameter(torch.eye(width))
        self.value = nn.Parameter(torch.zeros(width, width))

    def forward(self, tokens, sources, bias=None):
        if not self.value.requires_grad and not self.training:
            # Frozen initial values are zero. Loaded, trained values still use attention.
            if torch.count_nonzero(self.value).item() == 0:
                return tokens
        q_input = tokens / tokens.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k_input = sources / sources.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scores = 4 * (linear(q_input, self.query) @ linear(k_input, self.key).T)
        if bias is not None:
            scores = scores + bias
        return tokens + scores.softmax(dim=-1) @ linear(sources, self.value)


class OrthogonalProjection(nn.Module):
    """Predict gene reliability and a ridge, then factor the sample's weighted Gram matrix."""

    def __init__(self, width=32):
        super().__init__()
        self.reliability = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, 1))
        self.ridge = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, 1))
        for network in (self.reliability, self.ridge):
            nn.init.zeros_(network[-1].weight)
            nn.init.zeros_(network[-1].bias)

    def forward(self, profiles, bulk):
        normalized = profiles / profiles.norm(dim=1, keepdim=True).clamp_min(1e-6)
        scale = profiles.mean().clamp_min(1e-6)
        gene_mass = normalized.abs().sum(dim=0).clamp_min(1e-6)
        features = torch.stack((
            (profiles.mean(dim=0) / scale).log1p(),
            (profiles.amax(dim=0) / scale).log1p(),
            normalized.abs().amax(dim=0) / gene_mass,
            (bulk.mean(dim=0).clamp_min(0) / scale).log1p(),
            (bulk.std(dim=0, unbiased=False) / scale).log1p(),
            (bulk.mean(dim=0) / scale - profiles.mean(dim=0) / scale).asinh(),
        ), dim=1)
        weight = (1.5 * self.reliability(features).squeeze(-1).tanh()).exp()
        weighted_profiles = profiles * weight.sqrt()
        weighted_bulk = bulk * weight.sqrt()
        length = weighted_profiles.norm(dim=1).clamp_min(1e-6)
        unit = weighted_profiles / length[:, None]
        gram = unit @ unit.T
        identity = torch.eye(len(profiles), device=gram.device, dtype=gram.dtype)
        overlap = (gram - identity).abs()
        ridge_features = torch.stack((overlap.mean(), overlap.amax(),
                                      length.log().std(unbiased=False),
                                      features[:, 4].mean(), features[:, 5].abs().mean()))
        ridge = 2e-4 * (4 * self.ridge(ridge_features).squeeze().tanh()).exp() + 2e-6
        # Columns give the common feature map of the weighted genes. Applying it to
        # both inputs preserves B' = P @ E' for a noiseless linear mixture.
        factor = torch.linalg.cholesky(gram + ridge * identity)
        dual = torch.cholesky_solve(unit, factor).T / length
        return weighted_profiles @ dual, weighted_bulk @ dual, ridge


class DeconvolutionTransformer(nn.Module):
    """Use K NMF-ordered spectra and 100 bulk rows per sample."""

    def __init__(self, *, encoder_layers=1, bulk_attention=True, metric_width=32):
        super().__init__()
        if encoder_layers < 1:
            raise ValueError("Encoder layers must be positive.")
        self.encoder = nn.ModuleList(ResidualAttention(GENES) for _ in range(encoder_layers))
        self.orthogonalizer = OrthogonalProjection(metric_width)
        self.cross_query = nn.Parameter(torch.eye(MAX_COMPONENTS))
        self.cross_key = nn.Parameter(torch.eye(MAX_COMPONENTS))
        self.bulk_attention = ResidualAttention(MAX_COMPONENTS) if bulk_attention else None
        self.stage = 1
        self.set_stage(1)

    def set_stage(self, stage):
        if stage not in (1, 2):
            raise ValueError("Stage must be 1 or 2.")
        self.stage = stage
        self.encoder.requires_grad_(stage == 2)
        self.cross_query.requires_grad_(stage == 2)
        self.cross_key.requires_grad_(stage == 2)
        if self.bulk_attention is not None:
            self.bulk_attention.requires_grad_(stage == 2)

    def encode(self, profiles, references, pairs):
        if self.stage == 1:
            return profiles
        rows, columns = pairs.nonzero(as_tuple=True)
        matched = references.index_select(0, columns)
        k = len(profiles)
        bias = profiles.new_zeros((k, k + len(rows)))
        if len(rows):
            bias[:, k:] = float("-inf")
            bias[rows, k + torch.arange(len(rows), device=rows.device)] = 2.0
        refined = profiles
        for block in self.encoder:
            refined = block(refined, torch.cat((refined, matched), dim=0), bias).clamp_min(0)
        return refined

    def forward(self, profiles, references, pairs, bulk):
        k = len(profiles)
        if profiles.shape != (k, GENES) or not 1 <= k <= MAX_COMPONENTS:
            raise ValueError("Expected one to fourteen NMF spectra on 800 aligned genes.")
        if bulk.shape != (BULKS, GENES) or pairs.shape != (k, len(references)):
            raise ValueError("Expected 100 bulk rows and one pairing row per NMF spectrum.")
        refined = self.encode(profiles, references, pairs)
        projected_profiles, projected_bulk, ridge = self.orthogonalizer(refined, bulk)
        projected_bulk = pad(projected_bulk, (0, MAX_COMPONENTS - k))
        projected_keys = pad(projected_profiles, (0, MAX_COMPONENTS - k))
        if self.bulk_attention is not None and self.stage == 2:
            projected_bulk = self.bulk_attention(projected_bulk, projected_bulk)
        query = linear(projected_bulk, self.cross_query)
        key = linear(projected_keys, self.cross_key)
        scores = query @ key.T
        proportions = pad(project_simplex(scores), (0, MAX_COMPONENTS - k))
        return Output(refined, proportions, scores, projected_profiles, ridge)


def load_base_model(checkpoint_path=BASE_CHECKPOINT):
    """Load stage-two baseline weights in evaluation mode."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = {"encoder_layers": 1, **checkpoint["config"]}
    if config != BASE_CONFIG or checkpoint["stage"] != 2 or checkpoint["expression_weight"] != EXPRESSION_WEIGHT:
        raise ValueError("Checkpoint must match the one-layer baseline with bulk attention and lambda 0.01.")
    model = DeconvolutionTransformer(**BASE_CONFIG)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.set_stage(2)
    return model.eval()
