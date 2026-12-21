"""Sample-conditioned orthogonal projection and single-head attention deconvolution."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import linear, mse_loss

from final_code.paths import MODEL_DIR


GENES = 800
BULKS = 100
MAX_COMPONENTS = 14
EXPRESSION_WEIGHT = 0.01
BASE_CONFIG = {"encoder_layers": 1, "bulk_attention": True}
ARCHITECTURE = "bulk_first_compact"
BASE_CHECKPOINT = MODEL_DIR / "final_base_model.pt"
INITIAL_CHECKPOINT = BASE_CHECKPOINT.with_name("initialized_base_model.pt")


def project_simplex(scores: Tensor) -> Tensor:
    """Euclidean projection of each row onto nonnegative proportions summing to one."""
    ordered = scores.sort(dim=-1, descending=True).values
    counts = torch.arange(1, scores.shape[-1] + 1, device=scores.device, dtype=scores.dtype)
    thresholds = (ordered.cumsum(dim=-1) - 1) / counts
    active = (ordered > thresholds).sum(dim=-1, keepdim=True).clamp_min(1)
    offset = thresholds.gather(-1, active - 1)
    positive = (scores - offset).clamp_min(0)
    return positive / positive.sum(dim=-1, keepdim=True)


def clip_normalize(scores: Tensor) -> Tensor:
    """Normalize the positive scores and use uniform proportions on empty rows."""
    positive = scores.clamp_min(0)
    totals = positive.sum(dim=-1, keepdim=True)
    has_positive = totals > 0
    normalized = positive / torch.where(has_positive, totals, 1.0)
    return torch.where(has_positive, normalized, 1.0 / scores.shape[-1])


PROPORTION_NORMALIZERS = {"simplex": project_simplex, "clip_normalize": clip_normalize}


class Output(NamedTuple):
    refined_profiles: Tensor
    proportions: Tensor
    scores: Tensor
    projected_profiles: Tensor
    projected_bulk: Tensor
    orthogonal_error: Tensor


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


class SpectrumProjection(nn.Module):
    """Learn gene weights and a ridge from the refined spectra alone."""

    def __init__(self, width=32):
        super().__init__()
        self.reliability = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, 1))
        self.ridge = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, 1))
        for network in (self.reliability, self.ridge):
            nn.init.zeros_(network[-1].weight)
            nn.init.zeros_(network[-1].bias)

    def forward(self, profiles, bulk):
        profiles_unit = profiles / profiles.norm(dim=1, keepdim=True).clamp_min(1e-6)
        scale = profiles.mean().clamp_min(1e-6)
        features = torch.stack((
            (profiles.mean(dim=0) / scale).log1p(),
            (profiles.amax(dim=0) / scale).log1p(),
            profiles_unit.amax(dim=0) / profiles_unit.sum(dim=0).clamp_min(1e-6),
        ), dim=1)
        sqrt_weights = (0.75 * self.reliability(features).squeeze(-1).tanh()).exp()
        weighted_profiles = profiles * sqrt_weights
        weighted_bulk = bulk * sqrt_weights
        length = weighted_profiles.norm(dim=1).clamp_min(1e-6)
        unit = weighted_profiles / length[:, None]
        gram = unit @ unit.T
        identity = torch.eye(len(profiles), device=gram.device, dtype=gram.dtype)
        overlap = (gram - identity).abs()
        ridge_features = torch.stack((overlap.mean(), overlap.amax(), length.log().std(unbiased=False)))
        ridge = 2e-4 * (4 * self.ridge(ridge_features).squeeze().tanh()).exp() + 2e-6
        # Columns give the common feature map of the weighted genes. Applying it to
        # both inputs preserves B' = P @ E' for a noiseless linear mixture.
        factor = torch.linalg.cholesky(gram + ridge * identity)
        dual = torch.cholesky_solve(unit, factor).T / length
        return weighted_profiles @ dual, weighted_bulk @ dual


class RawSpectrumCoordinates(nn.Module):
    """Use direct, scale-normalized spectral dot products without orthogonalization."""

    def forward(self, profiles, bulk):
        dual = profiles.T / profiles.square().sum(dim=1).clamp_min(1e-6)
        return profiles @ dual, bulk @ dual


class DeconvolutionTransformer(nn.Module):
    """Use K NMF-ordered spectra and 100 bulk rows per sample."""

    def __init__(self, *, encoder_layers=1, bulk_attention=True, metric_width=32,
                 proportion_normalization="simplex"):
        super().__init__()
        if encoder_layers < 1:
            raise ValueError("Encoder layers must be positive.")
        if proportion_normalization not in PROPORTION_NORMALIZERS:
            raise ValueError(f"Unknown proportion normalization: {proportion_normalization}")
        self.proportion_normalization = proportion_normalization
        self.encoder = nn.ModuleList(ResidualAttention(GENES) for _ in range(encoder_layers))
        self.orthogonalizer = SpectrumProjection(metric_width)
        self.cross_query = nn.Parameter(torch.eye(MAX_COMPONENTS))
        self.cross_key = nn.Parameter(torch.eye(MAX_COMPONENTS))
        self.bulk_attention = ResidualAttention(GENES) if bulk_attention else None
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

    def normalize_proportions(self, scores):
        return PROPORTION_NORMALIZERS[self.proportion_normalization](scores)

    def forward(self, profiles, references, pairs, bulk, *, shuffle_components=True, generator=None):
        """Shuffle stage-two training components and return input-aligned outputs."""
        k = len(profiles)
        if profiles.shape != (k, GENES) or not 1 <= k <= MAX_COMPONENTS:
            raise ValueError("Expected one to fourteen NMF spectra on 800 aligned genes.")
        if bulk.shape != (BULKS, GENES) or pairs.shape != (k, len(references)):
            raise ValueError("Expected 100 bulk rows and one pairing row per NMF spectrum.")
        restore_order = None
        if self.training and self.stage == 2 and shuffle_components and k > 1:
            order = torch.randperm(k, device=profiles.device, generator=generator)
            profiles = profiles.index_select(0, order)
            pairs = pairs.index_select(0, order)
            restore_order = order.argsort()

        refined = self.encode(profiles, references, pairs)
        if self.bulk_attention is not None and self.stage == 2:
            bulk = self.bulk_attention(bulk, bulk)
        projected_profiles, projected_bulk = self.orthogonalizer(refined, bulk)
        identity = torch.eye(k, device=profiles.device, dtype=profiles.dtype)
        orthogonal_error = (projected_profiles @ projected_profiles.T - identity).square().mean()
        if self.stage == 1:
            scores = projected_bulk @ projected_profiles.T
        else:
            query = linear(projected_bulk, self.cross_query[:k, :k])
            key = linear(projected_profiles, self.cross_key[:k, :k])
            scores = query @ key.T

        proportions = self.normalize_proportions(scores)
        if restore_order is not None:
            refined = refined.index_select(0, restore_order)
            scores = scores.index_select(1, restore_order)
            proportions = proportions.index_select(1, restore_order)
            # Both rows and projected coordinates are indexed by the components.
            projected_profiles = projected_profiles.index_select(0, restore_order).index_select(1, restore_order)
            projected_bulk = projected_bulk.index_select(1, restore_order)
        return Output(refined, proportions, scores, projected_profiles, projected_bulk, orthogonal_error)


def load_base_model(checkpoint_path=BASE_CHECKPOINT, *, device="cpu"):
    """Load stage-two baseline weights in evaluation mode."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if (checkpoint["architecture"] != ARCHITECTURE or checkpoint["config"] != BASE_CONFIG
            or checkpoint["stage"] != 2 or checkpoint["expression_weight"] != EXPRESSION_WEIGHT):
        raise ValueError("Checkpoint must match the one-layer baseline with bulk attention and lambda 0.01.")
    model = DeconvolutionTransformer(**BASE_CONFIG).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.set_stage(2)
    return model.eval()
