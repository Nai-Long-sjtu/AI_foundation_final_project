"""Final encoders with 2+14 identity bits and unrestricted attention."""

import torch
from torch.nn.functional import linear, one_hot

from final_code.deconvolution.score_architectures import ARCHITECTURES
from .encoder_bulk.model import EncoderBulkModel
from .model_variants import CellModel, base


CODE_SCALE = 0.25
BULK_COUNT = 10
NORMALIZATION = "clip_normalize"
TAIL_CONFIG = dict(type_bits=2, component_bits=base.MAX_COMPONENTS,
                   code_scale=CODE_SCALE, attention_bias=False, reference_tokens="matched")


def profile_reference_tokens(profiles, references, pairs):
    k = len(profiles)
    rows, columns = pairs.nonzero(as_tuple=True)
    identity = one_hot(torch.arange(k, device=profiles.device), base.MAX_COMPONENTS).to(profiles)
    profile_kind = profiles.new_tensor((1, 0)).expand(k, -1)
    reference_kind = profiles.new_tensor((0, 1)).expand(len(rows), -1)
    profile_tokens = torch.cat((profiles, profile_kind, identity), dim=1)
    reference_tokens = torch.cat((references[columns], reference_kind, identity[rows]), dim=1)
    return torch.cat((profile_tokens, reference_tokens), dim=0), identity


def encoded_update(profiles, tokens, attention):
    spectra = tokens[:, :base.GENES]
    normalized = torch.cat((spectra / spectra.norm(dim=1, keepdim=True).clamp_min(1e-6),
                            tokens[:, base.GENES:] * CODE_SCALE), dim=1)
    queries = linear(normalized[:len(profiles)], attention.query)
    scores = 4 * ((queries @ attention.key) @ normalized.T)
    update = linear(scores.softmax(dim=-1) @ tokens, attention.value[:base.GENES])
    return (profiles + update).clamp_min(0)


class TailEncodingModel(base.DeconvolutionTransformer):
    def __init__(self, *, encoder_layers=1, bulk_attention=False, proportion_normalization=NORMALIZATION):
        super().__init__(encoder_layers=encoder_layers, bulk_attention=bulk_attention,
                         proportion_normalization=proportion_normalization)
        self.encoder = torch.nn.ModuleList(
            base.ResidualAttention(base.GENES + 2 + base.MAX_COMPONENTS)
            for _ in range(encoder_layers))
        self.set_stage(2)

    def encode(self, profiles, references, pairs):
        if self.stage == 1:
            return profiles
        refined = profiles
        for attention in self.encoder:
            tokens, _ = profile_reference_tokens(refined, references, pairs)
            refined = encoded_update(refined, tokens, attention)
        return refined


class TailCellEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = base.ResidualAttention(base.GENES + 2 + base.MAX_COMPONENTS)

    def forward(self, profiles, references, pairs, cells, valid):
        tokens, identity = profile_reference_tokens(profiles, references, pairs)
        reference_ids = (pairs.T.to(profiles) @ identity).clamp_max(1)
        cell_kind = profiles.new_tensor((1, 1)).expand(len(references), -1)
        cell_codes = torch.cat((cell_kind, reference_ids), dim=1)
        cell_codes = cell_codes.repeat_interleave(cells.shape[1], dim=0)
        cell_tokens = torch.cat((cells.flatten(0, 1), cell_codes), dim=1)
        tokens = torch.cat((tokens, cell_tokens[valid.flatten()]), dim=0)
        return encoded_update(profiles, tokens, self.attention)


class TailBulkModel(EncoderBulkModel):
    def encode_with_bulk(self, profiles, references, pairs, bulk):
        tokens, _ = profile_reference_tokens(profiles, references, pairs)
        bulk_tokens = torch.cat((bulk, bulk.new_zeros((len(bulk), 2 + base.MAX_COMPONENTS))), dim=1)
        return encoded_update(profiles, torch.cat((tokens, bulk_tokens), dim=0), self.encoder[0])


def build_tail_model(name, *, proportion_normalization=NORMALIZATION):
    if name in ARCHITECTURES:
        layers, bulk_attention = ARCHITECTURES[name]
        return TailEncodingModel(encoder_layers=layers, bulk_attention=bulk_attention,
                                 proportion_normalization=proportion_normalization)
    if name == "bulk":
        return TailBulkModel(BULK_COUNT, proportion_normalization=proportion_normalization)
    if name == "single-cell":
        model = CellModel(**base.BASE_CONFIG, proportion_normalization=proportion_normalization)
        model.encoder[0] = TailCellEncoder()
        model.set_stage(2)
        return model
    model = TailEncodingModel(proportion_normalization=proportion_normalization)
    if name == "no_orthogonal_projection":
        model.orthogonalizer = base.RawSpectrumCoordinates()
    elif name == "stage1":
        model.set_stage(1)
    else:
        raise ValueError(f"Unknown final model {name}")
    return model
