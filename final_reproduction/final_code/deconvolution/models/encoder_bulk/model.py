"""Single-head baseline with a 2+14 encoding for encoder bulk tokens."""

import sys
from pathlib import Path

import torch
from torch.nn.functional import linear, one_hot


from final_code.deconvolution.models.model_variants import base


BULK_COUNTS = (10, 50, 100)
SELECTION_SEED = 42
ARCHITECTURE = "encoder1_decoder0_bulk_2plus14"


class EncoderBulkModel(base.DeconvolutionTransformer):
    """Use a subset in the encoder and all 100 bulk rows in the decoder."""

    def __init__(self, encoder_bulk_count, *, proportion_normalization="simplex"):
        if encoder_bulk_count not in BULK_COUNTS:
            raise ValueError(f"Expected one of these encoder bulk counts: {BULK_COUNTS}.")
        super().__init__(encoder_layers=1, bulk_attention=False,
                         proportion_normalization=proportion_normalization)
        self.encoder_bulk_count = encoder_bulk_count
        self.encoder[0] = base.ResidualAttention(base.GENES + 2 + base.MAX_COMPONENTS)
        generator = torch.Generator().manual_seed(SELECTION_SEED)
        order = torch.randperm(base.BULKS, generator=generator)
        self.register_buffer("evaluation_bulk_rows", order[:encoder_bulk_count].sort().values,
                             persistent=False)
        self.set_stage(2)

    def select_bulk(self, bulk, generator):
        if not self.training:
            return bulk.index_select(0, self.evaluation_bulk_rows)
        order = torch.randperm(base.BULKS, device=bulk.device, generator=generator)
        selected = order[:self.encoder_bulk_count].sort().values
        return bulk.index_select(0, selected)

    def reference_logit_bias(self, pairs, rows):
        return 2.0

    def encode_with_bulk(self, profiles, references, pairs, bulk):
        k = len(profiles)
        rows, columns = pairs.nonzero(as_tuple=True)
        identity = one_hot(torch.arange(k, device=profiles.device), base.MAX_COMPONENTS).to(profiles)
        profile_type = profiles.new_tensor((1, 0)).expand(k, -1)
        reference_type = profiles.new_tensor((0, 1)).expand(len(rows), -1)
        profiles_tokens = torch.cat((profiles, profile_type, identity), dim=1)
        references_tokens = torch.cat((references[columns], reference_type, identity[rows]), dim=1)
        bulk_tokens = torch.cat((bulk, bulk.new_zeros((len(bulk), 2 + base.MAX_COMPONENTS))), dim=1)
        tokens = torch.cat((profiles_tokens, references_tokens, bulk_tokens))

        bias = profiles.new_zeros((k, len(tokens)))
        if len(rows):
            bias[:, k:k + len(rows)] = -torch.inf
            bias[rows, k + torch.arange(len(rows), device=rows.device)] = self.reference_logit_bias(pairs, rows)
        spectra = tokens[:, :base.GENES]
        normalized = torch.cat((spectra / spectra.norm(dim=1, keepdim=True).clamp_min(1e-6),
                                tokens[:, base.GENES:] * 0.25), dim=1)
        attention = self.encoder[0]
        # Put the projections on the shorter side of each matrix multiplication.
        queries = linear(normalized[:k], attention.query)
        scores = 4 * ((queries @ attention.key) @ normalized.T) + bias
        update = linear(scores.softmax(dim=-1) @ tokens, attention.value[:base.GENES])
        return (profiles + update).clamp_min(0)

    def forward(self, profiles, references, pairs, bulk, *, shuffle_components=True, generator=None):
        k = len(profiles)
        if profiles.shape != (k, base.GENES) or not 1 <= k <= base.MAX_COMPONENTS:
            raise ValueError("Expected one to fourteen NMF spectra on 800 aligned genes.")
        if bulk.shape != (base.BULKS, base.GENES) or pairs.shape != (k, len(references)):
            raise ValueError("Expected 100 bulk rows and one pairing row per NMF spectrum.")
        if self.stage == 1:
            return super().forward(profiles, references, pairs, bulk,
                                   shuffle_components=shuffle_components, generator=generator)

        restore_order = None
        if self.training and shuffle_components and k > 1:
            order = torch.randperm(k, device=profiles.device, generator=generator)
            profiles, pairs = profiles[order], pairs[order]
            restore_order = order.argsort()

        refined = self.encode_with_bulk(profiles, references, pairs, self.select_bulk(bulk, generator))
        spectra, mixtures = self.orthogonalizer(refined, bulk)
        query = linear(mixtures, self.cross_query[:k, :k])
        key = linear(spectra, self.cross_key[:k, :k])
        scores = query @ key.T
        proportions = self.normalize_proportions(scores)
        identity = torch.eye(k, device=profiles.device, dtype=profiles.dtype)
        gram_error = (spectra @ spectra.T - identity).square().mean()
        if restore_order is not None:
            refined = refined[restore_order]
            proportions, scores = proportions[:, restore_order], scores[:, restore_order]
            spectra = spectra[restore_order][:, restore_order]
            mixtures = mixtures[:, restore_order]
        return base.Output(refined, proportions, scores, spectra, mixtures, gram_error)


def initialize(encoder_bulk_count, checkpoint=base.INITIAL_CHECKPOINT):
    baseline = base.load_base_model(checkpoint)
    model = EncoderBulkModel(encoder_bulk_count)
    state = {name: weight for name, weight in baseline.state_dict().items()
             if not name.startswith("bulk_attention.")}
    for name in ("query", "key", "value"):
        weight_name = f"encoder.0.{name}"
        expanded = model.state_dict()[weight_name].clone()
        expanded[:base.GENES, :base.GENES].copy_(state[weight_name])
        state[weight_name] = expanded
    model.load_state_dict(state, strict=True)
    return model


def load_model(checkpoint, *, device="cpu"):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved["architecture"] != ARCHITECTURE:
        raise ValueError("Expected a 2+14 encoder bulk checkpoint.")
    model = EncoderBulkModel(saved["encoder_bulk_count"],
                             proportion_normalization=saved.get("proportion_normalization", "simplex")).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval()
