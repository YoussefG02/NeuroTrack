"""
NeuroTrack BaseBackbone — OSTrack-style joint template+search ViT backbone,
with an *optional* Similarity-Guided Layer-Adaptive (SGLA) path.

Default behaviour (``use_sgla=False``): clean OSTrack layout — all 12
transformer blocks run sequentially on the concatenated template+search
token stream. Matches the code that produced our 0.7355 Kaggle baseline.

SGLA behaviour (``use_sgla=True``): runs the first ``start_layer`` blocks
normally, then uses a small MLP on the CLS token to score the remaining
blocks and only executes the top-k of them. The CosSim auxiliary tensor is
returned so the training actor can apply the Similarity-Guided loss.

Positional-embedding handling and the patch-embed re-interpolation logic in
``finetune_track`` are OSTrack-derived (MIT, Copyright (c) 2022 Botao Ye).
The SGLA mechanism is adapted from SGLATrack (MIT, Copyright (c) 2025
GXNU-ZhongLab), enabled only when the config flag is set.
"""
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import to_2tuple, trunc_normal_

from lib.models.layers.patch_embed import PatchEmbed
from lib.models.neurotrack.utils import combine_tokens, recover_tokens


# SGLA constants (same values as SGLATrack's published config)
_SGLA_START_LAYER = 5           # run blocks 0..start_layer normally
_SGLA_ENABLED_LAYER_NUM = 1     # keep top-k of remaining blocks after start
_SGLA_MLP_HIDDEN = 160


class ThreeLayerMLP(nn.Module):
    """Layer-selection MLP from SGLATrack: takes the CLS-token feature and
    emits a probability per post-``start_layer`` transformer block."""

    def __init__(self, input_dim=320, output_dim=6, hidden_dim=_SGLA_MLP_HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc2(self.relu(self.fc1(x))))


class BaseBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        # original ViT defaults (overridden by subclasses)
        self.pos_embed = None
        self.img_size = [224, 224]
        self.patch_size = 16
        self.embed_dim = 384

        self.cat_mode = 'direct'

        self.pos_embed_z = None
        self.pos_embed_x = None

        self.template_segment_pos_embed = None
        self.search_segment_pos_embed = None

        self.return_inter = False
        self.return_stage = [2, 5, 8, 11]

        self.add_cls_token = False
        self.add_sep_seg = False

        # SGLA: default OFF. ``finetune_track`` reads cfg.MODEL.USE_SGLA and
        # flips this on + allocates self.MLP if requested.
        self.use_sgla = False
        self.MLP = None

    def finetune_track(self, cfg, patch_start_index=1):
        """Re-interpolate patch embedding and positional embeddings for the
        tracking template/search resolutions. Adapted directly from OSTrack.
        Also allocates the SGLA MLP if the config requests it.
        """
        search_size = to_2tuple(cfg.DATA.SEARCH.SIZE)
        template_size = to_2tuple(cfg.DATA.TEMPLATE.SIZE)
        new_patch_size = cfg.MODEL.BACKBONE.STRIDE

        self.cat_mode = cfg.MODEL.BACKBONE.CAT_MODE
        self.return_inter = cfg.MODEL.RETURN_INTER
        self.return_stage = cfg.MODEL.RETURN_STAGES
        self.add_sep_seg = cfg.MODEL.BACKBONE.SEP_SEG

        # resize patch embedding kernel to the tracking stride
        print('Timm patch embedding is reload!')
        old_patch_embed = {}
        for name, param in self.patch_embed.named_parameters():
            if 'weight' in name:
                param = nn.functional.interpolate(
                    param, size=(new_patch_size, new_patch_size),
                    mode='bicubic', align_corners=False)
                param = nn.Parameter(param)
            old_patch_embed[name] = param
        self.patch_embed = PatchEmbed(
            img_size=self.img_size, patch_size=new_patch_size, in_chans=3,
            embed_dim=self.embed_dim)
        self.patch_embed.proj.bias = old_patch_embed['proj.bias']
        self.patch_embed.proj.weight = old_patch_embed['proj.weight']

        # interpolate positional embeddings for template and search regions
        patch_pos_embed = self.pos_embed[:, patch_start_index:, :]
        patch_pos_embed = patch_pos_embed.transpose(1, 2)
        B, E, Q = patch_pos_embed.shape
        P_H, P_W = self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size
        patch_pos_embed = patch_pos_embed.view(B, E, P_H, P_W)

        # search region
        H, W = search_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        search_patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed, size=(new_P_H, new_P_W), mode='bicubic',
            align_corners=False)
        search_patch_pos_embed = search_patch_pos_embed.flatten(2).transpose(1, 2)

        # template region
        H, W = template_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        template_patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed, size=(new_P_H, new_P_W), mode='bicubic',
            align_corners=False)
        template_patch_pos_embed = template_patch_pos_embed.flatten(2).transpose(1, 2)

        self.pos_embed_z = nn.Parameter(template_patch_pos_embed)
        self.pos_embed_x = nn.Parameter(search_patch_pos_embed)

        if self.add_cls_token and patch_start_index > 0:
            cls_pos_embed = self.pos_embed[:, 0:1, :]
            self.cls_pos_embed = nn.Parameter(cls_pos_embed)

        if self.add_sep_seg:
            self.template_segment_pos_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.template_segment_pos_embed = trunc_normal_(self.template_segment_pos_embed, std=.02)
            self.search_segment_pos_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.search_segment_pos_embed = trunc_normal_(self.search_segment_pos_embed, std=.02)

        if self.return_inter:
            for i_layer in self.return_stage:
                if i_layer != 11:
                    norm_layer = partial(nn.LayerNorm, eps=1e-6)
                    layer = norm_layer(self.embed_dim)
                    layer_name = f'norm{i_layer}'
                    self.add_module(layer_name, layer)

        # SGLA: read flag from config (default False). If on, allocate the
        # layer-selection MLP. input_dim = 320 matches SGLATrack's default
        # token-pooling. output_dim = depth - 1 - start_layer (6 for depth=12,
        # start_layer=5).
        self.use_sgla = bool(getattr(cfg.MODEL, 'USE_SGLA', False))
        if self.use_sgla:
            depth = len(self.blocks)
            output_dim = depth - 1 - _SGLA_START_LAYER
            if output_dim < 1:
                raise ValueError(
                    f"SGLA requires depth > 1+start_layer; "
                    f"got depth={depth}, start_layer={_SGLA_START_LAYER}")
            self.MLP = ThreeLayerMLP(input_dim=320, output_dim=output_dim,
                                     hidden_dim=_SGLA_MLP_HIDDEN)
            print(f'[NeuroTrack-SGLA] MLP layer-selector active '
                  f'(start_layer={_SGLA_START_LAYER}, keep={_SGLA_ENABLED_LAYER_NUM})')

    # -----------------------------------------------------------------
    # Forward paths
    # -----------------------------------------------------------------

    def _forward_full(self, z, x):
        """OSTrack-style full forward: run every block."""
        z = self.patch_embed(z)
        x = self.patch_embed(x)
        z = z + self.pos_embed_z
        x = x + self.pos_embed_x

        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]

        x = combine_tokens(z, x, mode=self.cat_mode)
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = recover_tokens(x, lens_z, lens_x, mode=self.cat_mode)
        return self.norm(x), {"attn": None}

    def _forward_sgla_train(self, z, x):
        """SGLA training-time forward. Runs first ``start_layer`` blocks,
        uses the MLP on the CLS-token slice to score the rest, runs the
        top-k selected blocks, and computes cosine-similarity targets for
        the pro-loss over ALL remaining blocks (under torch.no_grad)."""
        B = x.shape[0]
        start_layer = _SGLA_START_LAYER
        enabled = _SGLA_ENABLED_LAYER_NUM

        z = self.patch_embed(z)
        x = self.patch_embed(x)
        z = z + self.pos_embed_z
        x = x + self.pos_embed_x
        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]
        x = combine_tokens(z, x, mode=self.cat_mode)
        x = self.pos_drop(x)

        mid = None
        pro = None
        sorted_topk_indices = None
        for i, blk in enumerate(self.blocks):
            if i < start_layer:
                x = blk(x)
            elif i == start_layer:
                x = blk(x)
                mid = x.detach()
                # CLS-token slice used by SGLATrack: x[:, :, 0] is per-token
                # first-feature across all tokens (shape [B, N]). N == 320 in
                # the published config (template + search token count).
                pro = self.MLP(x[:, :, 0].clone())
                _, topk_indices = torch.topk(pro, enabled, dim=1)
                sorted_topk_indices = torch.sort(topk_indices, dim=1).values + start_layer + 1
            else:
                idx = torch.where(sorted_topk_indices[:, :] == i)[0]
                if len(idx) > 0:
                    x[idx] = blk(x[idx])

        # Cosine-similarity targets for the pro-loss (computed on the
        # pre-selection ``mid`` features, no gradient through this branch).
        with torch.no_grad():
            depth = len(self.blocks)
            cos_tensor = torch.ones(
                B, depth - 1 - start_layer, device=x.device)
            for i, blk in enumerate(self.blocks):
                if i > start_layer:
                    temp = blk(mid)
                    cos = F.cosine_similarity(mid, temp)
                    cos_tensor[:, i - (start_layer + 1)] = cos.mean(dim=1)

        x = recover_tokens(x, lens_z, lens_x, mode=self.cat_mode)
        aux_dict = {"attn": None, "cos_tensor": cos_tensor.detach(), "pro": pro}
        return self.norm(x), aux_dict

    def _forward_sgla_test(self, z, x):
        """SGLA inference forward: same layer-selection but early-exit
        after the first selected block. Matches SGLATrack's test path."""
        start_layer = _SGLA_START_LAYER
        enabled = _SGLA_ENABLED_LAYER_NUM

        z = self.patch_embed(z)
        x = self.patch_embed(x)
        z = z + self.pos_embed_z
        x = x + self.pos_embed_x
        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]
        x = combine_tokens(z, x, mode=self.cat_mode)
        x = self.pos_drop(x)

        sorted_topk_indices = None
        for i, blk in enumerate(self.blocks):
            if i < start_layer:
                x = blk(x)
            elif i == start_layer:
                x = blk(x)
                pro = self.MLP(x[:, :, 0].clone())
                _, topk_indices = torch.topk(pro, enabled, dim=1)
                sorted_topk_indices = torch.sort(topk_indices, dim=1).values + start_layer + 1
            else:
                idx = torch.where(sorted_topk_indices[:, :] == i)[0]
                if len(idx) > 0:
                    x[idx] = blk(x[idx])
                    break
        x = recover_tokens(x, lens_z, lens_x, mode=self.cat_mode)
        return self.norm(x), {"attn": None}

    def forward(self, z, x, ce_template_mask=None, ce_keep_rate=None,
                return_last_attn=False, **kwargs):
        """Dispatch to the correct forward path based on training mode +
        SGLA flag. ``ce_*`` kwargs are accepted for call-site compatibility
        but not used."""
        if self.use_sgla:
            if self.training:
                return self._forward_sgla_train(z, x)
            else:
                return self._forward_sgla_test(z, x)
        return self._forward_full(z, x)

    # Alias for call-sites (e.g. older trackers) that invoke forward_test.
    def forward_test(self, z, x, **kwargs):
        if self.use_sgla:
            return self._forward_sgla_test(z, x)
        return self._forward_full(z, x)
