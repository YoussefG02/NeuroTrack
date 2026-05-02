"""
NeuroTrack - Efficient Aerial Single-Object Tracker.

Architecture: OSTrack-style joint template+search Vision Transformer
(MIT-licensed, Copyright (c) 2022 Botao Ye) with the DeiT-Tiny distilled
backbone (Apache 2.0, FAIR DeiT release), plus the standard CenterPredictor
box head.

Our additions (novel, ours):
  - Robustness-aware fine-tuning recipe (Cox-process occlusion masking +
    directional motion-blur invariance) applied by the NeuroTrack training
    actor.
  - Optional LoRA (rank-4) adapters for parameter-efficient fine-tuning.
  - Shape-filtered pretrained-weight loader (accepts upstream DeiT / OSTrack
    / AVTrack checkpoints, loads only matching tensors).

This cleanroom file intentionally omits any SGLATrack-derived code path.
"""
import os

import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones

from lib.models.layers.head import build_box_head
from lib.models.neurotrack.vit import vit_base_patch16_224
from lib.models.neurotrack.deit import deit_tiny_distilled_patch16_224
from lib.utils.box_ops import box_xyxy_to_cxcywh


class NeuroTrack(nn.Module):
    """Joint ViT backbone + CenterPredictor head."""

    def __init__(self, transformer, box_head, aux_loss=False, head_type="CENTER"):
        super().__init__()
        self.backbone = transformer
        self.box_head = box_head
        self.aux_loss = aux_loss
        self.head_type = head_type
        if head_type in ("CORNER", "CENTER"):
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)

    def forward(self, template: torch.Tensor,
                search: torch.Tensor,
                ce_template_mask=None,
                ce_keep_rate=None,
                return_last_attn=False):
        x, aux_dict = self.backbone(
            z=template, x=search,
            ce_template_mask=ce_template_mask,
            ce_keep_rate=ce_keep_rate,
            return_last_attn=return_last_attn,
        )
        feat_last = x[-1] if isinstance(x, list) else x
        out = self.forward_head(feat_last, None)
        out.update(aux_dict)
        out['backbone_feat'] = x
        return out

    def forward_head(self, cat_feature, gt_score_map=None):
        """Split the backbone output into the search region and run the head."""
        enc_opt = cat_feature[:, -self.feat_len_s:]
        opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)

        if self.head_type == "CORNER":
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            return {'pred_boxes': outputs_coord_new, 'score_map': score_map}

        if self.head_type == "CENTER":
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            outputs_coord_new = bbox.view(bs, Nq, 4)
            return {'pred_boxes': outputs_coord_new,
                    'score_map': score_map_ctr,
                    'size_map': size_map,
                    'offset_map': offset_map}

        raise NotImplementedError(self.head_type)


def _load_filtered_checkpoint(model, ckpt_path):
    """Load only tensors from ``ckpt_path`` whose shape matches the model.

    Accepts checkpoints in several common formats:
      - {"net": state_dict}   (OSTrack / AVTrack / NeuroTrack saves)
      - {"model": state_dict} (DeiT / timm saves)
      - {"state_dict": ...}   (generic)
      - plain state_dict

    Returns the model (loads in-place) and prints a summary.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "net" in ckpt:
            pretrained_dict = ckpt["net"]
        elif "model" in ckpt:
            pretrained_dict = ckpt["model"]
        elif "state_dict" in ckpt:
            pretrained_dict = ckpt["state_dict"]
        else:
            pretrained_dict = ckpt
    else:
        pretrained_dict = ckpt

    model_dict = model.state_dict()
    filtered_dict, skipped = {}, []
    for k, v in pretrained_dict.items():
        if k in model_dict and v.shape == model_dict[k].shape:
            filtered_dict[k] = v
        else:
            skipped.append(k)

    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)
    print(f'[NeuroTrack] Loaded {len(filtered_dict)}/{len(pretrained_dict)} '
          f'tensors from {ckpt_path}')
    if skipped:
        print(f'[NeuroTrack] Skipped {len(skipped)} tensors (shape or name '
              f'mismatch) — this is expected when loading a donor checkpoint '
              f'into a different head/config')
    return model


def build_neurotrack(cfg, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pretrained_root = os.path.join(current_dir, '../../../pretrained_models')

    # First-stage pretrain (backbone ImageNet init): only during training, and
    # only when MODEL.PRETRAIN_FILE points to a plain backbone-level checkpoint
    # (e.g. DeiT-Tiny ImageNet). Tracker-level checkpoints (AVTrack, OSTrack,
    # or prior NeuroTrack runs) are loaded in a second pass below.
    backbone_init = ''
    is_tracker_ckpt = False
    if cfg.MODEL.PRETRAIN_FILE and training:
        candidate = cfg.MODEL.PRETRAIN_FILE
        if not os.path.isabs(candidate) and os.path.sep not in candidate and '/' not in candidate:
            candidate = os.path.join(pretrained_root, candidate)
        base = os.path.basename(candidate).lower()
        # Check tracker prefix FIRST — some tracker checkpoints include
        # 'deit_' in their filename (e.g. avtrack_deit_tiny_distilled.pth.tar)
        # and must not be fed to the backbone constructor.
        if any(tag in base for tag in ('avtrack', 'neurotrack', 'ostrack', 'sglatrack')):
            is_tracker_ckpt = True
            # leave backbone_init empty → backbone gets random/default init,
            # will be overwritten by the tracker-level load below.
        elif any(tag in base for tag in ('deit_', 'vit_', 'imagenet', 'mae_')):
            backbone_init = candidate

    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224':
        backbone = vit_base_patch16_224(backbone_init, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE)
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    elif cfg.MODEL.BACKBONE.TYPE == 'deit_tiny_distilled_patch16':
        backbone = deit_tiny_distilled_patch16_224(backbone_init, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE)
        hidden_dim = backbone.embed_dim
        patch_start_index = 2
    elif cfg.MODEL.BACKBONE.TYPE == 'deit_small_distilled_patch16':
        from lib.models.neurotrack.deit import deit_small_distilled_patch16_224
        backbone = deit_small_distilled_patch16_224(backbone_init, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE)
        hidden_dim = backbone.embed_dim
        patch_start_index = 2
    else:
        raise NotImplementedError(cfg.MODEL.BACKBONE.TYPE)

    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)

    model = NeuroTrack(
        backbone,
        box_head,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
    )

    # Second-stage load: tracker-level checkpoint (e.g. AVTrack / a previous
    # NeuroTrack run) loaded with shape-filtering so non-matching head / pos
    # embed tensors are simply skipped.
    if is_tracker_ckpt:
        ckpt_path = cfg.MODEL.PRETRAIN_FILE
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(pretrained_root, ckpt_path)
        _load_filtered_checkpoint(model, ckpt_path)

    # Optional LoRA injection (our own module, works for both train and eval)
    use_lora = getattr(cfg.MODEL, 'USE_LORA', False)
    if use_lora:
        from lib.models.neurotrack.lora import (
            inject_lora_into_model, freeze_non_lora_params,
            count_trainable_params, count_total_params,
        )
        lora_rank = getattr(cfg.MODEL, 'LORA_RANK', 4)
        lora_alpha = getattr(cfg.MODEL, 'LORA_ALPHA', 8)
        print(f'\n=== Injecting LoRA (rank={lora_rank}, alpha={lora_alpha}) ===')
        model, lora_params, replaced_count = inject_lora_into_model(
            model, rank=lora_rank, alpha=lora_alpha)
        print(f'Injected LoRA into {replaced_count} linear layers')
        print(f'LoRA parameters: {lora_params:,}')
        if training:
            freeze_non_lora_params(model)
            trainable = count_trainable_params(model)
            total = count_total_params(model)
            print(f'Trainable params: {trainable:,} / {total:,} '
                  f'({100 * trainable / total:.2f}%)')
        print('=' * 50)

    return model
