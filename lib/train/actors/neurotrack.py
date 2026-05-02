from . import BaseActor
from lib.utils.misc import NestedTensor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
import torch.nn.functional as F
import numpy as np
from lib.utils.merge import merge_template_search
from ...utils.heapmap_utils import generate_heatmap
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate
from lib.train.data.cox_process_mask import generate_cox_mask, apply_cox_mask
from lib.train.data.motion_blur import apply_motion_blur


class NeuroTrackActor(BaseActor):
    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize
        self.cfg = cfg

        # Robustness hyperparameters. Defaults match the ep17 recipe; any can
        # be overridden from the cfg (TRAIN.ROBUSTNESS_* keys) for ablations.
        def _tcfg(k, default):
            return getattr(cfg.TRAIN, k, default) if cfg is not None else default

        self.robustness_weight = _tcfg('ROBUSTNESS_WEIGHT', 0.5)
        # Probability of applying ANY corruption this step (vs clean-only).
        # Original recipe: 1.0 (always apply one of the two). Keep at 1.0 by
        # default; the 0.5 Cox/blur coin-flip was already inside the branch.
        self.robustness_prob = _tcfg('ROBUSTNESS_PROB', 1.0)
        # Cox-process mask intensity knobs
        self.cox_max_mask_ratio = _tcfg('COX_MAX_MASK_RATIO', 0.4)
        self.cox_sigma_max = _tcfg('COX_SIGMA_MAX', 48)
        # Motion-blur kernel knobs
        self.blur_kernel_max = _tcfg('BLUR_KERNEL_MAX', 15)

    def __call__(self, data):
        out_dict = self.forward_pass(data)
        loss, status = self.compute_losses(out_dict, data)
        return loss, status

    def forward_pass(self, data):
        assert len(data['template_images']) == 1
        assert len(data['search_images']) == 1

        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:])
            template_list.append(template_img_i)

        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])

        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                            data['template_anno'][0])
            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                                total_epochs=ce_start_epoch + ce_warm_epoch,
                                                ITERS_PER_EPOCH=1,
                                                base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])

        if len(template_list) == 1:
            template_list = template_list[0]

        # === Main forward pass (clean template) ===
        out_dict = self.net(template=template_list,
                            search=search_img,
                            ce_template_mask=box_mask_z,
                            ce_keep_rate=ce_keep_rate,
                            return_last_attn=False)

        # === Robustness forward pass (corrupted template) ===
        # Randomly apply either Cox masking OR motion blur (50/50)
        try:
            template_clean = template_list if isinstance(template_list, torch.Tensor) else template_list[0]
            B, C, H, W = template_clean.shape

            if np.random.random() < 0.5:
                # Cox process masking (simulates occlusion). Intensity read
                # from config so we can sweep stronger augmentation variants.
                mask = generate_cox_mask(
                    H, W, num_centers=1,
                    sigma_range=(16, self.cox_sigma_max),
                    max_mask_ratio=self.cox_max_mask_ratio,
                )
                template_corrupted = apply_cox_mask(template_clean, mask)
            else:
                # Motion blur (simulates fast drone movement). Upper bound of
                # the kernel-size range is config-driven.
                template_corrupted = apply_motion_blur(
                    template_clean,
                    kernel_size_range=(5, self.blur_kernel_max),
                )

            # Forward pass with corrupted template
            out_corrupted = self.net(template=template_corrupted,
                                     search=search_img,
                                     ce_template_mask=box_mask_z,
                                     ce_keep_rate=ce_keep_rate,
                                     return_last_attn=False)

            # Extract backbone features (search region tokens) from both passes
            clean_feat = out_dict['backbone_feat']
            corrupted_feat = out_corrupted['backbone_feat']

            if isinstance(clean_feat, list):
                clean_feat = clean_feat[-1]
            if isinstance(corrupted_feat, list):
                corrupted_feat = corrupted_feat[-1]

            # MSE loss between clean and corrupted features (detach clean = target)
            robustness_loss = F.mse_loss(corrupted_feat, clean_feat.detach())
            out_dict['robustness_loss'] = robustness_loss
        except Exception as e:
            # If robustness pass fails for any reason, skip it
            out_dict['robustness_loss'] = torch.tensor(0.0, device=search_img.device)

        return out_dict

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        gt_bbox = gt_dict['search_anno'][-1]
        gt_gaussian_maps = generate_heatmap(gt_dict['search_anno'], self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)

        pred_boxes = pred_dict['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0, max=1.0)

        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)
        except:
            giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()

        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)

        if 'score_map' in pred_dict:
            location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)

        # Layer-adaptive loss
        if 'cos_tensor' in pred_dict and 'pro' in pred_dict:
            cos_tensor = pred_dict['cos_tensor']
            indices = torch.argmax(cos_tensor, dim=1)
            pro_target = torch.zeros_like(cos_tensor)
            pro_target.scatter_(1, indices.unsqueeze(1), 1)
            pro = pred_dict['pro']
            pro_loss = self.objective['l1'](pro, pro_target)
        else:
            pro_loss = torch.tensor(0.0, device=l1_loss.device)

        # Robustness loss (Cox masking / motion blur invariance)
        robustness_loss = pred_dict.get('robustness_loss', torch.tensor(0.0, device=l1_loss.device))

        loss = (self.loss_weight['giou'] * giou_loss
                + self.loss_weight['l1'] * l1_loss
                + self.loss_weight['focal'] * location_loss
                + 0.2 * pro_loss
                + self.robustness_weight * robustness_loss)

        if return_status:
            mean_iou = iou.detach().mean()
            status = {"Loss/total": loss.item(),
                      "Loss/giou": giou_loss.item(),
                      "Loss/l1": l1_loss.item(),
                      "Loss/location": location_loss.item(),
                      "pro_loss": pro_loss.item(),
                      "robust_loss": robustness_loss.item(),
                      "IoU": mean_iou.item()}
            return loss, status
        else:
            return loss
