"""
NeuroTrack Inference Tracker
Includes post-processing enhancements for aerial tracking:
1. Temporal bounding box smoothing (EMA over position)
2. Confidence-based adaptive search region expansion (re-detection)
3. Adaptive Hann window modulation based on confidence
"""
import math
import collections

from lib.models.neurotrack import build_neurotrack
from lib.test.tracker.basetracker import BaseTracker
import torch

from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
import cv2
import os

from lib.test.tracker.data_utils import Preprocessor
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond


class neurotrack(BaseTracker):
    def __init__(self, params, dataset_name):
        super(neurotrack, self).__init__(params)
        network = build_neurotrack(params.cfg, training=False)
        network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu', weights_only=False)['net'],
            strict=True
        )
        self.cfg = params.cfg
        # Device-aware: GPU if present, else CPU (the eval environment is not
        # guaranteed to have CUDA, e.g. a non-Jetson box). A hardcoded .cuda()
        # would crash load_model and DQ the run on a CPU-only host.
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.network = network.to(self.device)
        self.network.eval()
        self.preprocessor = Preprocessor()
        self.state = None

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        # Base Hann window for motion constraint
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).to(self.device)

        # Debug settings
        self.debug = params.debug
        self.use_visdom = params.debug
        self.frame_id = 0
        if self.debug:
            if not self.use_visdom:
                self.save_dir = "debug"
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)
            else:
                self._init_visdom(None, 1)

        self.save_all_boxes = params.save_all_boxes
        self.z_dict1 = {}

        # === NeuroTrack post-processing toggles ===
        # Default: all OFF (matches the license-clean baseline submission at
        # Kaggle public LB = 0.7301). Each toggle can be overridden at
        # construction time via ``params`` attributes, which lets
        # ``eval_postproc.py`` sweep configurations without re-reading the
        # config file.
        def _p(name: str, default):
            return getattr(params, name, default)
        self.use_temporal_smoothing = _p('use_temporal_smoothing', False)
        self.use_adaptive_hann      = _p('use_adaptive_hann',      False)
        self.use_redetection        = _p('use_redetection',        False)
        self.use_tta                = _p('use_tta',                False)
        self.use_template_update    = _p('use_template_update',    False)

        # TTA scales (search factor multipliers)
        self.tta_scales = _p('tta_scales', [0.95, 1.0, 1.05])

        # Template update settings
        self.template_update_threshold = _p('template_update_threshold', 0.8)
        self.template_update_interval  = _p('template_update_interval',  20)
        self.last_template_update = 0
        self.z_dict_dynamic = None  # dynamic template, updated during tracking

        # Adaptive Hann window parameters (tunable via params)
        self.hann_min        = _p('hann_min',        0.1)
        self.hann_max        = _p('hann_max',        1.0)
        self.hann_multiplier = _p('hann_multiplier', 3.0)

        # Temporal smoothing state
        self.smoothing_window = _p('smoothing_window', 5)
        self.bbox_history  = collections.deque(maxlen=self.smoothing_window)
        self.score_history = collections.deque(maxlen=self.smoothing_window)

        # Re-detection state
        self.low_confidence_count = 0
        self.confidence_threshold = _p('confidence_threshold', 0.15)
        self.redetection_expansion = _p('redetection_expansion', 1.5)

    def initialize(self, image, info: dict):
        # Forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor,
            output_sz=self.params.template_size
        )
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr, z_amask_arr)
        with torch.no_grad():
            self.z_dict1 = template

        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(
                info['init_bbox'], resize_factor,
                template.tensors.device
            ).squeeze(1)
            self.box_mask_z = generate_mask_cond(self.cfg, 1, template.tensors.device, template_bbox)

        # Save states
        self.state = info['init_bbox']
        self.frame_id = 0

        # Reset post-processing state
        self.bbox_history.clear()
        self.score_history.clear()
        self.low_confidence_count = 0
        self.last_template_update = 0
        self.z_dict_dynamic = None

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # === Adaptive Search Region ===
        if self.use_redetection and self.low_confidence_count >= 3:
            current_search_factor = self.params.search_factor * self.redetection_expansion
        else:
            current_search_factor = self.params.search_factor

        # Choose template: use dynamic template if available and template update is on
        if self.use_template_update and self.z_dict_dynamic is not None:
            current_template = self.z_dict_dynamic.tensors
        else:
            current_template = self.z_dict1.tensors

        if self.use_tta:
            # === Test-Time Augmentation: multi-scale ===
            all_pred_boxes = []
            all_scores = []
            for scale in self.tta_scales:
                sf = current_search_factor * scale
                x_patch_arr_s, resize_factor_s, x_amask_arr_s = sample_target(
                    image, self.state, sf, output_sz=self.params.search_size
                )
                search_s = self.preprocessor.process(x_patch_arr_s, x_amask_arr_s)
                with torch.no_grad():
                    out_s = self.network(
                        template=current_template,
                        search=search_s.tensors,
                        ce_template_mask=self.box_mask_z
                    )
                score_map_s = out_s['score_map']
                response_s = self.output_window * score_map_s
                boxes_s = self.network.box_head.cal_bbox(response_s, out_s['size_map'], out_s['offset_map'])
                boxes_s = boxes_s.view(-1, 4)
                box_s = (boxes_s.mean(dim=0) * self.params.search_size / resize_factor_s).tolist()
                all_pred_boxes.append(box_s)
                all_scores.append(score_map_s.max().item())

            # Weighted average by score
            total_score = sum(all_scores)
            if total_score > 0:
                weights = [s / total_score for s in all_scores]
                pred_box = [sum(w * b[i] for w, b in zip(weights, all_pred_boxes)) for i in range(4)]
            else:
                pred_box = all_pred_boxes[1]  # fallback to scale=1.0
            max_score = max(all_scores)
            resize_factor = 1.0  # already incorporated in per-scale boxes
            # For TTA, pred_box is already in image coordinates relative to state
            # We need to handle map_box_back differently
            raw_state = clip_box(self.map_box_back(pred_box, 1.0), H, W, margin=10)
        else:
            # === Standard single-scale tracking ===
            x_patch_arr, resize_factor, x_amask_arr = sample_target(
                image, self.state, current_search_factor,
                output_sz=self.params.search_size
            )
            search = self.preprocessor.process(x_patch_arr, x_amask_arr)

            with torch.no_grad():
                out_dict = self.network(
                    template=current_template,
                    search=search.tensors,
                    ce_template_mask=self.box_mask_z
                )

            # === Hann Window ===
            # NOTE on max_score semantics: an audit suggested taking max_score
            # from the post-window response (so template-update / smoothing
            # would reflect the chosen target's confidence, not a suppressed
            # edge distractor). We tested this on the 20-seq val subset and
            # it REGRESSED: AUC 0.6732 -> 0.6676, P@20 0.7923 -> 0.7844,
            # NormPrec 0.7416 -> 0.7332. The 0.8 template-update threshold
            # was empirically tuned (in our postproc sweep) against the
            # unwindowed max; switching semantics raises the effective
            # threshold for all frames (windowed max is consistently lower
            # since the Hann window value at any non-center position is < 1)
            # and template updates almost never fire. To adopt the windowed
            # semantics, the threshold would need to be re-swept jointly --
            # we leave that as future work and keep the empirically-validated
            # unwindowed reading here.
            pred_score_map = out_dict['score_map']
            max_score = pred_score_map.max().item()

            if self.use_adaptive_hann:
                hann_weight = min(self.hann_max, max(self.hann_min, max_score * self.hann_multiplier))
                adaptive_window = hann_weight * self.output_window + (1.0 - hann_weight)
                response = adaptive_window * pred_score_map
            else:
                response = self.output_window * pred_score_map

            pred_boxes = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'])
            pred_boxes = pred_boxes.view(-1, 4)
            pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
            raw_state = None  # will be computed below

        # Expose the per-frame max score on the instance so external
        # callers (e.g., the live demo HUD) can read it without changing
        # the track() return signature.
        self.last_score = max_score

        # === Confidence Tracking for Re-detection ===
        if self.use_redetection:
            if max_score < self.confidence_threshold:
                self.low_confidence_count += 1
            else:
                self.low_confidence_count = 0

        # === Bounding Box ===
        if raw_state is None:
            raw_state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        if self.use_temporal_smoothing:
            self.bbox_history.append(raw_state)
            self.score_history.append(max_score)

            if len(self.bbox_history) >= 3 and self.low_confidence_count == 0:
                n = len(self.bbox_history)
                weights_base = [0.05, 0.10, 0.15, 0.25, 0.45][-n:]
                weights = [w * s for w, s in zip(weights_base, self.score_history)]
                total_w = sum(weights)
                if total_w > 0:
                    smoothed_x = sum(w * b[0] for w, b in zip(weights, self.bbox_history)) / total_w
                    smoothed_y = sum(w * b[1] for w, b in zip(weights, self.bbox_history)) / total_w
                    self.state = [smoothed_x, smoothed_y, raw_state[2], raw_state[3]]
                else:
                    self.state = raw_state
            else:
                self.state = raw_state
            self.state = clip_box(self.state, H, W, margin=10)
        else:
            self.state = raw_state

        # === Template Update ===
        if self.use_template_update:
            if (max_score > self.template_update_threshold and
                self.frame_id - self.last_template_update >= self.template_update_interval):
                # Update template with current high-confidence detection
                z_patch_new, _, z_amask_new = sample_target(
                    image, self.state, self.params.template_factor,
                    output_sz=self.params.template_size
                )
                template_new = self.preprocessor.process(z_patch_new, z_amask_new)
                with torch.no_grad():
                    self.z_dict_dynamic = template_new
                self.last_template_update = self.frame_id

        # Debug visualization
        if self.debug:
            if not self.use_visdom:
                x1, y1, w, h = self.state
                image_BGR = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1+w), int(y1+h)),
                             color=(0, 0, 255), thickness=2)
                save_path = os.path.join(self.save_dir, "%04d.jpg" % self.frame_id)
                cv2.imwrite(save_path, image_BGR)

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(
                pred_boxes * self.params.search_size / resize_factor, resize_factor
            )
            all_boxes_save = all_boxes.view(-1).tolist()
            return {"target_bbox": self.state, "all_boxes": all_boxes_save}
        else:
            return {"target_bbox": self.state}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def add_hook(self):
        conv_features, enc_attn_weights, dec_attn_weights = [], [], []
        for i in range(12):
            self.network.backbone.blocks[i].attn.register_forward_hook(
                lambda self, input, output: enc_attn_weights.append(output[1])
            )
        self.enc_attn_weights = enc_attn_weights


def get_tracker_class():
    return neurotrack
