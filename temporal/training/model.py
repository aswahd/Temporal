from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from temporal.sam2.modeling.sam2_base import SAM2Base

if TYPE_CHECKING:
    from temporal.data.batching import EpisodeBatch


class SAM2Train(SAM2Base):
    def __init__(
        self,
        image_encoder,
        memory_attention=None,
        memory_encoder=None,
        forward_backbone_per_frame_for_eval=False,
        freeze_image_encoder=False,
        later_support_prompt_probability=0.5,
        stochastic_prompting_in_eval=False,
        first_frame_prompt_only=False,
        **kwargs,
    ):
        super().__init__(image_encoder, memory_attention, memory_encoder, **kwargs)
        self.later_support_prompt_probability = float(later_support_prompt_probability)
        self.stochastic_prompting_in_eval = bool(stochastic_prompting_in_eval)
        self.first_frame_prompt_only = first_frame_prompt_only
        if not 0 <= self.later_support_prompt_probability <= 1:
            raise ValueError("later_support_prompt_probability must be in [0,1]")
        self.forward_backbone_per_frame_for_eval = forward_backbone_per_frame_for_eval
        self.rng = np.random.default_rng(42)
        if freeze_image_encoder:
            for parameter in self.image_encoder.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        """Switch module mode without changing configured mask-output behavior."""
        super().train(mode)
        return self

    def forward(self, input: EpisodeBatch):
        self._validate_episode(input)
        if self.training or not self.forward_backbone_per_frame_for_eval:
            # precompute image features on all frames before tracking
            backbone_out = self.forward_image(input.flat_img_batch)
        else:
            # defer image feature computation on a frame until it's being tracked
            backbone_out = {"backbone_fpn": None, "vision_pos_enc": None}
        backbone_out = self.prepare_prompt_inputs(backbone_out, input)
        return self.forward_tracking(backbone_out, input)

    @torch.inference_mode()
    def forward_cache(self, input: EpisodeBatch, backbone_out: dict):
        """Predict from assembled support/query outputs of ``forward_image``.

        Inference only. Features must come from the same model and preprocessing,
        including the high-resolution decoder projections in ``forward_image``.
        Each level is (B*T, C_level, H_level, W_level), ordered exactly like
        input.flat_img_batch: all frames of episode 0, then episode 1, etc.
        Supply both backbone_fpn and vision_pos_enc on the execution device,
        with the original encoding dtypes and matching autocast context.
        The caller encodes each new query and assembles it with cached supports.
        Pixels in input.img_batch are unused; masks and object mappings are used.
        No mask prompts or memory states are cached or reused between calls.
        """
        if self.training or self.stochastic_prompting_in_eval:
            raise ValueError("forward_cache requires model.eval()")
        self._validate_episode(input)
        num_images = input.num_frames * input.num_videos
        features = backbone_out["backbone_fpn"]
        positions = backbone_out["vision_pos_enc"]
        if len(features) != len(positions) or len(features) < self.num_feature_levels:
            raise ValueError("cache must contain matching FPN and position encoding levels")
        for feature, position in zip(features, positions):
            # FPN channels can differ from positional channels after projection.
            if (
                feature.ndim != 4
                or position.ndim != 4
                or feature.shape[0] != num_images
                or position.shape[0] != num_images
                or feature.shape[-2:] != position.shape[-2:]
            ):
                raise ValueError("cached levels must be (B*T,C,H,W) with matching batch and spatial sizes")
        # Prompt preparation writes episode-specific entries; keep the cache reusable.
        backbone_out = self.prepare_prompt_inputs(backbone_out.copy(), input)
        return self.forward_tracking(backbone_out, input)

    @staticmethod
    def _validate_episode(input: EpisodeBatch):
        # input.masks: (T, O, H, W)
        # input.metadata.unique_objects_identifier: (T, O, 3) -> (video_id, object_id, frame_id)
        assert input.masks.ndim == 4, f"Expected masks (T,O,H,W), got {input.masks.shape}"
        assert input.metadata.unique_objects_identifier.ndim == 3, (
            f"Expected unique_objects_identifier (T,O,3), got {input.metadata.unique_objects_identifier.shape}"
        )
        num_frames, num_objects = input.masks.shape[:2]
        assert input.metadata.unique_objects_identifier.shape[:2] == (
            num_frames,
            num_objects,
        ), (
            "Metadata/mask shape mismatch: "
            f"masks(T,O)={(num_frames, num_objects)} vs "
            f"metadata={input.metadata.unique_objects_identifier.shape[:2]}"
        )
        # Object slot i must refer to the same (video_id, object_id) across all frames.
        # If this fails, memory/object pointers will mix objects across time.
        object_slots = input.metadata.unique_objects_identifier[..., :2]
        expected_slots = object_slots[0].unsqueeze(0).expand_as(object_slots)
        assert torch.equal(object_slots, expected_slots), (
            "Object slot mapping is not stable across frames. Expected fixed (video_id, object_id) per slot."
        )

    def _prepare_backbone_features_per_frame(self, img_batch, img_ids):
        """Compute the image backbone features on the fly for the given img_ids."""
        # Only forward backbone on unique image ids to avoid repetitive computation
        # (if `img_ids` has only one element, it's already unique so we skip this step).
        if img_ids.numel() > 1:
            unique_img_ids, inv_ids = torch.unique(img_ids, return_inverse=True)
        else:
            unique_img_ids, inv_ids = img_ids, None

        # Compute the image features on those unique image ids
        image = img_batch[unique_img_ids]
        backbone_out = self.forward_image(image)
        (
            _,
            vision_feats,
            vision_pos_embeds,
            feat_sizes,
        ) = self._prepare_backbone_features(backbone_out)
        # Inverse-map image features for `unique_img_ids` to the final image features
        # for the original input `img_ids`.
        if inv_ids is not None:
            image = image[inv_ids]
            vision_feats = [x[:, inv_ids] for x in vision_feats]
            vision_pos_embeds = [x[:, inv_ids] for x in vision_pos_embeds]

        return image, vision_feats, vision_pos_embeds, feat_sizes

    def prepare_prompt_inputs(self, backbone_out, input, start_frame_idx=0):
        """Independent per-visible-object prompting; final query is never inspected."""
        num_frames = input.num_frames
        if start_frame_idx != 0 or num_frames < 2:
            raise ValueError("expected at least one support followed by a query")
        # Read SUPPORT masks only. Query labels belong exclusively to the losses.
        support_masks = input.masks[:1] if self.first_frame_prompt_only else input.masks[:-1]
        visible = support_masks.flatten(2).any(2)  # (K,O), bool
        batch_indices = input.obj_to_frame_idx[0, :, 1]
        for batch_index in torch.unique(batch_indices):
            if not visible[0, batch_indices == batch_index].any():
                raise ValueError("every episode needs a positive object on its first support")
        prompts = torch.zeros((num_frames, visible.shape[1]), dtype=torch.bool, device=visible.device)
        if self.training:
            draws = torch.as_tensor(
                self.rng.random(visible.shape) < self.later_support_prompt_probability,
                device=visible.device,
            )
            prompts[:len(visible)] = visible & draws
        else:
            prompts[:len(visible)] = visible  # Prompt every available positive support annotation.
        prompts[0] = visible[0]
        eligible_frames = torch.nonzero(visible.any(1), as_tuple=False).flatten().tolist()
        backbone_out.update(
            {
                "num_frames": num_frames,
                "query_frame_idx": num_frames - 1,
                "init_cond_frames": eligible_frames,
                "frames_not_in_init_cond": [t for t in range(num_frames) if t not in eligible_frames],
                "prompt_present_per_frame": prompts,
                "mask_inputs_per_frame": {t: input.masks[t].unsqueeze(1) for t in eligible_frames},
                "point_inputs_per_frame": {},
                "frames_to_add_correction_pt": [],
            }
        )
        return backbone_out

    def forward_tracking(self, backbone_out, input: EpisodeBatch, return_dict=False):
        """Causal forward pass with independent per-object mask prompts."""
        img_feats_already_computed = backbone_out["backbone_fpn"] is not None
        if img_feats_already_computed:
            # Prepare the backbone features
            # - vision_feats and vision_pos_embeds are in (HW)BC format
            (
                _,
                vision_feats,
                vision_pos_embeds,
                feat_sizes,
            ) = self._prepare_backbone_features(backbone_out)

        # Starting the stage loop
        num_frames = backbone_out["num_frames"]
        frames_to_add_correction_pt = backbone_out["frames_to_add_correction_pt"]
        # Process causally. Later conditioning prompts must not influence losses
        # on earlier frames whose object slots have not been introduced yet.
        processing_order = list(range(num_frames))
        output_dict = {
            "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
        }
        for stage_id in processing_order:
            # Get the image features for the current frames
            # img_ids = input.find_inputs[stage_id].img_ids
            img_ids = input.flat_obj_to_img_idx[stage_id]
            if img_feats_already_computed:
                # Retrieve image features according to img_ids (if they are already computed).
                current_vision_feats = [x[:, img_ids] for x in vision_feats]
                current_vision_pos_embeds = [x[:, img_ids] for x in vision_pos_embeds]
            else:
                # Otherwise, compute the image features on the fly for the given img_ids
                # (this might be used for evaluation on long videos to avoid backbone OOM).
                (
                    _,
                    current_vision_feats,
                    current_vision_pos_embeds,
                    feat_sizes,
                ) = self._prepare_backbone_features_per_frame(input.flat_img_batch, img_ids)

            # Get output masks based on this frame's prompts and previous memory
            point_inputs = (
                backbone_out["point_inputs_per_frame"][stage_id]
                if stage_id in backbone_out["point_inputs_per_frame"]
                else None
            )
            mask_inputs = (
                backbone_out["mask_inputs_per_frame"][stage_id]
                if stage_id in backbone_out["mask_inputs_per_frame"]
                else None
            )
            mask_prompt_present = backbone_out["prompt_present_per_frame"][stage_id]
            init_cond_frame = self._get_init_cond_frame(mask_prompt_present, output_dict)
            current_out = self.track_step(
                frame_idx=stage_id,
                is_init_cond_frame=init_cond_frame,
                current_vision_feats=current_vision_feats,
                current_vision_pos_embeds=current_vision_pos_embeds,
                feat_sizes=feat_sizes,
                point_inputs=point_inputs,
                mask_inputs=mask_inputs,
                mask_prompt_present=mask_prompt_present,
                frames_to_add_correction_pt=frames_to_add_correction_pt,
                output_dict=output_dict,
                num_frames=num_frames,
            )
            current_out["prompt_present"] = mask_prompt_present
            current_out["prompt_masks"] = mask_inputs
            final_point_inputs = current_out["multistep_point_inputs"][-1]
            if final_point_inputs is None:
                current_out["prompt_points"] = None
                current_out["prompt_point_labels"] = None
            else:
                current_out["prompt_points"] = final_point_inputs["point_coords"]
                current_out["prompt_point_labels"] = final_point_inputs["point_labels"]
            # Append the output, depending on whether it's a conditioning frame
            # Storage records prompting; initialization remains per object.
            add_output_as_cond_frame = bool(mask_prompt_present.any())
            if add_output_as_cond_frame:
                output_dict["cond_frame_outputs"][stage_id] = current_out
            else:
                output_dict["non_cond_frame_outputs"][stage_id] = current_out

        if return_dict:
            return output_dict
        # turn `output_dict` into a list for loss function
        all_frame_outputs = {}
        all_frame_outputs.update(output_dict["cond_frame_outputs"])
        all_frame_outputs.update(output_dict["non_cond_frame_outputs"])
        all_frame_outputs = [all_frame_outputs[t] for t in range(num_frames)]
        # Make DDP happy with activation checkpointing by removing unused keys
        all_frame_outputs = [{k: v for k, v in d.items() if k != "obj_ptr"} for d in all_frame_outputs]

        return all_frame_outputs

    def track_step(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        point_inputs,
        mask_inputs,
        mask_prompt_present,
        output_dict,
        num_frames,
        track_in_reverse=False,  # tracking in reverse time order (for demo usage)
        run_mem_encoder=True,  # Whether to run the memory encoder on the predicted masks.
        prev_sam_mask_logits=None,  # The previously predicted SAM mask logits.
        frames_to_add_correction_pt=None,
    ):
        if point_inputs is not None or frames_to_add_correction_pt:
            raise ValueError("SAM2Train uses only independent dense-mask prompting")
        # mask_prompt_present: (O,), bool. A mask tensor may carry inactive
        # object slots, so prompt presence must never be inferred from its value.
        assert mask_prompt_present.ndim == 1
        if mask_inputs is None:
            assert not mask_prompt_present.any()
        else:
            assert mask_prompt_present.shape == (mask_inputs.shape[0],)
        current_out, sam_outputs, _, _ = self._track_step(
            frame_idx=frame_idx,
            is_init_cond_frame=is_init_cond_frame,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=point_inputs,
            mask_inputs=mask_inputs,
            scribble_inputs=None,
            mask_prompt_present=mask_prompt_present,
            scribble_prompt_present=None,
            output_dict=output_dict,
            num_frames=num_frames,
            track_in_reverse=track_in_reverse,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )

        (
            low_res_multimasks,
            high_res_multimasks,
            ious,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            object_score_logits,
        ) = sam_outputs

        current_out["multistep_pred_masks"] = low_res_masks
        current_out["multistep_pred_masks_high_res"] = high_res_masks
        current_out["multistep_pred_multimasks"] = [low_res_multimasks]
        current_out["multistep_pred_multimasks_high_res"] = [high_res_multimasks]
        current_out["multistep_pred_ious"] = [ious]
        current_out["multistep_point_inputs"] = [point_inputs]
        current_out["multistep_object_score_logits"] = [object_score_logits]

        # Loss keys above retain RAW tensors. State/output keys below are derived.
        self._finalize_frame_outputs(
            current_out,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            object_score_logits,
            mask_inputs,
            mask_prompt_present,
            point_inputs,
        )

        # Finally run the memory encoder on the predicted mask to encode
        # it into a new memory feature (that can be used in future frames)
        self._encode_memory_in_output(
            current_vision_feats=current_vision_feats,
            feat_sizes=feat_sizes,
            point_inputs=point_inputs,
            mask_inputs=mask_inputs,
            run_mem_encoder=run_mem_encoder,
            high_res_masks=high_res_masks,
            object_score_logits=object_score_logits,
            current_out=current_out,
        )
        return current_out
