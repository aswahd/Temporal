# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Adapted for Temporal. See LICENSE-SAM2 for the upstream license.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Tuple, Type

import torch
from torch import nn

from ..position_encoding import PositionEmbeddingRandom
from ..sam2_utils import LayerNorm2d


class PromptEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        image_embedding_size: Tuple[int, int],
        input_image_size: Tuple[int, int],
        mask_in_chans: int,
        scribble_in_chans: int = 2,
        init_scribble_downscaling_from_mask: bool = True,
        use_scribble_prompt: bool = False,
        activation: Type[nn.Module] = nn.GELU,
    ) -> None:
        """
        Encodes prompts for input to SAM's mask decoder.

        Arguments:
          embed_dim (int): The prompts' embedding dimension
          image_embedding_size (tuple(int, int)): The spatial size of the
            image embedding, as (H, W).
          input_image_size (int): The padded size of the image as input
            to the image encoder, as (H, W).
          mask_in_chans (int): The number of hidden channels used for
            encoding input masks.
          activation (nn.Module): The activation to use when encoding
            input masks.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        self.scribble_in_chans = scribble_in_chans
        self.init_scribble_downscaling_from_mask = init_scribble_downscaling_from_mask
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)

        self.num_point_embeddings: int = 4  # pos/neg point + 2 box corners
        point_embeddings = [nn.Embedding(1, embed_dim) for i in range(self.num_point_embeddings)]
        self.point_embeddings = nn.ModuleList(point_embeddings)
        self.not_a_point_embed = nn.Embedding(1, embed_dim)

        self.mask_input_size = (
            4 * image_embedding_size[0],
            4 * image_embedding_size[1],
        )
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans // 4),
            activation(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans),
            activation(),
            nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
        )
        if use_scribble_prompt:
            self.scribble_downscaling = nn.Sequential(
                nn.Conv2d(scribble_in_chans, mask_in_chans // 4, kernel_size=2, stride=2),
                LayerNorm2d(mask_in_chans // 4),
                activation(),
                nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
                LayerNorm2d(mask_in_chans),
                activation(),
                nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
            )
        # These embeddings are branch-level identities, not frame-level prompt markers.
        # An unprompted/query frame is a temporal role outside the prompt encoder.
        # Inside the encoder, each object still chooses between the active branch
        # embedding (`*_type_embed + encoded_prompt`) and the inactive branch
        # identity (`no_*_embed`) independently for mask and scribble.
        self.no_mask_embed = nn.Embedding(1, embed_dim)
        if use_scribble_prompt and self.init_scribble_downscaling_from_mask:
            self.no_scribble_embed = nn.Embedding(1, embed_dim)
            self.mask_type_embed = nn.Embedding(1, embed_dim)
            self.scribble_type_embed = nn.Embedding(1, embed_dim)
            nn.init.zeros_(self.mask_type_embed.weight)
            nn.init.zeros_(self.no_scribble_embed.weight)
            nn.init.zeros_(self.scribble_type_embed.weight)

            self._copy_mask_downscaling_to_scribble()
        self.use_scribble_prompt = use_scribble_prompt

    def _copy_mask_downscaling_to_scribble(self) -> None:
        with torch.no_grad():
            self.scribble_downscaling[0].weight.copy_(
                self.mask_downscaling[0].weight.repeat(1, self.scribble_in_chans, 1, 1) / float(self.scribble_in_chans)
            )
            self.scribble_downscaling[0].bias.copy_(self.mask_downscaling[0].bias)
            self.scribble_downscaling[1].load_state_dict(self.mask_downscaling[1].state_dict())
            self.scribble_downscaling[3].load_state_dict(self.mask_downscaling[3].state_dict())
            self.scribble_downscaling[4].load_state_dict(self.mask_downscaling[4].state_dict())
            self.scribble_downscaling[6].load_state_dict(self.mask_downscaling[6].state_dict())

    def _inject_scribble_downscaling_from_mask_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
    ) -> None:
        if not (self.use_scribble_prompt and self.init_scribble_downscaling_from_mask):
            return

        scribble_weight_key = prefix + "scribble_downscaling.0.weight"
        if scribble_weight_key in state_dict:
            return
        mask_weight_key = prefix + "mask_downscaling.0.weight"
        if mask_weight_key not in state_dict:
            return
        state_dict[scribble_weight_key] = state_dict[mask_weight_key].repeat(1, self.scribble_in_chans, 1, 1) / float(
            self.scribble_in_chans
        )
        state_dict[prefix + "scribble_downscaling.0.bias"] = state_dict[prefix + "mask_downscaling.0.bias"]
        state_dict[prefix + "scribble_downscaling.1.weight"] = state_dict[prefix + "mask_downscaling.1.weight"]
        state_dict[prefix + "scribble_downscaling.1.bias"] = state_dict[prefix + "mask_downscaling.1.bias"]
        state_dict[prefix + "scribble_downscaling.3.weight"] = state_dict[prefix + "mask_downscaling.3.weight"]
        state_dict[prefix + "scribble_downscaling.3.bias"] = state_dict[prefix + "mask_downscaling.3.bias"]
        state_dict[prefix + "scribble_downscaling.4.weight"] = state_dict[prefix + "mask_downscaling.4.weight"]
        state_dict[prefix + "scribble_downscaling.4.bias"] = state_dict[prefix + "mask_downscaling.4.bias"]
        state_dict[prefix + "scribble_downscaling.6.weight"] = state_dict[prefix + "mask_downscaling.6.weight"]
        state_dict[prefix + "scribble_downscaling.6.bias"] = state_dict[prefix + "mask_downscaling.6.bias"]

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        self._inject_scribble_downscaling_from_mask_state_dict(state_dict, prefix)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def get_dense_pe(self) -> torch.Tensor:
        """
        Returns the positional encoding used to encode point prompts,
        applied to a dense set of points the shape of the image encoding.

        Returns:
          torch.Tensor: Positional encoding with shape
            1x(embed_dim)x(embedding_h)x(embedding_w)
        """
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)

    def _embed_points(
        self,
        points: torch.Tensor,
        labels: torch.Tensor,
        pad: bool,
    ) -> torch.Tensor:
        """Embeds point prompts."""
        points = points + 0.5  # Shift to center of pixel
        if pad:
            padding_point = torch.zeros((points.shape[0], 1, 2), device=points.device)
            padding_label = -torch.ones((labels.shape[0], 1), device=labels.device)
            points = torch.cat([points, padding_point], dim=1)
            labels = torch.cat([labels, padding_label], dim=1)
        point_embedding = self.pe_layer.forward_with_coords(points, self.input_image_size)

        point_embedding = torch.where(
            (labels == -1).unsqueeze(-1),
            torch.zeros_like(point_embedding) + self.not_a_point_embed.weight,
            point_embedding,
        )
        point_embedding = torch.where(
            (labels == 0).unsqueeze(-1),
            point_embedding + self.point_embeddings[0].weight,
            point_embedding,
        )
        point_embedding = torch.where(
            (labels == 1).unsqueeze(-1),
            point_embedding + self.point_embeddings[1].weight,
            point_embedding,
        )
        point_embedding = torch.where(
            (labels == 2).unsqueeze(-1),
            point_embedding + self.point_embeddings[2].weight,
            point_embedding,
        )
        point_embedding = torch.where(
            (labels == 3).unsqueeze(-1),
            point_embedding + self.point_embeddings[3].weight,
            point_embedding,
        )
        return point_embedding

    def _embed_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        """Embeds box prompts."""
        boxes = boxes + 0.5  # Shift to center of pixel
        coords = boxes.reshape(-1, 2, 2)
        corner_embedding = self.pe_layer.forward_with_coords(coords, self.input_image_size)
        corner_embedding[:, 0, :] += self.point_embeddings[2].weight
        corner_embedding[:, 1, :] += self.point_embeddings[3].weight
        return corner_embedding

    def _embed_masks(self, masks: torch.Tensor) -> torch.Tensor:
        """Embeds mask inputs."""
        mask_embedding = self.mask_downscaling(masks)
        return mask_embedding

    def _embed_scribbles(self, scribbles: torch.Tensor) -> torch.Tensor:
        """Embeds scribble inputs."""
        scribble_embedding = self.scribble_downscaling(scribbles)
        return scribble_embedding

    def _get_batch_size(
        self,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]],
        boxes: Optional[torch.Tensor],
        masks: Optional[torch.Tensor],
        scribbles: Optional[torch.Tensor],
    ) -> int:
        """
        Gets the batch size of the output given the batch size of the input prompts.
        """
        if points is not None:
            return points[0].shape[0]
        elif boxes is not None:
            return boxes.shape[0]
        elif masks is not None:
            return masks.shape[0]
        elif scribbles is not None:
            return scribbles.shape[0]
        else:
            return 1

    def _get_device(self) -> torch.device:
        return self.point_embeddings[0].weight.device

    def forward(
        self,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]],
        boxes: Optional[torch.Tensor],
        masks: Optional[torch.Tensor],
        scribbles: Optional[torch.Tensor],
        mask_prompt_present: Optional[torch.Tensor] = None,
        scribble_prompt_present: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Embeds different types of prompts, returning both sparse and dense
        embeddings.

        Arguments:
          points (tuple(torch.Tensor, torch.Tensor) or none): point coordinates
            and labels to embed.
          boxes (torch.Tensor or none): boxes to embed
          masks (torch.Tensor or none): masks to embed
          scribbles (torch.Tensor or none): scribbles to embed, shape [B, 2, H, W]
          mask_prompt_present (torch.Tensor or none): [B] bool tensor indicating
            which batch items should use the mask branch instead of `no_mask_embed`
          scribble_prompt_present (torch.Tensor or none): [B] bool tensor indicating
            which batch items should use the scribble branch instead of `no_scribble_embed`

        Returns:
          torch.Tensor: sparse embeddings for the points and boxes, with shape
            BxNx(embed_dim), where N is determined by the number of input points
            and boxes.
          torch.Tensor: dense embeddings for the masks, in the shape
            Bx(embed_dim)x(embed_H)x(embed_W)
        """
        bs = self._get_batch_size(points, boxes, masks, scribbles)
        sparse_embeddings = torch.empty((bs, 0, self.embed_dim), device=self._get_device())
        if points is not None:
            coords, labels = points
            point_embeddings = self._embed_points(coords, labels, pad=(boxes is None))
            sparse_embeddings = torch.cat([sparse_embeddings, point_embeddings], dim=1)
        if boxes is not None:
            box_embeddings = self._embed_boxes(boxes)
            sparse_embeddings = torch.cat([sparse_embeddings, box_embeddings], dim=1)

        if mask_prompt_present is None:
            mask_prompt_present = torch.zeros((bs,), dtype=torch.bool, device=self._get_device())
            if masks is not None:
                mask_prompt_present[:] = True
        if scribble_prompt_present is None:
            scribble_prompt_present = torch.zeros((bs,), dtype=torch.bool, device=self._get_device())
            if scribbles is not None:
                scribble_prompt_present[:] = True
        mask_prompt_present = mask_prompt_present.reshape(bs, 1, 1, 1)
        scribble_prompt_present = scribble_prompt_present.reshape(bs, 1, 1, 1)

        # mask_dense / scribble_dense: (B, D, H_e, W_e)
        # If a branch is inactive for a given object, we still add its learned
        # `no_*_embed` so "branch absent" is distinct from an all-zero tensor.
        mask_dense = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
            bs, -1, self.image_embedding_size[0], self.image_embedding_size[1]
        )
        if masks is not None:
            encoded_masks = self._embed_masks(masks)
            if self.use_scribble_prompt:
                encoded_masks = encoded_masks + self.mask_type_embed.weight.reshape(1, -1, 1, 1)
            mask_dense = torch.where(mask_prompt_present, encoded_masks, mask_dense)

        if not self.use_scribble_prompt:
            return sparse_embeddings, mask_dense

        scribble_dense = self.no_scribble_embed.weight.reshape(1, -1, 1, 1).expand(
            bs, -1, self.image_embedding_size[0], self.image_embedding_size[1]
        )
        if scribbles is not None:
            encoded_scribbles = self._embed_scribbles(scribbles)
            encoded_scribbles = encoded_scribbles + self.scribble_type_embed.weight.reshape(1, -1, 1, 1)
            scribble_dense = torch.where(scribble_prompt_present, encoded_scribbles, scribble_dense)

        dense_embeddings = mask_dense + scribble_dense

        return sparse_embeddings, dense_embeddings
