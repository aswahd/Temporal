import random
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch
from iopath.common.file_io import g_pathmgr
from PIL import Image as PILImage
from torchvision.datasets.vision import VisionDataset

from temporal.data.batching import Episode, Frame, Object
from temporal.data.sampling import StridedEpisodeSampler
from temporal.data.volume_source import IndexedVolumeDataset


class WithinVolumeEpisodeDataset(VisionDataset):
    def __init__(
        self,
        transforms,
        training: bool,
        sequence_dataset: IndexedVolumeDataset,
        sampler: StridedEpisodeSampler,
        samples_per_epoch: int,
        class_sampling: str,
        always_target=True,
        target_segments_available=True,
        deterministic_seed=None,
    ):
        self._transforms = transforms
        self.training = training
        self.deterministic_seed = deterministic_seed
        self.sequence_dataset = sequence_dataset
        self.sampler = sampler
        self.samples_per_epoch = int(samples_per_epoch)
        self.class_sampling = class_sampling
        assert self.samples_per_epoch >= 1
        assert self.class_sampling in ("uniform", "frequency_weighted")
        assert isinstance(self.sampler, StridedEpisodeSampler), (
            "training videos require pre-indexed StridedEpisodeSampler"
        )

        self.sequence_indices = []
        self.sequence_classes = {}
        self.class_sequences = {
            False: defaultdict(list),
            True: defaultdict(list),
        }
        for sequence_index in range(len(self.sequence_dataset)):
            sequence, segment_loader = self.sequence_dataset.load_sequence(sequence_index)
            del segment_loader
            valid_classes = self.sampler.index_sequence(sequence)
            if valid_classes[False]:
                self.sequence_indices.append(sequence_index)
                self.sequence_classes[sequence_index] = valid_classes
                for query_type in (False, True):
                    for object_id in valid_classes[query_type]:
                        self.class_sequences[query_type][object_id].append(sequence_index)
        assert self.sequence_indices, "no sequences contain a valid episode"
        self.positive_classes = tuple(sorted(self.class_sequences[False]))
        assert self.positive_classes, "no class has a valid positive sequence episode"
        if self.sampler.absent_query_probability > 0:
            absent_query_classes = tuple(sorted(self.class_sequences[True]))
            assert absent_query_classes == self.positive_classes, (
                "every sampled sequence class needs both positive and negative query clips; "
                f"positive={self.positive_classes}, negative={absent_query_classes}"
            )
        self.repeat_factors = torch.ones(len(self.sequence_indices), dtype=torch.float32)
        print(f"Indexed sequences={len(self.sequence_indices)}, episodes_per_epoch={self.samples_per_epoch}")

        self.curr_epoch = 0  # Used in case data loader behavior changes across epochs
        self.always_target = always_target
        self.target_segments_available = target_segments_available

    def set_epoch(self, epoch: int) -> None:
        self.curr_epoch = epoch

    def set_support_selection(self, support_selection: str) -> None:
        assert support_selection in ("random", "retrieval")
        # These episodes model within-volume slice propagation. Their supports
        # stay in the indexed anatomical sequence in both training stages.
        self.support_selection = "sequence"

    def _get_datapoint(self, idx):
        rng = random if self.deterministic_seed is None else random.Random(self.deterministic_seed + int(idx))
        absent_query = rng.random() < self.sampler.absent_query_probability
        if self.class_sampling == "uniform":
            object_id = rng.choice(self.positive_classes)
            sequence_index = rng.choice(self.class_sequences[absent_query][object_id])
        else:
            sequence_index = self.sequence_indices[idx]
            object_id = rng.choice(self.sequence_classes[sequence_index][absent_query])
        sequence, segment_loader = self.sequence_dataset.load_sequence(sequence_index)
        sampled_episode = self.sampler.sample_episode(
            sequence,
            object_id=object_id,
            absent_query=absent_query,
            rng=rng,
        )

        datapoint = self._assemble_episode(sequence, sampled_episode, segment_loader)
        for transform in self._transforms:
            datapoint = transform(datapoint, epoch=self.curr_epoch)
        return datapoint

    def _assemble_episode(self, sequence, sampled_episode, segment_loader):
        """
        Constructs a Episode sample to pass to transforms
        """
        sampled_frames = sampled_episode.frames
        sampled_object_ids = sampled_episode.object_ids

        images = []
        rgb_images = load_images(sampled_frames)
        # Iterate over the sampled frames and store their rgb data and object data (bbox, segment)
        for frame_idx, frame in enumerate(sampled_frames):
            w, h = rgb_images[frame_idx].size
            images.append(
                Frame(
                    data=rgb_images[frame_idx],
                    objects=[],
                )
            )
            # We load the gt segments associated with the current frame
            segments = segment_loader.load(frame.frame_index)
            for obj_id in sampled_object_ids:
                # Extract the segment
                if obj_id in segments:
                    assert segments[obj_id] is not None, "None targets are not supported"
                    # segment is uint8 and remains uint8 throughout the transforms
                    segment = segments[obj_id].to(torch.uint8)
                else:
                    # There is no target, we either use a zero mask target or drop this object
                    if not self.target_segments_available:
                        continue

                    segment = torch.zeros(h, w, dtype=torch.uint8)

                images[frame_idx].objects.append(
                    Object(
                        object_id=obj_id,
                        frame_index=frame.frame_index,
                        segment=segment,
                    )
                )
        return Episode(
            frames=images,
            video_id=sequence.sequence_id,
            size=(h, w),
        )

    def __getitem__(self, idx):
        return self._get_datapoint(idx)

    def __len__(self):
        return len(self.sequence_indices)


def load_images(frames):
    all_images = []
    cache = {}
    for frame in frames:
        if frame.data is None:
            # Load the frame rgb data from file
            path = frame.image_path
            if path in cache:
                all_images.append(deepcopy(all_images[cache[path]]))
                continue
            with g_pathmgr.open(path, "rb") as fopen:
                all_images.append(PILImage.open(fopen).convert("RGB"))
            cache[path] = len(all_images) - 1
        else:
            # The frame rgb data has already been loaded
            # Convert it to a PILImage
            all_images.append(tensor_to_pil_image(frame.data))

    return all_images


def tensor_to_pil_image(data: torch.Tensor) -> PILImage.Image:
    data = data.cpu().numpy().transpose((1, 2, 0)) * 255.0
    data = data.astype(np.uint8)
    return PILImage.fromarray(data)
