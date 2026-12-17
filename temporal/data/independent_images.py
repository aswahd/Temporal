import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image
from torchvision.datasets.vision import VisionDataset

from temporal.data.batching import Episode, Frame, Object
from temporal.data.segments import load_binary_segments
from temporal.data.volume_source import VolumeFrame, VolumeSequence
from temporal.retrieval.selection import order_mmr_supports, random_support_indices, rank_mmr_supports


@dataclass
class IndexedFrame:
    sample_id: str
    dataset_kind: str
    image_path: Path
    mask_path: Path
    group_id: str
    label_ids: tuple[int, ...]


@dataclass
class ClassFrameIndex:
    frame_indices_by_class: dict[int, list[int]] = field(default_factory=lambda: defaultdict(list))


class IndependentImageEpisodeDataset(VisionDataset):
    """Image episodes whose support and query slices come from different patients."""
    def __init__(
        self,
        query_img_folders,
        query_manifest_paths,
        dataset_name,
        num_frames,
        max_num_objects,
        transforms,
        samples_per_epoch,
        absent_query_probability,
        class_sampling,
        retrieval_features_path,
        support_img_folders,
        support_manifest_paths,
        split="train",
        deterministic_seed=None,
        random_support_foreground_fraction=None,
    ):
        self.dataset_name = dataset_name
        self.num_frames = num_frames
        self.max_num_objects = max_num_objects
        self.samples_per_epoch = int(samples_per_epoch)
        self.absent_query_probability = float(absent_query_probability)
        self.class_sampling = class_sampling
        self.retrieval_features_path = Path(retrieval_features_path)
        self.split = split
        self.deterministic_seed = None if deterministic_seed is None else int(deterministic_seed)
        self.support_selection = "random"
        self.random_support_foreground_fraction = random_support_foreground_fraction
        self.retrieval_features = None
        self.curr_epoch = 0  # Used in case data loader behavior changes across epochs
        self._transforms = transforms

        assert self.num_frames >= 2, f"expected at least one support and one query, got {self.num_frames} frames"
        if random_support_foreground_fraction is not None:
            if not 1 / (num_frames - 1) <= random_support_foreground_fraction <= 1:
                raise ValueError("Random support fraction must allow at least one positive anchor")
        assert self.max_num_objects >= 1, f"expected max_num_objects >= 1, got {self.max_num_objects}"
        assert self.samples_per_epoch >= 1
        assert 0.0 <= self.absent_query_probability < 1.0
        assert self.class_sampling in ("uniform", "frequency_weighted")

        if len(query_img_folders) != len(query_manifest_paths) or not query_manifest_paths:
            raise ValueError("query image folders and manifests must be nonempty and have equal length")
        self.all_frames = []
        self.query_sources = []
        for query_img_folder, query_manifest_path in zip(query_img_folders, query_manifest_paths):
            query_base = Path(query_img_folder).parents[1]
            query_manifest_path = Path(query_manifest_path)
            query_records = []
            with query_manifest_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    if record["dataset"] == self.dataset_name and record["split"] == split:
                        query_records.append(record)
            query_kinds = {record["dataset_kind"] for record in query_records}
            if len(query_kinds) != 1:
                raise ValueError(f"expected one dataset kind in {query_manifest_path}, got {sorted(query_kinds)}")
            query_kind = query_kinds.pop()
            query_ids = [record["sample_id"] for record in query_records]
            self.query_sources.append((query_kind, query_ids))
            self.all_frames.extend(
                IndexedFrame(
                    sample_id=record["sample_id"],
                    dataset_kind=query_kind,
                    image_path=query_base / record["image_path"],
                    mask_path=query_base / record["mask_path"],
                    group_id=record["group_id"],
                    label_ids=tuple(int(label) for label in record["label_ids"]),
                )
                for record in query_records
            )
        if len({kind for kind, _ in self.query_sources}) != len(self.query_sources):
            raise ValueError("query manifests must contain distinct dataset kinds")
        if len(support_img_folders) != len(support_manifest_paths) or not support_manifest_paths:
            raise ValueError("support image folders and manifests must be nonempty and have equal length")
        self.support_frames = []
        self.support_sources = []
        for support_img_folder, support_manifest_path in zip(support_img_folders, support_manifest_paths):
            support_base = Path(support_img_folder).parents[1]
            support_manifest_path = Path(support_manifest_path)
            support_records = []
            with support_manifest_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    if record["dataset"] == self.dataset_name and record["split"] == "train":
                        support_records.append(record)
            support_kinds = {record["dataset_kind"] for record in support_records}
            if len(support_kinds) != 1:
                raise ValueError(f"expected one dataset kind in {support_manifest_path}, got {sorted(support_kinds)}")
            support_kind = support_kinds.pop()
            support_ids = [record["sample_id"] for record in support_records]
            self.support_sources.append((support_kind, support_ids))
            self.support_frames.extend(
                IndexedFrame(
                    sample_id=record["sample_id"],
                    dataset_kind=support_kind,
                    image_path=support_base / record["image_path"],
                    mask_path=support_base / record["mask_path"],
                    group_id=record["group_id"],
                    label_ids=tuple(int(label) for label in record["label_ids"]),
                )
                for record in support_records
            )
        if len({kind for kind, _ in self.support_sources}) != len(self.support_sources):
            raise ValueError("support manifests must contain distinct dataset kinds")
        self.support_sample_ids = [(frame.dataset_kind, frame.sample_id) for frame in self.support_frames]
        self.support_group_ids = [frame.group_id for frame in self.support_frames]
        self.class_index = self._index_class_frames()
        self.sample_ids = [frame.sample_id for frame in self.all_frames]
        self.query_sample_ids = [(frame.dataset_kind, frame.sample_id) for frame in self.all_frames]
        self.group_ids = [frame.group_id for frame in self.all_frames]
        support_classes = {object_id for frame in self.support_frames for object_id in frame.label_ids}
        self.positive_classes = tuple(
            object_id for object_id in self.class_index.frame_indices_by_class if object_id in support_classes
        )
        if not self.positive_classes or len(self.support_frames) < self.num_frames - 1:
            raise ValueError("need positive query classes and enough training support images")
        if len(set(self.query_sample_ids)) != len(self.query_sample_ids):
            raise ValueError("duplicate sample identities in frame index")
        if len({frame.image_path.resolve() for frame in self.all_frames}) != len(self.all_frames):
            raise ValueError("one physical image appears under multiple sample identities")
        self.absent_query_indices = {
            object_id: [index for index, frame in enumerate(self.all_frames) if object_id not in frame.label_ids]
            for object_id in self.positive_classes
        }
        if random_support_foreground_fraction is not None:
            self.shared_pool = self.query_sample_ids == self.support_sample_ids
            if self.shared_pool:
                self.support_positives = self.class_index.frame_indices_by_class
            else:
                self.support_positives = defaultdict(list)
                for i, frame in enumerate(self.support_frames):
                    for label in frame.label_ids:
                        self.support_positives[label].append(i)
        self.absent_query_classes = tuple(object_id for object_id, indices in self.absent_query_indices.items() if indices)
        if self.absent_query_probability > 0:
            assert self.absent_query_classes == self.positive_classes, (
                f"every sampled class in {self.dataset_name} needs class-absent queries; "
                f"positive={self.positive_classes}, negative={self.absent_query_classes}"
            )
        self.class_frequencies = tuple(
            len(self.class_index.frame_indices_by_class[object_id]) for object_id in self.positive_classes
        )

        self.repeat_factors = torch.ones(len(self.all_frames), dtype=torch.float32)
        print(
            f"Indexed dataset {self.dataset_name}: frames={len(self.all_frames)}, "
            f"episodes_per_epoch={self.samples_per_epoch}"
        )

    def _index_class_frames(self) -> ClassFrameIndex:
        class_index = ClassFrameIndex()
        for frame_index, frame in enumerate(self.all_frames):
            for class_id in frame.label_ids:
                class_index.frame_indices_by_class[class_id].append(frame_index)

        return class_index

    def __getstate__(self):
        state = self.__dict__.copy()
        # Spawn otherwise copies each file-mapped tensor into /dev/shm. Reopen
        # the bank in each worker so all ranks read the same file-backed pages.
        state['retrieval_features'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.support_selection == 'retrieval':
            self._load_retrieval_features()

    def _load_retrieval_features(self) -> None:
        payload = torch.load(self.retrieval_features_path, map_location="cpu", weights_only=True, mmap=True)
        if payload["format"] not in ("sam2_spatial_v2", "sam2_spatial_v3"):
            raise ValueError(f"unsupported retrieval cache format: {payload['format']}")
        assert payload["dataset"] == self.dataset_name
        features = payload["features"]
        assert features.ndim == 4
        assert features.shape[2:] == (payload["feature_size"], payload["feature_size"])
        self.query_feature_indices = []
        for query_kind, query_ids in self.query_sources:
            query_source = payload["sources"][query_kind][self.split]
            assert query_source["sample_ids"] == query_ids, (
                f"retrieval query order does not match {query_kind}/{self.split} index for {self.dataset_name}"
            )
            query_start = int(query_source["start"])
            query_stop = int(query_source["stop"])
            assert 0 <= query_start < query_stop <= features.shape[0]
            assert query_stop - query_start == len(query_ids)
            self.query_feature_indices.extend(range(query_start, query_stop))
        assert len(self.query_feature_indices) == len(self.all_frames)
        self.support_feature_indices = []
        for support_kind, support_ids in self.support_sources:
            support_source = payload["sources"][support_kind]["train"]
            assert support_source["sample_ids"] == support_ids, (
                f"retrieval support order does not match {support_kind}/train index for {self.dataset_name}"
            )
            support_start = int(support_source["start"])
            support_stop = int(support_source["stop"])
            assert 0 <= support_start < support_stop <= features.shape[0]
            assert support_stop - support_start == len(support_ids)
            self.support_feature_indices.extend(range(support_start, support_stop))
        assert len(self.support_feature_indices) == len(self.support_frames)
        self.support_index_by_feature_index = {
            feature_index: support_index
            for support_index, feature_index in enumerate(self.support_feature_indices)
        }
        self.retrieval_features = features

    def set_support_selection(self, support_selection: str) -> None:
        assert support_selection in ("random", "retrieval")
        if support_selection == "retrieval" and self.retrieval_features is None:
            self._load_retrieval_features()
        self.support_selection = support_selection

    def _sample_supports(self, object_id: int, query_index: int, rng=random) -> list[IndexedFrame]:
        if self.support_selection == "random" and self.random_support_foreground_fraction is not None:
            count = self.num_frames - 1
            # Stochastic rounding includes the positive anchor in the requested fraction.
            expected = count * self.random_support_foreground_fraction
            n_positive = int(expected) + int(rng.random() < expected - int(expected))
            group = self.group_ids[query_index]
            positives = [i for i in self.support_positives[object_id] if self.support_group_ids[i] != group]
            selected = rng.sample(positives, n_positive)
            if n_positive < count:
                if self.shared_pool:
                    negatives = [i for i in self.absent_query_indices[object_id] if self.support_group_ids[i] != group]
                else:
                    negatives = [i for i, frame in enumerate(self.support_frames)
                                 if frame.group_id != group and object_id not in frame.label_ids]
                selected.extend(rng.sample(negatives, count - n_positive))
            tail = selected[1:]
            rng.shuffle(tail)
            return [self.support_frames[i] for i in [selected[0], *tail]]

        positive = [object_id in frame.label_ids for frame in self.support_frames]
        count = self.num_frames - 1
        if self.support_selection == "random":
            selected = random_support_indices(
                self.support_sample_ids,
                self.support_group_ids,
                positive,
                self.query_sample_ids[query_index],
                self.group_ids[query_index],
                count,
                rng,
            )
        else:
            query_group = self.group_ids[query_index]
            eligible = [
                feature_index
                for feature_index, group_id in zip(self.support_feature_indices, self.support_group_ids)
                if group_id != query_group
            ]
            positive_indices = {
                feature_index
                for feature_index, present in zip(self.support_feature_indices, positive)
                if present
            }
            ranking, relevance = rank_mmr_supports(
                self.retrieval_features,
                self.retrieval_features[self.query_feature_indices[query_index]],
                positive_indices,
                eligible,
                count,
                candidate_cap=100,
                relevance_weight=0.7,
            )
            selected_features = order_mmr_supports(ranking[:count], positive_indices, relevance)
            selected = [self.support_index_by_feature_index[index] for index in selected_features]
        return [self.support_frames[i] for i in selected]

    def _sample_object_ids(
        self, first_support: IndexedFrame, primary_object_id: int, rng=random, supports=None
    ) -> list[int]:
        # The object set is chosen per episode, not truncated to a batch-wide
        # minimum (the collator no longer resamples).
        assert primary_object_id in first_support.label_ids
        frames = [first_support] if supports is None else supports
        additional = sorted({object_id for frame in frames for object_id in frame.label_ids} - {primary_object_id})
        rng.shuffle(additional)
        return [primary_object_id, *additional[: self.max_num_objects - 1]]

    def sample_frames(self, idx):
        rng = random if self.deterministic_seed is None else random.Random(self.deterministic_seed + int(idx))
        if self.class_sampling == "uniform":
            obj_id = rng.choice(self.positive_classes)
        else:
            obj_id = rng.choices(
                self.positive_classes,
                weights=self.class_frequencies,
                k=1,
            )[0]
        absent_query = rng.random() < self.absent_query_probability
        if absent_query:
            query_index = rng.choice(self.absent_query_indices[obj_id])
        else:
            query_index = rng.choice(self.class_index.frame_indices_by_class[obj_id])
        query_frame = self.all_frames[query_index]
        supports = self._sample_supports(obj_id, query_index, rng)
        sampled_obj_ids = self._sample_object_ids(supports[0], obj_id, rng, supports)
        return supports + [query_frame], sampled_obj_ids

    def _build_episode(self, idx):
        sampled_frames, sampled_obj_ids = self.sample_frames(idx)
        rgb_images = [Image.open(frame.image_path).convert("RGB") for frame in sampled_frames]
        sequence_frames = [
            VolumeFrame(frame_index, image_path=str(frame.image_path))
            for frame_index, frame in enumerate(sampled_frames)
        ]
        sequence = VolumeSequence(
            sequence_name=sampled_frames[-1].image_path.name,
            sequence_id=idx,
            frames=sequence_frames,
        )
        datapoint = self._assemble_episode(
            sequence,
            sampled_obj_ids,
            sampled_frames,
            rgb_images,
            self.load_segment_masks,
        )
        for transform in self._transforms:
            datapoint = transform(datapoint, epoch=self.curr_epoch)
        return datapoint

    def load_segment_masks(self, mask_path: str | Path):
        return load_binary_segments(mask_path)

    def _assemble_episode(
        self,
        sequence,
        sampled_obj_ids: list[int],
        sampled_frames: list[IndexedFrame],
        rgb_images: list[Image.Image],
        segment_loader,
    ):
        """
        Constructs a Episode sample to pass to transforms
        """
        # Iterate over the sampled frames and store their rgb data and object data (bbox, segment)
        images = []
        assert 1 <= len(sampled_obj_ids) <= self.max_num_objects
        assert sampled_obj_ids[0] in sampled_frames[0].label_ids, (
            "the primary object must be visible on the first_support frame"
        )
        for frame_idx, frame in enumerate(sampled_frames):
            w, h = rgb_images[frame_idx].size
            images.append(
                Frame(
                    data=rgb_images[frame_idx],
                    objects=[],
                )
            )

            # We load the gt segments associated with the current frame
            segments = segment_loader(frame.mask_path)

            for obj_id in sampled_obj_ids:
                # segment is uint8 and remains uint8 throughout the transforms
                # There is no target, we either use a zero mask target or drop this object
                if obj_id in segments:
                    segment = segments[obj_id].to(torch.uint8)
                else:
                    segment = torch.zeros(h, w, dtype=torch.uint8)

                images[frame_idx].objects.append(
                    Object(
                        object_id=obj_id,
                        frame_index=frame_idx,
                        segment=segment,
                    )
                )

        return Episode(frames=images, video_id=sequence.sequence_id, size=(h, w))

    def __getitem__(self, idx):
        return self._build_episode(idx)

    def __len__(self):
        return len(self.all_frames)

    def set_epoch(self, epoch: int) -> None:
        self.curr_epoch = epoch
