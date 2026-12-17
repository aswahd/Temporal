import glob
import json
import os
from dataclasses import dataclass

import torch
from iopath.common.file_io import g_pathmgr

from temporal.data.segments import PalettisedPNGSegmentLoader


@dataclass
class VolumeFrame:
    frame_index: int
    image_path: str
    data: torch.Tensor | None = None
    object_ids: tuple[int, ...] = ()


@dataclass
class VolumeSequence:
    sequence_name: str
    sequence_id: int
    frames: list[VolumeFrame]

    def __len__(self):
        return len(self.frames)


class IndexedVolumeDataset:
    def __init__(
        self,
        img_folder,
        gt_folder,
        manifest_path,
        dataset_name,
        min_num_frames,
        split="train",
    ):
        self.img_folder = img_folder
        self.gt_folder = gt_folder
        self.dataset_name = dataset_name
        self.min_num_frames = int(min_num_frames)
        assert self.min_num_frames >= 1

        self.frame_labels = {}
        with g_pathmgr.open(manifest_path, "r") as handle:
            for line in handle:
                record = json.loads(line)
                if record["dataset"] == self.dataset_name and record["split"] == split:
                    sequence_id = record["sequence_id"]
                    assert sequence_id
                    if sequence_id not in self.frame_labels:
                        self.frame_labels[sequence_id] = {}
                    frame_index = int(record["frame_index"])
                    assert frame_index not in self.frame_labels[sequence_id]
                    self.frame_labels[sequence_id][frame_index] = tuple(int(label) for label in record["label_ids"])
        assert self.frame_labels, f"no valid sequence frames in {manifest_path}"

        self.sequence_names = sorted(
            [
                video_name
                for video_name in self.frame_labels
                if len(self.frame_labels[video_name]) >= self.min_num_frames
            ]
        )
        assert self.sequence_names, f"no {self.dataset_name} sequences contain {self.min_num_frames} valid frames"

    def load_sequence(self, index):
        """Load one indexed frame sequence and its mask loader."""
        sequence_name = self.sequence_names[index]

        video_frame_root = os.path.join(self.img_folder, sequence_name)
        video_mask_root = os.path.join(self.gt_folder, sequence_name)
        segment_loader = PalettisedPNGSegmentLoader(video_mask_root)

        all_frame_paths = sorted(
            glob.glob(os.path.join(video_frame_root, "*.png")),
            key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
        )
        frames = []
        for fpath in all_frame_paths:
            fid = int(os.path.basename(fpath).split(".")[0])
            if fid in self.frame_labels[sequence_name]:
                frames.append(
                    VolumeFrame(
                        fid,
                        image_path=fpath,
                        object_ids=self.frame_labels[sequence_name][fid],
                    )
                )
        assert len(frames) >= self.min_num_frames
        sequence = VolumeSequence(sequence_name, index, frames)
        return sequence, segment_loader

    def __len__(self):
        return len(self.sequence_names)
