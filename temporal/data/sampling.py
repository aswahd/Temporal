import random
from dataclasses import dataclass

from temporal.data.volume_source import VolumeFrame


@dataclass
class SampledVolumeEpisode:
    frames: list[VolumeFrame]
    object_ids: list[int]


class StridedEpisodeSampler:
    """Within-volume episode sampling over real anatomical slice order.

    An episode is a strided clip: frame 0 (the start_frame) must contain the primary
    class; the final frame is positive or class-absent for the primary class
    according to the sampled query type. Intermediate frames are unconstrained,
    so genuine disappearance/reappearance arises naturally from anatomy rather
    than from engineered presence patterns.
    """

    def __init__(
        self,
        num_frames,
        max_num_objects,
        reverse_time_prob=0.0,
        strides=(1,),
        absent_query_probability=0.0,
    ):
        self.num_frames = num_frames
        self.max_num_objects = max_num_objects
        self.reverse_time_prob = reverse_time_prob
        self.strides = [int(s) for s in strides]
        self.absent_query_probability = float(absent_query_probability)
        self.presence = {}

        assert self.num_frames >= 2, f"expected num_frames >= 2, got {self.num_frames}"
        assert self.max_num_objects >= 1, f"expected max_num_objects >= 1, got {self.max_num_objects}"
        assert len(self.strides) > 0, "strides must be a non-empty sequence"
        assert all(s >= 1 for s in self.strides), f"all strides must be >= 1, got {strides}"
        assert 0.0 <= self.absent_query_probability < 1.0

    def index_sequence(self, sequence):
        # Index feasible endpoints only; intermediate presence is unconstrained.
        by_id = {frame.frame_index: frame for frame in sequence.frames}
        clips = {False: {}, True: {}}
        directions = []
        if self.reverse_time_prob < 1:
            directions.append(1)
        if self.reverse_time_prob > 0:
            directions.append(-1)
        for start_frame in sequence.frames:
            for stride in self.strides:
                for direction in directions:
                    ids = [start_frame.frame_index + step * stride * direction for step in range(self.num_frames)]
                    if not all(index in by_id for index in ids):
                        continue
                    query = by_id[ids[-1]]
                    for object_id in start_frame.object_ids:
                        negative = object_id not in query.object_ids
                        if object_id not in clips[negative]:
                            clips[negative][object_id] = {}
                        key = (direction, stride)
                        if key not in clips[negative][object_id]:
                            clips[negative][object_id][key] = []
                        clips[negative][object_id][key].append(start_frame.frame_index)
        self.presence[sequence.sequence_id] = clips
        eligible = set(clips[False])
        if self.absent_query_probability > 0:
            eligible &= set(clips[True])
        return {kind: tuple(sorted(eligible & set(clips[kind]))) for kind in (False, True)}

    def sample_episode(self, sequence, object_id: int, absent_query: bool, rng=random):
        options = self.presence[sequence.sequence_id][absent_query][object_id]
        directions = sorted({key[0] for key in options})
        weights = [
            self.reverse_time_prob if direction == -1 else 1 - self.reverse_time_prob for direction in directions
        ]
        direction = rng.choices(directions, weights=weights, k=1)[0]
        stride = rng.choice([stride for d, stride in options if d == direction])
        start = rng.choice(options[(direction, stride)])
        by_id = {frame.frame_index: frame for frame in sequence.frames}
        frames = [by_id[start + step * stride * direction] for step in range(self.num_frames)]
        additional = sorted({candidate for frame in frames[:-1] for candidate in frame.object_ids} - {object_id})
        rng.shuffle(additional)
        return SampledVolumeEpisode(frames, [object_id, *additional[: self.max_num_objects - 1]])
