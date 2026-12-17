"""Wrappers that give episode datasets explicit train and validation budgets."""

import torch
from torch.utils.data import Dataset


class FixedEpisodeSet(Dataset):
    """Expose a fixed set of deterministic episode indices for validation."""

    def __init__(self, dataset: Dataset, num_episodes: int) -> None:
        self.dataset = dataset
        self.num_episodes = int(num_episodes)
        assert self.num_episodes >= 1

    def __len__(self) -> int:
        return self.num_episodes

    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(0)

    def set_support_selection(self, support_selection: str) -> None:
        self.dataset.set_support_selection(support_selection)

    def __getitem__(self, index: int):
        return self.dataset[index]


class EpisodeBudget(Dataset):
    """Sample a fixed number of episodes from one source each epoch."""

    def __init__(self, dataset: Dataset, seed: int = 0) -> None:
        self.dataset = dataset
        self.samples_per_epoch = int(dataset.samples_per_epoch)
        self.seed = seed
        self.episode_indices = None
        assert self.samples_per_epoch >= 1

    def __len__(self) -> int:
        if self.episode_indices is None:
            raise RuntimeError("call set_epoch before reading the episode budget")
        return len(self.episode_indices)

    def set_epoch(self, epoch: int) -> None:
        generator = torch.Generator().manual_seed(self.seed + epoch)
        self.episode_indices = torch.randint(
            len(self.dataset),
            (self.samples_per_epoch,),
            generator=generator,
        )
        self.dataset.set_epoch(epoch)

    def set_support_selection(self, support_selection: str) -> None:
        self.dataset.set_support_selection(support_selection)

    def __getitem__(self, index: int):
        if self.episode_indices is None:
            raise RuntimeError("call set_epoch before sampling an episode")
        return self.dataset[self.episode_indices[index]]
