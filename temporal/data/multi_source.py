import functools
import logging
from typing import Callable, Iterable, List, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset


class SourceDispatchDataset(Dataset):
    """Dispatch `(source_index, sample_index)` requests to the selected source."""

    def __init__(self, datasets: List[Dataset], source_names: List[str]):
        self.datasets = datasets
        self.source_names = source_names

    def __getitem__(self, item):
        dataset_idx, local_idx = item
        datapoint = self.datasets[dataset_idx][local_idx]
        return (self.source_names[dataset_idx], datapoint)

    def __len__(self):
        return sum(len(dataset) for dataset in self.datasets)


def _collate_source_batch(batch, collate_fn):
    """Collate a source-homogeneous batch tagged by its source_name."""
    batch_sources = {source_name for source_name, _ in batch}
    assert len(batch_sources) == 1, f"batch mixes sources {sorted(batch_sources)}"
    out = collate_fn([datapoint for _, datapoint in batch])
    out.source_name = next(iter(batch_sources))
    return out


class SourceBatchSampler:
    """Emits source-homogeneous batches covering every source's episode budget,
    sharded across distributed ranks and shuffled in a rank-consistent order."""

    def __init__(self, plans, shuffle: bool, drop_last: bool, seed: int = 42):
        # plans: list of (dataset_idx, effective_dataset, batch_size)
        self.plans = plans
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.batches = None

    def build(self, epoch: int) -> None:
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        batches = []
        for dataset_idx, dataset, batch_size in self.plans:
            generator = torch.Generator()
            generator.manual_seed(self.seed * 10_000 + epoch * 100 + dataset_idx)
            if len(dataset) % world_size:
                raise ValueError(
                    f"source {dataset_idx} episode budget {len(dataset)} must be divisible by world_size={world_size}"
                )
            indices = torch.randperm(len(dataset), generator=generator) if self.shuffle else torch.arange(len(dataset))
            indices = indices[rank::world_size]
            for chunk in torch.split(indices, batch_size):
                if len(chunk) < batch_size and self.drop_last:
                    continue
                batches.append([(dataset_idx, int(index)) for index in chunk])
        if self.shuffle:
            order = torch.randperm(len(batches), generator=generator.manual_seed(self.seed + epoch))
            batches = [batches[i] for i in order.tolist()]
        self.batches = batches

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)


class MultiSourceEpisodeLoader:
    def __init__(
        self,
        datasets: List[Dataset],
        batch_sizes: List[int],
        num_workers: int,
        shuffle: bool,
        pin_memory: bool,
        drop_last: bool,
        collate_fn: Optional[Callable] = None,
        worker_init_fn: Optional[Callable] = None,
        dataset_chunks_per_epoch: int = 1,
        source_names: Optional[List[str]] = None,
        prefetch_factor: int = 2,
    ) -> None:
        """
        Args:
            datasets (List[Dataset]): Sources to load from.
            batch_sizes (List[int]): Batch sizes for each dataset in the list.
            num_workers (int): Number of workers per dataloader.
            shuffle (bool): Whether or not to shuffle data.
            pin_memory (bool): If True, use pinned memory when loading tensors from disk.
            drop_last (bool): Whether or not to drop the last batch of data.
            collate_fn (Callable): Function to merge a list of samples into a mini-batch.
            worker_init_fn (Callable): Function to init each dataloader worker.
            dataset_chunks_per_epoch (int): Number of optimizer epochs used to consume one source epoch.
        """

        self.datasets = datasets
        self.batch_sizes = batch_sizes
        self.num_workers = num_workers
        if prefetch_factor < 1:
            raise ValueError('prefetch_factor must be positive')
        self.prefetch_factor = prefetch_factor
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.worker_init_fn = worker_init_fn
        assert len(self.datasets) > 0
        for dataset in self.datasets:
            assert not isinstance(dataset, IterableDataset), "Not supported"
            # `EpisodeBudget` requires calling set_epoch first to get its length
            self._set_dataset_epoch(dataset, 0)
        self.dataset_chunks_per_epoch = dataset_chunks_per_epoch
        self.source_names = source_names
        self.chunks = [None] * len(datasets)
        if self.source_names is not None:
            assert len(self.source_names) == len(self.datasets), (
                f"source_names length must match datasets length. "
                f"Got len(source_names)={len(self.source_names)} and len(datasets)={len(self.datasets)}"
            )

        source_names = (
            self.source_names if self.source_names is not None else [str(index) for index in range(len(datasets))]
        )
        episode_budgets = [len(dataset) for dataset in self.datasets]
        total_episodes = sum(episode_budgets)
        episode_shares = [budget / total_episodes for budget in episode_budgets]
        logging.info(f"Source episode budgets: {dict(zip(source_names, episode_budgets))}")
        logging.info(f"Source episode shares: {dict(zip(source_names, episode_shares))}")

    def _set_dataset_epoch(self, dataset, epoch: int) -> None:
        dataset.set_epoch(epoch)

    def set_support_selection(self, support_selection: str) -> None:
        assert support_selection in ("random", "retrieval")
        for dataset in self.datasets:
            dataset.set_support_selection(support_selection)

    def get_loader(self, epoch) -> Iterable:
        # One DataLoader with a shared worker pool per rank replaces one loader
        # per source: N sources x num_workers workers per rank previously; now
        # num_workers per rank total. Per-domain episode budgets, source-
        # homogeneous batches, and rank-consistent shuffling are preserved by
        # SourceBatchSampler. The loader is still rebuilt each epoch (no
        # persistent workers) because set_epoch / set_support_selection state must
        # reach the workers with each new loader.
        effective_datasets = []
        for d_idx, (dataset, batch_size) in enumerate(zip(self.datasets, self.batch_sizes)):
            if self.dataset_chunks_per_epoch > 1:
                # Major epoch that loops over entire dataset
                # len(main_epoch) == dataset_chunks_per_epoch * len(epoch)
                main_epoch = epoch // self.dataset_chunks_per_epoch

                # Phase within the main epoch
                local_phase = epoch % self.dataset_chunks_per_epoch

                # Start of new data-epoch or job is resumed after preemption.
                if local_phase == 0 or self.chunks[d_idx] is None:
                    # set seed for dataset epoch
                    # If using EpisodeBudget, this step currently re-samples indices before chunking.
                    self._set_dataset_epoch(dataset, main_epoch)

                    # Separate random generator for subset sampling
                    g = torch.Generator()
                    g.manual_seed(main_epoch)
                    self.chunks[d_idx] = torch.chunk(
                        torch.randperm(len(dataset), generator=g),
                        self.dataset_chunks_per_epoch,
                    )

                effective_datasets.append(Subset(dataset, self.chunks[d_idx][local_phase]))
            else:
                self._set_dataset_epoch(dataset, epoch)
                effective_datasets.append(dataset)

        batch_sampler = SourceBatchSampler(
            [(d_idx, dataset, self.batch_sizes[d_idx]) for d_idx, dataset in enumerate(effective_datasets)],
            shuffle=self.shuffle,
            drop_last=self.drop_last,
        )
        batch_sampler.build(epoch)

        source_names = (
            self.source_names if self.source_names is not None else [str(i) for i in range(len(self.datasets))]
        )
        dispatch_dataset = SourceDispatchDataset(effective_datasets, source_names)
        collate_fn = None
        if self.collate_fn is not None:
            collate_fn = functools.partial(_collate_source_batch, collate_fn=self.collate_fn)
        return DataLoader(
            dispatch_dataset,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            worker_init_fn=self.worker_init_fn,
            multiprocessing_context="spawn" if self.num_workers > 0 else None,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
        )
