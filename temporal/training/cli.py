"""Train Temporal with Python or torchrun."""

import logging
import math
import os
import sys
from argparse import ArgumentParser

import torch.distributed as dist
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from iopath.common.file_io import g_pathmgr
from omegaconf import OmegaConf

from temporal.training.logging import shutdown_logging
from temporal.training.runtime import makedir, register_omegaconf_resolvers

os.environ["HYDRA_FULL_ERROR"] = "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def setup_distributed(master_port: int):
    """Initialize distributed training environment from torchrun env vars."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        # Single GPU mode
        rank = 0
        world_size = 1
        local_rank = 0
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["LOCAL_RANK"] = "0"
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)

    return rank, world_size, local_rank


def _run(args) -> None:
    # Setup distributed
    rank, world_size, local_rank = setup_distributed(args.master_port)

    # Load config
    cfg = compose(config_name=args.config, overrides=args.overrides)

    if cfg.device not in ("cuda", "cpu"):
        raise ValueError("device must be cuda or cpu")
    if cfg.dataset.image_episodes < 1 or cfg.dataset.video_episodes < 0:
        raise ValueError("Use a positive image budget and a nonnegative video budget")
    # Each process handles one episode per update, sharded evenly by source.
    episodes = cfg.dataset.image_episodes + cfg.dataset.video_episodes
    cfg.trainer.max_epochs = math.ceil(cfg.experiment.total_optimizer_steps * world_size / episodes)
    if cfg.dataset.video_episodes == 0:
        train = cfg.trainer.data.train
        train.datasets.pop()
        train.source_names.pop()
        train.batch_sizes.pop()

    # Only rank 0 prints config and saves files
    if rank == 0:
        print("=" * 60)
        print("Temporal training configuration")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg, resolve=True))
        print("=" * 60)

        makedir(cfg.launcher.experiment_log_dir)

        # Save config
        config_path = os.path.join(cfg.launcher.experiment_log_dir, "config.yaml")
        with g_pathmgr.open(config_path, "w") as f:
            f.write(OmegaConf.to_yaml(cfg))

        # Save resolved config
        cfg_resolved = OmegaConf.to_container(cfg, resolve=False)
        cfg_resolved = OmegaConf.create(cfg_resolved)
        resolved_path = os.path.join(cfg.launcher.experiment_log_dir, "config_resolved.yaml")
        with g_pathmgr.open(resolved_path, "w") as f:
            f.write(OmegaConf.to_yaml(cfg_resolved, resolve=True))

        logger.info(f"Rank: {rank}, World Size: {world_size}, Local Rank: {local_rank}")
        logger.info(f"Experiment log dir: {cfg.launcher.experiment_log_dir}")

    # Instantiate and run trainer
    trainer = instantiate(cfg.trainer, _recursive_=False)
    try:
        trainer.run()
    finally:
        shutdown_logging()
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    initialize_config_module("temporal.configs", version_base="1.2")
    register_omegaconf_resolvers()
    parser = ArgumentParser(description="Temporal training with torchrun")
    parser.add_argument(
        "-c",
        "--config",
        required=True,
        type=str,
        help="Hydra config path, for example example",
    )
    parser.add_argument(
        "--master-port",
        type=int,
        default=29500,
        help="TCP rendezvous port for a direct single-process launch; ignored under torchrun",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra overrides, for example experiment.resolution=256",
    )

    _run(parser.parse_args())


if __name__ == "__main__":
    main()
