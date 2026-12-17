"""Training and validation loops used by :class:`temporal.training.trainer.Trainer`."""

import gc
import json
import logging
import math
import os
import time
from collections import OrderedDict
from typing import Dict, List

import torch
import torch.distributed as dist
import torch.nn as nn
from iopath.common.file_io import g_pathmgr

from temporal.data.batching import EpisodeBatch
from temporal.training.constants import CORE_LOSS_KEY
from torch.distributed import barrier
from temporal.training.runtime import (
    AverageMeter,
    MemMeter,
    Phase,
    ProgressMeter,
    get_amp_type,
    human_readable_time,
)


class TrainingLoops:
    def _walltime_reached(self):
        if self.stop_at_unix is None:
            return False
        # Check every ten updates; all ranks stop at the same optimizer boundary.
        reached = torch.tensor(time.time() >= self.stop_at_unix, device=self.device)
        if dist.is_initialized():
            dist.all_reduce(reached, op=dist.ReduceOp.MAX)
        return bool(reached)

    def is_intermediate_val_epoch(self, epoch):
        return epoch % self.val_epoch_freq == 0 and epoch < self.max_epochs - 1

    def _step(
        self,
        batch: EpisodeBatch,
        model: nn.Module,
        phase: str,
    ):
        outputs = model(batch)
        targets = batch.masks
        batch_size = len(batch.img_batch)

        source_name = batch.source_name
        assert isinstance(source_name, str), f"Expected source_name to be string, got {type(source_name)}"
        assert tuple(self.loss.keys()) == ("all",), (
            f"meta-training requires one explicit shared loss, got {tuple(self.loss.keys())}"
        )
        loss = self.loss["all"](outputs, targets)
        loss_str = f"Losses/{phase}_{source_name}_loss"

        loss_log_str = os.path.join("Step_Losses", loss_str)

        # loss contains multiple sub-components we wish to log
        step_losses = {}
        if isinstance(loss, dict):
            loss_for_logging = self._scale_loss_components_for_logging(
                loss,
                self.loss["all"].weight_dict,
            )
            step_losses.update(
                {f"Losses/{phase}_{source_name}_{name}": value for name, value in loss_for_logging.items()}
            )
            # Verbose logging for debugging
            if self.steps[phase] % 10 == 0 and self.distributed_rank == 0:
                logging.info(f"[{phase.upper()}] Step {self.steps[phase]} Weighted loss components:")
                for k, v in loss_for_logging.items():
                    logging.info(f"  {k}: {v.item():.4f}")
            loss = self._log_loss_detailed_and_return_core_loss(
                loss_for_logging,
                loss_log_str,
                self.steps[phase],
            )

        if self.steps[phase] % self.logging_conf.log_scalar_frequency == 0:
            self.logger.log(
                loss_log_str,
                loss,
                self.steps[phase],
            )

        self.steps[phase] += 1

        ret_tuple = {loss_str: loss}, batch_size, step_losses, outputs

        if phase in self.meters and source_name in self.meters[phase]:
            meters_dict = self.meters[phase][source_name]
            if meters_dict is not None:
                for _, meter in meters_dict.items():
                    meter.update(
                        find_stages=outputs,
                        find_metadatas=batch.metadata,
                    )

        return ret_tuple

    @staticmethod
    def _compute_segmentation_metrics_from_batch_outputs(outputs, targets):
        """Score the final unprompted query only, never the support frames."""
        # logits: (O, 1, H, W), targets: (T, O, H, W).
        pred_mask = outputs[-1]["pred_masks_high_res"][:, 0] > 0
        gt_mask = targets[-1].bool()
        if pred_mask.shape != gt_mask.shape:
            raise ValueError(f"Query shape mismatch: {pred_mask.shape} vs {gt_mask.shape}")
        pred_f = pred_mask.float()
        gt_f = gt_mask.float()
        intersection = (pred_f * gt_f).flatten(1).sum(dim=1)
        pred_sum = pred_f.flatten(1).sum(dim=1)
        gt_sum = gt_f.flatten(1).sum(dim=1)
        union = pred_sum + gt_sum - intersection
        denominator = pred_sum + gt_sum
        dice = torch.where(denominator > 0, 2.0 * intersection / denominator, torch.ones_like(denominator))
        iou = torch.where(union > 0, intersection / union, torch.ones_like(union))

        # Positive-query overlap metrics exclude objects absent from the query.
        empty_gt = gt_sum == 0
        dice[empty_gt] = torch.nan
        iou[empty_gt] = torch.nan
        valid_objects = (~empty_gt).sum()

        return {
            "dice_sum": torch.nansum(dice),
            "iou_sum": torch.nansum(iou),
            "pred_fg_ratio_sum": pred_f.flatten(1).mean(dim=1).sum(),
            "valid_objects": valid_objects.to(torch.float32),
            "query_objects": torch.tensor(pred_f.shape[0], dtype=torch.float32, device=pred_f.device),
        }

    def run_train(self):
        while self.epoch < self.max_epochs and (
            self.max_train_steps is None or self.steps[Phase.TRAIN] < self.max_train_steps
        ):
            if self.epoch == self.retrieval_start_epoch and self.retrieval_start_epoch > 0:
                self.save_checkpoint(self.epoch, ["pre_retrieval_final"])
                barrier()
            support_selection = (
                self.support_selection_before_retrieval
                if self.epoch < self.retrieval_start_epoch
                else self.support_selection_after_retrieval
            )
            self.train_dataset.set_support_selection(support_selection)
            logging.info(
                f"Training curriculum epoch={self.epoch}: support_selection={support_selection}; "
                "within-volume datasets retain indexed slice supports"
            )
            dataloader = self.train_dataset.get_loader(epoch=int(self.epoch))
            barrier()
            outs = self.train_epoch(dataloader)
            self.logger.log_dict(outs, self.epoch)  # Logged only on rank 0

            # log train to text file.
            if self.distributed_rank == 0:
                with g_pathmgr.open(
                    os.path.join(self.logging_conf.log_dir, "train_stats.json"),
                    "a",
                ) as f:
                    f.write(json.dumps(outs) + "\n")

            if self.stop_requested:
                # A partial epoch resumes at its current epoch counter. Adam
                # moments, scaler and the completed optimizer-step count survive.
                self.save_checkpoint(self.epoch)
                barrier()
                logging.info('Saved continuation checkpoint before the daily walltime limit')
                return

            # Save checkpoint before validating
            self.save_checkpoint(self.epoch + 1)

            del dataloader
            gc.collect()

            # Run val, not running on last epoch since will run after the
            # loop anyway
            last_update = self.max_train_steps is not None and self.steps[Phase.TRAIN] >= self.max_train_steps
            if not last_update and self.is_intermediate_val_epoch(self.epoch):
                self.run_val()
                if self.stop_requested:
                    self.save_checkpoint(self.epoch + 1)
                    barrier()
                    return

            if self.distributed_rank == 0:
                self.best_meter_values.update(self._get_trainer_state("train"))
                with g_pathmgr.open(
                    os.path.join(self.logging_conf.log_dir, "best_stats.json"),
                    "a",
                ) as f:
                    f.write(json.dumps(self.best_meter_values) + "\n")

            self.epoch += 1
        # epoch was incremented in the loop but the val step runs out of the loop
        self.epoch -= 1

    def run_val(self):
        if not self.val_dataset:
            return

        dataloader = self.val_dataset.get_loader(epoch=int(self.epoch))
        outs = self.val_epoch(dataloader, phase=Phase.VAL)
        del dataloader
        gc.collect()
        if self.stop_requested:
            return
        self.logger.log_dict(outs, self.epoch)  # Logged only on rank 0

        if self.distributed_rank == 0:
            with g_pathmgr.open(
                os.path.join(self.logging_conf.log_dir, "val_stats.json"),
                "a",
            ) as f:
                f.write(json.dumps(outs) + "\n")

    def val_epoch(self, val_loader, phase):
        batch_time = AverageMeter("Batch Time", self.device, ":.2f")
        data_time = AverageMeter("Data Time", self.device, ":.2f")
        mem = MemMeter("Mem (GB)", self.device, ":.2f")

        iters_per_epoch = len(val_loader)

        curr_phases = [phase]
        curr_models = [self.model]

        loss_names = []
        for p in curr_phases:
            for key in self.loss.keys():
                loss_names.append(f"Losses/{p}_{key}_loss")

        loss_mts = OrderedDict([(name, AverageMeter(name, self.device, ":.2e")) for name in loss_names])
        extra_loss_mts = {}
        dataset_loss_mts = {}
        # [dice sum, IoU sum, predicted-foreground sum, positive-query objects, all query objects]
        val_metric_totals = torch.zeros(5, dtype=torch.float64, device=self.device)
        val_metrics_by_dataset = {}

        for model in curr_models:
            model.eval()

        progress = ProgressMeter(
            iters_per_epoch,
            [batch_time, data_time, mem, self.time_elapsed_meter, *loss_mts.values()],
            self._get_meters(curr_phases),
            prefix="Val Epoch: [{}]".format(self.epoch),
        )

        end = time.time()

        for data_iter, batch in enumerate(val_loader):
            # measure data loading time
            data_time.update(time.time() - end)

            batch = batch.to(self.device, non_blocking=True)

            # compute output
            with torch.no_grad():
                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=(self.optim_conf.amp.enabled if self.optim_conf else False),
                    dtype=(get_amp_type(self.optim_conf.amp.amp_dtype) if self.optim_conf else None),
                ):
                    for phase, model in zip(curr_phases, curr_models):
                        loss_dict, batch_size, extra_losses, outputs = self._step(
                            batch,
                            model,
                            phase,
                        )

                        seg_metrics = self._compute_segmentation_metrics_from_batch_outputs(
                            outputs=outputs,
                            targets=batch.masks,
                        )
                        batch_key = batch.source_name
                        metric_values = torch.stack(
                            [
                                seg_metrics["dice_sum"],
                                seg_metrics["iou_sum"],
                                seg_metrics["pred_fg_ratio_sum"],
                                seg_metrics["valid_objects"],
                                seg_metrics["query_objects"],
                            ]
                        ).to(torch.float64)
                        val_metric_totals += metric_values
                        if batch_key not in val_metrics_by_dataset:
                            val_metrics_by_dataset[batch_key] = torch.zeros_like(val_metric_totals)
                        val_metrics_by_dataset[batch_key] += metric_values

                        assert len(loss_dict) == 1
                        loss_key, loss = loss_dict.popitem()

                        if loss_key not in loss_mts:
                            loss_mts[loss_key] = AverageMeter(loss_key, self.device, ":.2e")
                        loss_mts[loss_key].update(loss.item(), batch_size)
                        if batch_key not in dataset_loss_mts:
                            dataset_loss_mts[batch_key] = AverageMeter(
                                f"Losses/{phase}_{batch_key}_loss_epoch",
                                self.device,
                                ":.2e",
                            )
                        dataset_loss_mts[batch_key].update(loss.item(), batch_size)

                        for k, v in extra_losses.items():
                            if k not in extra_loss_mts:
                                extra_loss_mts[k] = AverageMeter(k, self.device, ":.2e")
                            extra_loss_mts[k].update(v.item(), batch_size)

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            self.time_elapsed_meter.update(time.time() - self.start_time + self.ckpt_time_elapsed)

            if self.device.type == "cuda":
                mem.update(reset_peak_usage=True)

            if data_iter % self.logging_conf.log_freq == 0:
                progress.display(data_iter)

            if data_iter % self.logging_conf.log_scalar_frequency == 0:
                # Log progress meters.
                for progress_meter in progress.meters:
                    self.logger.log(
                        os.path.join("Step_Stats", phase, progress_meter.name),
                        progress_meter.val,
                        self.steps[Phase.VAL],
                    )

            if data_iter % 10 == 0:
                dist.barrier()
                if self._walltime_reached():
                    self.stop_requested = True
                    self._reset_meters(curr_phases)
                    return None

        self.est_epoch_time[phase] = batch_time.avg * iters_per_epoch
        self._log_timers(phase)

        out_dict = self._log_meters_and_save_best_ckpts(curr_phases)

        for k, v in loss_mts.items():
            out_dict[k] = v.avg
        for k, v in extra_loss_mts.items():
            out_dict[k] = v.avg

        dist.all_reduce(val_metric_totals)
        for dataset_key in sorted(val_metrics_by_dataset):
            dist.all_reduce(val_metrics_by_dataset[dataset_key])

        assert val_metric_totals[3] > 0, "validation produced no positive query objects"
        assert val_metric_totals[4] > 0, "validation produced no query objects"
        out_dict["Metrics/val_dice_micro"] = (val_metric_totals[0] / val_metric_totals[3]).item()
        out_dict["Metrics/val_iou_micro"] = (val_metric_totals[1] / val_metric_totals[3]).item()
        out_dict["Metrics/val_pred_fg_ratio"] = (val_metric_totals[2] / val_metric_totals[4]).item()
        out_dict["Metrics/val_positive_query_objects"] = val_metric_totals[3].item()
        out_dict["Metrics/val_query_objects"] = val_metric_totals[4].item()
        dataset_dice = []
        dataset_iou = []
        for dataset_key in sorted(val_metrics_by_dataset):
            dataset_metrics = val_metrics_by_dataset[dataset_key]
            assert dataset_metrics[3] > 0, f"{dataset_key} validation produced no positive query objects"
            assert dataset_metrics[4] > 0, f"{dataset_key} validation produced no query objects"
            out_dict[f"Metrics/val_dice/{dataset_key}"] = (dataset_metrics[0] / dataset_metrics[3]).item()
            out_dict[f"Metrics/val_iou/{dataset_key}"] = (dataset_metrics[1] / dataset_metrics[3]).item()
            dataset_dice.append(out_dict[f"Metrics/val_dice/{dataset_key}"])
            dataset_iou.append(out_dict[f"Metrics/val_iou/{dataset_key}"])
            out_dict[f"Metrics/val_pred_fg_ratio/{dataset_key}"] = (dataset_metrics[2] / dataset_metrics[4]).item()
            out_dict[f"Metrics/val_positive_query_objects/{dataset_key}"] = dataset_metrics[3].item()
            out_dict[f"Metrics/val_query_objects/{dataset_key}"] = dataset_metrics[4].item()
            out_dict[f"Losses/{phase}_{dataset_key}_loss_epoch"] = dataset_loss_mts[dataset_key].avg
        out_dict["Metrics/val_dice"] = sum(dataset_dice) / len(dataset_dice)
        out_dict["Metrics/val_iou"] = sum(dataset_iou) / len(dataset_iou)
        best_metric_key = "Metrics/val_dice"
        if (
            best_metric_key not in self.best_meter_values
            or out_dict[best_metric_key] > self.best_meter_values[best_metric_key]
        ):
            self.best_meter_values[best_metric_key] = out_dict[best_metric_key]
            self.save_checkpoint(self.epoch + 1, ["best_val_dice"])

        for phase in curr_phases:
            out_dict.update(self._get_trainer_state(phase))
        self._reset_meters(curr_phases)
        for dataset_key in sorted(val_metrics_by_dataset):
            logging.info(
                f"[VAL][Dataset={dataset_key}] "
                f"dice={out_dict[f'Metrics/val_dice/{dataset_key}']:.4f}, "
                f"iou={out_dict[f'Metrics/val_iou/{dataset_key}']:.4f}, "
                f"loss={out_dict[f'Losses/{phase}_{dataset_key}_loss_epoch']:.4e}, "
                f"positive_queries={out_dict[f'Metrics/val_positive_query_objects/{dataset_key}']:.0f}"
            )
        logging.info(f"Meters: {out_dict}")
        return out_dict

    def _get_trainer_state(self, phase):
        return {
            "Trainer/where": self.where,
            "Trainer/epoch": self.epoch,
            f"Trainer/steps_{phase}": self.steps[phase],
        }

    def train_epoch(self, train_loader):
        # Init stat meters
        batch_time_meter = AverageMeter("Batch Time", self.device, ":.2f")
        data_time_meter = AverageMeter("Data Time", self.device, ":.2f")
        mem_meter = MemMeter("Mem (GB)", self.device, ":.2f")
        data_times = []
        phase = Phase.TRAIN

        iters_per_epoch = len(train_loader)

        loss_names = []
        for batch_key in self.loss.keys():
            loss_names.append(f"Losses/{phase}_{batch_key}_loss")

        loss_mts = OrderedDict([(name, AverageMeter(name, self.device, ":.2e")) for name in loss_names])
        extra_loss_mts = {}
        dataset_loss_mts = {}
        dataset_extra_loss_mts = {}

        progress = ProgressMeter(
            iters_per_epoch,
            [
                batch_time_meter,
                data_time_meter,
                mem_meter,
                self.time_elapsed_meter,
                *loss_mts.values(),
            ],
            self._get_meters([phase]),
            prefix="Train Epoch: [{}]".format(self.epoch),
        )

        # Model training loop
        self.model.train()
        end = time.time()

        for data_iter, batch in enumerate(train_loader):
            if self.max_train_steps is not None and self.steps[phase] >= self.max_train_steps:
                break
            # measure data loading time
            data_time_meter.update(time.time() - end)
            data_times.append(data_time_meter.val)
            batch = batch.to(self.device, non_blocking=True)  # move tensors in a tensorclass

            step_info = self._run_step(batch, phase, loss_mts, extra_loss_mts)
            batch_key = step_info["batch_key"]
            batch_loss = step_info["loss"]
            batch_size = step_info["batch_size"]

            if batch_key not in dataset_loss_mts:
                dataset_loss_mts[batch_key] = AverageMeter(
                    f"Losses/{phase}_{batch_key}_loss_epoch",
                    self.device,
                    ":.2e",
                )
            dataset_loss_mts[batch_key].update(batch_loss, batch_size)

            if batch_key not in dataset_extra_loss_mts:
                dataset_extra_loss_mts[batch_key] = {}
            for extra_name, extra_val in step_info["extra_losses"].items():
                if extra_name not in dataset_extra_loss_mts[batch_key]:
                    dataset_extra_loss_mts[batch_key][extra_name] = AverageMeter(
                        f"{extra_name}_epoch/{batch_key}",
                        self.device,
                        ":.2e",
                    )
                dataset_extra_loss_mts[batch_key][extra_name].update(extra_val, batch_size)

            # compute gradient and do optim step
            exact_epoch = self.epoch + float(data_iter) / iters_per_epoch
            optimizer_step = self.steps[phase] - 1
            if self.max_train_steps is None:
                self.where = float(exact_epoch) / self.max_epochs
            else:
                self.where = optimizer_step / self.max_train_steps
            assert 0 <= self.where < 1.0
            self.optim.step_schedulers(self.where, step=optimizer_step)

            # Log schedulers
            if data_iter % self.logging_conf.log_scalar_frequency == 0:
                for j, param_group in enumerate(self.optim.optimizer.param_groups):
                    for option in self.optim.schedulers[j]:
                        optim_prefix = "" + f"{j}_" if len(self.optim.optimizer.param_groups) > 1 else ""
                        self.logger.log(
                            os.path.join("Optim", f"{optim_prefix}", option),
                            param_group[option],
                            self.steps[phase],
                        )

            # Clipping gradients and detecting diverging gradients
            if self.gradient_clipper is not None:
                self.scaler.unscale_(self.optim.optimizer)
                self.gradient_clipper(model=self.model)

            if self.gradient_logger is not None:
                self.gradient_logger(self.model, rank=self.distributed_rank, where=self.where)

            # Optimizer step: the scaler will make sure gradients are not
            # applied if the gradients are infinite
            self.scaler.step(self.optim.optimizer)
            self.scaler.update()

            # Checkpoint cadence is expressed in local optimizer iterations.
            # All ranks participate so rank zero can write a consistent state.
            iteration = self.steps[phase]
            if (
                self.checkpoint_conf.save_freq > 0
                and iteration % self.checkpoint_conf.save_freq == 0
            ) or iteration in self.checkpoint_conf.save_list:
                self.save_checkpoint(
                    self.epoch,
                    ["checkpoint", f"checkpoint_{iteration}"],
                )
                barrier()

            if iteration % 10 == 0 and self._walltime_reached():
                self.stop_requested = True
                break

            # measure elapsed time
            batch_time_meter.update(time.time() - end)
            end = time.time()

            self.time_elapsed_meter.update(time.time() - self.start_time + self.ckpt_time_elapsed)

            if self.device.type == "cuda":
                mem_meter.update(reset_peak_usage=True)
            if data_iter % self.logging_conf.log_freq == 0:
                progress.display(data_iter)
                logging.info(
                    f"[TRAIN][Dataset={batch_key}] iter={data_iter}/{iters_per_epoch} loss={batch_loss:.4e}"
                )

            if data_iter % self.logging_conf.log_scalar_frequency == 0:
                # Log progress meters.
                for progress_meter in progress.meters:
                    self.logger.log(
                        os.path.join("Step_Stats", phase, progress_meter.name),
                        progress_meter.val,
                        self.steps[phase],
                    )

        self.est_epoch_time[Phase.TRAIN] = batch_time_meter.avg * iters_per_epoch
        self._log_timers(Phase.TRAIN)
        self._log_sync_data_times(Phase.TRAIN, data_times)

        out_dict = self._log_meters_and_save_best_ckpts([Phase.TRAIN])

        for k, v in loss_mts.items():
            out_dict[k] = v.avg
        for k, v in extra_loss_mts.items():
            out_dict[k] = v.avg
        for dataset_key in sorted(dataset_loss_mts.keys()):
            out_dict[f"Losses/{phase}_{dataset_key}_loss_epoch"] = dataset_loss_mts[dataset_key].avg
            for extra_name, meter in dataset_extra_loss_mts[dataset_key].items():
                out_dict[f"{extra_name}_epoch/{dataset_key}"] = meter.avg
        out_dict.update(self._get_trainer_state(phase))
        for dataset_key in sorted(dataset_loss_mts.keys()):
            logging.info(
                f"[TRAIN][Dataset={dataset_key}] epoch_loss={out_dict[f'Losses/{phase}_{dataset_key}_loss_epoch']:.4e}"
            )
        logging.info(f"Losses and meters: {out_dict}")
        self._reset_meters([phase])
        return out_dict

    def _log_sync_data_times(self, phase, data_times):
        times = torch.tensor(data_times, device=self.device)
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        data_times = times.tolist()
        steps = range(self.steps[phase] - len(data_times), self.steps[phase])
        for step, data_time in zip(steps, data_times):
            if step % self.logging_conf.log_scalar_frequency == 0:
                self.logger.log(
                    os.path.join("Step_Stats", phase, "Data Time Synced"),
                    data_time,
                    step,
                )

    def _run_step(
        self,
        batch: EpisodeBatch,
        phase: str,
        loss_mts: Dict[str, AverageMeter],
        extra_loss_mts: Dict[str, AverageMeter],
        raise_on_error: bool = True,
    ):
        """
        Run the forward / backward
        """

        # it's important to set grads to None, especially with Adam since 0
        # grads will also update a model even if the step doesn't produce
        # gradients
        self.optim.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=self.device.type,
            enabled=self.optim_conf.amp.enabled,
            dtype=get_amp_type(self.optim_conf.amp.amp_dtype),
        ):
            loss_dict, batch_size, extra_losses, outputs = self._step(
                batch,
                self.model,
                phase,
            )

        assert len(loss_dict) == 1
        loss_key, loss = loss_dict.popitem()

        if not math.isfinite(loss.item()):
            error_msg = f"Loss is {loss.item()}, attempting to stop training"
            logging.error(error_msg)
            if raise_on_error:
                raise FloatingPointError(error_msg)
            else:
                return

        self.scaler.scale(loss).backward()
        if loss_key not in loss_mts:
            loss_mts[loss_key] = AverageMeter(loss_key, self.device, ":.2e")
        loss_mts[loss_key].update(loss.item(), batch_size)
        for extra_loss_key, extra_loss in extra_losses.items():
            if extra_loss_key not in extra_loss_mts:
                extra_loss_mts[extra_loss_key] = AverageMeter(extra_loss_key, self.device, ":.2e")
            extra_loss_mts[extra_loss_key].update(extra_loss.item(), batch_size)
        return {
            "batch_key": batch.source_name,
            "loss_key": loss_key,
            "loss": loss.item(),
            "batch_size": batch_size,
            "extra_losses": {k: v.item() for k, v in extra_losses.items()},
        }

    def _log_meters_and_save_best_ckpts(self, phases: List[str]):
        logging.info("Synchronizing meters")
        out_dict = {}
        checkpoint_save_keys = []
        for key, meter in self._get_meters(phases).items():
            meter_output = meter.compute_synced()
            is_better_check = meter.is_better

            for meter_subkey, meter_value in meter_output.items():
                out_dict[os.path.join("Meters_train", key, meter_subkey)] = meter_value

                if is_better_check is None:
                    continue

                tracked_meter_key = os.path.join(key, meter_subkey)
                if tracked_meter_key not in self.best_meter_values or is_better_check(
                    meter_value,
                    self.best_meter_values[tracked_meter_key],
                ):
                    self.best_meter_values[tracked_meter_key] = meter_value

                    if (
                        self.checkpoint_conf.save_best_meters is not None
                        and key in self.checkpoint_conf.save_best_meters
                    ):
                        checkpoint_save_keys.append(tracked_meter_key.replace("/", "_"))

        if len(checkpoint_save_keys) > 0:
            self.save_checkpoint(self.epoch + 1, checkpoint_save_keys)

        return out_dict

    def _log_timers(self, phase):
        time_remaining = 0
        epochs_remaining = self.max_epochs - self.epoch - 1
        val_epochs_remaining = sum(n % self.val_epoch_freq == 0 for n in range(self.epoch, self.max_epochs))

        # Adding the guaranteed val run at the end if val_epoch_freq doesn't coincide with
        # the end epoch.
        if (self.max_epochs - 1) % self.val_epoch_freq != 0:
            val_epochs_remaining += 1

        # Remove the current val run from estimate
        if phase == Phase.VAL:
            val_epochs_remaining -= 1

        time_remaining += (
            epochs_remaining * self.est_epoch_time[Phase.TRAIN] + val_epochs_remaining * self.est_epoch_time[Phase.VAL]
        )

        self.logger.log(
            os.path.join("Step_Stats", phase, self.time_elapsed_meter.name),
            self.time_elapsed_meter.val,
            self.steps[phase],
        )

        logging.info(f"Estimated time remaining: {human_readable_time(time_remaining)}")

    def _reset_meters(self, phases: str) -> None:
        for meter in self._get_meters(phases).values():
            meter.reset()

    def _check_validation_sources(self, source_names, phase):
        if source_names is not None:
            assert len(source_names) == len(set(source_names)), f"duplicate validation source names: {source_names}"

            if self.meters_conf is not None and phase in self.meters_conf:
                meter_sources = set(self.meters_conf[phase])
                assert set(source_names) == meter_sources, (
                    "validation sources do not match meter sources"
                    f"\nMissing in meters: {set(source_names) - meter_sources}"
                    f"\nMissing in validation data: {meter_sources - set(source_names)}"
                )

            if self.loss_conf is not None:
                assert tuple(self.loss_conf.keys()) == ("all",), (
                    f"meta-training validation requires one shared loss, got {tuple(self.loss_conf.keys())}"
                )

    @staticmethod
    def _scale_loss_components_for_logging(loss, weight_dict):
        return {key: value if key == CORE_LOSS_KEY else value * weight_dict[key] for key, value in loss.items()}

    def _log_loss_detailed_and_return_core_loss(self, loss, loss_str, step):
        core_loss = loss.pop(CORE_LOSS_KEY)
        if step % self.logging_conf.log_scalar_frequency == 0:
            for k in loss:
                log_str = os.path.join(loss_str, k)
                self.logger.log(log_str, loss[k], step)
        return core_loss
