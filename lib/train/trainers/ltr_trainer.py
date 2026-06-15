import os
from collections import OrderedDict
from lib.train.trainers import BaseTrainer
from lib.train.admin import AverageMeter, StatValue
from lib.train.admin import TensorboardWriter
import torch
import time
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast, GradScaler
from torch.optim.swa_utils import AveragedModel
import lib.utils.misc as misc
from lib.train.admin import multigpu
import glob
import traceback
import random
import numpy as np


class LTRTrainer(BaseTrainer):
    def __init__(
        self, actor, loaders, optimizer, settings, lr_scheduler=None, use_amp=False
    ):
        """
        args:
            actor - The actor for training the network
            loaders - list of dataset loaders, e.g. [train_loader, val_loader]. In each epoch, the trainer runs one
                        epoch for each loader.
            optimizer - The optimizer used for training, e.g. Adam
            settings - Training settings
            lr_scheduler - Learning rate scheduler
        """
        super().__init__(actor, loaders, optimizer, settings, lr_scheduler)
        self._set_default_settings()

        # Initialize statistics variables
        self.stats = OrderedDict({loader.name: None for loader in self.loaders})

        # Initialize tensorboard
        if settings.local_rank in [-1, 0]:
            tensorboard_writer_dir = os.path.join(
                self.settings.env.tensorboard_dir, self.settings.project_path
            )
            if not os.path.exists(tensorboard_writer_dir):
                os.makedirs(tensorboard_writer_dir)
            self.tensorboard_writer = TensorboardWriter(
                tensorboard_writer_dir, [l.name for l in loaders]
            )

        self.move_data_to_gpu = getattr(settings, "move_data_to_gpu", True)
        self.settings = settings
        self.use_amp = use_amp
        if use_amp:
            self.scaler = GradScaler("cuda")

    def _set_default_settings(self):
        # Dict of all default values
        default = {"print_interval": 10, "print_stats": None, "description": ""}

        for param, default_value in default.items():
            if getattr(self.settings, param, None) is None:
                setattr(self.settings, param, default_value)

    def cycle_dataset(self, loader):
        """Do a cycle of training or validation."""

        self.actor.train(loader.training)
        torch.set_grad_enabled(loader.training)

        # '''fix the normalization layers in the pretrained seqtrackv1 model'''
        # if self.settings.fix_norm:
        #     self.actor.fix_norms()

        self._init_timing()
        print("Current Epoch: ", self.epoch)
        # print(loader.training)

        for i, data in enumerate(loader, 1):
            if self.move_data_to_gpu:
                data = data.to(self.device)

            data["epoch"] = self.epoch
            data["settings"] = self.settings
            # forward pass
            if not self.use_amp:
                loss, stats = self.actor(data)
            else:
                with autocast():
                    loss, stats = self.actor(data)

            # backward pass and update weights
            if loader.training:
                self.optimizer.zero_grad()
                if not self.use_amp:
                    loss.backward()
                    if self.settings.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.actor.net.parameters(), self.settings.grad_clip_norm
                        )
                    self.optimizer.step()
                else:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            torch.cuda.synchronize()

            # update statistics
            batch_size = data["template_images"].shape[loader.stack_dim]
            self._update_stats(stats, batch_size, loader)

            # print statistics
            self._print_stats(i, loader, batch_size)

    def train_epoch(self):
        """Do one epoch for each loader."""
        for loader in self.loaders:
            if self.epoch % loader.epoch_interval == 0:
                # 2021.1.10 Set epoch
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(self.epoch)
                self.cycle_dataset(loader)

        self._stats_new_epoch()
        if self.settings.local_rank in [-1, 0]:
            self._write_tensorboard()

    def _init_timing(self):
        self.num_frames = 0
        self.start_time = time.time()
        self.prev_time = self.start_time

    def _update_stats(self, new_stats: OrderedDict, batch_size, loader):
        # Initialize stats if not initialized yet
        if loader.name not in self.stats.keys() or self.stats[loader.name] is None:
            self.stats[loader.name] = OrderedDict(
                {name: AverageMeter() for name in new_stats.keys()}
            )

        for name, val in new_stats.items():
            if name not in self.stats[loader.name].keys():
                self.stats[loader.name][name] = AverageMeter()
            self.stats[loader.name][name].update(val, batch_size)

    def _print_stats(self, i, loader, batch_size):
        self.num_frames += batch_size
        current_time = time.time()
        batch_fps = batch_size / (current_time - self.prev_time)
        average_fps = self.num_frames / (current_time - self.start_time)
        self.prev_time = current_time
        if i % self.settings.print_interval == 0 or i == loader.__len__():
            print_str = "[%s: %d, %d / %d] " % (
                loader.name,
                self.epoch,
                i,
                loader.__len__(),
            )
            print_str += "FPS: %.1f (%.1f)  ,  " % (average_fps, batch_fps)
            for name, val in self.stats[loader.name].items():
                if (
                    self.settings.print_stats is None
                    or name in self.settings.print_stats
                ):
                    if hasattr(val, "avg"):
                        print_str += "%s: %.5f  ,  " % (name, val.avg)

            print(print_str[:-5])
            log_str = print_str[:-5] + "\n"
            if misc.is_main_process():
                # print(self.settings.log_file)
                with open(self.settings.log_file, "a") as f:
                    f.write(log_str)

    def _stats_new_epoch(self):
        # Record learning rate
        for loader in self.loaders:
            if loader.training:
                try:
                    lr_list = self.lr_scheduler.get_last_lr()
                except:
                    lr_list = self.lr_scheduler._get_lr(self.epoch)
                for i, lr in enumerate(lr_list):
                    var_name = "LearningRate/group{}".format(i)
                    if var_name not in self.stats[loader.name].keys():
                        self.stats[loader.name][var_name] = StatValue()
                    self.stats[loader.name][var_name].update(lr)

        for loader_stats in self.stats.values():
            if loader_stats is None:
                continue
            for stat_value in loader_stats.values():
                if hasattr(stat_value, "new_epoch"):
                    stat_value.new_epoch()

    def _write_tensorboard(self):
        if self.epoch == 1:
            self.tensorboard_writer.write_info(
                self.settings.script_name, self.settings.description
            )

        self.tensorboard_writer.write_epoch(self.stats, self.epoch)


class LTRTrainer_adapt(BaseTrainer):
    def __init__(
        self,
        actor,
        loaders,
        optimizer,
        optimizer_adapt,
        settings,
        lr_scheduler=None,
        lr_scheduler_adapt=None,
        use_amp=False,
        loader_val=None,
    ):
        """
        args:
            actor - The actor for training the network
            loaders - list of dataset loaders, e.g. [train_loader, val_loader]. In each epoch, the trainer runs one
                        epoch for each loader.
            optimizer - The optimizer used for training, e.g. Adam
            settings - Training settings
            lr_scheduler - Learning rate scheduler
        """
        super().__init__(actor, loaders, optimizer, settings, lr_scheduler)
        self._set_default_settings()

        # Initialize statistics variables
        self.stats = OrderedDict({loader.name: None for loader in self.loaders})

        # Initialize tensorboard
        if settings.local_rank in [-1, 0]:
            tensorboard_writer_dir = os.path.join(
                self.settings.env.tensorboard_dir, self.settings.project_path
            )
            if not os.path.exists(tensorboard_writer_dir):
                os.makedirs(tensorboard_writer_dir)
            self.tensorboard_writer = TensorboardWriter(
                tensorboard_writer_dir, [l.name for l in loaders]
            )

        self.move_data_to_gpu = getattr(settings, "move_data_to_gpu", True)
        self.settings = settings
        self.use_amp = use_amp
        if use_amp:
            self.scaler = GradScaler("cuda")

        self.optimizer_adapt = optimizer_adapt
        self.lr_scheduler_adapt = lr_scheduler_adapt
        self.best_val_loss = float("inf")
        self.loader_val = loader_val
        self.best_epoch_in_window = -1
        # IoU-based selection
        self.best_val_iou = -float("inf")
        self.best_val_iou_epoch = -1
        self.global_best_val_iou = -float("inf")
        self.global_best_epoch = -1
        # Last epoch stats for CSV / gap
        self.last_train_loss = 0.0
        self.last_train_iou = 0.0
        self.last_val_loss = 0.0
        self.last_val_iou = 0.0
        # SWA (Stochastic Weight Averaging) — running average of weights
        self.swa_start_epoch = (
            20  # start averaging from epoch 20 (flattest tail plateau)
        )
        self.swa_model = None  # AveragedModel, created lazily

    def _log_val_loss(self, epoch, val_loss, val_iou):
        import csv

        path = os.path.join(
            self._checkpoint_dir, self.settings.project_path, "val_log.csv"
        )
        if epoch == 1:
            with open(path, "w") as f:
                csv.writer(f).writerow(
                    [
                        "epoch",
                        "train_loss",
                        "train_iou",
                        "val_loss",
                        "val_iou",
                        "gap_loss",
                        "gap_iou",
                    ]
                )
        with open(path, "a") as f:
            gap_loss = self.last_train_loss - val_loss
            gap_iou = self.last_train_iou - val_iou
            csv.writer(f).writerow(
                [
                    epoch,
                    f"{self.last_train_loss:.4f}",
                    f"{self.last_train_iou:.4f}",
                    f"{val_loss:.4f}",
                    f"{val_iou:.4f}",
                    f"{gap_loss:+.4f}",
                    f"{gap_iou:+.4f}",
                ]
            )

    def _set_default_settings(self):
        # Dict of all default values
        default = {"print_interval": 10, "print_stats": None, "description": ""}

        for param, default_value in default.items():
            if getattr(self.settings, param, None) is None:
                setattr(self.settings, param, default_value)

    def train(
        self,
        max_epochs,
        load_latest=False,
        fail_safe=True,
        load_previous_ckpt=False,
        distill=False,
    ):
        epoch = -1
        num_tries = 1
        for i in range(num_tries):
            try:
                if load_latest:
                    self.load_checkpoint()
                    # print(f" {[group['lr'] for group in self.optimizer.param_groups]}")
                    # print(f"Resumed LR adapt: {[group['lr'] for group in self.optimizer_adapt.param_groups]}")
                if load_previous_ckpt:
                    directory = "{}/{}".format(
                        self._checkpoint_dir, self.settings.project_path_prv
                    )
                    self.load_state_dict(directory)
                if distill:
                    directory_teacher = "{}/{}".format(
                        self._checkpoint_dir, self.settings.project_path_teacher
                    )
                    self.load_state_dict(directory_teacher, distill=True)

                # Dynamic print interval: exactly 5 prints per epoch
                for loader in self.loaders:
                    if loader.training:
                        total_batches = loader.__len__()
                        self.settings.print_interval = max(1, total_batches // 5)
                        break

                for epoch in range(self.epoch + 1, max_epochs + 1):
                    self.epoch = epoch

                    self.train_epoch()

                    if self.lr_scheduler is not None:
                        if self.settings.scheduler_type != "cosine":
                            self.lr_scheduler.step()
                        else:
                            self.lr_scheduler.step(epoch - 1)
                    if self.lr_scheduler_adapt is not None:
                        if self.settings.scheduler_type != "cosine":
                            self.lr_scheduler_adapt.step()
                        else:
                            self.lr_scheduler_adapt.step(epoch - 1)

                    # SWA: update running average of weights
                    if epoch >= self.swa_start_epoch:
                        net = (
                            self.actor.net.module
                            if multigpu.is_multi_gpu(self.actor.net)
                            else self.actor.net
                        )
                        if self.swa_model is None:
                            self.swa_model = AveragedModel(net)
                        else:
                            self.swa_model.update_parameters(net)

                    if self.settings.local_rank in [-1, 0]:
                        if self._checkpoint_dir:
                            # --- run validation ---
                            val_loss, val_iou = self.val_epoch()
                            self.last_val_loss = val_loss
                            self.last_val_iou = val_iou
                            self._log_val_loss(epoch, val_loss, val_iou)

                            print(
                                f"[Epoch {epoch}] Validation — Loss: {val_loss:.4f}, IoU: {val_iou:.4f}"
                            )
                            print(
                                f"[Epoch {epoch}] Gap — Loss: {self.last_train_loss - val_loss:+.4f}, IoU: {self.last_train_iou - val_iou:+.4f}"
                            )

                            # Track best within window (don't save yet)
                            if val_iou > self.best_val_iou:
                                self.best_val_iou = val_iou
                                self.best_val_iou_epoch = epoch
                                print(
                                    f"[Epoch {epoch}] → Window best so far (IoU {val_iou:.4f})"
                                )

                            # Global best by IoU (never resets)
                            if val_iou > self.global_best_val_iou:
                                self.global_best_val_iou = val_iou
                                self.global_best_epoch = epoch
                                self.save_checkpoint(is_global_best=True)
                                print(
                                    f"[Epoch {epoch}] → Global best (IoU {val_iou:.4f})"
                                )

                            # Save window best on close (every 10 epochs or at max_epochs)
                            is_window_close = (epoch % 10 == 0) or (epoch == max_epochs)
                            if is_window_close and self.best_val_iou_epoch > 0:
                                self.save_checkpoint(is_window_best=True)
                                print(
                                    f"[Epoch {epoch}] → Window closed (best IoU {self.best_val_iou:.4f} at epoch {self.best_val_iou_epoch})"
                                )
                                self.best_val_iou = -float("inf")
                                self.best_val_iou_epoch = -1

                            if epoch == max_epochs:
                                self.save_checkpoint(is_last=True)
                                print(f"[Epoch {epoch}] → Last epoch checkpoint saved")

                # --- SWA finalization: load averaged weights, update BN, save ---
                if self.swa_model is not None and self.settings.local_rank in [-1, 0]:
                    net = (
                        self.actor.net.module
                        if multigpu.is_multi_gpu(self.actor.net)
                        else self.actor.net
                    )
                    swa_net = (
                        self.swa_model.module
                        if hasattr(self.swa_model, "module")
                        else self.swa_model
                    )
                    # Temporarily load SWA weights into net
                    orig_state = {k: v.clone() for k, v in net.state_dict().items()}
                    net.load_state_dict(swa_net.state_dict())
                    # Custom BN update: val loader yields dicts, not (img, target) tuples
                    # so PyTorch's update_bn() would crash. Run forward passes through
                    # actor which properly unpacks data for the model.
                    net.train()
                    with torch.no_grad():
                        for data in self.loader_val:
                            try:
                                if self.move_data_to_gpu:
                                    data = data.to(self.device)
                                data["epoch"] = self.epoch
                                data["settings"] = self.settings
                                self.actor(data)
                            except Exception as e:
                                print(
                                    f"[SWA BN update] Skipping batch due to error: {e}"
                                )
                                continue
                    net.eval()
                    # Save SWA checkpoint (only if we have a checkpoint_dir)
                    if self._checkpoint_dir:
                        directory = "{}/{}".format(
                            self._checkpoint_dir, self.settings.project_path
                        )
                        swa_path = "{}/swa_ep{:04d}_{:.4f}.pth.tar".format(
                            directory, max_epochs, self.last_val_iou
                        )
                        torch.save(
                            {
                                "epoch": max_epochs,
                                "net": net.state_dict(),
                                "net_type": type(net).__name__,
                                "val_iou": self.last_val_iou,
                            },
                            swa_path,
                        )
                        print(f"[SWA] Checkpoint saved to {swa_path}")
                    # Restore original non-SWA weights so training can resume
                    net.load_state_dict(orig_state)

            except:
                print("Training crashed at epoch {}".format(epoch))
                if fail_safe:
                    self.epoch -= 1
                    load_latest = True
                    print("Traceback for the error!")
                    print(traceback.format_exc())
                    print("Restarting training from last epoch ...")
                else:
                    raise

        print("Finished training!")

    def save_checkpoint(
        self, is_window_best=False, is_last=False, is_global_best=False
    ):
        """Saves a checkpoint of the network and other variables."""
        net = (
            self.actor.net.module
            if multigpu.is_multi_gpu(self.actor.net)
            else self.actor.net
        )
        adaptive_net = (
            self.actor.adaptive_net.module
            if multigpu.is_multi_gpu(self.actor.adaptive_net)
            else self.actor.adaptive_net
        )
        actor_type = type(self.actor).__name__
        net_type = type(net).__name__
        adaptive_net_type = type(adaptive_net).__name__

        state = {
            "epoch": self.epoch,
            "actor_type": actor_type,
            "net_type": net_type,
            "net": net.state_dict(),
            "net_info": getattr(net, "info", None),
            "constructor": getattr(net, "constructor", None),
            "optimizer": self.optimizer.state_dict(),
            "adaptive_net_type": adaptive_net_type,
            "adaptive_net": adaptive_net.state_dict(),
            "adaptive_net_info": getattr(adaptive_net, "info", None),
            "adaptive_constructor": getattr(adaptive_net, "constructor", None),
            "optimizer_adapt": self.optimizer_adapt.state_dict(),
            "stats": self.stats,
            "seed": 42,
            "settings": self.settings,
            "best_val_iou": self.best_val_iou,
            "best_val_iou_epoch": self.best_val_iou_epoch,
            "global_best_val_iou": self.global_best_val_iou,
            "global_best_epoch": self.global_best_epoch,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None,
            },
        }

        directory = "{}/{}".format(self._checkpoint_dir, self.settings.project_path)
        if not os.path.exists(directory):
            print("directory doesn't exist. creating...")
            os.makedirs(directory)

        if is_window_best:
            file_path = "{}/ep{:04d}_{:.4f}.pth.tar".format(
                directory, self.best_val_iou_epoch, self.best_val_iou
            )
            torch.save(state, file_path)

        if is_last:
            file_path = "{}/last_ep{:04d}_{:.4f}.pth.tar".format(
                directory, self.epoch, self.last_val_iou
            )
            torch.save(state, file_path)

        if is_global_best:
            # Remove previous global best so only one exists
            old_best = sorted(glob.glob(os.path.join(directory, "best_ep*.pth.tar")))
            for f in old_best:
                os.remove(f)
            file_path = "{}/best_ep{:04d}_{:.4f}.pth.tar".format(
                directory, self.global_best_epoch, self.global_best_val_iou
            )
            torch.save(state, file_path)

    def load_checkpoint(
        self, checkpoint=None, fields=None, ignore_fields=None, load_constructor=False
    ):
        """Loads a network checkpoint file.

        Can be called in three different ways:
            load_checkpoint():
                Loads the latest epoch from the workspace. Use this to continue training.
            load_checkpoint(epoch_num):
                Loads the network at the given epoch number (int).
            load_checkpoint(path_to_checkpoint):
                Loads the file from the given absolute path (str).
        """

        net = (
            self.actor.net.module
            if multigpu.is_multi_gpu(self.actor.net)
            else self.actor.net
        )
        adaptive_net = (
            self.actor.adaptive_net.module
            if multigpu.is_multi_gpu(self.actor.adaptive_net)
            else self.actor.adaptive_net
        )

        actor_type = type(self.actor).__name__
        net_type = type(net).__name__
        adaptive_net_type = type(adaptive_net).__name__

        if checkpoint is None:
            checkpoint_list = sorted(
                glob.glob(
                    os.path.join(
                        self._checkpoint_dir, self.settings.project_path, "*ep*.pth.tar"
                    )
                )
            )
            if checkpoint_list:
                checkpoint_path = checkpoint_list[-1]
            else:
                print("No matching checkpoint file found")
                return
        elif isinstance(checkpoint, int):
            matches = sorted(
                glob.glob(
                    os.path.join(
                        self._checkpoint_dir,
                        self.settings.project_path,
                        f"*ep{checkpoint:04d}_*.pth.tar",
                    )
                )
            )
            if matches:
                checkpoint_path = matches[0]
            else:
                print(f"No checkpoint found for epoch {checkpoint}")
                return
        elif isinstance(checkpoint, str):
            if os.path.isdir(checkpoint):
                checkpoint_list = sorted(
                    glob.glob(os.path.join(checkpoint, "*ep*.pth.tar"))
                )
                if checkpoint_list:
                    checkpoint_path = checkpoint_list[-1]
                else:
                    raise Exception("No checkpoint found")
            else:
                checkpoint_path = os.path.expanduser(checkpoint)
        else:
            raise TypeError

        checkpoint_dict = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )

        if fields is None:
            fields = checkpoint_dict.keys()
        if ignore_fields is None:
            ignore_fields = ["settings"]

        ignore_fields.extend(
            [
                "lr_scheduler",
                "lr_scheduler_adapt",
                "constructor",
                "adaptive_constructor",
                "net_type",
                "adaptive_net_type",
                "actor_type",
                "net_info",
                "adaptive_net_info",
                "rng_state",  # handled manually below
            ]
        )

        for key in fields:
            if key in ignore_fields:
                continue
            if key == "net":
                # Filter out keys with shape mismatches (e.g. adjust_layers
                # from a different teacher architecture). strict=False does
                # NOT handle size mismatches, so we handle them here.
                model_state = net.state_dict()
                ckpt_state = checkpoint_dict[key]
                filtered = {}
                for k, v in ckpt_state.items():
                    if k in model_state and v.shape != model_state[k].shape:
                        print(
                            f"  Skipping net.{k}: checkpoint {v.shape} != model {model_state[k].shape}"
                        )
                    else:
                        filtered[k] = v
                net.load_state_dict(filtered, strict=False)
            elif key == "adaptive_net":
                adaptive_net.load_state_dict(checkpoint_dict[key], strict=False)
            elif key == "optimizer":
                try:
                    self.optimizer.load_state_dict(checkpoint_dict[key])
                except ValueError:
                    print(" Skipping optimizer state — size mismatch, starting fresh")
            elif key == "optimizer_adapt":
                try:
                    self.optimizer_adapt.load_state_dict(checkpoint_dict[key])
                except ValueError:
                    print(
                        " Skipping optimizer_adapt state — size mismatch, starting fresh"
                    )
            else:
                setattr(self, key, checkpoint_dict[key])

        if (
            load_constructor
            and "constructor" in checkpoint_dict
            and checkpoint_dict["constructor"] is not None
        ):
            net.constructor = checkpoint_dict["constructor"]
        if "net_info" in checkpoint_dict and checkpoint_dict["net_info"] is not None:
            net.info = checkpoint_dict["net_info"]

        if (
            load_constructor
            and "adaptive_constructor" in checkpoint_dict
            and checkpoint_dict["adaptive_constructor"] is not None
        ):
            adaptive_net.constructor = checkpoint_dict["adaptive_constructor"]
        if (
            "adaptive_net_info" in checkpoint_dict
            and checkpoint_dict["adaptive_net_info"] is not None
        ):
            adaptive_net.info = checkpoint_dict["adaptive_net_info"]

        self.best_val_loss = checkpoint_dict.get("best_val_loss", float("inf"))
        self.best_epoch_in_window = checkpoint_dict.get("best_epoch_in_window", -1)
        self.best_val_iou = checkpoint_dict.get("best_val_iou", -float("inf"))
        self.best_val_iou_epoch = checkpoint_dict.get("best_val_iou_epoch", -1)
        self.global_best_val_iou = checkpoint_dict.get(
            "global_best_val_iou", -float("inf")
        )
        self.global_best_epoch = checkpoint_dict.get("global_best_epoch", -1)

        if "epoch" in fields:
            if "optimizer" in checkpoint_dict:
                saved_lrs = [
                    group["lr"]
                    for group in checkpoint_dict["optimizer"]["param_groups"]
                ]
                for group, lr in zip(self.optimizer.param_groups, saved_lrs):
                    group["lr"] = lr
                if self.lr_scheduler is not None:
                    self.lr_scheduler.last_epoch = self.epoch
                    self.lr_scheduler._last_lr = saved_lrs
            else:
                print("  No optimizer state in checkpoint — skipping LR restore")

            if "optimizer_adapt" in checkpoint_dict:
                saved_lrs_adapt = [
                    group["lr"]
                    for group in checkpoint_dict["optimizer_adapt"]["param_groups"]
                ]
                for group, lr in zip(
                    self.optimizer_adapt.param_groups, saved_lrs_adapt
                ):
                    group["lr"] = lr
                if self.lr_scheduler_adapt is not None:
                    self.lr_scheduler_adapt.last_epoch = self.epoch
                    self.lr_scheduler_adapt._last_lr = saved_lrs_adapt
            else:
                print("  No optimizer_adapt state in checkpoint — skipping LR restore")

            # print(f" LR restored: optimizer={saved_lrs}, adapt={saved_lrs_adapt}")

            for loader in self.loaders:
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(self.epoch)

        # Restore RNG state if available
        rng_state = checkpoint_dict.get("rng_state")
        if rng_state is not None:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"])
            if rng_state["torch_cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
            print(" RNG state restored")
        else:
            print(" No RNG state in checkpoint — data order will differ on this resume")

        return True

    def val_epoch(self):
        """Run one pass over the val loader and return (avg_loss, avg_iou)."""
        self.actor.net.eval()
        self.actor.adaptive_net.eval()
        loss_meter = AverageMeter()
        iou_meter = AverageMeter()
        with torch.no_grad():
            for data in self.loader_val:
                try:
                    # Skip batch if any sample was marked invalid by processing
                    if "valid" in data and isinstance(data["valid"], torch.Tensor):
                        if not data["valid"].all():
                            continue
                    if self.move_data_to_gpu:
                        data = data.to(self.device)
                    data["epoch"] = self.epoch
                    data["settings"] = self.settings
                    loss, loss_adapt, stats = self.actor(data)
                    batch_size = data["template_images"].shape[
                        self.loader_val.stack_dim
                    ]
                    loss_meter.update(stats["Loss/supervised"], batch_size)
                    iou_meter.update(stats["IoU_student"], batch_size)
                except Exception as e:
                    print(f"[val_epoch] Skipping batch due to error: {e}")
                    continue
        self.actor.net.train()
        self.actor.adaptive_net.train()
        return loss_meter.avg, iou_meter.avg

    def load_state_dict(self, checkpoint=None, distill=False):
        """Loads a network checkpoint file.

        Can be called in three different ways:
            load_checkpoint():
                Loads the latest epoch from the workspace. Use this to continue training.
            load_checkpoint(epoch_num):
                Loads the network at the given epoch number (int).
            load_checkpoint(path_to_checkpoint):
                Loads the file from the given absolute path (str).
        """
        if distill:
            net = (
                self.actor.net_teacher.module
                if multigpu.is_multi_gpu(self.actor.net_teacher)
                else self.actor.net_teacher
            )
        else:
            net = (
                self.actor.net.module
                if multigpu.is_multi_gpu(self.actor.net)
                else self.actor.net
            )
            adaptive_net = (
                self.actor.adaptive_net.module
                if multigpu.is_multi_gpu(self.actor.adaptive_net)
                else self.actor.adaptive_net
            )

        net_type = type(net).__name__
        adaptive_net_type = type(adaptive_net).__name__

        if isinstance(checkpoint, str):
            # checkpoint is the path
            if os.path.isdir(checkpoint):
                checkpoint_list = sorted(
                    glob.glob("{}/*_ep*.pth.tar".format(checkpoint))
                )
                if checkpoint_list:
                    checkpoint_path = checkpoint_list[-1]
                else:
                    raise Exception("No checkpoint found")
            else:
                checkpoint_path = os.path.expanduser(checkpoint)
        else:
            raise TypeError

        # Load network
        print("Loading pretrained model from ", checkpoint_path)
        checkpoint_dict = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        # chenxin temporarily shut down chenxin
        # assert net_type == checkpoint_dict['net_type'], 'Network is not of correct type.'

        missing_k, unexpected_k = net.load_state_dict(
            checkpoint_dict["net"], strict=False
        )

        missing_k_adapt, unexpected_k_adapt = adaptive_net.load_state_dict(
            checkpoint_dict["adaptive_net"], strict=False
        )
        print("previous checkpoint is loaded.")
        print("missing keys: ", missing_k)
        print("unexpected keys:", unexpected_k)
        print("missing_adapt keys: ", missing_k_adapt)
        print("unexpected_adapt keys:", unexpected_k_adapt)

        return True

    def cycle_dataset(self, loader):
        """Do a cycle of training or validation."""

        self.actor.train(loader.training)
        torch.set_grad_enabled(loader.training)

        # '''fix the normalization layers in the pretrained seqtrackv1 model'''
        # if self.settings.fix_norm:
        #     self.actor.fix_norms()

        self._init_timing()
        print("Current Epoch: ", self.epoch)
        # print(loader.training)
        # torch.autograd.set_detect_anomaly(True)
        for i, data in enumerate(loader, 1):
            if self.move_data_to_gpu:
                data = data.to(self.device)

            data["epoch"] = self.epoch
            data["settings"] = self.settings
            # forward pass
            if not self.use_amp:
                loss, loss_adapt, stats = self.actor(data)
            else:
                with autocast("cuda"):
                    loss, loss_adapt, stats = self.actor(data)

            if loader.training:
                self.optimizer_adapt.zero_grad()
                if not self.use_amp:
                    loss_adapt.backward()
                    if self.settings.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.actor.adaptive_net.parameters(),
                            self.settings.grad_clip_norm,
                        )
                    self.optimizer_adapt.step()
                else:
                    self.scaler.scale(loss_adapt).backward()
                    self.scaler.step(self.optimizer_adapt)
                    self.scaler.update()

                self.optimizer.zero_grad()
                if not self.use_amp:
                    loss.backward()
                    if self.settings.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.actor.net.parameters(), self.settings.grad_clip_norm
                        )
                    self.optimizer.step()
                else:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            torch.cuda.synchronize()

            # update statistics
            batch_size = data["template_images"].shape[loader.stack_dim]
            self._update_stats(stats, batch_size, loader)

            # print statistics
            self._print_stats(i, loader, batch_size)

    def train_epoch(self):
        """Do one epoch for each loader."""
        for loader in self.loaders:
            if self.epoch % loader.epoch_interval == 0:
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(self.epoch)
                self.cycle_dataset(loader)

        if self.settings.local_rank in [-1, 0]:
            for loader in self.loaders:
                if (
                    loader.training
                    and loader.name in self.stats
                    and self.stats[loader.name] is not None
                ):
                    s = self.stats[loader.name]
                    if "Loss/supervised" in s:
                        self.last_train_loss = s["Loss/supervised"].avg
                    if "IoU_student" in s:
                        self.last_train_iou = s["IoU_student"].avg
                    print(
                        f"[Epoch {self.epoch}] Training - Loss: {self.last_train_loss:.4f}, IoU: {self.last_train_iou:.4f}"
                    )

        self._stats_new_epoch()
        if self.settings.local_rank in [-1, 0]:
            self._write_tensorboard()

    def _init_timing(self):
        self.num_frames = 0
        self.start_time = time.time()
        self.prev_time = self.start_time

    def _update_stats(self, new_stats: OrderedDict, batch_size, loader):
        # Initialize stats if not initialized yet
        if loader.name not in self.stats.keys() or self.stats[loader.name] is None:
            self.stats[loader.name] = OrderedDict(
                {name: AverageMeter() for name in new_stats.keys()}
            )

        for name, val in new_stats.items():
            if name not in self.stats[loader.name].keys():
                self.stats[loader.name][name] = AverageMeter()
            self.stats[loader.name][name].update(val, batch_size)

    def _print_stats(self, i, loader, batch_size):
        self.num_frames += batch_size
        current_time = time.time()
        batch_fps = batch_size / (current_time - self.prev_time)
        average_fps = self.num_frames / (current_time - self.start_time)
        self.prev_time = current_time
        if i % self.settings.print_interval == 0 or i == loader.__len__():
            print_str = "[%s: %d, %d / %d] " % (
                loader.name,
                self.epoch,
                i,
                loader.__len__(),
            )
            print_str += "FPS: %.1f (%.1f)  ,  " % (average_fps, batch_fps)
            for name, val in self.stats[loader.name].items():
                if (
                    self.settings.print_stats is None
                    or name in self.settings.print_stats
                ):
                    if hasattr(val, "avg"):
                        print_str += "%s: %.5f  ,  " % (name, val.avg)

            print(print_str[:-5])
            log_str = print_str[:-5] + "\n"
            if misc.is_main_process():
                # print(self.settings.log_file)
                with open(self.settings.log_file, "a") as f:
                    f.write(log_str)

    def _stats_new_epoch(self):
        # Record learning rate
        for loader in self.loaders:
            if loader.training:
                try:
                    lr_list = self.lr_scheduler.get_last_lr()

                except:
                    lr_list = self.lr_scheduler._get_lr(self.epoch)
                try:
                    lr_list_adapt = self.lr_scheduler_adapt.get_last_lr()
                except:
                    lr_list_adapt = self.lr_scheduler_adapt._get_lr(self.epoch)
                for i, lr in enumerate(lr_list):
                    var_name = "LearningRate/group{}".format(i)
                    if var_name not in self.stats[loader.name].keys():
                        self.stats[loader.name][var_name] = StatValue()
                    self.stats[loader.name][var_name].update(lr)

                for i, lr in enumerate(lr_list_adapt):
                    var_name = "LearningRateAdapt/group{}".format(i)
                    if var_name not in self.stats[loader.name].keys():
                        self.stats[loader.name][var_name] = StatValue()
                    self.stats[loader.name][var_name].update(lr)

        for loader_stats in self.stats.values():
            if loader_stats is None:
                continue
            for stat_value in loader_stats.values():
                if hasattr(stat_value, "new_epoch"):
                    stat_value.new_epoch()

    def _write_tensorboard(self):
        if self.epoch == 1:
            self.tensorboard_writer.write_info(
                self.settings.script_name, self.settings.description
            )

        self.tensorboard_writer.write_epoch(self.stats, self.epoch)
