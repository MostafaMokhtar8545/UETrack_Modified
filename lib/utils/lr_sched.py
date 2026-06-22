# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math


class CosineWarmUp:
    def __init__(self, optimizer, cfg):
        self.optimizer = optimizer
        self.cfg = cfg
        self.last_epoch = 0
        # Preserve per-group LR ratios (e.g. encoder multiplier)
        base_lr = float(cfg.TRAIN.LR)
        self.lr_scales = [group["lr"] / base_lr for group in optimizer.param_groups]
        # Set initial LR for epoch 1 (no step() called yet)
        self._set_lr_for_epoch(1)

    def step(self, epoch=None):
        """Compatible with trainer's .step(epoch) interface.

        Trainer calls step(epoch-1) where epoch is 1-indexed and
        the call happens AFTER train_epoch(). So step(arg) receives
        a 0-indexed just-completed epoch number. We compute LR for
        the next epoch (arg + 2 in 1-indexed terms).
        """
        if epoch is None:
            epoch = self.last_epoch + 1
        self._set_lr_for_epoch(epoch + 2)

    def _set_lr_for_epoch(self, next_epoch):
        """Set learning rate for a specific 1-indexed epoch number."""
        self.last_epoch = next_epoch
        cfg = self.cfg
        lr_max = float(cfg.TRAIN.LR)
        lr_min = float(cfg.TRAIN.MIN_LR)
        warmup_epochs = cfg.TRAIN.WARMUP_EPOCHS
        if warmup_epochs > 0 and next_epoch <= warmup_epochs:
            lr_base = lr_max * next_epoch / warmup_epochs
        else:
            t_cur = next_epoch - warmup_epochs - 1
            t_max_raw = cfg.TRAIN.SCHEDULER.get('T_MAX', 0) or cfg.TRAIN.EPOCH
            t_max = t_max_raw - warmup_epochs
            if t_max <= 0:
                # No cosine phase — use min LR
                lr_base = lr_min
            else:
                lr_base = lr_min + (lr_max - lr_min) * 0.5 * (
                    1.0 + math.cos(math.pi * t_cur / t_max)
                )
        for param_group, scale in zip(self.optimizer.param_groups, self.lr_scales):
            param_group["lr"] = lr_base * scale

    def get_last_lr(self):
        """Return current learning rates (for trainer's stats logging)."""
        return [group["lr"] for group in self.optimizer.param_groups]

    def _get_lr(self, epoch):
        """Compute LR for a given 1-indexed epoch (for trainer's stats fallback)."""
        lr_max = float(self.cfg.TRAIN.LR)
        lr_min = float(self.cfg.TRAIN.MIN_LR)
        warmup_epochs = self.cfg.TRAIN.WARMUP_EPOCHS
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            lr_base = lr_max * epoch / warmup_epochs
        else:
            t_cur = epoch - warmup_epochs - 1
            t_max_raw = self.cfg.TRAIN.SCHEDULER.get('T_MAX', 0) or self.cfg.TRAIN.EPOCH
            t_max = t_max_raw - warmup_epochs
            if t_max <= 0:
                lr_base = lr_min
            else:
                lr_base = lr_min + (lr_max - lr_min) * 0.5 * (
                    1.0 + math.cos(math.pi * t_cur / t_max)
                )
        return [lr_base * scale for scale in self.lr_scales]
