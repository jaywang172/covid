"""PyTorch Lightning module for training, validation, testing, and metric logging."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torchmetrics.classification import MulticlassAccuracy, MulticlassAUROC, MulticlassF1Score

from models_zoo import build_model


class ChestLitModule(LightningModule):
    def __init__(
        self,
        arch: str,
        num_classes: int,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        label_smoothing: float = 0.05,
        pretrained: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_model(arch, num_classes=num_classes, pretrained=pretrained)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        self.train_acc = MulticlassAccuracy(num_classes=num_classes)
        self.val_acc = MulticlassAccuracy(num_classes=num_classes)
        self.test_acc = MulticlassAccuracy(num_classes=num_classes)

        self.val_auroc = MulticlassAUROC(num_classes=num_classes, average="macro")
        self.test_auroc = MulticlassAUROC(num_classes=num_classes, average="macro")

        self.val_f1 = MulticlassF1Score(num_classes=num_classes, average="macro")
        self.test_f1 = MulticlassF1Score(num_classes=num_classes, average="macro")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.train_acc(logits, y)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_acc", self.train_acc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        probs = F.softmax(logits, dim=-1)
        self.val_acc(logits, y)
        self.val_auroc(probs, y)
        self.val_f1(logits, y)
        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self.log("val_acc", self.val_acc, prog_bar=True, on_epoch=True)
        self.log("val_auroc", self.val_auroc, prog_bar=True, on_epoch=True)
        self.log("val_f1_macro", self.val_f1, prog_bar=True, on_epoch=True)

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        probs = F.softmax(logits, dim=-1)
        self.test_acc(logits, y)
        self.test_auroc(probs, y)
        self.test_f1(logits, y)

    def on_test_epoch_end(self):
        self.log("test_acc", self.test_acc.compute())
        self.log("test_auroc_macro", self.test_auroc.compute())
        self.log("test_f1_macro", self.test_f1.compute())

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sch, "monitor": "val_loss", "interval": "epoch", "frequency": 1},
        }
