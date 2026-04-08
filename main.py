"""
Full three-class chest X-ray pipeline:
morphology preprocessing -> classic CNNs -> Lightning training -> benchmark evaluation.

Expected folder structure (compatible with torchvision.ImageFolder):

  DATA_ROOT/
    covid/
    normal/
    pneumonia/

If your images are still stored in a single flat directory, move them into
class-specific subfolders before pointing DATA_ROOT to that location.

Examples:

  python main.py train --data_root "D:\\data\\covid-dataset" --epochs 15 --arch resnet18
  python main.py benchmark --data_root "D:\\data\\covid-dataset" --ckpt runs/resnet18/best.ckpt
  python main.py compare --data_root "D:\\data\\covid-dataset" --epochs 5 --models resnet18,small_cnn,densenet121
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from benchmark_utils import collect_predictions, run_benchmark_report
from data_covid import make_loaders
from lit_classifier import ChestLitModule


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)

    @property
    def encoding(self):
        return getattr(self.streams[0], "encoding", "utf-8")


@contextmanager
def tee_output(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log_file:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = TeeStream(old_stdout, log_file)
        sys.stderr = TeeStream(old_stderr, log_file)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = old_stdout, old_stderr


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_train(args):
    seed_everything(args.seed, workers=True)
    run_dir = Path(args.out) / args.arch
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    with tee_output(log_path):
        print(f"[{_utc_now()}] Starting training run for {args.arch}")
        train_loader, val_loader, test_loader, _base, classes = make_loaders(
            data_root=args.data_root,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_morphology=args.morphology,
            seed=args.seed,
            test_frac=args.test_frac,
            val_frac=args.val_frac,
        )
        num_classes = len(classes)
        lit = ChestLitModule(
            arch=args.arch,
            num_classes=num_classes,
            lr=args.lr,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            pretrained=not args.no_pretrained,
        )

        csv_logger = CSVLogger(save_dir=str(run_dir), name="logs")
        ckpt_cb = ModelCheckpoint(
            dirpath=str(run_dir),
            filename="best",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
        )
        es = EarlyStopping(monitor="val_loss", patience=args.patience, mode="min")
        lr_mon = LearningRateMonitor(logging_interval="epoch")

        run_config = {
            "started_at": _utc_now(),
            "arch": args.arch,
            "data_root": args.data_root,
            "classes": classes,
            "seed": args.seed,
            "img_size": args.img_size,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "morphology": args.morphology,
            "test_frac": args.test_frac,
            "val_frac": args.val_frac,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "patience": args.patience,
            "pretrained": not args.no_pretrained,
            "device": str(_device()),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "platform": platform.platform(),
        }
        _write_json(run_dir / "run_config.json", run_config)

        trainer = Trainer(
            max_epochs=args.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            deterministic="warn",
            callbacks=[ckpt_cb, es, lr_mon],
            logger=csv_logger,
            log_every_n_steps=10,
        )
        trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)

        best = ckpt_cb.best_model_path
        if not best:
            raise RuntimeError("No checkpoint was saved.")
        print(f"Best checkpoint: {best}")

        lit_best = ChestLitModule.load_from_checkpoint(best)
        test_results = trainer.test(lit_best, dataloaders=test_loader)

        device = _device()
        lit_best = lit_best.to(device)
        y_true, y_pred, y_prob = collect_predictions(lit_best.model, test_loader, device)
        rep = run_benchmark_report(y_true, y_pred, y_prob, classes, out_dir=run_dir, prefix=args.arch)
        brief = {k: rep[k] for k in ("accuracy", "macro_f1", "macro_auroc_ovr")}

        def _json_safe(o):
            import math

            if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
                return None
            return o

        summary = {
            "ended_at": _utc_now(),
            "best_checkpoint": best,
            "log_dir": csv_logger.log_dir,
            "metrics_csv": str(Path(csv_logger.log_dir) / "metrics.csv"),
            "test_results": test_results,
            "benchmark_summary": {k: _json_safe(v) for k, v in brief.items()},
        }
        _write_json(run_dir / "run_summary.json", summary)

        print(json.dumps(summary["benchmark_summary"], indent=2))
        print(f"Saved run log to: {log_path}")
        print(f"Saved config to: {run_dir / 'run_config.json'}")
        print(f"Saved summary to: {run_dir / 'run_summary.json'}")
        print(f"Saved Lightning CSV logs to: {Path(csv_logger.log_dir) / 'metrics.csv'}")


def cmd_benchmark(args):
    out = Path(args.out) if args.out else Path(args.ckpt).parent
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "benchmark.log"
    with tee_output(log_path):
        print(f"[{_utc_now()}] Starting benchmark evaluation from checkpoint {args.ckpt}")
        _, _, test_loader, _base, classes = make_loaders(
            data_root=args.data_root,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_morphology=args.morphology,
            seed=args.seed,
            test_frac=args.test_frac,
            val_frac=args.val_frac,
        )
        lit = ChestLitModule.load_from_checkpoint(args.ckpt)
        if len(classes) != lit.hparams.num_classes:
            raise ValueError(
                f"Checkpoint num_classes={lit.hparams.num_classes} does not match "
                f"the dataset class count {len(classes)}. Make sure data_root matches the training setup."
            )

        device = _device()
        lit = lit.to(device)
        y_true, y_pred, y_prob = collect_predictions(lit.model, test_loader, device)
        prefix = f"{lit.hparams.arch}_eval"
        rep = run_benchmark_report(y_true, y_pred, y_prob, classes, out_dir=out, prefix=prefix)
        _write_json(
            out / "benchmark_summary.json",
            {
                "evaluated_at": _utc_now(),
                "checkpoint": args.ckpt,
                "log_file": str(log_path),
                "summary": {
                    "accuracy": rep["accuracy"],
                    "macro_f1": rep["macro_f1"],
                    "macro_auroc_ovr": rep["macro_auroc_ovr"],
                },
            },
        )
        print("Saved metrics and confusion plot under:", out)
        print("Saved benchmark log to:", log_path)


def cmd_compare(args):
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    table = []
    compare_dir = Path(args.out)
    compare_dir.mkdir(parents=True, exist_ok=True)
    compare_log = compare_dir / "compare.log"
    with tee_output(compare_log):
        print(f"[{_utc_now()}] Starting compare run for models: {models}")
        for arch in models:
            sub = argparse.Namespace(**vars(args))
            sub.arch = arch
            sub.out = args.out
            cmd_train(sub)
            run_dir = Path(args.out) / arch
            jf = run_dir / f"{arch}_metrics.json"
            if jf.is_file():
                table.append(json.loads(jf.read_text(encoding="utf-8")))
        if table:
            import pandas as pd

            df = pd.DataFrame(
                [
                    {
                        "model": models[i],
                        "accuracy": table[i].get("accuracy"),
                        "macro_f1": table[i].get("macro_f1"),
                        "macro_auroc_ovr": table[i].get("macro_auroc_ovr"),
                    }
                    for i in range(len(table))
                ]
            )
            print(df.to_string(index=False))
            df.to_csv(compare_dir / "benchmark_compare.csv", index=False)
            _write_json(
                compare_dir / "benchmark_compare.json",
                {
                    "finished_at": _utc_now(),
                    "models": models,
                    "log_file": str(compare_log),
                    "rows": df.to_dict(orient="records"),
                },
            )
            print("Saved compare log to:", compare_log)
            print("Saved compare table to:", compare_dir / "benchmark_compare.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True, help="ImageFolder root directory containing class subfolders")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--morphology", action="store_true", help="Apply morphology preprocessing to train/val/test data")
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--val_frac", type=float, default=0.15)

    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        help="resnet18|resnet34|resnet50|vgg16|densenet121|small_cnn",
    )
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight_decay", type=float, default=1e-2)
    t.add_argument("--label_smoothing", type=float, default=0.05)
    t.add_argument("--patience", type=int, default=5)
    t.add_argument("--no_pretrained", action="store_true")
    t.add_argument("--out", type=str, default="runs")
    t.set_defaults(func=cmd_train)

    b = sub.add_parser("benchmark")
    b.add_argument("--ckpt", type=str, required=True)
    b.add_argument("--out", type=str, default="")
    b.set_defaults(func=cmd_benchmark)

    c = sub.add_parser("compare")
    c.add_argument("--models", type=str, default="resnet18,small_cnn,vgg16,densenet121")
    c.add_argument("--epochs", type=int, default=10)
    c.add_argument("--lr", type=float, default=1e-4)
    c.add_argument("--weight_decay", type=float, default=1e-2)
    c.add_argument("--label_smoothing", type=float, default=0.05)
    c.add_argument("--patience", type=int, default=4)
    c.add_argument("--no_pretrained", action="store_true")
    c.add_argument("--out", type=str, default="runs_compare")
    c.set_defaults(func=cmd_compare)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
