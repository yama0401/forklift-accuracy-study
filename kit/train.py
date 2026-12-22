"""RF-DETRの追加学習。"""

from __future__ import annotations

import shutil
from pathlib import Path

from . import common as c

MODELS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium"}

# 上下反転や大きな回転は実際のカメラでは起きないため入れない。
STRONG_AUG = {
    "HorizontalFlip": {"p": 0.5},
    "Perspective": {"scale": (0.02, 0.08), "p": 0.3},
    "Rotate": {"limit": 7, "p": 0.3},
    "RandomBrightnessContrast": {"brightness_limit": 0.35, "contrast_limit": 0.3, "p": 0.6},
    "HueSaturationValue": {"hue_shift_limit": 8, "sat_shift_limit": 30, "val_shift_limit": 0, "p": 0.3},
    "MotionBlur": {"blur_limit": (3, 7), "p": 0.15},
    "GaussNoise": {"std_range": (0.02, 0.08), "p": 0.2},
    "ImageCompression": {"quality_range": (40, 85), "p": 0.2},
    "CoarseDropout": {
        "num_holes_range": (1, 5),
        "hole_height_range": (0.04, 0.18),
        "hole_width_range": (0.04, 0.18),
        "p": 0.4,
    },
}


def build_model(size: str, **kwargs):
    import rfdetr

    return getattr(rfdetr, MODELS[size])(**kwargs)


def vram_gb() -> float:
    import torch

    return torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0.0


def train(
    stage: str,
    model: str,
    epochs: int,
    batch: int | None,
    workers: int,
    resolution: int | None = None,
    aug: str | None = None,
    extra: bool | None = None,
    base: str | None = None,
    resume: bool = False,
    force: bool = False,
    allow_cpu: bool = False,
) -> None:
    if stage == "s0":
        raise SystemExit("段階0は追加学習をしません。eval --stage s0 を実行してください。")
    preset = c.STAGES.get(base or stage)
    if preset is None:
        raise SystemExit("独自の名前を使う場合は、--base s1 のように元にする段階を指定してください。")
    out = c.RUNS / stage
    if (out / "finished").exists() and not force:
        print(f"{stage} は学習済みです。やり直す場合は --force を付けてください。")
        return
    gpu = vram_gb()
    if not gpu and not allow_cpu:
        raise SystemExit("GPUが使えません。python run.py check で確認してください。")

    info = {
        "name": stage,
        "title": preset.title if stage == preset.name else f"{stage}（{preset.name}をもとに変更）",
        "resolution": resolution or preset.resolution,
        "strong_aug": preset.strong_aug if aug is None else aug == "strong",
        "extra": preset.extra if extra is None else extra,
        "model": model,
        "epochs": epochs,
    }
    dataset = c.DATASET_EXTRA if info["extra"] else c.DATASET
    if not (dataset / "train" / "_annotations.coco.json").exists():
        raise SystemExit("学習データがありません。download と prepare を先に実行してください。")

    last = out / "last.ckpt"
    if resume and not last.exists():
        raise SystemExit(f"再開用のファイルがありません: {last}")
    if not resume:
        shutil.rmtree(out, ignore_errors=True)
    elif (saved := out / "stage.json").exists():
        info = c.read_json(saved)
        dataset = c.DATASET_EXTRA if info["extra"] else c.DATASET
    c.write_json(out / "stage.json", info)

    print(f"\n=== {stage}: {info['title']} ===")
    print(f"モデル {info['model']} / 入力 {info['resolution']} / 変化を加える {info['strong_aug']} / 追加画像 {info['extra']}")
    save_memory = 0 < gpu < 10
    detector = build_model(info["model"], resolution=info["resolution"], gradient_checkpointing=save_memory)
    size = batch or ("auto" if gpu else 2)
    detector.train(
        dataset_dir=str(dataset),
        output_dir=str(out),
        epochs=info["epochs"],
        batch_size=size,
        grad_accum_steps=1 if size == "auto" else max(1, round(16 / size)),
        lr_scheduler="cosine",
        warmup_epochs=1.0 if info["epochs"] > 5 else 0.0,
        early_stopping=True,
        early_stopping_patience=10,
        aug_config=STRONG_AUG if info["strong_aug"] else None,
        num_workers=workers,
        progress_bar="tqdm",
        tensorboard=False,
        log_per_class_metrics=True,
        seed=42,
        **({"resume": str(last)} if resume else {}),
    )
    if not c.checkpoint(stage).exists():
        raise SystemExit(f"学習結果のファイルが見つかりません: {c.checkpoint(stage)}")
    (out / "finished").touch()
    print(f"学習が終わりました: {c.checkpoint(stage)}")


def load(stage: str, model: str = "small"):
    if stage == "s0":
        return build_model(model)
    path = c.checkpoint(stage)
    if not path.exists():
        raise SystemExit(f"{stage} の学習結果がありません。先に train --stage {stage} を実行してください。")
    from rfdetr import RFDETR

    return RFDETR.from_checkpoint(str(Path(path)))
