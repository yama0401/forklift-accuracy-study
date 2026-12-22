"""データ・比較条件を実験単位で固定する。画像と機種ラベルは実験間で共有する。"""

import hashlib
import re
from pathlib import Path

from . import common as c
from . import data


def check_name(name: str) -> None:
    if not re.fullmatch(r"[\w-]+", name):
        raise SystemExit("実験・段階名には文字、数字、-、_ のみ使用できます。")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _dataset(folder: Path) -> dict:
    path = folder / data.COCO_JSON
    if not path.is_file():
        raise SystemExit(f"データがありません。prepare を実行してください: {path}")
    coco = c.read_json(path)
    h = hashlib.sha256(path.read_bytes())
    for image in coco["images"]:
        h.update(digest(folder / image["file_name"]).encode())
    return {"sha256": h.hexdigest(), "images": len(coco["images"]), "boxes": len(coco["annotations"])}


def settings() -> dict:
    return c.read_json(c.EXPERIMENT / "experiment.json")


def open_run(name: str, model=None, min_precision=None, min_forklift_recall=None) -> dict:
    check_name(name)
    root = c.HOME / "experiments" / name
    path = root / "experiment.json"
    saved = c.read_json(path) if path.exists() else {}
    config = {
        "version": 2,
        "name": name,
        "model": model or saved.get("model", "small"),
        "min_precision": saved.get("min_precision", 0.8) if min_precision is None else min_precision,
        "min_forklift_recall": saved.get("min_forklift_recall", 0.5) if min_forklift_recall is None else min_forklift_recall,
        "iou": c.IOU_MATCH,
        "vehicle_threshold": c.VEHICLE_THRESHOLD,
        "confidence_floor": c.CONF_FLOOR,
        "splits": {key: list(val) for key, val in c.SPLITS.items()},
    }
    for k in ("min_precision", "min_forklift_recall"):
        if not 0 <= config[k] <= 1:
            raise SystemExit(f"{k} は0〜1で指定してください。")
    datasets = {
        "train": _dataset(c.DATASET / "train"),
        "val": _dataset(data.eval_folder("val")),
        "test": _dataset(data.eval_folder("test")),
    }
    if data.has_extra():
        datasets["extra"] = _dataset(c.DATASET_EXTRA / "train")
        if _dataset(c.DATASET_EXTRA / "valid") != datasets["val"]:
            raise SystemExit("段階4の調整用データが一致しません。prepare を実行してください。")
        config["sources"] = c.read_json(c.DATASET_EXTRA / "sources.json")
    config["data"] = datasets
    if saved and saved != config:
        raise SystemExit("実験条件・データが異なります。--experiment で新しい実験名を指定してください。")
    if not saved:
        c.write_json(path, config)
    c.EXPERIMENT = root
    c.RUNS, c.RESULTS, c.REPORT = root / "runs", root / "results", root / "report"
    return config


def weights(stage: str) -> str:
    check_name(stage)
    checkpoint = c.checkpoint(stage)
    marker = checkpoint.parent / "finished"
    if not marker.is_file() or not checkpoint.is_file() or digest(checkpoint) != marker.read_text():
        raise SystemExit(f"{stage} の重みが未完成、または変更されています。学習状態を確認してください。")
    return marker.read_text()


def require_mutable() -> None:
    if (c.EXPERIMENT / "selection.json").exists():
        raise SystemExit("最終試験の条件は確定済みです。変更には別の --experiment を使用してください。")
