"""共通の設定。パス、クラス、データの分け方、実験の段階を定義する。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("KIT_HOME", ROOT)).resolve()
DATA = HOME / "data"
DOWNLOADS = DATA / "downloads"
IMAGES = DATA / "loco_images"
EXTRA = DATA / "extra"
DATASET = DATA / "dataset"
DATASET_EXTRA = DATA / "dataset_extra"
EVAL = DATA / "eval"
LABELS = HOME / "labels" / "hand_truck_types.csv"
EXPERIMENT = HOME / "experiments" / "default"
RUNS = EXPERIMENT / "runs"
RESULTS = EXPERIMENT / "results"
REPORT = EXPERIMENT / "report"

CLASSES = ["forklift", "hand_truck"]
CLASS_JA = {"forklift": "フォークリフト", "hand_truck": "手押し系"}
LOCO_TO_CLASS = {"forklift": "forklift", "pallet_truck": "hand_truck"}

BASELINE_MAP = {"car": "forklift", "truck": "forklift", "bus": "forklift"}
VEHICLES = ("car", "truck", "bus", "motorcycle")
VEHICLE_THRESHOLD = 0.5
TARGET_TYPES = ("hand", "electric")

# LOCOは5つの倉庫(subset)で撮影されている。倉庫単位で分け、
# 同じ場所の似た画像が学習と試験の両方に入ることを防ぐ。
SPLITS = {"train": (1, 3, 5), "val": (2,), "test": (4,)}
SPLIT_JA = {"val": "調整用の倉庫", "test": "試験用の倉庫"}

TYPES = {
    "hand": "ハンドパレット",
    "electric": "電動歩行式",
    "ride": "乗るタイプ",
    "unknown": "判別できない",
}

# 画像の長辺に対する、枠の長辺の割合
SIZE_BINS = [
    ("small", "小（画像の8%未満）", 0.0, 0.08),
    ("medium", "中（8〜20%）", 0.08, 0.20),
    ("large", "大（20%以上）", 0.20, float("inf")),
]

IOU_MATCH = 0.5
CONF_FLOOR = 0.01


@dataclass(frozen=True)
class Stage:
    name: str
    title: str
    resolution: int = 512
    strong_aug: bool = False
    extra: bool = False


STAGES = {
    s.name: s
    for s in (
        Stage("s0", "学習済みモデルのまま"),
        Stage("s1", "フォークリフトと手押し系を追加学習"),
        Stage("s2", "入力画像を大きくする", resolution=704),
        Stage("s3", "明るさ・向き・隠れ方の変化を加える", resolution=704, strong_aug=True),
        Stage("s4", "他の公開画像を追加", resolution=704, strong_aug=True, extra=True),
    )
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def stage_info(name: str) -> dict[str, Any]:
    """学習時に記録した設定を優先して返す（独自の設定で学習した段階にも対応する）。"""
    saved = RUNS / name / "stage.json"
    if saved.exists():
        return read_json(saved)
    if name in STAGES:
        return dict(STAGES[name].__dict__)
    raise SystemExit(f"段階 {name} は見つかりません。先に train を実行してください。")


def warehouses(split: str) -> str:
    return "倉庫" + "・".join(map(str, SPLITS[split]))


def checkpoint(name: str) -> Path:
    return RUNS / name / "checkpoint_best_total.pth"
