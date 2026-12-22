"""検知の実行と結果の保存、例の画像の書き出し。"""

from __future__ import annotations

import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import common as c
from . import data, metrics
from .train import load

DEFAULT_MIN_PRECISION = 0.8
COLORS = {"hit": "#1f6feb", "miss": "#e5484d", "fp": "#f59e0b"}


def _merge(rows: list[list[float]], limit: float = 0.7) -> list[list[float]]:
    """段階0でcarとtruckが同じ物に重なって出た場合、信頼度の高いほうだけ残す。"""
    kept: list[list[float]] = []
    for r in sorted(rows, key=lambda r: -r[1]):
        if all(metrics.iou(np.array([r[2:]]), np.array([k[2:]]))[0, 0] < limit for k in kept):
            kept.append(r)
    return kept


def detect(detector: Any, image: Image.Image, threshold: float) -> list[tuple[str, float, list[float]]]:
    d = detector.predict(image, threshold=threshold, include_source_image=False)
    names = d.data.get("class_name", [])
    return [(str(n), float(s), [float(v) for v in b]) for n, s, b in zip(names, d.confidence, d.xyxy)]


def predict_split(stage: str, split: str, model: str, force: bool = False) -> None:
    path = c.RESULTS / split / f"{stage}.json"
    ckpt = c.checkpoint(stage)
    if stage == "s0":
        fresh = path.exists() and c.read_json(path)["model"] == model
    else:
        fresh = path.exists() and ckpt.exists() and path.stat().st_mtime > ckpt.stat().st_mtime
    if fresh and not force:
        print(f"{stage}: {c.SPLIT_JA[split]}での検知は実行済みです。")
        return
    coco = data.load_eval(split)
    detector = load(stage, model)
    out: dict[str, list] = {}
    times = []
    total = len(coco["images"])
    for i, im in enumerate(coco["images"], 1):
        with Image.open(data.eval_folder(split) / im["file_name"]) as f:
            image = f.convert("RGB")
        start = time.perf_counter()
        found = detect(detector, image, c.CONF_FLOOR)
        times.append((time.perf_counter() - start) * 1000)
        mapped = [
            [c.CLASSES.index(target), round(conf, 5), *(round(v, 2) for v in box)]
            for name, conf, box in found
            if (target := c.BASELINE_MAP.get(name) if stage == "s0" else name) in c.CLASSES
        ]
        out[im["file_name"]] = _merge(mapped) if stage == "s0" else mapped
        if i % 20 == 0 or i == total:
            print(f"\r{stage}: {c.SPLIT_JA[split]} {i}/{total}枚", end="", flush=True)
    print()
    ms = statistics.median(times[5:] or times)
    c.write_json(path, {"stage": stage, "ms": ms, "device": _device(), "model": model, "images": out})


def _device() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def result(stage: str, split: str, min_precision: float = DEFAULT_MIN_PRECISION) -> dict[str, Any]:
    """保存済みの検知結果から指標を計算する。信頼度は必ず調整用の倉庫で決める。"""
    val_pred = c.read_json(c.RESULTS / "val" / f"{stage}.json")
    val_groups = metrics.collect(data.load_eval("val"), val_pred)
    thr = metrics.thresholds(val_groups, min_precision)
    if split == "val":
        pred, groups = val_pred, val_groups
    else:
        pred = c.read_json(c.RESULTS / split / f"{stage}.json")
        groups = metrics.collect(data.load_eval(split), pred)
    return {
        "stage": stage,
        "split": split,
        "ms": pred["ms"],
        "device": pred["device"],
        "classes": metrics.summarize(groups, thr),
        "groups": groups,
    }


def score(res: dict[str, Any]) -> tuple[float, float]:
    """段階を選ぶ基準。適合率の下限を守れたときの再現率の平均、同点ならAP50の平均。"""
    cls = res["classes"].values()
    return (
        sum(x["tuned"]["recall"] if x["precision_reached"] else 0.0 for x in cls) / len(c.CLASSES),
        sum(x["ap50"] for x in cls) / len(c.CLASSES),
    )


def evaluated(split: str) -> list[str]:
    return sorted(p.stem for p in (c.RESULTS / split).glob("*.json"))


def best_stage(min_precision: float, among: list[str] | None = None) -> str:
    trained = [s for s in (among or evaluated("val")) if s != "s0"]
    if not trained:
        raise SystemExit("調整用の倉庫で評価した段階がありません。先に train と eval を実行してください。")
    return max(trained, key=lambda s: score(result(s, "val", min_precision)))


def print_result(res: dict[str, Any]) -> None:
    print(f"\n[{res['stage']}] {c.SPLIT_JA[res['split']]}")
    for name, m in res["classes"].items():
        t = m["tuned"]
        p = "-" if t["precision"] is None else f"{t['precision']:.1%}"
        print(
            f"  {c.CLASS_JA[name]}: 再現率 {t['recall']:.1%}（{t['found']}/{t['total']}） 適合率 {p} "
            f"AP50 {m['ap50']:.1%} 信頼度 {t['threshold']:.2f}"
        )


def write_samples(res: dict[str, Any], out: Path, limit: int = 6) -> dict[str, dict[str, list[str]]]:
    """検知できた例、見逃した例、誤検知の例を画像で書き出す。"""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    folder = data.eval_folder(res["split"])
    made: dict[str, dict[str, list[str]]] = {}
    for name, g in res["groups"].items():
        thr = res["classes"][name]["tuned"]["threshold"]
        picks = {
            "hit": [x for x in g["gts"] if x["conf"] >= thr],
            "miss": sorted((x for x in g["gts"] if x["conf"] < thr), key=lambda x: -x["ratio"]),
            "fp": [x for x in g["dets"] if not x["tp"] and x["conf"] >= thr],
        }
        made[name] = {}
        for kind, rows in picks.items():
            files: list[str] = []
            for row in rows:
                if row["file"] not in files:
                    files.append(row["file"])
            if kind == "hit" and len(files) > limit:
                files = [files[int(i)] for i in np.linspace(0, len(files) - 1, limit)]
            made[name][kind] = []
            for i, file in enumerate(files[:limit]):
                target = out / f"{name}_{kind}_{i + 1}.jpg"
                _draw(folder / file, file, g, thr, target)
                made[name][kind].append(target.name)
    return made


def _draw(src: Path, file: str, group: dict[str, Any], thr: float, target: Path) -> None:
    with Image.open(src) as f:
        image = f.convert("RGB")
    width = max(2, round(max(image.size) / 320))
    draw = ImageDraw.Draw(image)
    for g in group["gts"]:
        if g["file"] == file:
            draw.rectangle(g["box"], outline=COLORS["hit" if g["conf"] >= thr else "miss"], width=width)
    for d in group["dets"]:
        if d["file"] == file and not d["tp"] and d["conf"] >= thr:
            draw.rectangle(d["box"], outline=COLORS["fp"], width=width)
    image.thumbnail((960, 960))
    image.save(target, quality=85)
