"""検知の実行と結果の保存、例の画像の書き出し。"""

from __future__ import annotations

import shutil
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import common as c
from . import data, experiment, inference, metrics

COLORS = {"hit": "#1f6feb", "miss": "#e5484d", "fp": "#f59e0b"}


def _signature(stage: str, split: str) -> dict:
    config = experiment.settings()
    sig = {
        "stage": stage, "split": split, "experiment": config,
        "rfdetr": version("rfdetr"), "torch": version("torch"),
    }
    if stage != "s0":
        sig["weights"] = experiment.weights(stage)
        sig["training"] = c.stage_info(stage)
        if sig["training"].get("model") != config["model"]:
            raise SystemExit("学習モデルが実験条件と異なります。")
    return sig


def read_predictions(stage: str, split: str) -> dict:
    path = c.RESULTS / split / f"{stage}.json"
    if not path.is_file():
        raise SystemExit(f"{stage} の {split} の結果がありません。")
    pred = c.read_json(path)
    if pred.get("signature") != _signature(stage, split):
        raise SystemExit(f"{stage} の検知条件が一致しません。別の実験名で実行してください。")
    return pred


def predict_split(stage: str, split: str, model: str, force: bool = False) -> None:
    experiment.check_name(stage)
    if model != experiment.settings()["model"]:
        raise SystemExit("実験とモデルが異なります。")
    path = c.RESULTS / split / f"{stage}.json"
    if split == "test":
        selected = selection()
        if not selected or stage not in ("s0", selected["stage"]) or force:
            raise SystemExit("最終試験は確定した段階だけ実行できます。")
    if path.exists() and not force:
        read_predictions(stage, split)
        print(f"{stage}: {c.SPLIT_JA[split]}での検知は実行済みです。")
        return
    if split == "val":
        experiment.require_mutable()
    signature = _signature(stage, split)
    coco = data.load_eval(split)
    models = inference.detectors(stage, model)
    out: dict[str, list] = {}
    times = {}
    total = len(coco["images"])
    for i, im in enumerate(coco["images"], 1):
        with Image.open(data.eval_folder(split) / im["file_name"]) as f:
            image = f.convert("RGB")
        start = time.perf_counter()
        out[im["file_name"]] = inference.raw_frame(models, image)
        times[im["file_name"]] = (time.perf_counter() - start) * 1000
        if i % 20 == 0 or i == total:
            print(f"\r{stage}: {c.SPLIT_JA[split]} {i}/{total}枚", end="", flush=True)
    print()
    pred = {"signature": signature, "device": _device(), "images": out}
    groups = metrics.collect(coco, pred)
    thresholds = {n: t for n, (t, _) in _thresholds(stage, split, groups).items()}
    elapsed = []
    for file, raw in out.items():
        start = time.perf_counter()
        inference.filter_frame(raw, thresholds)
        elapsed.append(times[file] + (time.perf_counter() - start) * 1000)
    pred["ms"] = statistics.median(elapsed[5:] or elapsed)
    c.write_json(path, pred)


def _device() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def _thresholds(stage: str, split: str, groups: dict) -> dict:
    if stage == "s0":
        return {}
    if split == "val":
        return metrics.thresholds(groups, experiment.settings()["min_precision"])
    selected = selection()
    if not selected or selected["stage"] != stage:
        raise SystemExit("確定した段階の試験結果ではありません。")
    return {k: (v, True) for k, v in selected["thresholds"].items()}


def result(stage: str, split: str) -> dict[str, Any]:
    """車両枠は追加学習の枠を消さないので、クラス一致の照合はしきい値決定前に行える。"""
    pred = read_predictions(stage, split)
    groups = metrics.collect(data.load_eval(split), pred)
    thr = _thresholds(stage, split, groups)
    thresholds = {n: v[0] for n, v in thr.items()}
    frames = {file: inference.filter_frame(raw, thresholds) for file, raw in pred["images"].items()}
    hand = groups["hand_truck"]["gts"]
    return {
        "stage": stage,
        "split": split,
        "ms": pred["ms"],
        "device": pred["device"],
        "classes": metrics.summarize(groups, thr) if thr else {},
        "presence": metrics.presence(groups, frames),
        "target": metrics.target(hand, thresholds["hand_truck"]) if thr else None,
        "coverage": metrics.coverage(hand),
        "thresholds": thresholds,
        "groups": groups,
    }


def score(res: dict, min_forklift_recall: float) -> tuple | None:
    if res["stage"] == "s0" or res["coverage"]["missing"] or res["target"]["recall"] is None:
        return None
    cls = res["classes"]
    if not all(m["precision_reached"] for m in cls.values()):
        return None
    if cls["forklift"]["tuned"]["recall"] < min_forklift_recall:
        return None
    return res["target"]["recall"], -sum(m["tuned"]["fp_per_image"] for m in cls.values()), -res["ms"]


def evaluated(split: str) -> list[str]:
    return sorted(p.stem for p in (c.RESULTS / split).glob("*.json"))


def best_stage(results: list[dict], requested: str | None = None) -> dict | None:
    lower = experiment.settings()["min_forklift_recall"]
    candidates = []
    for r in results:
        allowed = (requested,) if requested else c.STAGES
        if r["split"] != "val" or r["stage"] not in allowed:
            continue
        rank = score(r, lower)
        if rank is not None:
            candidates.append((rank, r))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else None


def label_progress(split: str) -> dict:
    types = metrics.load_types()
    return metrics.coverage([
        {"type": types.get(a["key"], "")} for a in data.load_eval(split)["annotations"]
        if a["category_id"] == c.CLASSES.index("hand_truck")
    ])


def selection() -> dict | None:
    path = c.EXPERIMENT / "selection.json"
    if not path.exists():
        return None
    saved = c.read_json(path)
    if not c.LABELS.exists() or saved["labels"] != experiment.digest(c.LABELS):
        raise SystemExit("確定後に機種分けが変わっています。元に戻すか、別の実験名を指定してください。")
    for stage, digest in saved["validation"].items():
        file = c.RESULTS / "val" / f"{stage}.json"
        if not file.exists() or experiment.digest(file) != digest:
            raise SystemExit("確定後に調整結果が変わっています。")
    return saved


def freeze(requested: str | None = None) -> dict | None:
    """試験に先立ち、採用段階・しきい値・選定の根拠を固定する。"""
    saved = selection()
    if saved:
        if requested and requested != saved["stage"]:
            raise SystemExit("最終試験の段階は確定済みです。")
        return saved
    if any(label_progress(s)["missing"] for s in ("val", "test")):
        return None
    stages = evaluated("val")
    if "s0" not in stages:
        raise SystemExit("先に段階0を調整用の倉庫で評価してください。")
    labels = experiment.digest(c.LABELS)
    candidates = [s for s in stages if s in (("s0", requested) if requested else c.STAGES)]
    best = best_stage([result(s, "val") for s in candidates], requested)
    if not best:
        return None
    saved = {
        "stage": best["stage"], "thresholds": best["thresholds"], "labels": labels,
        "validation": {s: experiment.digest(c.RESULTS / "val" / f"{s}.json") for s in candidates},
    }
    if labels != experiment.digest(c.LABELS):
        raise SystemExit("機種分けの変更が終わってから再実行してください。")
    c.write_json(c.EXPERIMENT / "selection.json", saved)
    return saved


def print_result(res: dict[str, Any]) -> None:
    print(f"\n[{res['stage']}] {c.SPLIT_JA[res['split']]}")
    for name in c.CLASSES:
        p = res["presence"][name]
        print(f"  {c.CLASS_JA[name]}: 存在検知 {p['found']}/{p['total']}")
    if not res["classes"]:
        print("  クラス一致は非対応")
    else:
        t = res["target"]
        print(f"  対象2機種のクラス一致 {t['found']}/{t['total']}（未分類 {res['coverage']['missing']}件）")
    for name, m in res["classes"].items():
        t = m["tuned"]
        p = "-" if t["precision"] is None else f"{t['precision']:.1%}"
        print(
            f"  {c.CLASS_JA[name]}: クラス一致再現率 {t['recall']:.1%}（{t['found']}/{t['total']}） 適合率 {p} "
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
