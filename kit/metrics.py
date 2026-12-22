"""検知結果と正解の照合、再現率・適合率・AP50の計算。"""

from __future__ import annotations

import csv
from typing import Any

import numpy as np

from . import common as c


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """xyxy形式の枠どうしのIoU。"""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def match(gt: np.ndarray, boxes: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """信頼度の高い順に正解へ割り当てる。

    戻り値は、検知ごとの正解番号（誤検知は-1）と、正解ごとの割り当て先の信頼度（見逃しは-1）。
    高い順に決めるため、信頼度のしきい値を後から変えても照合をやり直す必要がない。
    """
    assigned = np.full(len(boxes), -1)
    gt_conf = np.full(len(gt), -1.0)
    overlaps = iou(boxes, gt)
    for d in np.argsort(-conf, kind="stable"):
        free = np.where(gt_conf < 0, overlaps[d], -1.0) if len(gt) else np.empty(0)
        if len(free) and free.max() >= c.IOU_MATCH:
            g = int(free.argmax())
            assigned[d], gt_conf[g] = g, conf[d]
    return assigned, gt_conf


def average_precision(tp: np.ndarray, n_gt: int) -> float:
    """信頼度の高い順に並んだ正誤から、適合率-再現率曲線の面積を求める。"""
    if not n_gt or not len(tp):
        return 0.0
    hits = np.cumsum(tp)
    recall = np.concatenate([[0.0], hits / n_gt])
    precision = hits / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision))


def choose_threshold(conf: np.ndarray, tp: np.ndarray, n_gt: int, min_precision: float) -> tuple[float, bool]:
    """適合率の下限を守る範囲で、再現率が最大になる信頼度を選ぶ。

    下限を守れる点がなければF1が最大の点を使い、2番目の値にFalseを返す。
    """
    if not len(conf) or not n_gt or not tp.any():
        return 0.5, False
    order = np.argsort(-conf, kind="stable")
    conf, tp = conf[order], tp[order]
    hits = np.cumsum(tp)
    precision = hits / np.arange(1, len(tp) + 1)
    recall = hits / n_gt
    last_of_tie = np.append(conf[1:] != conf[:-1], True)
    ok = last_of_tie & (precision >= min_precision) & (hits > 0)
    if ok.any():
        best = max(np.flatnonzero(ok), key=lambda i: (recall[i], precision[i]))
        return float(conf[best]), True
    f1 = np.where(last_of_tie, 2 * precision * recall / np.maximum(precision + recall, 1e-9), -1)
    return float(conf[int(f1.argmax())]), False


def load_types() -> dict[str, str]:
    if not c.LABELS.exists():
        return {}
    with c.LABELS.open(encoding="utf-8-sig", newline="") as f:
        return {row["key"]: row["type"] for row in csv.DictReader(f) if row["type"] in c.TYPES}


def _size_bin(ratio: float) -> str:
    return next(key for key, _, lo, hi in c.SIZE_BINS if lo <= ratio < hi)


def collect(coco: dict, pred: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """クラスごとに、全画像の照合結果をまとめる。"""
    types = load_types()
    gts: dict[tuple[int, int], list[dict]] = {}
    for a in coco["annotations"]:
        gts.setdefault((a["image_id"], a["category_id"]), []).append(a)
    out = {}
    for ci, name in enumerate(c.CLASSES):
        dets, gt_rows = [], []
        for im in coco["images"]:
            rows = [r for r in pred["images"][im["file_name"]] if r[0] == name]
            boxes = np.array([r[2] for r in rows], float).reshape(-1, 4)
            conf = np.array([r[1] for r in rows], float)
            anns = gts.get((im["id"], ci), [])
            g = np.array([a["bbox"] for a in anns], float).reshape(-1, 4)
            g[:, 2:] += g[:, :2]
            assigned, gt_conf = match(g, boxes, conf)
            dets += [
                {"file": im["file_name"], "conf": float(s), "tp": bool(m >= 0), "box": b.tolist()}
                for s, m, b in zip(conf, assigned, boxes)
            ]
            for a, b, s in zip(anns, g, gt_conf):
                ratio = max(a["bbox"][2:]) / max(im["width"], im["height"])
                gt_rows.append(
                    {
                        "file": im["file_name"],
                        "box": b.tolist(),
                        "conf": float(s),
                        "size": _size_bin(ratio),
                        "ratio": ratio,
                        "type": types.get(a["key"], ""),
                    }
                )
        dets.sort(key=lambda d: -d["conf"])
        out[name] = {"dets": dets, "gts": gt_rows, "images": len(coco["images"])}
    return out


def coverage(rows: list[dict]) -> dict:
    missing = sum(g["type"] not in c.TYPES for g in rows)
    return {"labeled": len(rows) - missing, "missing": missing, "total": len(rows)}


def _counts(rows: list[dict], threshold: float) -> dict:
    found = sum(g["conf"] >= threshold for g in rows)
    return {"found": found, "total": len(rows), "recall": found / len(rows) if rows else None}


def target(rows: list[dict], threshold: float) -> dict:
    return _counts([g for g in rows if g["type"] in c.TARGET_TYPES], threshold)


def presence(groups: dict, frames: dict) -> dict:
    """クラスを無視し、全正解を一緒に照合する。クラス一致用の信頼度は変更しない。"""
    by_image, by_class = {}, {}
    for name, group in groups.items():
        rows = by_class[name] = [g.copy() for g in group["gts"]]
        for row in rows:
            by_image.setdefault(row["file"], []).append(row)
    for file, rows in by_image.items():
        dets = frames[file]
        _, scores = match(
            np.array([g["box"] for g in rows]),
            np.array([d[2] for d in dets]).reshape(-1, 4),
            np.array([d[1] for d in dets], float),
        )
        for row, score in zip(rows, scores):
            row["conf"] = float(score)
    out = {name: _counts(rows, 0) for name, rows in by_class.items()}
    out["target"] = target(by_class["hand_truck"], 0)
    out["by_type"] = _recall_by(by_class["hand_truck"], "type", 0)
    out["by_size"] = {name: _recall_by(rows, "size", 0) for name, rows in by_class.items()}
    return out


def _at(group: dict[str, Any], thr: float) -> dict[str, float]:
    kept = [d for d in group["dets"] if d["conf"] >= thr]
    tp = sum(d["tp"] for d in kept)
    n = len(group["gts"])
    return {
        "threshold": thr,
        "recall": tp / n if n else 0.0,
        "precision": tp / len(kept) if kept else None,
        "fp_per_image": (len(kept) - tp) / max(group["images"], 1),
        "found": tp,
        "total": n,
    }


def _recall_by(gts: list[dict], key: str, thr: float) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for g in gts:
        r = out.setdefault(g[key], {"found": 0, "total": 0})
        r["total"] += 1
        r["found"] += g["conf"] >= thr
    for r in out.values():
        r["recall"] = r["found"] / r["total"]
    return out


def thresholds(groups: dict[str, dict[str, Any]], min_precision: float) -> dict[str, tuple[float, bool]]:
    return {
        name: choose_threshold(
            np.array([d["conf"] for d in g["dets"]]),
            np.array([d["tp"] for d in g["dets"]], bool),
            len(g["gts"]),
            min_precision,
        )
        for name, g in groups.items()
    }


def summarize(groups: dict[str, dict[str, Any]], thr: dict[str, tuple[float, bool]]) -> dict[str, Any]:
    out = {}
    for name, g in groups.items():
        t, reached = thr[name]
        tuned = _at(g, t)
        out[name] = {
            "ap50": average_precision(np.array([d["tp"] for d in g["dets"]], bool), len(g["gts"])),
            "default": _at(g, 0.5),
            "tuned": tuned,
            "precision_reached": reached,
            "by_size": _recall_by(g["gts"], "size", t),
            "by_type": _recall_by(g["gts"], "type", t) if name == "hand_truck" else {},
        }
    return out
