"""調整・最終試験・手持ち画像の共通検知処理。"""

import numpy as np

from . import common as c
from . import metrics, train


def detectors(stage: str, model: str) -> tuple:
    return train.load("s0", model), None if stage == "s0" else train.load(stage, model)


def _detect(detector, image, threshold, classes):
    d = detector.predict(image, threshold=threshold, include_source_image=False)
    return [
        (str(n), float(s), [float(v) for v in b])
        for n, s, b in zip(d.data["class_name"], d.confidence, d.xyxy)
        if n in classes
    ]


def raw_frame(models: tuple, image) -> list:
    coco, trained = models
    rows = _detect(coco, image, c.VEHICLE_THRESHOLD, c.VEHICLES)
    if trained is not None:
        rows.extend(_detect(trained, image, c.CONF_FLOOR, c.CLASSES))
    return rows


def combine(vehicles: list, targets: list, limit: float = c.IOU_MATCH) -> list:
    """追加学習した枠を優先し、同じ位置の車両枠・車両同士の重複を除く。"""
    kept = targets.copy()
    for vehicle in sorted(vehicles, key=lambda v: -v[1]):
        if not kept or metrics.iou(np.array([vehicle[2]]), np.array([d[2] for d in kept])).max() < limit:
            kept.append(vehicle)
    return kept


def filter_frame(raw: list, thresholds: dict) -> list:
    vehicles = [d for d in raw if d[0] in c.VEHICLES and d[1] >= c.VEHICLE_THRESHOLD]
    targets = [d for d in raw if d[0] in thresholds and d[1] >= thresholds[d[0]]]
    return combine(vehicles, targets)
