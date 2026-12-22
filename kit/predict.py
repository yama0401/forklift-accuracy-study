"""手持ちの画像や動画で、車系とフォークリフト・手押し系をまとめて検知する。

車系は学習済みモデル、フォークリフトと手押し系は追加学習したモデルが受け持つ。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import common as c
from . import evaluate, experiment, inference

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
COLOR = {"forklift": "#f59e0b", "hand_truck": "#e5484d"}


def predict(source: Path, stage: str | None) -> None:
    if not source.exists():
        raise SystemExit(f"見つかりません: {source}")
    files = sorted(source.iterdir()) if source.is_dir() else [source]
    files = [f for f in files if f.suffix.lower() in IMAGE_EXT | VIDEO_EXT]
    if not files:
        raise SystemExit("対応する画像・動画がありません。")
    selected = evaluate.selection()
    if selected:
        if stage and stage != selected["stage"]:
            raise SystemExit("最終試験の段階と異なります。")
        stage, thr = selected["stage"], selected["thresholds"]
        evaluate.read_predictions(stage, "val")  # 現在の重みと検知条件を照合
    elif stage:
        thr = evaluate.result(stage, "val")["thresholds"]
        print("最終試験前の参考出力です。")
    else:
        raise SystemExit("先に final を実行してください。試しに使う場合は --stage を指定してください。")
    models = inference.detectors(stage, experiment.settings()["model"])
    print(f"段階 {stage} のモデルを使います。信頼度: " + "、".join(f"{c.CLASS_JA[n]} {t}" for n, t in thr.items()))

    def run(image: Image.Image) -> Image.Image:
        detections = inference.filter_frame(inference.raw_frame(models, image), thr)
        draw = ImageDraw.Draw(image)
        width = max(2, round(max(image.size) / 400))
        size = max(14, round(max(image.size) / 70))
        font = ImageFont.load_default(size)
        for name, conf, box in detections:
            color = COLOR.get(name, "#1f6feb")
            draw.rectangle(box, outline=color, width=width)
            draw.text((box[0] + width, max(0, box[1] - size - 4)), f"{name} {conf:.2f}", fill=color, font=font)
        return image

    out = c.RESULTS / "predict"
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f.suffix.lower() in IMAGE_EXT:
            with Image.open(f) as im:
                run(im.convert("RGB")).save(out / f"{f.stem}.jpg", quality=90)
        else:
            _video(f, out / f"{f.stem}.mp4", run)
        print(f"  {f.name}")
    print(f"保存先: {out}")


def _video(src: Path, target: Path, run) -> None:
    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"動画を開けません: {src}")
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 15, size)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        image = run(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    cap.release()
    writer.release()
