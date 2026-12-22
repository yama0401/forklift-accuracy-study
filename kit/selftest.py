"""小さなダミー画像で、学習から報告書までの流れが動くかを確かめる。

精度の確認ではない。LOCOと同じ配置の偽データを作り、本番と同じ処理に通す。
"""

from __future__ import annotations

import io
import random
import zipfile

from PIL import Image, ImageDraw

from . import common as c
from . import data

COLORS = {"forklift": "#e8a200", "pallet_truck": "#c8202a"}


def _picture(rng: random.Random, names: list[str]) -> tuple[bytes, list[tuple[str, list[int]]]]:
    w, h = 640, 360
    image = Image.new("RGB", (w, h), (rng.randint(60, 180),) * 3)
    draw = ImageDraw.Draw(image)
    boxes = []
    for i, name in enumerate(names):
        bw, bh = (150, 170) if name == "forklift" else (120, 60)
        x, y = 30 + i * 300 + rng.randint(0, 80), rng.randint(20, h - bh - 10)
        draw.rectangle([x, y, x + bw, y + bh], fill=COLORS[name])
        draw.ellipse([x + 5, y + bh - 25, x + 30, y + bh], fill="black")
        boxes.append((name, [x, y, bw, bh]))
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    return buf.getvalue(), boxes


def make_dummy(per_subset: int = 6) -> None:
    if (c.ROOT / "data").resolve() == c.DATA.resolve():
        raise SystemExit("本番のデータ置き場にはダミーを作れません。")
    rng = random.Random(0)
    c.DOWNLOADS.mkdir(parents=True, exist_ok=True)
    cats = [{"id": 5, "name": "forklift"}, {"id": 7, "name": "pallet"}, {"id": 11, "name": "pallet_truck"}]
    ids = {k["name"]: k["id"] for k in cats}

    def build(add_file, start: int, count: int) -> dict:
        coco = {"images": [], "annotations": [], "categories": cats}
        for i in range(count):
            names = [["forklift", "pallet_truck"], ["pallet_truck"], []][i % 3]
            body, boxes = _picture(rng, names)
            file = f"{start + i},07.jpg"
            add_file(file, body)
            image_id = start + i
            coco["images"].append({"id": image_id, "file_name": file, "width": 640, "height": 360})
            for name, box in boxes:
                coco["annotations"].append(
                    {"id": len(coco["annotations"]) + 1, "image_id": image_id, "category_id": ids[name], "bbox": box}
                )
        return coco

    with zipfile.ZipFile(c.DOWNLOADS / "loco_dataset.zip", "w") as z:
        for sub, ann in data.LOCO_ANN.items():
            coco = build(lambda f, b, s=sub: z.writestr(f"dataset/subset-{s}/cam/{f}", b), sub * 1000, per_subset)
            c.write_json(c.DOWNLOADS / ann, coco)
    for part in ("train", "valid", "test"):
        folder = c.EXTRA / "dummy" / part
        folder.mkdir(parents=True, exist_ok=True)
        # 背景だけの単色画像は別の倉庫のダミーと同じ内容になり得る。
        coco = build(lambda f, b: (folder / f).write_bytes(b), 9000, 2)
        c.write_json(folder / data.COCO_JSON, coco)
