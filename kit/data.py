"""公開データの取得と、学習・調整・試験への分割。"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from . import common as c

LOCO_ZIP_URL = "https://go.mytum.de/239870"
LOCO_ANN_URL = "https://raw.githubusercontent.com/tum-fml/loco/main/rgb/"
LOCO_ANN = {
    1: "loco-sub1-v1-val.json",
    2: "loco-sub2-v1-train.json",
    3: "loco-sub3-v1-train.json",
    4: "loco-sub4-v1-val.json",
    5: "loco-sub5-v1-train.json",
}
COCO_JSON = "_annotations.coco.json"


def fetch(url: str, dest: Path, attempts: int = 5) -> None:
    """ダウンロードする。途中で切れた場合は続きから再開する。"""
    if dest.exists():
        print(f"  取得済み: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        done = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if r.status != 206:
                    done = 0
                length = r.headers.get("Content-Length")
                total = done + int(length) if length else None
                shown = 0.0
                with part.open("ab" if done else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - shown > 1:
                            shown = time.time()
                            size = f"{done / 1e6:.0f}" + (f" / {total / 1e6:.0f}" if total else "")
                            print(f"\r  {dest.name}: {size} MB", end="", flush=True)
            if total and done < total:
                raise OSError("通信が途中で切れました")
            part.replace(dest)
            print(f"\r  完了: {dest.name}（{done / 1e6:.1f} MB）      ")
            return
        except (urllib.error.URLError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 416:
                part.unlink(missing_ok=True)
            print(f"\n  失敗（{attempt}/{attempts}回目）: {e}")
            time.sleep(min(30, 2**attempt))
    raise SystemExit(
        f"{url} を取得できませんでした。\n"
        f"ブラウザで上のURLを開いて保存し、次の名前で置いてから再実行してください。\n  {dest}"
    )


def download() -> None:
    print("LOCOの注釈")
    for name in LOCO_ANN.values():
        fetch(LOCO_ANN_URL + name, c.DOWNLOADS / name)
    archive = c.DOWNLOADS / "loco_dataset.zip"
    if not (c.IMAGES / ".done").exists():
        print("LOCOの画像（約770MB）")
        fetch(LOCO_ZIP_URL, archive)
        if not zipfile.is_zipfile(archive):
            archive.unlink()
            raise SystemExit("取得した画像ファイルが壊れていました。download をもう一度実行してください。")
        _extract_loco(archive)


def _extract_loco(archive: Path) -> None:
    print("  画像を展開しています")
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            path = PurePosixPath(info.filename)
            m = re.search(r"subset-(\d)", info.filename)
            if info.is_dir() or not m or path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            out = c.IMAGES / m.group(1) / path.name
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    (c.IMAGES / ".done").touch()


def _clip(box: list[float], w: int, h: int) -> list[float] | None:
    x1, y1 = max(0.0, box[0]), max(0.0, box[1])
    x2, y2 = min(float(w), box[0] + box[2]), min(float(h), box[1] + box[3])
    return [x1, y1, x2 - x1, y2 - y1] if x2 - x1 > 1 and y2 - y1 > 1 else None


class _Builder:
    """COCO形式のデータを組み立てる。画像はハードリンクで置き、容量を増やさない。"""

    def __init__(self) -> None:
        self.images: list[dict] = []
        self.annotations: list[dict] = []
        self.sources: list[tuple[Path, str]] = []

    def add(self, coco: dict, mapping: dict[str, str], locate, prefix: str) -> None:
        names = {k["id"]: mapping.get(k["name"]) for k in coco["categories"]}
        by_image: dict[int, list[dict]] = {}
        for a in coco["annotations"]:
            if names.get(a["category_id"]):
                by_image.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            src = locate(im["file_name"])
            if not src.exists():
                raise SystemExit(f"画像がありません: {src}")
            image_id = len(self.images) + 1
            name = f"{prefix}_{image_id}{src.suffix}" if prefix.startswith("extra") else f"{prefix}_{src.name}"
            self.sources.append((src, name))
            self.images.append({"id": image_id, "file_name": name, "width": im["width"], "height": im["height"]})
            for a in by_image.get(im["id"], []):
                box = _clip(a["bbox"], im["width"], im["height"])
                if box:
                    self.annotations.append(
                        {
                            "id": len(self.annotations) + 1,
                            "key": f"{prefix}:{a['id']}",
                            "image_id": image_id,
                            "category_id": c.CLASSES.index(names[a["category_id"]]),
                            "bbox": box,
                            "area": box[2] * box[3],
                            "iscrowd": 0,
                        }
                    )

    def write(self, folder: Path) -> None:
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for src, name in self.sources:
            try:
                os.link(src, folder / name)
            except OSError:
                shutil.copy2(src, folder / name)
        c.write_json(
            folder / COCO_JSON,
            {
                "images": self.images,
                "annotations": self.annotations,
                "categories": [{"id": i, "name": n, "supercategory": n} for i, n in enumerate(c.CLASSES)],
            },
        )

    def summary(self, title: str) -> None:
        n = Counter(a["category_id"] for a in self.annotations)
        detail = "、".join(f"{c.CLASS_JA[name]} {n[i]}枠" for i, name in enumerate(c.CLASSES))
        print(f"  {title}: 画像 {len(self.images)}枚、{detail}")


def _add_loco(b: _Builder, split: str) -> None:
    for sub in c.SPLITS[split]:
        coco = c.read_json(c.DOWNLOADS / LOCO_ANN[sub])
        b.add(coco, c.LOCO_TO_CLASS, lambda name, s=sub: c.IMAGES / str(s) / name, f"loco{sub}")


def _extra_class(name: str) -> str | None:
    """追加データのクラス名を、このキットの2クラスに対応づける。"""
    key = re.sub(r"[^a-z]", "", name.lower())
    if "forklift" in key and "hand" not in key and "manual" not in key:
        return "forklift"
    if re.search(r"(pallet|hand)(truck|jack|lift|stacker|forklift)|palletizer|manualforklift", key):
        return "hand_truck"
    return None


def has_extra() -> bool:
    return (c.DATASET_EXTRA / "sources.json").is_file()


def prepare() -> None:
    if not (c.IMAGES / ".done").exists():
        raise SystemExit("先に download を実行してください。")
    (c.DATASET_EXTRA / "sources.json").unlink(missing_ok=True)
    print("倉庫ごとに分割しています")
    loco = []
    for split, folder in (
        ("train", c.DATASET / "train"),
        ("val", c.DATASET / "valid"),
        ("test", c.EVAL / "test"),
    ):
        b = _Builder()
        _add_loco(b, split)
        loco.extend(src for src, _ in b.sources)
        b.write(folder)
        b.summary({"train": "学習用", "val": "調整用", "test": "試験用"}[split] + f"（{c.warehouses(split)}）")

    sources = sorted(p.parent for p in c.EXTRA.glob(f"*/train/{COCO_JSON}"))
    if not sources:
        print("  追加データがないため、段階4は実行できません。")
        return
    b = _Builder()
    _add_loco(b, "train")
    seen = {hashlib.sha256(p.read_bytes()).digest() for p in loco}
    used = []
    for i, folder in enumerate(sources):
        coco = c.read_json(folder / COCO_JSON)
        mapping = {k["name"]: t for k in coco["categories"] if (t := _extra_class(k["name"]))}
        def locate(name: str) -> Path:
            path = (folder / name).resolve()
            if not path.is_relative_to(folder.resolve()) or not path.is_file():
                raise SystemExit(f"追加画像のパスを確認してください: {name}")
            return path

        candidate = _Builder()
        candidate.add(coco, mapping, locate, f"extra{i}")
        if {a["category_id"] for a in candidate.annotations} != set(range(len(c.CLASSES))):
            print(f"  除外: {folder.name}（両クラスの正解枠が必要です）")
            continue
        for src, _ in candidate.sources:
            digest = hashlib.sha256(src.read_bytes()).digest()
            if digest in seen:
                raise SystemExit(f"追加画像が既存の画像と重複しています: {src}")
            seen.add(digest)
        used.append({"source": folder.parent.name, "mapping": mapping, "images": len(candidate.images)})
        print(f"  追加: {folder.relative_to(c.EXTRA)}  クラス対応 {mapping}")
        b.add(coco, mapping, locate, f"extra{i}")
    if not used:
        return
    b.write(c.DATASET_EXTRA / "train")
    b.summary("学習用＋追加データ")
    v = _Builder()
    _add_loco(v, "val")
    v.write(c.DATASET_EXTRA / "valid")
    c.write_json(c.DATASET_EXTRA / "sources.json", used)


def eval_folder(split: str) -> Path:
    return c.DATASET / "valid" if split == "val" else c.EVAL / "test"


def load_eval(split: str) -> dict:
    path = eval_folder(split) / COCO_JSON
    if not path.exists():
        raise SystemExit("先に prepare を実行してください。")
    return c.read_json(path)
