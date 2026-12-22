import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from kit import common as c
from kit import data, label, metrics
from kit.inference import combine


@pytest.fixture
def home(tmp_path, monkeypatch):
    names = ["DATA", "DOWNLOADS", "IMAGES", "EXTRA", "DATASET", "DATASET_EXTRA", "EVAL", "LABELS", "RUNS", "RESULTS", "REPORT"]
    for name in names:
        monkeypatch.setattr(c, name, tmp_path / getattr(c, name).relative_to(c.HOME))
    return tmp_path


def test_match_uses_each_answer_once():
    gt = np.array([[0, 0, 10, 10]], float)
    boxes = np.array([[0, 0, 10, 9], [0, 0, 10, 10]], float)
    assigned, conf = metrics.match(gt, boxes, np.array([0.6, 0.9]))
    assert assigned.tolist() == [-1, 0]
    assert conf.tolist() == [0.9]


def test_match_without_answers_or_detections():
    empty = np.empty((0, 4))
    box = np.array([[0, 0, 5, 5]], float)
    assert metrics.match(empty, box, np.array([0.5]))[0].tolist() == [-1]
    assert metrics.match(box, empty, np.empty(0))[1].tolist() == [-1.0]


def test_average_precision():
    assert metrics.average_precision(np.array([True, True]), 2) == 1.0
    assert metrics.average_precision(np.array([True, False, True]), 2) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert metrics.average_precision(np.array([], bool), 2) == 0.0


def test_threshold_maximizes_recall_within_precision_limit():
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    tp = np.array([True, False, True, True, False])
    assert metrics.choose_threshold(conf, tp, 4, 0.75) == (0.6, True)
    assert metrics.choose_threshold(conf, tp, 4, 1.0) == (0.9, True)


def test_threshold_falls_back_and_respects_ties():
    conf = np.array([0.9, 0.5, 0.5])
    tp = np.array([False, True, False])
    thr, reached = metrics.choose_threshold(conf, tp, 1, 0.9)
    assert (thr, reached) == (0.5, False)
    assert metrics.choose_threshold(np.empty(0), np.empty(0, bool), 3, 0.8) == (0.5, False)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Forklift", "forklift"),
        ("pallet_truck", "hand_truck"),
        ("hand-pallet-truck", "hand_truck"),
        ("Pallet Jack", "hand_truck"),
        ("manual forklift", "hand_truck"),
        ("person", None),
        ("pallet", None),
        ("truck", None),
    ],
)
def test_extra_class_mapping(name, expected):
    assert data._extra_class(name) == expected


def test_combine_drops_truck_overlapping_forklift():
    fork = ("forklift", 0.8, [0, 0, 100, 100])
    same = ("truck", 0.9, [5, 0, 100, 100])
    other = ("car", 0.9, [300, 0, 400, 100])
    assert combine([same, other], [fork]) == [fork, other]


def test_split_keeps_warehouses_apart_and_labels_are_saved(home):
    from kit.selftest import make_dummy

    make_dummy()
    data.download()
    data.prepare()
    files = {
        split: {im["file_name"].split("_")[0] for im in data.c.read_json(folder / data.COCO_JSON)["images"]}
        for split, folder in {
            "train": c.DATASET / "train",
            "val": c.DATASET / "valid",
            "test": c.EVAL / "test",
        }.items()
    }
    assert files == {"train": {"loco1", "loco3", "loco5"}, "val": {"loco2"}, "test": {"loco4"}}
    extra = {im["file_name"].split("_")[0] for im in c.read_json(c.DATASET_EXTRA / "train" / data.COCO_JSON)["images"]}
    assert extra == {"loco1", "loco3", "loco5", "extra0"}

    server = label.make_server(["test"], 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    items = json.load(urllib.request.urlopen(url + "/items"))
    assert items and all(x["key"].startswith("loco4:") for x in items)

    def post(body, **headers):
        req = urllib.request.Request(url + "/save", json.dumps(body).encode(), headers)
        return urllib.request.urlopen(req).status

    assert post({"key": items[0]["key"], "type": "electric"}) == 200
    assert metrics.load_types() == {items[0]["key"]: "electric"}
    for body, headers in (
        ({"key": items[0]["key"], "type": "bad"}, {}),
        ({"key": items[0]["key"], "type": "hand"}, {"Sec-Fetch-Site": "cross-site"}),
    ):
        with pytest.raises(urllib.error.HTTPError):
            post(body, **headers)
    server.shutdown()


def test_extra_requires_both_labels_and_excludes_held_out_images(home):
    from kit.selftest import make_dummy

    make_dummy()
    data.download()
    folder = c.EXTRA / "dummy" / "train"
    path = folder / data.COCO_JSON
    assert path.exists()
    original = c.read_json(path)
    c.write_json(path, {**original, "annotations": [a for a in original["annotations"] if a["category_id"] == 5]})
    data.prepare()
    assert not data.has_extra()
    c.write_json(path, original)
    data.prepare()
    assert data.has_extra()
    (folder / original["images"][0]["file_name"]).write_bytes(next((c.IMAGES / "4").glob("*.jpg")).read_bytes())
    with pytest.raises(SystemExit, match="重複"):
        data.prepare()
    assert not data.has_extra()


def test_label_pending_save_blocks_second_input():
    import subprocess
    import shutil

    if not shutil.which("node"):
        pytest.skip("操作の競合テストには Node.js が必要です")
    js = label.PAGE.split("<script>")[1].split("</script>")[0].replace("__TYPES__", json.dumps(c.TYPES))
    subprocess.run(["node", "-e", """
const assert=require("node:assert/strict");
const elem={append(){},style:{},dataset:{}};
const document={getElementById:()=>elem,createElement:()=>({...elem}),querySelectorAll:()=>[]};
const addEventListener=()=>{}, Image=class {};
let saved=0, release;
const fetch=path=>path==='/items'?new Promise(()=>{}):new Promise(resolve=>{saved++;release=resolve});
""" + js + """
(async()=>{
  items=[{key:'a'},{key:'b'},{key:'c'}];
  const first=mark('hand'); mark('ride'); move(1); jump();
  assert.equal(saved,1); assert.equal(i,0);
  release({ok:true}); await first;
  assert.equal(i,1); assert.equal(items[0].type,'hand');
})().catch(e=>{console.error(e);process.exitCode=1});
"""], check=True)
