from pathlib import Path

import pytest

from kit import common as c
from kit import data, train
from kit.selftest import make_dummy


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    for key, value in vars(c).copy().items():
        if isinstance(value, Path) and key != "ROOT" and value.is_relative_to(c.ROOT):
            monkeypatch.setattr(c, key, tmp_path / value.relative_to(c.ROOT))
    make_dummy()
    data.download()
    data.prepare()
    return tmp_path


def test_run_isolation_and_data_guard(prepared):
    from kit import experiment

    experiment.open_run("a", "nano", 0.7, 0.4)
    a = c.RESULTS
    assert a == prepared / "experiments/a/results"
    experiment.open_run("b", "small")
    assert c.RESULTS != a
    assert experiment.open_run("a")["model"] == "nano"
    with pytest.raises(SystemExit, match="実験"):
        experiment.open_run("a", "small")
    with pytest.raises(SystemExit, match="実験"):
        experiment.open_run("a", min_precision=0.75)
    next(data.eval_folder("test").glob("*.jpg")).write_bytes(b"changed")
    with pytest.raises(SystemExit, match="実験"):
        experiment.open_run("a")


def test_reuse_requires_same_settings_and_weights(prepared, monkeypatch):
    from kit import experiment

    experiment.open_run("a", "nano")
    monkeypatch.setattr(train, "vram_gb", lambda: 8)

    class Fake:
        def train(self, **kwargs):
            c.checkpoint("s1").write_bytes(b"fake")

    monkeypatch.setattr(train, "build_model", lambda *a, **kw: Fake())
    train.train("s1", "nano", 10, 2, 0)
    train.train("s1", "nano", 10, 2, 0)
    with pytest.raises(SystemExit, match="条件"):
        train.train("s1", "nano", 40, 2, 0)
    c.checkpoint("s1").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="重み"):
        train.train("s1", "nano", 10, 2, 0)


def test_resume_and_standard_stages_cannot_bypass_settings(prepared, monkeypatch):
    from kit import experiment

    experiment.open_run("trial", "small")
    monkeypatch.setattr(train, "vram_gb", lambda: 8)
    monkeypatch.setattr(train, "build_model", lambda *a, **kw: pytest.fail("不一致のまま学習を開始"))
    for stage, options in (("s4", {"extra": False}), ("s1", {"base": "s3"})):
        with pytest.raises(SystemExit):
            train.train(stage, "small", 5, 2, 0, **options)
    out = c.RUNS / "s2"
    out.mkdir(parents=True)
    (out / "last.ckpt").write_bytes(b"incomplete")
    with pytest.raises(SystemExit, match="設定"):
        train.train("s2", "small", 5, 2, 0, resume=True)


def test_raw_frame_includes_only_supported_classes_and_preserves_scores():
    from types import SimpleNamespace
    from kit import inference

    class Detector:
        def __init__(self, names, floor):
            self.names, self.floor = names, floor

        def predict(self, image, threshold, include_source_image):
            assert threshold == self.floor and not include_source_image
            return SimpleNamespace(data={"class_name": self.names}, confidence=[0.654321987] * 2,
                                   xyxy=[[0, 0, 2.12345, 3]] * 2)

    models = Detector(["car", "person"], 0.5), Detector(["hand_truck", "other"], 0.01)
    rows = inference.raw_frame(models, None)
    assert rows == [(n, 0.654321987, [0, 0, 2.12345, 3]) for n in ("car", "hand_truck")]


def test_output_names_are_single_identifiers(prepared):
    from kit import experiment

    for bad in ("", ".", "..", "bad/name", "bad\\name"):
        with pytest.raises(SystemExit):
            experiment.open_run(bad)
        with pytest.raises(SystemExit):
            train.train(bad, "nano", 1, 2, 0, base="s1")


@pytest.fixture
def simulated(prepared, monkeypatch):
    from kit import evaluate, experiment, inference

    experiment.open_run("demo", "nano")
    monkeypatch.setattr(evaluate, "_device", lambda: "dummy")
    monkeypatch.setattr(inference, "detectors", lambda stage, model: stage)
    for stage in ("s1", "custom"):
        info = dict(c.STAGES["s1"].__dict__, model="nano", epochs=5, seed=42, batch=2, workers=0)
        c.write_json(c.RUNS / stage / "stage.json", info)
        c.checkpoint(stage).write_bytes(stage.encode())
        (c.RUNS / stage / "finished").write_text(experiment.digest(c.checkpoint(stage)))

    def simulate(stage, split):
        coco = data.load_eval(split)
        rows = {im["id"]: [] for im in coco["images"]}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            box = [x, y, x + w, y + h]
            rows[a["image_id"]].append(("truck", 0.92, box))
            if stage != "s0":
                conf = 0.61234567 if split == "val" else 0.61
                rows[a["image_id"]].append((c.CLASSES[a["category_id"]], conf, box))
        stream = iter(rows.values())
        monkeypatch.setattr(inference, "raw_frame", lambda models, image: next(stream))
        evaluate.predict_split(stage, split, "nano")

    for stage in ("s0", "custom", "s1"):
        simulate(stage, "val")
    return simulate


def test_cache_and_partial_labels(simulated):
    from kit import evaluate, label, report

    baseline = evaluate.result("s0", "val")
    assert baseline["presence"]["hand_truck"]["recall"] == 1
    assert not baseline["classes"]
    label._save({label._items(["val"])[0]["key"]: "hand"})
    report.report()
    assert "暫定" in (c.REPORT / "report.html").read_text(encoding="utf-8")
    assert evaluate.freeze() is None
    with pytest.raises(SystemExit):
        simulated("s1", "test")
    path = c.RESULTS / "val/s1.json"
    pred = c.read_json(path)
    pred["signature"]["weights"] = "other"
    c.write_json(path, pred)
    with pytest.raises(SystemExit, match="条件"):
        simulated("s1", "val")


def test_final_and_prediction_share_locked_thresholds(simulated, monkeypatch):
    import csv
    from kit import evaluate, inference, label, predict, report

    types = {x["key"]: "hand" for x in label._items(["val", "test"])}
    label._save(types)
    assert evaluate.best_stage([evaluate.result("custom", "val")]) is None
    selected = evaluate.freeze()
    assert selected["stage"] == "s1"
    assert selected["thresholds"]["hand_truck"] == 0.61234567
    with pytest.raises(SystemExit):
        evaluate.freeze("custom")
    with pytest.raises(SystemExit):
        evaluate.predict_split("s1", "val", "nano", force=True)
    for stage in ("s0", "s1"):
        simulated(stage, "test")
    final = evaluate.result("s1", "test")
    assert final["target"]["recall"] == 0
    assert final["presence"]["target"]["recall"] == 1
    report.report()
    html = (c.REPORT / "report.html").read_text(encoding="utf-8")
    for text in ("対象2機種", "存在検知", "クラス一致", "nano", "512", "dummy", "0.61234567"):
        assert text in html
    with (c.REPORT / "results.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    baseline = next(r for r in rows if r["段階"] == "s0" and r["区分"] == "対象2機種")
    assert baseline["クラス一致再現率"] == ""
    assert float(baseline["存在検知率"]) == 1
    monkeypatch.setattr(inference, "raw_frame", lambda models, image: [])
    used = []
    monkeypatch.setattr(inference, "filter_frame", lambda raw, thresholds: used.append(thresholds) or [])
    predict.predict(next(data.eval_folder("test").glob("*.jpg")), None)
    assert used == [selected["thresholds"]]
    label._save({**types, next(iter(types)): "ride"})
    with pytest.raises(SystemExit, match="機種"):
        report.report()


def test_cli_all_without_extra_then_final(prepared, monkeypatch):
    import sys
    import run
    from kit import evaluate, experiment, inference, label

    c.EXTRA.rename(prepared / "unused")
    monkeypatch.setattr(run, "check", lambda: True)
    monkeypatch.setattr(train, "vram_gb", lambda: 8)
    monkeypatch.setattr(evaluate, "_device", lambda: "dummy")
    monkeypatch.setattr(inference, "detectors", lambda stage, model: stage)
    monkeypatch.setattr(inference, "raw_frame", lambda models, image: [])

    class Fake:
        def train(self, **kwargs):
            (Path(kwargs["output_dir"]) / "checkpoint_best_total.pth").write_bytes(b"fake")

    monkeypatch.setattr(train, "build_model", lambda *a, **kw: Fake())
    monkeypatch.setattr(sys, "argv", ["run.py", "all", "--experiment", "trial", "--model", "nano"])
    run.main()
    assert evaluate.evaluated("val") == ["s0", "s1", "s2", "s3"]
    assert evaluate.evaluated("test") == []
    assert experiment.settings()["model"] == "nano"
    label._save({x["key"]: "hand" for x in label._items(["val", "test"])})
    monkeypatch.setattr(sys, "argv", ["run.py", "final", "--experiment", "trial"])
    with pytest.raises(SystemExit, match="選定条件"):
        run.main()
    assert evaluate.selection() is None
    assert evaluate.evaluated("test") == []
