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


def test_output_names_are_single_identifiers(prepared):
    from kit import experiment

    for bad in ("", ".", "..", "bad/name", "bad\\name"):
        with pytest.raises(SystemExit):
            experiment.open_run(bad)
        with pytest.raises(SystemExit):
            train.train(bad, "nano", 1, 2, 0, base="s1")
