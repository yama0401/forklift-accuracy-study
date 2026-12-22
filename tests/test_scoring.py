import pytest

from kit import evaluate, metrics


def truth(name, kind, box):
    return {"file": "frame", "type": kind, "box": box, "conf": -1, "size": "small"}


def test_vehicle_counts_as_presence_once_but_not_classification():
    box = [0, 0, 10, 10]
    groups = {
        "forklift": {"gts": [truth("forklift", "", [20, 0, 30, 10])]},
        "hand_truck": {"gts": [truth("hand_truck", "hand", box), truth("hand_truck", "ride", box)]},
    }
    stats = metrics.presence(groups, {"frame": [("truck", 0.95, box)]})
    assert stats["hand_truck"]["found"] == 1
    assert stats["forklift"]["found"] == 0
    assert stats["target"] == {"found": 1, "total": 1, "recall": 1.0}
    assert groups["hand_truck"]["gts"][0]["conf"] == -1


def test_target_excludes_ride_and_unknown_and_counts_missing():
    rows = [{"type": t, "conf": s} for t, s in
            (("hand", 0.6), ("electric", 0.1), ("ride", 1), ("unknown", 1), ("", 1))]
    assert metrics.coverage(rows) == {"labeled": 4, "missing": 1, "total": 5}
    assert metrics.target(rows, 0.5) == {"found": 1, "total": 2, "recall": 0.5}
    assert metrics.target(rows[2:], 0.5)["recall"] is None


def candidate(hand, fork, precision=True, fp=1, ms=10):
    return {"stage": "s1", "ms": ms, "coverage": {"missing": 0}, "target": {"recall": hand},
            "classes": {n: {"precision_reached": precision, "tuned": {"recall": r, "fp_per_image": fp}}
                        for n, r in (("forklift", fork), ("hand_truck", 0.99))}}


def test_selection_is_constrained_and_prioritizes_target():
    a, b = candidate(0.5, 0.98), candidate(0.7, 0.75)
    assert evaluate.score(b, 0.6) > evaluate.score(a, 0.6)
    assert evaluate.score(candidate(0.9, 0.59), 0.6) is None
    assert evaluate.score(candidate(0.9, 0.9, False), 0.6) is None
    assert evaluate.score(candidate(None, 0.9), 0.6) is None
    assert evaluate.score(candidate(0.7, 0.75, fp=0), 0.6) > evaluate.score(b, 0.6)
    assert evaluate.score(candidate(0.7, 0.75, ms=9), 0.6) > evaluate.score(b, 0.6)
    b["coverage"]["missing"] = 1
    assert evaluate.score(b, 0.6) is None


@pytest.mark.parametrize("baseline", [True, False])
def test_shared_system_uses_same_threshold_and_suppression(baseline):
    from kit import inference

    box = [0, 0, 10, 10]
    truck = ("truck", 0.9, box)
    hand = ("hand_truck", 0.6234567, box)
    raw = [truck, ("car", 0.49, box), ("person", 0.98, box)]
    if not baseline:
        raw += [hand, ("forklift", 0.62, box)]
    actual = inference.filter_frame(raw, {"hand_truck": hand[1], "forklift": 0.7})
    assert actual == ([truck] if baseline else [hand])
