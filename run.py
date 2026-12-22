"""検知率向上テストの入り口。使い方は README.md を参照。"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def check() -> bool:
    import platform

    from kit import common as c

    ok = True
    print(f"Python {platform.python_version()} / {platform.system()}")
    if sys.version_info < (3, 10):
        print("  NG: Python 3.10以上が必要です。")
        ok = False
    try:
        import torch

        print(f"PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU {torch.cuda.get_device_name(0)}（メモリ {gb:.1f} GB）")
            if gb < 5.5:
                print("  注意: メモリが少ないため、--model nano を勧めます。")
        else:
            print("  NG: GPUを使えません。READMEの「GPUを使えないと表示されたら」を確認してください。")
            ok = False
    except ImportError:
        print("  NG: PyTorchが入っていません。READMEの準備の手順を実行してください。")
        ok = False
    try:
        from importlib.metadata import version

        import rfdetr  # noqa: F401

        print(f"RF-DETR {version('rfdetr')}")
    except ImportError as e:
        print(f"  NG: RF-DETRを読み込めません: {e}")
        ok = False
    free = shutil.disk_usage(c.HOME).free / 1e9
    print(f"空き容量 {free:.0f} GB")
    if free < 20:
        print("  NG: 20GB以上空けてください。")
        ok = False
    print("準備ができています。" if ok else "上のNGを解決してください。")
    return ok


def selftest(allow_cpu: bool, model: str) -> None:
    from kit import common as c

    home = c.ROOT / "work" / "selftest"
    if not os.environ.get("KIT_SELFTEST"):
        shutil.rmtree(home, ignore_errors=True)
        home.mkdir(parents=True)
        env = {**os.environ, "KIT_HOME": str(home), "KIT_SELFTEST": "1"}
        cmd = [sys.executable, str(Path(__file__).resolve()), "selftest", "--model", model]
        raise SystemExit(subprocess.call(cmd + (["--allow-cpu"] if allow_cpu else []), env=env))

    from kit import data, evaluate, experiment, label, report, train
    from kit.selftest import make_dummy

    make_dummy()
    data.download()
    data.prepare()
    experiment.open_run("dummy", model)
    label._save({row["key"]: "hand" for row in label._items(["val", "test"])})
    evaluate.predict_split("s0", "val", model)
    for stage, size in (("s1", 384), ("s4", 384)):
        train.train(stage, model, 1, 2, 0, resolution=size, allow_cpu=allow_cpu)
        evaluate.predict_split(stage, "val", model)
    selected = evaluate.freeze()
    if selected:
        for stage in ("s0", selected["stage"]):
            evaluate.predict_split(stage, "test", model)
    else:
        print("ダミーで選定条件を満たさなかったため最終試験は省略します。")
    report.report()
    print("\n動作確認に成功しました。ダミー画像なので、表示された検知率に意味はありません。")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description="カメラ設置前の検知率向上テスト")
    sub = p.add_subparsers(dest="command", required=True, metavar="コマンド")

    def add(name: str, text: str, *groups: str) -> argparse.ArgumentParser:
        s = sub.add_parser(name, help=text, description=text)
        if groups:
            s.add_argument("--experiment", default="default", help="実験名（別条件の実験は名前を変える）")
        if "model" in groups:
            s.add_argument("--model", choices=["nano", "small", "medium"], help="モデルの大きさ（初回はsmall）")
        if "train" in groups:
            s.add_argument("--epochs", type=int, default=40, help="学習の繰り返し回数の上限")
            s.add_argument("--batch", type=int, help="一度に処理する枚数（省略時は自動）")
            s.add_argument("--workers", type=int, default=2, help="画像を読む並列数")
        if "precision" in groups:
            s.add_argument("--min-precision", type=float, help="両クラスの適合率下限（初回は0.8）")
            s.add_argument("--min-forklift-recall", type=float, help="フォークリフト再現率下限（初回は0.5）")
        return s

    add("check", "GPUとライブラリを確認する")
    s = add("selftest", "ダミー画像で一連の流れを確認する")
    s.add_argument("--model", choices=["nano", "small", "medium"], default="nano")
    s.add_argument("--allow-cpu", action="store_true")
    add("download", "公開データを取得する")
    add("prepare", "倉庫ごとに学習・調整・試験へ分ける")
    s = add("label", "手押し系の機種を分ける画面を開く")
    s.add_argument("--split", choices=["test", "val", "both"], default="both")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")
    s = add("train", "1つの段階を学習する", "model", "train", "precision")
    s.add_argument("--stage", required=True, help="s1〜s4、または独自の名前")
    s.add_argument("--base", choices=["s1", "s2", "s3", "s4"], help="独自の名前を使うときの元の段階")
    s.add_argument("--resolution", type=int, help="入力画像の大きさ（32の倍数）")
    s.add_argument("--aug", choices=["default", "strong"], help="画像に加える変化")
    s.add_argument("--extra", action=argparse.BooleanOptionalAction, help="両クラスの注釈付き追加画像を使うか")
    s.add_argument("--resume", action="store_true", help="中断した学習を再開する")
    s.add_argument("--force", action="store_true", help="学習済みでもやり直す")
    s = add("eval", "調整用の倉庫で評価する", "model", "precision")
    s.add_argument("--stage", required=True)
    s.add_argument("--force", action="store_true")
    s = add("final", "最も良い段階を、試験用の倉庫で評価する", "model", "precision")
    s.add_argument("--stage", help="省略時は調整用の倉庫の結果から選ぶ")
    add("report", "報告書を作る", "precision")
    s = add("predict", "手持ちの画像・動画で検知する", "model", "precision")
    s.add_argument("--source", type=Path, required=True)
    s.add_argument("--stage")
    add("all", "取得から報告書までをまとめて実行する", "model", "train", "precision")
    a = p.parse_args()

    if a.command == "check":
        raise SystemExit(0 if check() else 1)
    if a.command == "selftest":
        return selftest(a.allow_cpu, a.model)

    from kit import data, evaluate, experiment, label, predict, report, train

    if a.command == "all":
        if not check():
            raise SystemExit(1)
        data.download()
        data.prepare()
    if hasattr(a, "experiment"):
        if getattr(a, "stage", None) is not None:
            experiment.check_name(a.stage)
        config = experiment.open_run(a.experiment, getattr(a, "model", None), a.min_precision, a.min_forklift_recall)
        a.model = config["model"]

    def run_eval(stage: str, force: bool = False) -> None:
        evaluate.predict_split(stage, "val", a.model, force)
        evaluate.print_result(evaluate.result(stage, "val"))

    def run_final(stage: str | None) -> None:
        if any(evaluate.label_progress(s)["missing"] for s in ("val", "test")):
            message = (f"機種分けが未完了です。python run.py label --split both を終えてから "
                       f"python run.py final --experiment {a.experiment} を実行してください。")
            if a.command == "all":
                print(message)
                return
            raise SystemExit(message)
        evaluate.predict_split("s0", "val", a.model)
        selected = evaluate.freeze(stage)
        if not selected:
            report.report()
            raise SystemExit("選定条件を満たす評価済み段階がないため、最終試験は行いません。")
        stage = selected["stage"]
        print(f"\n最終試験に使う段階: {stage}")
        for s in ("s0", stage):
            evaluate.predict_split(s, "test", a.model)
            evaluate.print_result(evaluate.result(s, "test"))
        report.report()

    if a.command == "download":
        data.download()
    elif a.command == "prepare":
        data.prepare()
    elif a.command == "label":
        label.label(["val", "test"] if a.split == "both" else [a.split], a.port, not a.no_browser)
    elif a.command == "train":
        train.train(
            a.stage, a.model, a.epochs, a.batch, a.workers, a.resolution, a.aug, a.extra, a.base, a.resume, a.force
        )
    elif a.command == "eval":
        run_eval(a.stage, a.force)
    elif a.command == "final":
        run_final(a.stage)
    elif a.command == "report":
        report.report()
    elif a.command == "predict":
        predict.predict(a.source, a.stage)
    elif a.command == "all":
        run_eval("s0")
        report.report()
        stages = ["s1", "s2", "s3"]
        if data.has_extra():
            stages.append("s4")
        for stage in stages:
            resume = (train.c.RUNS / stage / "last.ckpt").exists() and not (train.c.RUNS / stage / "finished").exists()
            train.train(stage, a.model, a.epochs, a.batch, a.workers, resume=resume)
            run_eval(stage)
            report.report()
        run_final(None)


if __name__ == "__main__":
    main()
