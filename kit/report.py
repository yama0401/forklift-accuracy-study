"""同じ集計行からHTML報告書とCSVを作る。"""

from __future__ import annotations

import csv
from html import escape

from . import common as c
from . import evaluate, experiment

CSS = """
body{margin:0;font:15px/1.75 system-ui,"Yu Gothic UI",Meiryo,sans-serif;color:#192332}
main{max-width:1100px;margin:auto;padding:32px 18px 80px}
h1{font-size:26px}h2{font-size:20px;margin:36px 0 10px;border-top:1px solid #ccd5df;padding-top:16px}
h3,summary{font-size:16px;margin:16px 0 6px;font-weight:bold}summary{cursor:pointer}
.lead{padding:16px;background:#edf5ff}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 9px;border-bottom:1px solid #dde3eb;text-align:right;white-space:nowrap}
th{font-size:13px;color:#46546a}td:first-child,th:first-child{text-align:left}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px}
img{width:100%;border-radius:6px}small{color:#46546a}
@media print{h2{break-after:avoid}.gallery img{break-inside:avoid}table{font-size:10px}}
"""


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def _table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v)) if v is not None else '—'}</td>" for v in row)
                   + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _groups(r, name):
    presence, cls = r["presence"], r["classes"].get(name, {})
    yield "全体", presence[name], cls.get("tuned", {})
    if name == "hand_truck":
        yield "対象2機種", presence["target"], r["target"] or {}
        for key, title in {**c.TYPES, "": "未分類"}.items():
            if key in presence["by_type"]:
                yield title, presence["by_type"][key], cls.get("by_type", {}).get(key, {})
    for key, title, *_ in c.SIZE_BINS:
        if key in presence["by_size"][name]:
            yield title, presence["by_size"][name][key], cls.get("by_size", {}).get(key, {})


def _rows(r, config, chosen):
    stage = r["stage"]
    info = c.stage_info(stage)
    trained = stage != "s0"
    sources = "、".join(s["source"] for s in config.get("sources", [])) if info["extra"] else ""
    training = config["data"]["extra" if info["extra"] else "train"]
    for name in c.CLASSES:
        cls = r["classes"].get(name, {})
        for title, presence, match in _groups(r, name):
            overall = title == "全体" and trained
            yield {
                "実験": config["name"], "データ": c.SPLIT_JA[r["split"]], "段階": stage,
                "内容": info["title"], "採用段階": chosen, "対象": c.CLASS_JA[name], "区分": title,
                "正解数": presence["total"], "存在検知数": presence["found"], "存在検知率": presence["recall"],
                "クラス一致数": match.get("found"), "クラス一致再現率": match.get("recall"),
                "適合率": match.get("precision"), "AP50": cls["ap50"] if overall else None,
                "誤検知/画像": match.get("fp_per_image"), "信頼度": r["thresholds"].get(name),
                "信頼度0.5での再現率": cls["default"]["recall"] if overall else None,
                "機種分類済": r["coverage"]["labeled"], "未分類": r["coverage"]["missing"],
                "モデル": config["model"], "入力": info["resolution"] if trained else "標準",
                "epochs上限": info.get("epochs"), "batch": info.get("batch"), "seed": info.get("seed"),
                "画像変化": ("強" if info["strong_aug"] else "標準") if trained else None,
                "追加データ": sources, "学習枚数": training["images"] if trained else None,
                "適合率下限": config["min_precision"], "フォークリフト再現率下限": config["min_forklift_recall"],
                "車両信頼度": config["vehicle_threshold"], "IoU": config["iou"],
                "デバイス": r["device"], "ms/画像": r["ms"],
            }


def _details(rows):
    def rate(r, key, count):
        if r[key] is None:
            return "—"
        return f"{_pct(r[key])} ({r[count]}/{r['正解数']})"

    def rates(r):
        return [rate(r, "存在検知率", "存在検知数"), rate(r, "クラス一致再現率", "クラス一致数")]

    html = "<h3>ハンドパレット＋電動歩行式（対象2機種）</h3>"
    head = ["存在検知率", "クラス一致再現率"]
    html += _table(["段階", *head], [[r["段階"], *rates(r)] for r in rows if r["区分"] == "対象2機種"])
    for name in c.CLASS_JA.values():
        group = [r for r in rows if r["対象"] == name]
        html += f"<h3>{name}全体</h3>"
        html += _table(["段階", *head, "適合率", "AP50", "誤検知/画像", "信頼度", "0.5での再現率"], [
            [r["段階"], *rates(r), _pct(r["適合率"]), _pct(r["AP50"]),
             round(r["誤検知/画像"], 3) if r["誤検知/画像"] is not None else None,
             r["信頼度"], _pct(r["信頼度0.5での再現率"])]
            for r in group if r["区分"] == "全体"
        ])
        html += "<details open><summary>内訳</summary>" + _table(["段階", "区分", *head], [
            [r["段階"], r["区分"], *rates(r)] for r in group if r["区分"] not in ("全体", "対象2機種")
        ]) + "</details>"
    html += "<h3>学習条件・推論時間</h3>"
    columns = ["段階", "内容", "入力", "epochs上限", "batch", "seed", "画像変化", "学習枚数", "追加データ", "デバイス"]
    return html + _table(columns + ["ms/画像"], [
        [r[k] for k in columns] + [round(r["ms/画像"], 2)]
        for r in rows if r["区分"] == "全体" and r["対象"] == c.CLASS_JA["forklift"]
    ])


def _gallery(shown):
    if not shown:
        return ""
    samples = evaluate.write_samples(shown, c.REPORT / "samples")
    html = f'<h2>クラス一致の例：{c.SPLIT_JA[shown["split"]]}・{escape(shown["stage"])}</h2>'
    html += "<p>青は検知できた正解枠、赤は見逃した正解枠、橙は誤検知した予測枠です。</p>"
    for name, cases in samples.items():
        for key, title in (("hit", "検知"), ("miss", "見逃し"), ("fp", "誤検知")):
            if cases[key]:
                html += f'<h3>{c.CLASS_JA[name]}：{title}</h3><div class="gallery">'
                html += "".join(f'<img loading="lazy" src="samples/{f}" alt="{title}">' for f in cases[key]) + "</div>"
    return html


def report() -> None:
    config = experiment.settings()
    selected = evaluate.selection()
    chosen = selected["stage"] if selected else None
    val = [evaluate.result(s, "val") for s in evaluate.evaluated("val")]
    if not val:
        raise SystemExit("評価結果がありません。先に eval を実行してください。")
    test = []
    if chosen and {"s0", chosen}.issubset(evaluate.evaluated("test")):
        test = [evaluate.result(s, "test") for s in ("s0", chosen)]
    if test:
        final = test[-1]
        lead = (f"最終試験：採用段階 {escape(chosen)}。対象2機種の存在検知率は "
                f"{_pct(final['presence']['target']['recall'])}、クラス一致再現率は {_pct(final['target']['recall'])}。")
    elif chosen:
        lead = f"段階 {escape(chosen)} で条件確定済み。final を再実行して最終試験を完了してください。"
    elif evaluate.best_stage(val):
        lead = "調整結果は選定条件を満たしています。最終試験は未実施です。"
    else:
        lead = "採用段階なし。機種分け未完了、対象なし、または標準段階で選定条件を満たしていません。"
    progress = []
    for split in ("val", "test"):
        p = evaluate.label_progress(split)
        note = "（機種別・対象2機種は暫定）" if p["missing"] else ""
        progress.append(f"{c.SPLIT_JA[split]}：分類済み {p['labeled']}/{p['total']}、未分類 {p['missing']}件{note}")
    val_rows = [row for r in val for row in _rows(r, config, chosen)]
    test_rows = [row for r in test for row in _rows(r, config, chosen)]
    c.REPORT.mkdir(parents=True, exist_ok=True)
    shown = test[-1] if test else next((r for r in reversed(val) if r["classes"]), None)
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>カメラ設置前の検知率向上テスト</title><style>{CSS}</style><main>
<h1>カメラ設置前の検知率向上テスト</h1>
<p>実験：{escape(config['name'])} ／ RF-DETR {escape(config['model'])}</p><p class="lead">{lead}</p>
<p>{'<br>'.join(progress)}</p>
<p>存在検知は車両または対象物として枠が出た割合、クラス一致は正しいクラスで枠が出た割合です。
括弧内は検知数/正解数。s0のクラス一致は非対応です。算出できない値は「—」で示します。</p>
<h2>最終試験（{c.warehouses('test')}）</h2>{_details(test_rows) if test else '<p>結果はまだありません。</p>'}
<h2>調整結果（{c.warehouses('val')}）</h2>{_details(val_rows)}
<h2>選定・測定の条件</h2><ul>
<li>公開データ LOCO（TUM fml）：{c.warehouses('train')}で追加学習、{c.warehouses('val')}で選定、{c.warehouses('test')}で最終試験。</li>
<li>調整用の両クラスで適合率 {_pct(config['min_precision'])} 以上を守れるしきい値のうち、各クラスの再現率が最大になる値を固定。
未達時はF1最大の参考値を示し、採用しない。フォークリフト再現率の下限は {_pct(config['min_forklift_recall'])}。</li>
<li>対象2機種のクラス一致再現率を優先し、同点なら2クラスの誤検知数/画像の合計、次に推論時間が小さい段階を選ぶ。
独自段階は明示指定時のみ対象。乗るタイプ・判別不能・未分類は対象2機種に含めない。</li>
<li>IoU {c.IOU_MATCH} 以上を信頼度順に1対1で照合。s0はCOCO車両4種（信頼度 {c.VEHICLE_THRESHOLD}）、
他はこれに追加学習モデルを併用。重なる車両枠を除去。時間はモデル推論と枠統合の合計の中央値（先頭5枚・画像入出力・描画を除く）。</li>
<li>手押し系は1クラス。機種別に示すのは再現率のみ。適合率・AP50・誤検知は各クラス全体の値。
車系の正解がないため、車系を含む全体の適合率・誤検知率は算出できない。</li></ul>
{_gallery(shown)}
<h2>結果の限界</h2><p>LOCOは歩行撮影で、似た連続画像もあります。固定カメラでの精度は保証しません。
設置後は各カメラで時間帯や天候を変えて正解付き画像を集め、現地で検証してください。</p></main></html>"""
    (c.REPORT / "report.html").write_text(html, encoding="utf-8")
    with (c.REPORT / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(val_rows[0]))
        writer.writeheader()
        writer.writerows(val_rows + test_rows)
    print(f"報告書: {c.REPORT / 'report.html'}\n数値の一覧: {c.REPORT / 'results.csv'}")
