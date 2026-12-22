"""結果をHTMLの報告書とCSVにまとめる。"""

from __future__ import annotations

import csv
from html import escape
from typing import Any

from . import common as c
from . import evaluate

CSS = """
:root{--ink:#1c2330;--sub:#5b6475;--line:#dde1e8;--blue:#1f6feb}
*{box-sizing:border-box}body{margin:0;font:15px/1.75 system-ui,"Yu Gothic UI","Hiragino Sans",Meiryo,sans-serif;color:var(--ink);background:#fff}
main{max-width:1040px;margin:auto;padding:36px 20px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:44px 0 10px;padding-top:18px;border-top:1px solid var(--line)}h3{font-size:16px;margin:26px 0 8px}
.lead{font-size:17px}.sub,small{color:var(--sub)}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:640px;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{font-weight:600;color:var(--sub);font-size:13px}th:first-child,td:first-child{text-align:left;white-space:normal}
tr.best td{background:#eef4ff;font-weight:600}.meter{display:inline-block;width:80px;height:8px;background:#edf0f4;border-radius:4px;margin-right:8px;vertical-align:middle}.meter i{display:block;height:100%;background:var(--blue);border-radius:4px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:10px}.gallery img{width:100%;border-radius:6px;display:block}
.key span{display:inline-block;width:12px;height:12px;border:3px solid;margin:0 6px 0 14px;vertical-align:-1px}@media print{h2{break-after:avoid}.gallery img{break-inside:avoid}}
"""


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.1f}%"


def _meter(v: float) -> str:
    return f'<span class="meter"><i style="width:{v * 100:.0f}%"></i></span>{_pct(v)}'


def _table(head: list[str], rows: list[tuple[list[str], bool]]) -> str:
    body = "".join(
        f'<tr{" class=best" if best else ""}>' + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row, best in rows
    )
    return f'<div class="scroll"><table><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead><tbody>{body}</tbody></table></div>'


def _title(stage: str) -> str:
    return f"{stage[1:] if stage in c.STAGES else escape(stage)}. {escape(c.stage_info(stage)['title'])}"


def _metric_rows(results: list[dict[str, Any]], name: str, best: str) -> list[tuple[list[str], bool]]:
    rows = []
    for r in results:
        m = r["classes"][name]
        t = m["tuned"]
        note = "" if m["precision_reached"] or not t["found"] else " *"
        if r["stage"] == "s0" and name == "hand_truck":
            rows.append(([_title("s0"), _meter(0.0), "該当クラスなし", "-", "-", "-", "-"], False))
            continue
        rows.append(
            (
                [
                    _title(r["stage"]),
                    f"{_meter(t['recall'])} <small>({t['found']}/{t['total']})</small>",
                    _pct(t["precision"]) + note,
                    _pct(m["ap50"]),
                    f"{t['fp_per_image']:.2f}",
                    f"{t['threshold']:.2f}",
                    _pct(m["default"]["recall"]),
                ],
                r["stage"] == best,
            )
        )
    return rows


HEAD = ["段階", "再現率（検知率）", "適合率", "AP50", "誤検知/画像", "信頼度", "信頼度0.5での再現率"]


def _breakdown(results: list[dict[str, Any]], name: str, key: str, labels: list[tuple[str, str]], best: str) -> str:
    present = [(k, ja) for k, ja in labels if any(k in r["classes"][name][key] for r in results)]
    if not present:
        return ""
    rows = []
    for r in results:
        cells = [_title(r["stage"])]
        for k, _ in present:
            v = r["classes"][name][key].get(k)
            cells.append(f"{_pct(v['recall'])} <small>({v['found']}/{v['total']})</small>" if v else "-")
        rows.append((cells, r["stage"] == best))
    return _table(["段階"] + [ja for _, ja in present], rows)


def _details(results: list[dict[str, Any]], best: str) -> str:
    html = ""
    sizes = [(k, ja) for k, ja, _, _ in c.SIZE_BINS]
    for name in c.CLASSES:
        html += f"<h3>{c.CLASS_JA[name]}</h3>" + _table(HEAD, _metric_rows(results, name, best))
        html += '<p class="sub">写る大きさ別の再現率</p>' + _breakdown(results, name, "by_size", sizes, best)
    types = _breakdown(results, "hand_truck", "by_type", list(c.TYPES.items()), best)
    html += '<p class="sub">手押し系の機種別の再現率</p>'
    return html + (types or "<p>機種分けが未実施です。<code>python run.py label</code> で分類すると表示されます。</p>")


def _csv(all_results: list[dict[str, Any]]) -> None:
    with (c.REPORT / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["データ", "段階", "内容", "対象", "区分", "再現率", "検知数", "正解数", "適合率", "AP50", "誤検知/画像", "信頼度"])
        for r in all_results:
            base = [c.SPLIT_JA[r["split"]], r["stage"], c.stage_info(r["stage"])["title"]]
            for name, m in r["classes"].items():
                t = m["tuned"]
                w.writerow(
                    base
                    + [c.CLASS_JA[name], "全体", t["recall"], t["found"], t["total"], t["precision"], m["ap50"]]
                    + [t["fp_per_image"], t["threshold"]]
                )
                labels = {k: ja for k, ja, _, _ in c.SIZE_BINS} | c.TYPES
                for group in ("by_size", "by_type"):
                    for k, v in m[group].items():
                        w.writerow(base + [c.CLASS_JA[name], labels[k], v["recall"], v["found"], v["total"]])


def report(min_precision: float) -> None:
    stages = evaluate.evaluated("val")
    if not stages:
        raise SystemExit("評価結果がありません。先に eval を実行してください。")
    c.REPORT.mkdir(parents=True, exist_ok=True)
    val = [evaluate.result(s, "val", min_precision) for s in stages]
    test = [evaluate.result(s, "test", min_precision) for s in evaluate.evaluated("test") if s in stages]
    tested = [r["stage"] for r in test if r["stage"] != "s0"]
    best = evaluate.best_stage(min_precision, tested) if tested or stages != ["s0"] else "s0"
    final = next((r for r in test if r["stage"] == best), None)

    if final:
        parts = []
        for name in c.CLASSES:
            now = final["classes"][name]["tuned"]
            before = next((r["classes"][name]["tuned"]["recall"] for r in test if r["stage"] == "s0"), None)
            change = f"{_pct(before)} から " if before is not None else ""
            parts.append(f"{c.CLASS_JA[name]}の検知率は {change}<b>{_pct(now['recall'])}</b>（適合率 {_pct(now['precision'])}）")
        lead = f"学習にも調整にも使っていない倉庫の画像で、{'、'.join(parts)}でした。採用した段階は「{_title(best)}」です。"
    else:
        lead = "最終試験はまだ実施していません。以下は調整用の倉庫での途中結果です。"

    shown = final or next(r for r in val if r["stage"] == best)
    samples = evaluate.write_samples(shown, c.REPORT / "samples")
    kinds = {"hit": "検知できた例", "miss": "見逃した例（大きく写っている順）", "fp": "誤検知の例（信頼度の高い順）"}
    gallery = ""
    for name in c.CLASSES:
        for kind, title in kinds.items():
            files = samples[name][kind]
            pics = "".join(f'<img loading="lazy" src="samples/{f}" alt="{title}">' for f in files)
            gallery += f"<h3>{c.CLASS_JA[name]}: {title}</h3>" + (f'<div class="gallery">{pics}</div>' if pics else "<p>該当なし</p>")

    speed = "、".join(f"{r['stage']} {r['ms']:.0f}ms" for r in val)
    col = evaluate.COLORS
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>カメラ設置前の検知率向上テスト</title><style>{CSS}</style><main>
<h1>カメラ設置前の検知率向上テスト</h1><p class="sub">対象: フォークリフト、手押し系（ハンドパレット・電動歩行式など）</p>
<p class="lead">{lead}</p>
<h2>最終試験の結果</h2>{_details(test, best) if final else "<p><code>python run.py final</code> を実行すると表示されます。</p>"}
<h2>段階ごとの比較（調整用の倉庫）</h2>
<p>どの改善に効果があったかを比べた結果です。採用する段階と信頼度は、この倉庫の結果だけで決めています。</p>{_details(val, best)}
<p class="sub">* 適合率の目標 {min_precision:.0%} に届かなかったため、再現率と適合率の釣り合いが最もよい信頼度を使っています。</p>
<h2>検知例と見逃し例</h2><p class="key">枠の色:<span style="border-color:{col['hit']}"></span>検知できた<span style="border-color:{col['miss']}"></span>見逃した<span style="border-color:{col['fp']}"></span>誤検知</p>{gallery}
<h2>測定の条件</h2><ul>
<li>データは公開データLOCO（5か所の倉庫で撮影）。{c.warehouses('train')}を学習、{c.warehouses('val')}を調整、{c.warehouses('test')}を最終試験に使用。</li>
<li>正解の枠とのIoUが0.5以上なら検知できたと数える。信頼度は、適合率 {min_precision:.0%} 以上を保つ範囲で再現率が最大になる値。</li>
<li>段階0のフォークリフトは、car・truck・busのどれかで検知できれば正解とした。手押し系に当たるクラスはない。</li>
<li>機種別は再現率だけを示す。モデルは手押し系を1種類として検知するため、機種別の適合率とAP50は計算できない。</li>
<li>1枚あたりの検知時間（高速化前の中央値、{escape(val[-1]['device'])}）: {speed}</li></ul>
<h2>結果の限界</h2><ul>
<li>LOCOは人が歩きながら撮った画像で、固定カメラとは高さと角度が違う。現地の検知率を保証しない。</li>
<li>連続して撮られた似た画像を含むため、件数ほど独立した確認にはなっていない。</li>
<li>乗用車やトラックはLOCOで正解が付いていないため、この試験では測っていない。</li></ul>
<h2>設置後に必要な作業</h2><ul>
<li>2台のカメラそれぞれで、時間帯と天候を変えて画像を集め、正解を付ける。</li>
<li>まず今回のモデルのまま検知率を測り、足りなければ現地画像を加えて再学習する。</li>
<li>信頼度をカメラごとに決め直す。</li></ul>
<p class="sub">データの出典: LOCO（TUM fml）、forklift-object-detection（keremberke、CC BY 4.0、段階4で使用）</p></main></html>"""
    (c.REPORT / "report.html").write_text(html, encoding="utf-8")
    _csv(val + test)
    print(f"報告書: {c.REPORT / 'report.html'}\n数値の一覧: {c.REPORT / 'results.csv'}")
