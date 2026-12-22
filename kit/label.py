"""手押し系の機種を、画像を見ながらキー操作で分けるための画面。

このPCの中だけで動き、外部には公開しない。
"""

from __future__ import annotations

import csv
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

from . import common as c
from . import data, metrics

PAGE = """<!doctype html><html lang="ja"><meta charset="utf-8"><title>手押し系の機種分け</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.6 system-ui,"Yu Gothic UI",Meiryo,sans-serif;background:#f4f5f7;color:#1c2330}
main{max-width:1100px;margin:auto;padding:20px}h1{font-size:20px;margin:0}
header{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.bar{height:6px;background:#dde1e8;border-radius:3px;margin:10px 0 16px}.bar i{display:block;height:100%;background:#1f6feb;border-radius:3px;width:0}
.views{display:grid;grid-template-columns:1fr 1fr;gap:12px}figure{margin:0;background:#fff;border:1px solid #dde1e8;border-radius:8px;padding:8px}
figure img{width:100%;height:46vh;object-fit:contain;display:block}figcaption{font-size:13px;color:#5b6475}
.buttons{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}button{font:inherit;padding:10px 16px;border:1px solid #c5cbd6;border-radius:8px;background:#fff;cursor:pointer}
button:hover{border-color:#1f6feb}button.on{background:#1f6feb;color:#fff;border-color:#1f6feb}kbd{font:600 13px ui-monospace,monospace;margin-right:6px;opacity:.7}
p{color:#5b6475;font-size:14px}#msg{color:#b42318}@media(max-width:700px){.views{grid-template-columns:1fr}figure img{height:34vh}}
</style><main><header><h1>手押し系の機種分け</h1><span id="count"></span></header><div class="bar"><i id="fill"></i></div>
<div id="work"><div class="views"><figure><img id="crop" alt="対象の拡大"><figcaption>対象の拡大</figcaption></figure>
<figure><img id="full" alt="全体"><figcaption>全体（赤枠が対象）</figcaption></figure></div>
<div class="buttons" id="types"></div>
<div class="buttons"><button id="prev"><kbd>←</kbd>戻る</button><button id="next"><kbd>→</kbd>進む</button><button id="jump"><kbd>N</kbd>次の未分類へ</button></div></div>
<p id="msg" role="alert"></p>
<p>押すたびに保存されます。途中で閉じても、次に開いたときは続きから始まります。<br>
ハンドパレット: 手でハンドルを押し引きする、モーターのないもの。電動歩行式: モーターや電池の箱が付き、人が歩いて操作するもの。乗るタイプ: 人が乗る台や座席があるもの。</p></main>
<script>
const T=__TYPES__;let items=[],i=0;const $=q=>document.getElementById(q);
const keys=Object.keys(T);
keys.forEach((k,n)=>{const b=document.createElement('button');b.dataset.k=k;b.innerHTML='<kbd>'+(n+1)+'</kbd>'+T[k];b.onclick=()=>mark(k);$('types').append(b)});
function show(){const done=items.filter(x=>x.type).length;$('count').textContent=`${i+1} 番目 / 全 ${items.length} 件（分類済み ${done} 件）`;
$('fill').style.width=100*done/items.length+'%';const x=items[i],q='?key='+encodeURIComponent(x.key);
$('crop').src='/crop'+q;$('full').src='/full'+q;document.querySelectorAll('#types button').forEach(b=>b.classList.toggle('on',b.dataset.k===x.type));
if(items[i+1])new Image().src='/crop?key='+encodeURIComponent(items[i+1].key)}
let saving=false;
function busy(active){saving=active;document.querySelectorAll('button').forEach(b=>b.disabled=active)}
async function mark(k){
if(saving||!items.length||$('crop').complete===false||$('full').complete===false)return;
const x=items[i];busy(true);
try{const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key:x.key,type:k})});if(!r.ok)throw 0}
catch{$('msg').textContent='保存できませんでした。黒い画面（ターミナル）が閉じていないか確認してください。';return}
finally{busy(false)}
$('msg').textContent='';x.type=k;if(items.every(y=>y.type))$('msg').textContent='すべて分類しました。画面を閉じて、ターミナルで Ctrl+C を押してください。';move(1)}
function move(d){if(saving||!items.length)return;i=Math.max(0,Math.min(items.length-1,i+d));show()}
function jump(){if(saving)return;const n=items.length;for(let s=1;s<=n;s++){const j=(i+s)%n;if(!items[j].type){i=j;return show()}}}
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('jump').onclick=jump;
addEventListener('keydown',e=>{if(e.repeat||!items.length)return;if(keys[e.key-1])mark(keys[e.key-1]);else if(e.key==='ArrowLeft')move(-1);else if(e.key==='ArrowRight')move(1);else if(e.key.toLowerCase()==='n')jump()});
fetch('/items').then(r=>r.json()).then(d=>{items=d;if(!d.length){$('work').hidden=true;$('msg').textContent='対象の枠がありません。';return}i=Math.max(0,d.findIndex(x=>!x.type));show()});
</script></html>"""


def _items(splits: list[str]) -> list[dict]:
    hand = c.CLASSES.index("hand_truck")
    out = []
    for split in splits:
        coco = data.load_eval(split)
        images = {im["id"]: im for im in coco["images"]}
        for a in coco["annotations"]:
            if a["category_id"] == hand:
                path = data.eval_folder(split) / images[a["image_id"]]["file_name"]
                out.append({"key": a["key"], "path": path, "bbox": a["bbox"]})
    return out


def _save(types: dict[str, str]) -> None:
    c.LABELS.parent.mkdir(parents=True, exist_ok=True)
    tmp = c.LABELS.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "type"])
        w.writerows(sorted(types.items()))
    tmp.replace(c.LABELS)


def _render(item: dict, crop: bool) -> bytes:
    with Image.open(item["path"]) as f:
        image = f.convert("RGB")
    x, y, w, h = item["bbox"]
    if crop:
        pad = max(w, h) * 0.25 + 8
        image = image.crop(
            (max(0, x - pad), max(0, y - pad), min(image.width, x + w + pad), min(image.height, y + h + pad))
        )
        scale = 640 / max(image.size)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    else:
        ImageDraw.Draw(image).rectangle([x, y, x + w, y + h], outline="#e5484d", width=max(3, image.width // 300))
        image.thumbnail((1280, 1280))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def make_server(splits: list[str], port: int) -> ThreadingHTTPServer:
    items = _items(splits)
    by_key = {x["key"]: x for x in items}
    types = metrics.load_types()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            item = by_key.get(parse_qs(url.query).get("key", [""])[0])
            if url.path == "/":
                page = PAGE.replace("__TYPES__", json.dumps(c.TYPES, ensure_ascii=False))
                self._send(page.encode(), "text/html; charset=utf-8")
            elif url.path == "/items":
                rows = [{"key": x["key"], "type": types.get(x["key"], "")} for x in items]
                self._send(json.dumps(rows).encode(), "application/json")
            elif url.path in ("/crop", "/full") and item:
                self._send(_render(item, url.path == "/crop"), "image/jpeg")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                return self._send(b"forbidden", "text/plain", 403)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                key, kind = body["key"], body["type"]
            except (ValueError, KeyError, TypeError):
                return self._send(b"bad request", "text/plain", 400)
            if self.path != "/save" or key not in by_key or kind not in c.TYPES:
                return self._send(b"bad request", "text/plain", 400)
            with lock:
                types[key] = kind
                _save(types)
            self._send(b"{}", "application/json")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def label(splits: list[str], port: int, open_browser: bool = True) -> None:
    server = make_server(splits, port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"ブラウザで開いてください: {url}\n終わったら Ctrl+C を押してください。")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\n保存先: {c.LABELS}")
