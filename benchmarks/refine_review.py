"""Human review UI for the refine stage: label each refine edit pass/fail to build an eval set.

Error-analysis workflow (look at the data first, binary labels, free-text notes that later become
rubric criteria and per-criterion judges). `build` pairs an EG2 + refine transcript with an
mlx-whisper transcript of the same source and writes the review items; `serve` opens a local page
that plays each segment's audio next to EG2 / refined / Whisper text and saves labels on every change.

    python benchmarks/refine_review.py build --name karpathy \
        --refined <eg2_refined>.json --whisper <mlx_whisper>.json
    python benchmarks/refine_review.py serve   # all built datasets, http://127.0.0.1:8765

Items: every segment refine changed ("edit") plus untouched segments whose words disagree most with
Whisper ("untouched", candidate missed fixes). Whisper is a second opinion, not ground truth.
Data lands in benchmarks/refine_evals/<name>/ (items.json, labels.json); audio is cached in
~/.cache/whisper_translate/review_audio/. An optional suggestions.json ({id: {label, confidence,
note}}, e.g. Claude pre-labels) is shown next to each item; accepting one records `source:
accepted`, so human-decided and accepted labels stay distinguishable.
"""

from __future__ import annotations

import argparse
import difflib
import json
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

EVALS_DIR = Path(__file__).resolve().parent / "refine_evals"
AUDIO_CACHE = Path.home() / ".cache" / "whisper_translate" / "review_audio"
CLIP_PAD = 0.5
UNTOUCHED_MIN_ERRORS = 2
UNTOUCHED_MAX = 40


def word_diff(old: str, new: str) -> List[List[str]]:
    a, b = old.split(), new.split()
    ops: List[List[str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "equal":
            ops.append(["eq", " ".join(a[i1:i2])])
            continue
        if i2 > i1:
            ops.append(["del", " ".join(a[i1:i2])])
        if j2 > j1:
            ops.append(["ins", " ".join(b[j1:j2])])
    return ops


def segment_errors(texts: List[List[str]], ref: List[str]) -> List[int]:
    """Align all segment tokens against the reference tokens at once; count mismatches per segment.

    Dropped words (reference tokens with no counterpart) count against the segment where they fall.
    """
    flat = [tok for toks in texts for tok in toks]
    owner = [i for i, toks in enumerate(texts) for _ in toks]
    errors = [0] * len(texts)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=flat, b=ref, autojunk=False).get_opcodes():
        if tag != "equal" and owner:
            errors[owner[min(i1, len(owner) - 1)]] += max(i2 - i1, j2 - j1)
    return errors


def ensure_audio(source: str, name: str, audio: Optional[Path]) -> Path:
    AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    wav = AUDIO_CACHE / f"{name}.wav"
    if wav.exists():
        return wav
    src = audio
    if src is None:
        yt_dlp = Path(sys.executable).with_name("yt-dlp")
        cmd = [str(yt_dlp) if yt_dlp.exists() else "yt-dlp", "-f", "bestaudio/best", "--no-playlist", "--quiet", "--no-warnings",
               "-o", str(AUDIO_CACHE / f"{name}.src.%(ext)s"), source]
        subprocess.run(cmd, check=True)
        src = next(AUDIO_CACHE.glob(f"{name}.src.*"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000", str(wav)],
                   check=True)
    if audio is None:
        src.unlink()
    return wav


def build(args: argparse.Namespace) -> None:
    from whisper_normalizer.english import EnglishTextNormalizer

    norm = EnglishTextNormalizer()
    refined = json.loads(args.refined.read_text())
    whisper = json.loads(args.whisper.read_text())
    refine_meta = refined.get("metadata", {}).get("refine")
    if not refine_meta:
        sys.exit(f"{args.refined} has no metadata.refine: run the CLI with --refine")
    originals = refine_meta["original_texts"]
    wsegs = whisper["segments"]

    def window(start: float, end: float, pad: float) -> str:
        return " ".join(w["text"].strip() for w in wsegs if w["end"] > start - pad and w["start"] < end + pad)

    ref_tokens = norm(" ".join(w["text"] for w in wsegs)).split()
    eg2_tokens = [norm(t).split() for t in originals]
    refined_tokens = [norm(s["text"]).split() for s in refined["segments"]]
    eg2_errors = segment_errors(eg2_tokens, ref_tokens)
    refined_errors = segment_errors(refined_tokens, ref_tokens)

    items: List[Dict[str, Any]] = []
    untouched: List[Dict[str, Any]] = []
    for idx, (seg, orig) in enumerate(zip(refined["segments"], originals)):
        item = {
            "id": f"s{idx:04d}", "segment": idx, "start": seg["start"], "end": seg["end"],
            "eg2": orig, "refined": seg["text"], "whisper": window(seg["start"], seg["end"], 0.3),
            "diff": word_diff(orig, seg["text"]),
            # Automatic proxy judge (word mismatches vs Whisper), hidden in the UI; scored later
            # against the human labels.
            "auto": {"eg2_errors": eg2_errors[idx], "refined_errors": refined_errors[idx]},
        }
        if seg["text"].strip() != orig.strip():
            items.append({**item, "kind": "edit"})
        elif eg2_errors[idx] >= UNTOUCHED_MIN_ERRORS:
            untouched.append({**item, "kind": "untouched"})
    untouched.sort(key=lambda it: -it["auto"]["eg2_errors"] / max(len(eg2_tokens[it["segment"]]), 1))
    items += untouched[:UNTOUCHED_MAX]
    items.sort(key=lambda it: it["start"])

    out_dir = EVALS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = ensure_audio(refined.get("source", ""), args.name, args.audio)
    dataset = {
        "name": args.name, "source": refined.get("source"), "title": refined.get("metadata", {}).get("x_title")
        or refined.get("metadata", {}).get("youtube_title") or args.refined.stem,
        "refined_file": args.refined.name, "whisper_file": args.whisper.name, "audio": str(wav),
        "refine": {k: v for k, v in refine_meta.items() if k != "original_texts"},
        "created_at": datetime.now(timezone.utc).isoformat(), "items": items,
    }
    (out_dir / "items.json").write_text(json.dumps(dataset, indent=2, ensure_ascii=False))
    kinds = {k: sum(it["kind"] == k for it in items) for k in ("edit", "untouched")}
    print(f"{len(items)} items ({kinds['edit']} edits, {kinds['untouched']} untouched) -> {out_dir / 'items.json'}")


class ReviewHandler(BaseHTTPRequestHandler):
    # name -> {"dataset": items.json, "suggestions": {...}, "labels_path": Path}
    datasets: Dict[str, Dict[str, Any]] = {}
    lock = threading.Lock()

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _labels(ds: Dict[str, Any]) -> Dict[str, Any]:
        return json.loads(ds["labels_path"].read_text()) if ds["labels_path"].exists() else {}

    def do_GET(self) -> None:
        url = urlparse(self.path)
        path = url.path
        if path == "/":
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/api/datasets":
            with self.lock:
                rows = [{"name": name, "title": ds["dataset"]["title"], "items": len(ds["dataset"]["items"]),
                         "labeled": sum(1 for v in self._labels(ds).values() if v.get("label"))}
                        for name, ds in self.datasets.items()]
            self._send(json.dumps(rows).encode(), "application/json")
        elif path == "/api/data":
            ds = self.datasets.get(parse_qs(url.query).get("ds", [""])[0])
            if ds is None:
                self._send(b"unknown dataset", "text/plain", 404)
                return
            with self.lock:
                payload = {**ds["dataset"], "labels": self._labels(ds), "suggestions": ds["suggestions"]}
            payload["items"] = [{k: v for k, v in it.items() if k != "auto"} for it in payload["items"]]
            self._send(json.dumps(payload).encode(), "application/json")
        elif path.startswith("/audio/"):
            name, _, item_id = path[len("/audio/"):].partition("/")
            ds = self.datasets.get(name)
            item = next((it for it in ds["dataset"]["items"] if it["id"] == item_id), None) if ds else None
            if item is None:
                self._send(b"not found", "text/plain", 404)
                return
            start = max(item["start"] - CLIP_PAD, 0)
            clip = subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", f"{item['end'] + CLIP_PAD - start:.2f}",
                 "-i", ds["dataset"]["audio"], "-f", "wav", "-"], capture_output=True, check=True).stdout
            self._send(clip, "audio/wav")
        else:
            self._send(b"not found", "text/plain", 404)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/label":
            self._send(b"not found", "text/plain", 404)
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        ds = self.datasets.get(body.pop("ds", ""))
        if ds is None:
            self._send(b"unknown dataset", "text/plain", 404)
            return
        item_id = body.pop("id")
        with self.lock:
            labels = self._labels(ds)
            entry = {**labels.get(item_id, {}), **body, "updated": datetime.now(timezone.utc).isoformat()}
            if not entry.get("label") and not entry.get("note") and not entry.get("correct"):
                labels.pop(item_id, None)
            else:
                labels[item_id] = entry
            tmp = ds["labels_path"].with_suffix(".tmp")
            tmp.write_text(json.dumps(labels, indent=2, ensure_ascii=False))
            tmp.replace(ds["labels_path"])
        self._send(b'{"ok": true}', "application/json")


def serve(args: argparse.Namespace) -> None:
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found in PATH")
    names = args.name.split(",") if args.name else sorted(p.parent.name for p in EVALS_DIR.glob("*/items.json"))
    for name in names:
        out_dir = EVALS_DIR / name
        items_path = out_dir / "items.json"
        if not items_path.exists():
            sys.exit(f"{items_path} not found: run `build --name {name}` first")
        suggestions_path = out_dir / "suggestions.json"
        ReviewHandler.datasets[name] = {
            "dataset": json.loads(items_path.read_text()),
            "suggestions": json.loads(suggestions_path.read_text()) if suggestions_path.exists() else {},
            "labels_path": out_dir / "labels.json",
        }
    if not ReviewHandler.datasets:
        sys.exit(f"no datasets under {EVALS_DIR}: run `build` first")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler)
    for name, ds in ReviewHandler.datasets.items():
        print(f"{name}: {len(ds['dataset']['items'])} items, labels -> {ds['labels_path']}", flush=True)
    print(f"Review -> http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Refine Review</title>
<style>
:root{--bg:#f7f7f5;--panel:#fff;--text:#1d1d1b;--muted:#6b6b66;--line:#e3e3de;--accent:#3559c7;
--pass:#1f8a4c;--fail:#c2362f;--ins:#d9f2e1;--del:#f9dcda;--ref:#f1f1ec}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--text:#ecece8;--muted:#9a9a94;
--line:#33332f;--accent:#7f9cf5;--pass:#4cc382;--fail:#f07167;--ins:#1e4d32;--del:#5c2522;--ref:#2a2a27}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 -apple-system,system-ui,sans-serif}
header{display:flex;gap:16px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
header h1{font-size:16px;margin:0}header .meta{color:var(--muted);font-size:13px}
.bar{height:6px;flex:1;min-width:120px;background:var(--line);border-radius:3px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent)}
main{display:grid;grid-template-columns:280px 1fr;height:calc(100vh - 58px)}
aside{border-right:1px solid var(--line);overflow:auto;background:var(--panel)}
aside .filters{display:flex;gap:4px;padding:8px;position:sticky;top:0;background:var(--panel);border-bottom:1px solid var(--line);flex-wrap:wrap}
select{font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
button{font:inherit;border:1px solid var(--line);background:var(--panel);color:var(--text);border-radius:6px;padding:4px 10px;cursor:pointer}
button.on{border-color:var(--accent);color:var(--accent)}
.row{display:flex;gap:8px;align-items:center;padding:6px 10px;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px}
.row.cur{background:var(--ref)}.row .t{color:var(--muted);width:48px;font-variant-numeric:tabular-nums}
.row .txt{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dot{width:9px;height:9px;border-radius:50%;border:1.5px solid var(--muted);flex:none}
.dot.pass{background:var(--pass);border-color:var(--pass)}.dot.fail{background:var(--fail);border-color:var(--fail)}
.kind{font-size:11px;padding:0 6px;border-radius:4px;background:var(--ref);color:var(--muted)}
section{overflow:auto;padding:20px 24px}
.q{font-size:14px;color:var(--muted);margin:4px 0 16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:12px}
.card h3{margin:0 0 6px;font-size:12px;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)}
.card p{margin:0;font-size:17px}
ins{background:var(--ins);text-decoration:none;border-radius:3px;padding:0 2px}
del{background:var(--del);border-radius:3px;padding:0 2px}
.ref p{color:var(--muted);font-size:15px}
.actions{display:flex;gap:8px;margin:16px 0}
.actions button{padding:8px 18px;font-weight:600}
.actions .pass.on{background:var(--pass);border-color:var(--pass);color:#fff}
.actions .fail.on{background:var(--fail);border-color:var(--fail);color:#fff}
textarea,input[type=text]{width:100%;font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
textarea{min-height:70px;resize:vertical}label{display:block;font-size:13px;color:var(--muted);margin:12px 0 4px}
.keys{color:var(--muted);font-size:12px;margin-top:20px}kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:11px}
.saved{font-size:12px;color:var(--muted);margin-left:auto}
.sug{border-style:dashed}.sug p{font-size:14px;margin-bottom:8px}.sug b.pass{color:var(--pass)}.sug b.fail{color:var(--fail)}
@media (max-width:760px){main{grid-template-columns:1fr;height:auto}aside{max-height:40vh}}
</style></head><body>
<header><select id="ds" onchange="location.search='?ds='+this.value"></select><h1 id="title">Refine Review</h1><span class="meta" id="count"></span><div class="bar"><i id="prog"></i></div><button id="bulk" onclick="bulkAccept()" style="display:none"></button></header>
<main><aside><div class="filters" id="filters"></div><div id="list"></div></aside>
<section id="detail"></section></main>
<script>
let D, L = {}, view = [], cur = 0, filter = "all", saveTimer;
const $ = s => document.querySelector(s);
const esc = s => s.replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const fmt = t => `${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,"0")}`;
const Q = {edit: "Refine changed this segment. Pass = the edit is an improvement and invents nothing. Fail = the edit is wrong, changes meaning, or adds words that were not said.",
           untouched: "Refine left this segment as-is. Pass = leaving it was fine. Fail = refine missed an error it should have fixed."};
let DS;
async function load(){ const sets = await (await fetch("/api/datasets")).json();
  DS = new URLSearchParams(location.search).get("ds"); if(!sets.some(s => s.name===DS)) DS = sets[0].name;
  $("#ds").innerHTML = sets.map(s => `<option value="${s.name}" ${s.name===DS?"selected":""}>${s.name} (${s.labeled}/${s.items})</option>`).join("");
  D = await (await fetch(`/api/data?ds=${encodeURIComponent(DS)}`)).json(); L = D.labels || {};
  $("#title").textContent = D.title; renderFilters(); applyFilter(); }
const S = id => (D.suggestions || {})[id];
const needsAudit = it => S(it.id) && (S(it.id).label==="fail" || S(it.id).confidence!=="high");
function renderFilters(){ $("#filters").innerHTML = ["all","audit","edit","untouched","unlabeled","fail"].map(f =>
  `<button class="${f===filter?"on":""}" onclick="filter='${f}';applyFilter()">${f}</button>`).join(""); }
function applyFilter(){ renderFilters(); const id = view[cur]?.id;
  view = D.items.filter(it => filter==="all" || it.kind===filter || (filter==="unlabeled" && !L[it.id]?.label) || (filter==="fail" && L[it.id]?.label==="fail") || (filter==="audit" && needsAudit(it)));
  cur = Math.max(0, view.findIndex(it => it.id===id)); renderList(); renderDetail(); }
function renderList(){ $("#list").innerHTML = view.map((it,i) => `<div class="row ${i===cur?"cur":""}" onclick="go(${i})">
  <span class="dot ${L[it.id]?.label||""}"></span><span class="t">${fmt(it.start)}</span><span class="txt">${esc(it.refined)}</span>
  <span class="kind">${it.kind==="edit"?"edit":"kept"}</span></div>`).join("");
  const done = D.items.filter(it => L[it.id]?.label).length, fails = D.items.filter(it => L[it.id]?.label==="fail").length;
  const human = D.items.filter(it => L[it.id]?.label && L[it.id]?.source==="human").length;
  $("#count").textContent = `${done}/${D.items.length} labeled (${human} by you, ${done-human} accepted) · ${fails} fail`; $("#prog").style.width = `${100*done/D.items.length}%`;
  const bulk = D.items.filter(it => !L[it.id]?.label && S(it.id)?.confidence==="high");
  $("#bulk").style.display = bulk.length ? "" : "none";
  $("#bulk").textContent = bulkArmed ? `Click again to accept ${bulk.length}` : `Accept ${bulk.length} high-confidence`;
  document.querySelector(".row.cur")?.scrollIntoView({block:"nearest"}); }
function diffHtml(it, side){ return it.diff.map(([op,t]) => op==="eq" ? esc(t) : op===side ? `<${op}>${esc(t)}</${op}>` : "").filter(Boolean).join(" "); }
function renderDetail(){ const it = view[cur]; if(!it){ $("#detail").innerHTML = "<p class='q'>Nothing in this filter.</p>"; return; }
  const lab = L[it.id] || {};
  $("#detail").innerHTML = `<div class="q">${fmt(it.start)}–${fmt(it.end)} · ${it.kind==="edit"?"refine edit":"untouched segment"} · ${Q[it.kind]}</div>
  <audio id="aud" controls preload="auto" src="/audio/${encodeURIComponent(DS)}/${it.id}"></audio>
  <div class="card"><h3>EG2 raw</h3><p>${diffHtml(it,"del")}</p></div>
  <div class="card"><h3>EG2 + refine</h3><p>${diffHtml(it,"ins")}</p></div>
  <div class="card ref"><h3>mlx-whisper (second opinion, not ground truth)</h3><p>${esc(it.whisper||"—")}</p></div>
  ${S(it.id) ? `<div class="card sug"><h3>Suggested label · ${S(it.id).confidence} confidence${lab.source ? ` · current: ${lab.source}` : ""}</h3>
    <p><b class="${S(it.id).label}">${S(it.id).label.toUpperCase()}</b> ${esc(S(it.id).note)}</p>
    <button onclick="accept()">Accept (a)</button></div>` : ""}
  <div class="actions"><button class="pass ${lab.label==="pass"?"on":""}" onclick="setLabel('pass')">Pass (p)</button>
  <button class="fail ${lab.label==="fail"?"on":""}" onclick="setLabel('fail')">Fail (f)</button><span class="saved" id="saved"></span></div>
  <label for="note">Note: why? what pattern is this? (n)</label><textarea id="note" placeholder="e.g. invented a word that was not said; fixed the tense correctly; wrong product name">${esc(lab.note||"")}</textarea>
  <label for="correct">What was actually said (optional, becomes ground truth)</label><input type="text" id="correct" value="${esc(lab.correct||"").replace(/"/g,"&quot;")}" placeholder="${esc(it.refined).replace(/"/g,"&quot;")}">
  <div class="keys"><kbd>j</kbd>/<kbd>k</kbd> or <kbd>↓</kbd>/<kbd>↑</kbd> next/prev · <kbd>space</kbd> play · <kbd>p</kbd> pass · <kbd>f</kbd> fail · <kbd>a</kbd> accept suggestion · <kbd>n</kbd> note · <kbd>esc</kbd> leave field</div>`;
  $("#note").oninput = $("#correct").oninput = () => { clearTimeout(saveTimer); saveTimer = setTimeout(saveFields, 500); }; }
async function post(id, patch){ L[id] = {...(L[id]||{}), ...patch};
  await fetch("/api/label", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({ds: DS, id, ...patch})});
  $("#saved") && ($("#saved").textContent = "saved"); renderList(); }
function saveFields(){ const it = view[cur]; post(it.id, {note: $("#note").value, correct: $("#correct").value}); }
async function setLabel(v, source="human", note){ const it = view[cur]; const next = L[it.id]?.label===v && source==="human" ? "" : v;
  await post(it.id, {label: next, source: next ? source : "", note: note ?? $("#note").value, correct: $("#correct").value});
  if(next && filter!=="unlabeled") go(cur+1); else applyFilter(); }
function accept(){ const s = S(view[cur].id); if(!s) return; $("#note").value ||= s.note; setLabel(s.label, "accepted"); }
let bulkArmed = false;
async function bulkAccept(){ if(!bulkArmed){ bulkArmed = true; renderList(); setTimeout(() => { bulkArmed = false; renderList(); }, 4000); return; }
  bulkArmed = false;
  for(const it of D.items.filter(it => !L[it.id]?.label && S(it.id)?.confidence==="high"))
    await post(it.id, {label: S(it.id).label, source: "bulk-accepted", note: L[it.id]?.note || S(it.id).note, correct: L[it.id]?.correct || ""});
  applyFilter(); }
function go(i){ if($("#note")) { clearTimeout(saveTimer); const it = view[cur]; const n = $("#note").value, c = $("#correct").value;
    if(n !== (L[it.id]?.note||"") || c !== (L[it.id]?.correct||"")) post(it.id, {note:n, correct:c}); }
  cur = Math.min(Math.max(i,0), view.length-1); renderList(); renderDetail(); }
document.addEventListener("keydown", e => { const typing = ["TEXTAREA","INPUT"].includes(document.activeElement.tagName);
  if(e.key==="Escape"){ document.activeElement.blur(); return; } if(typing) return;
  const a = $("#aud");
  if(e.key==="j"||e.key==="ArrowDown"){ e.preventDefault(); go(cur+1); }
  else if(e.key==="k"||e.key==="ArrowUp"){ e.preventDefault(); go(cur-1); }
  else if(e.key===" "){ e.preventDefault(); a && (a.paused ? (a.currentTime=0, a.play()) : a.pause()); }
  else if(e.key==="p") setLabel("pass"); else if(e.key==="f") setLabel("fail"); else if(e.key==="a") accept();
  else if(e.key==="n"){ e.preventDefault(); $("#note").focus(); } });
load();
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="pair an EG2+refine JSON with an mlx-whisper JSON into review items")
    b.add_argument("--name", required=True, help="dataset name, e.g. karpathy")
    b.add_argument("--refined", type=Path, required=True, help="CLI JSON from --backend eg2 --refine")
    b.add_argument("--whisper", type=Path, required=True, help="CLI JSON from --backend mlx-whisper")
    b.add_argument("--audio", type=Path, default=None, help="local media file (default: download the JSON's source)")
    s = sub.add_parser("serve", help="open the review page")
    s.add_argument("--name", default=None, help="comma-separated datasets (default: all built datasets)")
    s.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    build(args) if args.cmd == "build" else serve(args)


if __name__ == "__main__":
    main()
