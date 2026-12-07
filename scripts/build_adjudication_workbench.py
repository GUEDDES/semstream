# ruff: noqa: E501
"""Build a self-contained offline HTML adjudication workbench for inter-annotator disagreements (E16).

Reads two completed annotator JSONL sheets, runs `sheet_agreement`, and generates an offline
HTML page displaying ONLY the disagreeing `(entity_id, path, value)` pairs together with both
annotators' labels, notes, and the highlighted input payload. Exports `resolutions.json` in the
exact format accepted by `semstream annotate adjudicate --resolutions`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semstream.annotate.agreement import sheet_agreement
from semstream.io.jsonl import read_jsonl

ADJ_HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>SemStream — Arbitrage des désaccords (__COUNT__ cas)</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --card: #273549; --text: #f1f5f9; --muted: #94a3b8;
    --border: #334155; --accent: #38bdf8; --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }
  header { padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 16px; color: var(--accent); }
  .badge { padding: 3px 9px; border-radius: 999px; font-size: 12px; background: var(--card); border: 1px solid var(--border); }
  .spacer { flex: 1; }
  button { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #38bdf8; font-weight: 600; }
  main { flex: 1; display: grid; grid-template-columns: 1.05fr 1fr; gap: 12px; padding: 12px; min-height: 0; }
  .pane { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; display: flex; flex-direction: column; min-height: 0; overflow: hidden; }
  .pane-head { padding: 10px 14px; border-bottom: 1px solid var(--border); display: flex; gap: 8px; align-items: center; background: rgba(15,23,42,.4); font-size: 13px; }
  .pane-body { padding: 14px; overflow: auto; flex: 1; }
  pre.payload { margin: 0; font-family: Consolas, Menlo, monospace; font-size: 13px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; }
  mark.hl { background: #fde047; color: #0f172a; padding: 0 2px; border-radius: 3px; font-weight: 700; }
  .box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 12px; }
  .lbl-pill { display: inline-block; padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 12px; }
  .lbl-correct { background: rgba(34,197,94,.2); color: #86efac; }
  .lbl-incorrect { background: rgba(239,68,68,.25); color: #fca5a5; }
  .lbl-not_derivable { background: rgba(245,158,11,.25); color: #fcd34d; }
  .choice-row { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
  .choice-btn { padding: 10px 16px; font-size: 14px; font-weight: 600; }
  .choice-btn.sel[data-lbl="correct"] { background: var(--green); border-color: var(--green); color: #052e16; }
  .choice-btn.sel[data-lbl="incorrect"] { background: var(--red); border-color: var(--red); color: #fff; }
  .choice-btn.sel[data-lbl="not_derivable"] { background: var(--amber); border-color: var(--amber); color: #1c1917; }
  .note { margin-top: 6px; font-size: 12px; color: var(--muted); font-style: italic; }
  footer { padding: 8px 16px; background: var(--panel); border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); display: flex; gap: 14px; align-items: center; }
  kbd { background: var(--card); border: 1px solid var(--border); padding: 1px 5px; border-radius: 4px; color: var(--text); font-family: Consolas, monospace; }
</style>
</head>
<body>
<header>
  <h1>Arbitrage des désaccords — audit_100</h1>
  <span class="badge" id="progBadge">0 / __COUNT__</span>
  <span class="badge">Exact: __EXACT__% · κ=__KAPPA__ · α=__ALPHA__</span>
  <button id="prevBtn">← Préc.</button>
  <span id="idxLabel" style="font-size:13px;min-width:60px;text-align:center;">1 / __COUNT__</span>
  <button id="nextBtn">Suiv. →</button>
  <div class="spacer"></div>
  <button id="exportBtn" class="primary">⬇ Exporter resolutions.json</button>
</header>

<main>
  <section class="pane">
    <div class="pane-head">
      <strong id="entId">—</strong>
      <span class="badge" id="entMeta">—</span>
    </div>
    <div class="pane-body">
      <pre class="payload" id="payloadView"></pre>
    </div>
  </section>

  <section class="pane">
    <div class="pane-head"><strong>Décision d'arbitrage finale</strong></div>
    <div class="pane-body">
      <div class="box">
        <div style="font-size:12px;color:var(--muted);">Propriété / Valeur candidate (provider gold) :</div>
        <div style="margin-top:6px;font-family:Consolas,monospace;font-size:14px;">
          <strong style="color:var(--accent);" id="pairPath"></strong> = <span id="pairVal"></span>
        </div>
      </div>

      <div class="box">
        <div><strong>Annotateur 1 :</strong> <span id="lblA"></span></div>
        <div class="note" id="noteA"></div>
      </div>

      <div class="box">
        <div><strong>Annotateur 2 :</strong> <span id="lblB"></span></div>
        <div class="note" id="noteB"></div>
      </div>

      <div class="box">
        <div><strong>Verdict final (adjudicateur) :</strong></div>
        <div class="choice-row">
          <button class="choice-btn" data-lbl="correct">[1] correct</button>
          <button class="choice-btn" data-lbl="incorrect">[2] incorrect</button>
          <button class="choice-btn" data-lbl="not_derivable">[3] not_derivable</button>
        </div>
      </div>
    </div>
  </section>
</main>

<footer>
  <span>Raccourcis : <kbd>1</kbd> correct · <kbd>2</kbd> incorrect · <kbd>3</kbd> not_derivable · <kbd>←</kbd>/<kbd>→</kbd> naviguer</span>
  <span class="spacer"></span>
  <span id="saveStatus">Sauvegarde automatique active</span>
</footer>

<script>
const STORAGE_KEY = "semstream_adjudicate_audit100_v1";
const ITEMS = __ITEMS_JSON__;

let decisions = {};
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) decisions = JSON.parse(saved) || {};
} catch (e) {}

let cur = 0;

function keyOf(it) { return it.entity_id + "||" + it.path + "||" + it.value; }
function esc(s) { return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }

function highlightPayload(obj, val) {
  let out = esc(JSON.stringify(obj, null, 2));
  const s = String(val || "").trim();
  const probes = [s, s.slice(0, 40)].filter(x => x.length >= 3);
  for (const p of probes) {
    try {
      const rx = new RegExp(p.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&"), "gi");
      if (rx.test(out)) {
        out = out.replace(rx, m => `<mark class="hl">${m}</mark>`);
        break;
      }
    } catch (e) {}
  }
  return out;
}

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(decisions));
  document.getElementById("saveStatus").textContent = "Sauvegardé (" + new Date().toLocaleTimeString() + ")";
}

function render() {
  const resolved = ITEMS.filter(it => decisions[keyOf(it)]).length;
  document.getElementById("progBadge").textContent = `Arbitrés : ${resolved} / ${ITEMS.length}`;
  document.getElementById("idxLabel").textContent = `${cur + 1} / ${ITEMS.length}`;

  const it = ITEMS[cur];
  document.getElementById("entId").textContent = it.entity_id;
  document.getElementById("entMeta").textContent = `${it.source} · ${it.target_class}`;
  document.getElementById("payloadView").innerHTML = highlightPayload(it.payload, it.value);
  document.getElementById("pairPath").textContent = it.path;
  document.getElementById("pairVal").textContent = it.value;

  document.getElementById("lblA").innerHTML = `<span class="lbl-pill lbl-${it.label_a}">${it.label_a}</span>`;
  document.getElementById("noteA").textContent = it.note_a ? "Note A1 : " + it.note_a : "(aucune note)";
  document.getElementById("lblB").innerHTML = `<span class="lbl-pill lbl-${it.label_b}">${it.label_b}</span>`;
  document.getElementById("noteB").textContent = it.note_b ? "Note A2 : " + it.note_b : "(aucune note)";

  const chosen = decisions[keyOf(it)] || "";
  document.querySelectorAll(".choice-btn").forEach(btn => {
    btn.classList.toggle("sel", btn.dataset.lbl === chosen);
  });
}

function choose(lbl) {
  decisions[keyOf(ITEMS[cur])] = lbl;
  save();
  if (cur + 1 < ITEMS.length) cur++;
  render();
}

document.querySelectorAll(".choice-btn").forEach(btn => {
  btn.onclick = () => choose(btn.dataset.lbl);
});
document.getElementById("prevBtn").onclick = () => { if (cur > 0) { cur--; render(); } };
document.getElementById("nextBtn").onclick = () => { if (cur + 1 < ITEMS.length) { cur++; render(); } };

document.getElementById("exportBtn").onclick = () => {
  const missing = ITEMS.filter(it => !decisions[keyOf(it)]).length;
  if (missing > 0 && !confirm(`Il reste ${missing} désaccord(s) non arbitré(s). Exporter quand même ?`)) return;
  const out = {
    resolutions: ITEMS.map(it => ({
      entity_id: it.entity_id,
      path: it.path,
      value: it.value,
      label_a: it.label_a,
      label_b: it.label_b,
      final_label: decisions[keyOf(it)] || ""
    }))
  };
  const blob = new Blob([JSON.stringify(out, null, 2) + "\\n"], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "resolutions_audit100.json";
  a.click();
};

document.addEventListener("keydown", (e) => {
  if (e.key === "1") choose("correct");
  else if (e.key === "2") choose("incorrect");
  else if (e.key === "3") choose("not_derivable");
  else if (e.key === "ArrowRight") document.getElementById("nextBtn").click();
  else if (e.key === "ArrowLeft") document.getElementById("prevBtn").click();
});

render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline HTML adjudication page.")
    parser.add_argument("--sheet-a", type=Path, required=True)
    parser.add_argument("--sheet-b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows_a = read_jsonl(args.sheet_a)
    rows_b = read_jsonl(args.sheet_b)
    agr = sheet_agreement(rows_a, rows_b)
    map_a = {r["entity_id"]: r for r in rows_a}
    map_b = {r["entity_id"]: r for r in rows_b}

    items = []
    for d in agr["disagreements"]:
        eid = d["entity_id"]
        ra = map_a[eid]
        rb = map_b[eid]
        items.append(
            {
                "entity_id": eid,
                "source": ra["source"],
                "target_class": ra["target_class"],
                "payload": ra["payload"],
                "path": d["path"],
                "value": d["value"],
                "label_a": d["label_a"],
                "label_b": d["label_b"],
                "note_a": ra.get("notes", ""),
                "note_b": rb.get("notes", ""),
            }
        )

    items_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    rendered = (
        ADJ_HTML.replace("__COUNT__", str(len(items)))
        .replace("__EXACT__", f"{agr['exact_agreement'] * 100:.2f}")
        .replace("__KAPPA__", f"{agr['cohens_kappa']:.4f}")
        .replace("__ALPHA__", f"{agr['krippendorff_alpha']:.4f}")
        .replace("__ITEMS_JSON__", items_json)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"Built adjudication workbench ({len(items)} disagreements) -> {args.out}")


if __name__ == "__main__":
    main()
