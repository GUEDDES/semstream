# ruff: noqa: E501
"""Build self-contained offline HTML workbenches for independent dual human annotation (E16).

Reads exported `sheet_annotator_*.jsonl` files (never modified in place) and writes
standalone HTML files next to them (inside gitignored `data/annotation_sheets/`).
Exported JSONL files match the exact schema consumed by `semstream annotate agreement`
and `semstream annotate adjudicate`.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from semstream.io.jsonl import read_jsonl

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>SemStream — Atelier d'annotation humaine (__TITLE__)</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --card: #273549; --text: #f1f5f9; --muted: #94a3b8;
    --border: #334155; --accent: #38bdf8; --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }
  header { padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; color: var(--accent); }
  .badge { padding: 3px 8px; border-radius: 999px; font-size: 12px; background: var(--card); border: 1px solid var(--border); }
  .spacer { flex: 1; }
  button, select, input { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #38bdf8; font-weight: 600; }
  button.green { background: #15803d; border-color: var(--green); }
  main { flex: 1; display: grid; grid-template-columns: 1fr 1.15fr; gap: 12px; padding: 12px; min-height: 0; }
  .pane { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; display: flex; flex-direction: column; min-height: 0; overflow: hidden; }
  .pane-head { padding: 10px 14px; border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 8px; font-size: 13px; background: rgba(15,23,42,.4); }
  .pane-body { padding: 14px; overflow: auto; flex: 1; }
  pre.payload { margin: 0; font-family: Consolas, Menlo, monospace; font-size: 13px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; }
  mark.hl { background: #fde047; color: #0f172a; padding: 0 2px; border-radius: 3px; font-weight: 700; }
  .pair { padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; margin-bottom: 8px; background: var(--card); display: flex; flex-direction: column; gap: 6px; transition: border-color .1s; }
  .pair.active { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(56,189,248,.25); }
  .pair-top { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .pair-path { font-family: Consolas, monospace; color: var(--accent); font-weight: 700; font-size: 13px; }
  .pair-val { font-family: Consolas, monospace; font-size: 13px; word-break: break-word; color: #e2e8f0; }
  .pair-btns { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .lbl-btn { padding: 4px 10px; font-size: 12px; opacity: .75; }
  .lbl-btn.selected { opacity: 1; font-weight: 700; color: #fff; }
  .lbl-btn[data-lbl="correct"].selected { background: var(--green); border-color: var(--green); color: #052e16; }
  .lbl-btn[data-lbl="incorrect"].selected { background: var(--red); border-color: var(--red); }
  .lbl-btn[data-lbl="not_derivable"].selected { background: var(--amber); border-color: var(--amber); color: #1c1917; }
  .match-tag { font-size: 11px; padding: 2px 6px; border-radius: 4px; margin-left: auto; }
  .match-yes { background: rgba(34,197,94,.2); color: #86efac; }
  .match-no { background: rgba(245,158,11,.2); color: #fcd34d; }
  .missing-box { margin-top: 12px; padding-top: 12px; border-top: 1px dashed var(--border); }
  .missing-row { display: flex; gap: 6px; margin-top: 6px; }
  .missing-row input { flex: 1; cursor: text; }
  .chip { display: inline-flex; align-items: center; gap: 6px; padding: 3px 8px; margin: 4px 4px 0 0; background: #0f172a; border: 1px solid var(--border); border-radius: 6px; font-size: 12px; font-family: Consolas, monospace; }
  footer { padding: 8px 16px; background: var(--panel); border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); display: flex; gap: 14px; flex-wrap: wrap; align-items: center; }
  kbd { background: var(--card); border: 1px solid var(--border); padding: 1px 5px; border-radius: 4px; color: var(--text); font-family: Consolas, monospace; }
</style>
</head>
<body>
<header>
  <h1>SemStream Audit — __TITLE__</h1>
  <span class="badge" id="progBadge">0 / 0</span>
  <select id="filterSelect" title="Filtrer les entités">
    <option value="all">Toutes les entités</option>
    <option value="todo">Non terminées seulement</option>
    <option value="tricky">Priorité : paires non littérales</option>
    <option value="wdc">Source : wdc</option>
    <option value="datacite">Source : datacite</option>
    <option value="zenodo">Source : zenodo</option>
    <option value="huggingface">Source : huggingface</option>
    <option value="lever">Source : lever</option>
  </select>
  <button id="prevBtn">← Préc.</button>
  <span id="idxLabel" style="font-size:13px;min-width:74px;text-align:center;">1 / 1</span>
  <button id="nextBtn">Suiv. →</button>
  <button id="allCorrectBtn" class="green" title="Raccourci : A">✓ Tout marquer correct (A)</button>
  <div class="spacer"></div>
  <label style="font-size:12px;">Importer JSONL <input id="importInput" type="file" accept=".jsonl" style="width:155px;"></label>
  <button id="exportBtn" class="primary">⬇ Exporter JSONL complété</button>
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
    <div class="pane-head">
      <strong>Paires (path, value) du gold fournisseur à vérifier</strong>
      <span class="spacer"></span>
      <span id="entStatus" class="badge">—</span>
    </div>
    <div class="pane-body">
      <div id="pairsList"></div>
      <div class="missing-box">
        <div style="font-size:12px;color:var(--muted);">Paires dérivables manquantes dans le gold (optionnel) :</div>
        <div id="missingChips"></div>
        <div class="missing-row">
          <input id="missPath" placeholder="ex. author.name ou offers.price">
          <input id="missVal" placeholder="valeur normalisée observée dans le payload">
          <button id="addMissBtn">+ Ajouter</button>
        </div>
        <div class="missing-row" style="margin-top:8px;">
          <input id="notesInput" placeholder="Note libre sur cette entité (optionnel)...">
        </div>
      </div>
    </div>
  </section>
</main>

<footer>
  <span>Raccourcis : <kbd>1</kbd> correct · <kbd>2</kbd> incorrect · <kbd>3</kbd> not_derivable · <kbd>A</kbd> tout correct + suivant · <kbd>↑/↓</kbd> paire · <kbd>←/→</kbd> entité</span>
  <span class="spacer"></span>
  <span id="saveStatus">Sauvegarde locale automatique active</span>
</footer>

<script>
const STORAGE_KEY = __STORAGE_KEY__;
const EXPORT_NAME = __EXPORT_NAME__;
const INITIAL_DATA = __DATA_JSON__;

let data = INITIAL_DATA;
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) {
    const parsed = JSON.parse(saved);
    if (Array.isArray(parsed) && parsed.length === INITIAL_DATA.length) data = parsed;
  }
} catch (e) {}

let filteredIdx = data.map((_, i) => i);
let curPos = 0;
let curPair = 0;

function saveLocal() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
    document.getElementById("saveStatus").textContent = "Sauvegardé (" + new Date().toLocaleTimeString() + ")";
  } catch (e) {
    document.getElementById("saveStatus").textContent = "Mémoire locale pleine — pensez à exporter JSONL";
  }
}

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function isEntityDone(row) {
  return (row.pairs || []).every(p => p.label && p.label.length > 0);
}

function hasNonLiteral(row) {
  return (row.pairs || []).some(p => !hasTextMatch(row.payload, p.value));
}

function rebuildFilter() {
  const mode = document.getElementById("filterSelect").value;
  filteredIdx = [];
  data.forEach((r, i) => {
    if (mode === "all") filteredIdx.push(i);
    else if (mode === "todo") { if (!isEntityDone(r)) filteredIdx.push(i); }
    else if (mode === "tricky") { if (hasNonLiteral(r)) filteredIdx.push(i); }
    else if (r.source === mode) filteredIdx.push(i);
  });
  if (curPos >= filteredIdx.length) curPos = Math.max(0, filteredIdx.length - 1);
  curPair = 0;
  render();
}

function highlightPayload(payloadObj, val) {
  const raw = JSON.stringify(payloadObj, null, 2);
  let escaped = escapeHtml(raw);
  const needle = String(val || "").trim();
  if (needle.length >= 2) {
    try {
      const rx = new RegExp(needle.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&"), "gi");
      escaped = escaped.replace(rx, m => `<mark class="hl">${m}</mark>`);
    } catch (e) {}
  }
  return escaped;
}

function hasTextMatch(payloadObj, val) {
  const raw = JSON.stringify(payloadObj).toLowerCase();
  const v = String(val || "").trim().toLowerCase();
  if (!v) return false;
  if (raw.includes(v)) return true;
  const num = v.replace(/[^0-9.]/g, "");
  return num.length >= 2 && raw.includes(num);
}

function render() {
  const doneEnt = data.filter(isEntityDone).length;
  let donePairs = 0, totalPairs = 0;
  data.forEach(r => (r.pairs || []).forEach(p => { totalPairs++; if (p.label) donePairs++; }));
  document.getElementById("progBadge").textContent = `Entités : ${doneEnt}/${data.length} · Paires : ${donePairs}/${totalPairs}`;

  if (filteredIdx.length === 0) {
    document.getElementById("idxLabel").textContent = "0 / 0";
    document.getElementById("entId").textContent = "Aucune entité dans ce filtre (bravo !)";
    document.getElementById("entMeta").textContent = "—";
    document.getElementById("payloadView").innerHTML = "";
    document.getElementById("pairsList").innerHTML = "";
    return;
  }

  const row = data[filteredIdx[curPos]];
  if (curPair >= row.pairs.length) curPair = Math.max(0, row.pairs.length - 1);
  document.getElementById("idxLabel").textContent = `${curPos + 1} / ${filteredIdx.length}`;
  document.getElementById("entId").textContent = row.entity_id;
  document.getElementById("entMeta").textContent = `${row.source} · ${row.target_class}`;
  document.getElementById("entStatus").textContent = isEntityDone(row) ? "✓ Terminée" : "En cours";

  const activeVal = row.pairs[curPair] ? row.pairs[curPair].value : "";
  document.getElementById("payloadView").innerHTML = highlightPayload(row.payload, activeVal);

  const list = document.getElementById("pairsList");
  list.innerHTML = "";
  // Triage display: list non-verbatim pairs first so annotators spot tricky items immediately
  const ordered = row.pairs.map((p, idx) => ({ p, idx, matched: hasTextMatch(row.payload, p.value) }));
  ordered.sort((a, b) => Number(a.matched) - Number(b.matched) || a.idx - b.idx);
  ordered.forEach(({ p, idx, matched }) => {
    const div = document.createElement("div");
    div.className = "pair" + (idx === curPair ? " active" : "");
    div.onclick = () => { curPair = idx; render(); };
    div.innerHTML = `
      <div class="pair-top">
        <span class="pair-path">${escapeHtml(p.path)}</span>
        <span class="pair-val">${escapeHtml(p.value)}</span>
        <span class="match-tag ${matched ? "match-yes" : "match-no"}">${matched ? "✓ verbatim payload" : "⚠ à vérifier"}</span>
      </div>
      <div class="pair-btns">
        <button class="lbl-btn ${p.label === "correct" ? "selected" : ""}" data-lbl="correct">[1] correct</button>
        <button class="lbl-btn ${p.label === "incorrect" ? "selected" : ""}" data-lbl="incorrect">[2] incorrect</button>
        <button class="lbl-btn ${p.label === "not_derivable" ? "selected" : ""}" data-lbl="not_derivable">[3] not_derivable</button>
      </div>`;
    div.querySelectorAll(".lbl-btn").forEach(btn => {
      btn.onclick = (ev) => {
        ev.stopPropagation();
        setLabel(idx, btn.dataset.lbl);
      };
    });
    list.appendChild(div);
  });

  const chips = document.getElementById("missingChips");
  chips.innerHTML = "";
  (row.missing_pairs || []).forEach((mp, mi) => {
    const sp = document.createElement("span");
    sp.className = "chip";
    sp.innerHTML = `${escapeHtml(mp.path)} = ${escapeHtml(mp.value)} <a href="#" style="color:#f87171;text-decoration:none;">×</a>`;
    sp.querySelector("a").onclick = (ev) => {
      ev.preventDefault();
      row.missing_pairs.splice(mi, 1);
      saveLocal();
      render();
    };
    chips.appendChild(sp);
  });
  document.getElementById("notesInput").value = row.notes || "";
}

function setLabel(pairIdx, lbl) {
  if (!filteredIdx.length) return;
  const row = data[filteredIdx[curPos]];
  if (!row.pairs[pairIdx]) return;
  row.pairs[pairIdx].label = lbl;
  saveLocal();
  if (pairIdx + 1 < row.pairs.length) {
    curPair = pairIdx + 1;
  } else if (curPos + 1 < filteredIdx.length) {
    curPos++;
    curPair = 0;
  }
  render();
}

document.getElementById("prevBtn").onclick = () => { if (curPos > 0) { curPos--; curPair = 0; render(); } };
document.getElementById("nextBtn").onclick = () => { if (curPos + 1 < filteredIdx.length) { curPos++; curPair = 0; render(); } };
document.getElementById("filterSelect").onchange = rebuildFilter;
document.getElementById("allCorrectBtn").onclick = () => {
  if (!filteredIdx.length) return;
  const row = data[filteredIdx[curPos]];
  row.pairs.forEach(p => { if (!p.label) p.label = "correct"; });
  saveLocal();
  if (curPos + 1 < filteredIdx.length) { curPos++; curPair = 0; }
  render();
};

document.getElementById("addMissBtn").onclick = () => {
  if (!filteredIdx.length) return;
  const p = document.getElementById("missPath").value.trim();
  const v = document.getElementById("missVal").value.trim();
  if (!p || !v) return;
  const row = data[filteredIdx[curPos]];
  row.missing_pairs = row.missing_pairs || [];
  row.missing_pairs.push({ path: p, value: v });
  document.getElementById("missPath").value = "";
  document.getElementById("missVal").value = "";
  saveLocal();
  render();
};

document.getElementById("notesInput").oninput = (e) => {
  if (!filteredIdx.length) return;
  data[filteredIdx[curPos]].notes = e.target.value;
  saveLocal();
};

document.getElementById("exportBtn").onclick = () => {
  const lines = data.map(r => JSON.stringify(r)).join("\\n") + "\\n";
  const blob = new Blob([lines], { type: "application/jsonl;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = EXPORT_NAME;
  a.click();
};

document.getElementById("importInput").onchange = (ev) => {
  const file = ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const rows = String(reader.result).split(/\\r?\\n/).filter(Boolean).map(l => JSON.parse(l));
    if (rows.length === data.length) {
      data = rows;
      saveLocal();
      rebuildFilter();
      alert("Import JSONL réussi (" + rows.length + " entités).");
    } else {
      alert("Nombre d'entités incompatible : " + rows.length + " vs " + data.length);
    }
  };
  reader.readAsText(file, "utf-8");
};

document.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.key === "1") setLabel(curPair, "correct");
  else if (e.key === "2") setLabel(curPair, "incorrect");
  else if (e.key === "3") setLabel(curPair, "not_derivable");
  else if (e.key.toLowerCase() === "a") document.getElementById("allCorrectBtn").click();
  else if (e.key === "ArrowDown" || e.key.toLowerCase() === "j") {
    const row = data[filteredIdx[curPos]];
    if (row && curPair + 1 < row.pairs.length) { curPair++; render(); }
  } else if (e.key === "ArrowUp" || e.key.toLowerCase() === "k") {
    if (curPair > 0) { curPair--; render(); }
  } else if (e.key === "ArrowRight" || e.key.toLowerCase() === "n") {
    document.getElementById("nextBtn").click();
  } else if (e.key === "ArrowLeft" || e.key.toLowerCase() === "p") {
    document.getElementById("prevBtn").click();
  }
});

render();
</script>
</body>
</html>
"""


def build_workbench(jsonl_path: Path, out_html: Path | None = None) -> Path:
    rows = read_jsonl(jsonl_path)
    out = out_html or jsonl_path.with_suffix(".html")
    title = f"{jsonl_path.parent.name} / {jsonl_path.stem}"
    storage_key = f"semstream_workbench_v1_{jsonl_path.parent.name}_{jsonl_path.stem}"
    export_name = f"{jsonl_path.stem}_completed.jsonl"
    # Escape </script> safely inside embedded JSON
    data_json = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    rendered = (
        HTML_TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__STORAGE_KEY__", json.dumps(storage_key))
        .replace("__EXPORT_NAME__", json.dumps(export_name))
        .replace("__DATA_JSON__", data_json)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    return out


def export_audit_sheets(
    dataset_dir: Path,
    sheets_root: Path,
) -> Path:
    """Export fresh annotator_1 & annotator_2 sheets for `human_sample_ids.jsonl`."""
    from semstream.annotate.export import export_annotation_sheet

    sample_ids = [r["entity_id"] for r in read_jsonl(dataset_dir / "human_sample_ids.jsonl")]
    sample_set = set(sample_ids)
    recs_by_id: dict[str, dict] = {}
    gold_by_id: dict[str, dict] = {}
    for split in ("stream", "val"):
        for r in read_jsonl(dataset_dir / f"{split}_records.jsonl"):
            if r["entity_id"] in sample_set:
                recs_by_id[r["entity_id"]] = r
        for g in read_jsonl(dataset_dir / f"{split}_gold.jsonl"):
            if g["entity_id"] in sample_set:
                gold_by_id[g["entity_id"]] = g["jsonld"]
    ordered_recs = [recs_by_id[eid] for eid in sample_ids if eid in recs_by_id]
    out_dir = sheets_root / f"audit_{len(ordered_recs)}"
    for aid in ("annotator_1", "annotator_2"):
        export_annotation_sheet(ordered_recs, gold_by_id, annotator_id=aid, out_dir=out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline HTML annotation workbenches.")
    parser.add_argument(
        "--sheets-root",
        type=Path,
        default=Path("data/annotation_sheets"),
        help="Root directory containing calibration_20/ and audit_100/ JSONL sheets.",
    )
    parser.add_argument(
        "--export-from-dataset",
        type=Path,
        default=None,
        help="Optional built dataset dir to export fresh audit_<N> sheets before building HTML.",
    )
    args = parser.parse_args()
    if args.export_from_dataset is not None:
        exported_dir = export_audit_sheets(args.export_from_dataset, args.sheets_root)
        print(f"Exported fresh sheets -> {exported_dir}")
    sheets = sorted(args.sheets_root.rglob("sheet_annotator_*.jsonl"))
    if not sheets:
        raise SystemExit(f"No sheet_annotator_*.jsonl files found under {args.sheets_root}")
    for path in sheets:
        if path.stem.endswith("_completed"):
            continue
        out = build_workbench(path)
        print(f"Built {out} ({out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
