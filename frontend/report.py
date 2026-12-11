"""
CheckList Studio - Module 6: evaluation report builder.

Turns the per-model results of evaluator.evaluate_suite(..., as_frame=True) into a plain-language report:
  * which models PASSED and which FAILED (and exactly why),
  * where each model breaks (weak capabilities, dominant failure mode, worst example pairs),
  * recommendations per model and across models.

Pass / fail rule (both targets are adjustable in the UI):
  a model PASSES only if  overall pass rate >= t_overall  AND  every capability pass rate >= t_cap.

Public API:
  build_report(models, t_overall, t_cap) -> dict
  report_html_fragment(report)           -> str   (used inside the Streamlit tab)
  report_standalone_html(report)         -> str   (downloadable, print-to-PDF friendly)
  summary_csv(report)                    -> str
"""
from __future__ import annotations

import html
from datetime import date

import pandas as pd

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from core.evaluator import CAPABILITY_DISPLAY_NAMES

LOW_SAMPLE = 30   # fewer pairs than this per capability = indicative only

CAP_ADVICE = {
    "noise_robustness": "Add typo and character-noise augmentation to the training data, use sub-word (BPE / WordPiece) or "
                        "character n-gram features, or put a spell-correction step in front of the model.",
    "ner_fairness": "Mask or randomise person and city names during training (counterfactual augmentation), check the "
                    "training data for name or country skew, and re-test per group after every retrain.",
    "sentiment_override": "Train on mixed-sentiment sentences with contrast clauses (\"however\", \"in the end\"), prefer a "
                          "context-aware model (fine-tuned transformer) over bag-of-words, and make sure the final clause "
                          "carries enough weight.",
    "negation_handling": "Add negation templates (\"not bad\", \"did not dislike\", \"cannot recommend\") to the training set, use "
                         "word n-grams or a transformer, and review negation scope on the failing pairs.",
    "temporal_shift": "Add \"used to be X, now Y\" contrast examples and use a model that reads word order (transformer or "
                      "BiLSTM) so that the present state wins over the past one.",
}
MODE_ADVICE = {
    "Hard Label Flip": "Critical: harmless edits change the predicted label. Prioritise robustness training and add the "
                       "failing pairs to the training set.",
    "Confidence Collapse": "Calibrate the model (temperature scaling or Platt scaling) and send low-confidence cases to a "
                           "human or a fallback model.",
    "Shortcut / Keyword Anchoring": "The model latches onto sentiment keywords and ignores later context. Add contrastive "
                                    "examples and consider attention-based models.",
    "Syntactic / Scope Failure": "The model misses compositional structure such as negation or \"used to ... now\". Add "
                                 "compositional examples and use models that capture word order.",
}

REPORT_CSS = """
.rpt{font-family:'DM Sans',system-ui,sans-serif;color:#0A2E2D;line-height:1.55;font-size:.95rem;}
.rpt h3{font-family:'Playfair Display',Georgia,serif!important;font-weight:400!important;font-size:1.55rem;margin:30px 0 12px!important;color:#0A2E2D;}
.rpt h4{font-family:'Playfair Display',Georgia,serif!important;font-weight:400!important;font-size:1.25rem;margin:0!important;color:#0A2E2D;}
.rpt .meta{color:#587677;font-size:.86rem;margin:0 0 14px;}
.rpt .sum{background:#074240;color:#E5F4F3;border-radius:22px;padding:22px 26px;}
.rpt .sum p{margin:0 0 8px;} .rpt .sum p:last-child{margin:0;} .rpt .sum b{color:#fff;}
.rpt table{width:100%;border-collapse:collapse;font-size:.88rem;background:#fff;border-radius:16px;overflow:hidden;border:1px solid rgba(7,66,64,.14);}
.rpt th{text-align:left;font-weight:600;color:#587677;font-size:.78rem;padding:10px 12px;border-bottom:1px solid rgba(7,66,64,.14);background:#F6FAFB;}
.rpt td{padding:10px 12px;border-bottom:1px solid rgba(7,66,64,.1);vertical-align:top;}
.rpt tr:last-child td{border-bottom:none;}
.rpt td.c{text-align:center;font-weight:600;white-space:nowrap;}
.rpt td.ok{background:#DDF1EA;color:#0A5A4C;} .rpt td.bad{background:#FDE3E1;color:#9E2B27;}
.rpt td.na{background:#EEF3F4;color:#7A9293;}
.vd{display:inline-block;padding:3px 12px;border-radius:999px;font-weight:700;font-size:.76rem;letter-spacing:.03em;}
.vd.pass{background:#D9F0EA;color:#0A5A4C;} .vd.fail{background:#FDE0DE;color:#B0342F;}
.rpt .mrep{background:#fff;border:1px solid rgba(7,66,64,.14);border-radius:22px;padding:20px 24px;margin:0 0 16px;}
.rpt .mhead{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:center;margin-bottom:12px;}
.rpt .mhead .ov{margin-left:auto;color:#587677;font-size:.86rem;}
.rpt .cols{display:grid;grid-template-columns:1fr 1fr;gap:18px;}
.rpt .cols h5{font-size:.78rem;letter-spacing:.05em;text-transform:uppercase;color:#587677;margin:0 0 6px;font-weight:700;}
.rpt ul,.rpt ol{margin:0 0 6px;padding-left:20px;} .rpt li{margin:0 0 5px;}
.rpt .ex{background:#F6FAFB;border:1px solid rgba(7,66,64,.12);border-radius:14px;padding:10px 14px;margin:0 0 8px;font-size:.86rem;}
.rpt .ex .cap{font-size:.74rem;font-weight:700;color:#587677;text-transform:uppercase;letter-spacing:.04em;}
.rpt .ex .o{color:#587677;} .rpt .ex .m{font-weight:500;} .rpt .ex .pp{color:#587677;font-size:.8rem;margin-top:2px;}
.rpt mark{background:rgba(242,96,92,.2);color:#9E2B27;border-radius:5px;padding:0 3px;}
.rpt .recs{border-top:1px solid rgba(7,66,64,.12);margin-top:12px;padding-top:12px;}
.rpt .note{font-size:.82rem;color:#587677;}
@media(max-width:760px){.rpt .cols{grid-template-columns:1fr}}
"""


# ---------------------------------------------------------------- numbers
def _cap_label(cap: str) -> str:
    return CAPABILITY_DISPLAY_NAMES.get(cap, cap.replace("_", " ").title())


def capability_rows(res: dict) -> list[dict]:
    """One row per capability (test types merged): total, passed, failed, rate."""
    h = pd.DataFrame(res["heatmap"])
    if h.empty:
        return []
    g = (h.groupby("capability", sort=False)
         .agg(total=("total", "sum"), passed=("passed", "sum"), type=("test_type", lambda s: "/".join(dict.fromkeys(s))))
         .reset_index())
    g["failed"] = g["total"] - g["passed"]
    g["rate"] = (g["passed"] / g["total"] * 100.0).round(2)
    g["label"] = g["capability"].map(_cap_label)
    order = {c: i for i, c in enumerate(CAPABILITY_DISPLAY_NAMES)}
    g = g.sort_values("capability", key=lambda s: s.map(lambda c: order.get(c, 99)), kind="stable")
    return g.to_dict(orient="records")


def _examples(res: dict, caps: list[dict], limit_caps: int = 2, per_cap: int = 2) -> list[dict]:
    df = res["results_df"]
    out = []
    worst = [c for c in sorted(caps, key=lambda c: c["rate"]) if c["failed"] > 0][:limit_caps]
    for c in worst:
        sub = df[(df["capability"] == c["capability"]) & (df["status"] == "FAIL")]
        if sub.empty:
            continue
        sub = sub.assign(_a=sub["delta_p"].abs()).nlargest(per_cap, "_a")
        for _, r in sub.iterrows():
            out.append({"cap": c["label"], "orig": str(r["orig_text"]), "mut": str(r["mutated_text"]),
                        "op": str(r["orig_pred"]), "oc": float(r["orig_conf"]),
                        "mp": str(r["mutated_pred"]), "mc": float(r["mutated_conf"]),
                        "expected": str(r["expected_label"]) if r["test_type"] == "MFT" else "",
                        "type": str(r["test_type"])})
    return out


def summarize_model(name: str, res: dict, t_overall: float, t_cap: float, with_examples: bool = True) -> dict:
    k = res["kpis"]
    caps = capability_rows(res)
    for c in caps:
        c["ok"] = c["rate"] >= t_cap
    weak = sorted([c for c in caps if not c["ok"]], key=lambda c: c["rate"])
    strong = [c for c in caps if c["ok"]]

    reasons = []
    if k["overall_pass_rate"] < t_overall:
        reasons.append(f"overall pass rate {k['overall_pass_rate']:.1f}% is below the {t_overall:g}% target")
    for c in weak:
        reasons.append(f"{c['label']} passes only {c['rate']:.0f}% ({c['passed']}/{c['total']}), target {t_cap:g}%")
    verdict = "PASS" if not reasons else "FAIL"

    breakdown = res["failure_breakdown"]
    top = max(breakdown, key=lambda b: b["count"]) if breakdown else None
    mode = top if top and top["count"] > 0 else None

    recs = []
    for c in weak:
        recs.append(f"<b>Fix {html.escape(c['label'])} ({c['rate']:.0f}%).</b> " + html.escape(
            CAP_ADVICE.get(c["capability"], "Collect more examples of this behaviour, add them to the training data and re-test.")))
    if mode:
        recs.append(f"<b>Biggest root cause: {html.escape(mode['failure_mode'])} "
                    f"({mode['count']:,} pairs, {mode['percentage']:.0f}% of failures).</b> "
                    + html.escape(MODE_ADVICE.get(mode["failure_mode"], "")))
    if k["overall_pass_rate"] < t_overall and not weak:
        recs.append("<b>Raise overall robustness.</b> No single capability is below target, but the overall pass rate is. "
                    "Add more diverse training data and re-test.")
    if verdict == "PASS":
        low = min(caps, key=lambda c: c["rate"]) if caps else None
        recs.append("<b>Ready to use.</b> The model meets every target. Keep this suite as a regression test and re-run it "
                    "after each retrain." + (f" Keep an eye on {html.escape(low['label'])} ({low['rate']:.0f}%), the closest to the target."
                                             if low and low["rate"] < 90 else ""))
    else:
        recs.append("<b>Re-test after fixing.</b> Re-run the same suite on the retrained model and compare it with this report.")

    return {"name": name, "tests": k["total_tests"], "overall": k["overall_pass_rate"], "passed_tests": k["passed_tests"],
            "failed_tests": k["failed_tests"], "critical_flips": k["critical_flips"], "mean_shift": k["mean_conf_shift"],
            "verdict": verdict, "reasons": reasons, "caps": caps, "weak": weak, "strong": strong, "mode": mode,
            "modes": breakdown, "examples": _examples(res, caps) if with_examples else [], "recs": recs}


def build_report(models: dict[str, dict], t_overall: float = 80.0, t_cap: float = 70.0, with_examples: bool = True) -> dict:
    ms = [summarize_model(n, r, t_overall, t_cap, with_examples) for n, r in models.items()]
    ms.sort(key=lambda m: m["overall"], reverse=True)
    passed = [m["name"] for m in ms if m["verdict"] == "PASS"]
    failed = [m["name"] for m in ms if m["verdict"] == "FAIL"]

    cap_labels: dict[str, str] = {}
    for m in ms:
        for c in m["caps"]:
            cap_labels.setdefault(c["capability"], c["label"])
    order = {c: i for i, c in enumerate(CAPABILITY_DISPLAY_NAMES)}
    cap_order = sorted(cap_labels.items(), key=lambda kv: order.get(kv[0], 99))

    lines, cross = [], []
    n = len(ms)
    if n == 1:
        m = ms[0]
        lines.append(f"<b>{html.escape(m['name'])}</b> {'PASSED' if m['verdict'] == 'PASS' else 'FAILED'} the stress test "
                     f"with an overall pass rate of <b>{m['overall']:.1f}%</b> across {m['tests']:,} test pairs.")
    else:
        lines.append(f"<b>{len(passed)} of {n}</b> models passed the stress test.")
        lines.append("Passed: " + (", ".join(f"<b>{html.escape(x)}</b>" for x in passed) if passed else "none") + ". "
                     "Failed: " + (", ".join(f"<b>{html.escape(x)}</b>" for x in failed) if failed else "none") + ".")
        lines.append(f"Highest overall pass rate: <b>{html.escape(ms[0]['name'])}</b> ({ms[0]['overall']:.1f}%). "
                     f"Lowest: <b>{html.escape(ms[-1]['name'])}</b> ({ms[-1]['overall']:.1f}%).")
    wk = [m for m in ms if m["weak"]]
    if wk:
        worst = min((c for m in ms for c in m["weak"]), key=lambda c: c["rate"])
        owner = next(m["name"] for m in ms if worst in m["weak"])
        lines.append(f"Where models break most: <b>{html.escape(worst['label'])}</b> (as low as {worst['rate']:.0f}% for {html.escape(owner)}).")
    lines.append(f"A model passes when its overall pass rate is at least <b>{t_overall:g}%</b> and every capability is at least <b>{t_cap:g}%</b>.")

    if n > 1:
        common = [lbl for cap, lbl in cap_order if all(any(c["capability"] == cap and not c["ok"] for c in m["caps"]) for m in ms)]
        if common:
            cross.append(f"<b>Every model fails {html.escape(', '.join(common))}.</b> This points to a gap in the training data or "
                         "text representation that all of them share, so fix it with data augmentation rather than by switching models.")
        if passed:
            cross.append(f"<b>Recommended model: {html.escape(passed[0])}.</b> It passes every target with the highest overall pass rate "
                         f"among the passing models ({next(m['overall'] for m in ms if m['name'] == passed[0]):.1f}%).")
        else:
            cross.append(f"<b>No model is ready yet.</b> {html.escape(ms[0]['name'])} is the closest ({ms[0]['overall']:.1f}%); start by fixing its weakest capabilities.")
        if len(ms) >= 2 and ms[0]["overall"] - ms[1]["overall"] < 2:
            cross.append(f"<b>The top models are close</b> ({html.escape(ms[0]['name'])} {ms[0]['overall']:.1f}% vs {html.escape(ms[1]['name'])} "
                         f"{ms[1]['overall']:.1f}%). Use the capability matrix, not the overall number, to choose between them.")
    else:
        m = ms[0]
        if m["verdict"] == "FAIL":
            cross.append("Fix the weakest capability first, then re-run the same suite so that the before and after reports are comparable.")
    cross.append("Behaviour tests complement accuracy: share this report together with the model's normal accuracy figures.")

    notes = []
    small = sorted({c["label"] for m in ms for c in m["caps"] if c["total"] < LOW_SAMPLE})
    if small:
        notes.append("Fewer than %d test pairs exist for: %s. Treat those pass rates as indicative and add more sentences to get tighter estimates."
                     % (LOW_SAMPLE, ", ".join(small)))
    notes.append("Pass rates describe behaviour on this generated suite only; they are not a guarantee on real-world traffic.")

    return {"models": ms, "t_overall": t_overall, "t_cap": t_cap, "passed": passed, "failed": failed, "lines": lines,
            "cross": cross, "notes": notes, "cap_order": cap_order, "generated": date.today().strftime("%d %B %Y"),
            "total_tests": sum(m["tests"] for m in ms)}


# ---------------------------------------------------------------- HTML
def _diff(a: str, b: str) -> str:
    import difflib
    aw, bw = a.split(), b.split()
    out = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, aw, bw).get_opcodes():
        chunk = " ".join(bw[j1:j2])
        if chunk:
            out.append(html.escape(chunk) if tag == "equal" else f"<mark>{html.escape(chunk)}</mark>")
    return " ".join(out)


def _badge(v: str) -> str:
    return f'<span class="vd {v.lower()}">{v}</span>'


def _example_html(e: dict) -> str:
    if e["orig"] == e["mut"]:
        text = f'<div class="m">{html.escape(e["orig"])}</div>'
        want = f' Expected <b>{html.escape(e["expected"])}</b>.' if e["expected"] else ""
        pp = f'Predicted <b>{html.escape(e["mp"])}</b> ({e["mc"]:.2f}).{want}'
    else:
        text = f'<div class="o">{html.escape(e["orig"])}</div><div class="m">{_diff(e["orig"], e["mut"])}</div>'
        pp = (f'Original: <b>{html.escape(e["op"])}</b> ({e["oc"]:.2f}) &rarr; mutated: <b>{html.escape(e["mp"])}</b> ({e["mc"]:.2f}).')
    return (f'<div class="ex"><div class="cap">{html.escape(e["cap"])} &middot; {html.escape(e["type"])}</div>{text}'
            f'<div class="pp">{pp}</div></div>')


def _model_block(m: dict, t_cap: float) -> str:
    holds = "".join(f'<li>{html.escape(c["label"])}: <b>{c["rate"]:.0f}%</b> ({c["passed"]}/{c["total"]})</li>' for c in m["strong"]) \
        or "<li>No capability reaches the target.</li>"
    breaks = "".join(f'<li>{html.escape(c["label"])}: <b>{c["rate"]:.0f}%</b> ({c["failed"]} of {c["total"]} pairs failed, target {t_cap:g}%)</li>'
                     for c in m["weak"]) or "<li>Nothing below target.</li>"
    why = ("<p class=\"note\" style=\"margin:0 0 10px\"><b>Why it " + ("passed" if m["verdict"] == "PASS" else "failed") + ":</b> "
           + ("every target was met." if m["verdict"] == "PASS" else "; ".join(html.escape(r) for r in m["reasons"]) + ".") + "</p>")
    mode = (f'<li>Dominant failure mode: <b>{html.escape(m["mode"]["failure_mode"])}</b> '
            f'({m["mode"]["count"]:,} pairs, {m["mode"]["percentage"]:.0f}% of failures)</li>') if m["mode"] else ""
    flips = f'<li>Hard label flips: <b>{m["critical_flips"]:,}</b></li>' if m["critical_flips"] else ""
    ex = "".join(_example_html(e) for e in m["examples"])
    exblock = f'<div class="recs"><h5 style="font-size:.78rem;letter-spacing:.05em;text-transform:uppercase;color:#587677;margin:0 0 8px;font-weight:700">Where it breaks: worst failing examples</h5>{ex}</div>' if ex else ""
    recs = "".join(f"<li>{r}</li>" for r in m["recs"])
    return (f'<div class="mrep"><div class="mhead"><h4>{html.escape(m["name"])}</h4>{_badge(m["verdict"])}'
            f'<span class="ov">{m["overall"]:.1f}% overall &middot; {m["tests"]:,} pairs &middot; {m["failed_tests"]:,} failed</span></div>'
            f'{why}<div class="cols"><div><h5>Holds up</h5><ul>{holds}</ul></div>'
            f'<div><h5>Breaks</h5><ul>{breaks}{mode}{flips}</ul></div></div>{exblock}'
            f'<div class="recs"><h5 style="font-size:.78rem;letter-spacing:.05em;text-transform:uppercase;color:#587677;margin:0 0 6px;font-weight:700">Recommendations</h5><ol>{recs}</ol></div></div>')


def report_html_fragment(rep: dict) -> str:
    ms, t_cap = rep["models"], rep["t_cap"]
    summary = '<div class="sum">' + "".join(f"<p>{l}</p>" for l in rep["lines"]) + "</div>"

    rows = "".join(
        f'<tr><td><b>{html.escape(m["name"])}</b></td><td class="c">{m["tests"]:,}</td>'
        f'<td class="c {"ok" if m["overall"] >= rep["t_overall"] else "bad"}">{m["overall"]:.1f}%</td>'
        f'<td class="c">{m["critical_flips"]:,}</td><td class="c">{_badge(m["verdict"])}</td>'
        f'<td>{"All targets met." if m["verdict"] == "PASS" else html.escape("; ".join(m["reasons"]))}</td></tr>' for m in ms)
    verdicts = ('<h3>1. Verdict per model</h3><table><tr><th>Model</th><th>Test pairs</th><th>Overall pass</th>'
                f'<th>Label flips</th><th>Verdict</th><th>Why</th></tr>{rows}</table>')

    head = "".join(f"<th>{html.escape(lbl)}</th>" for _, lbl in rep["cap_order"])
    mrows = ""
    for m in ms:
        by = {c["capability"]: c for c in m["caps"]}
        cells = ""
        for cap, _ in rep["cap_order"]:
            c = by.get(cap)
            cells += ('<td class="c na">n/a</td>' if c is None else
                      f'<td class="c {"ok" if c["ok"] else "bad"}">{c["rate"]:.0f}%<br><span style="font-weight:400;font-size:.74rem">{c["passed"]}/{c["total"]}</span></td>')
        mrows += f'<tr><td><b>{html.escape(m["name"])}</b></td>{cells}</tr>'
    matrix = (f'<h3>2. Where each model breaks: capability matrix</h3><p class="meta">Green = at or above the {t_cap:g}% target, '
              f'red = below it.</p><table><tr><th>Model</th>{head}</tr>{mrows}</table>')

    detail = "<h3>3. Model details and recommendations</h3>" + "".join(_model_block(m, t_cap) for m in ms)
    cross = "<h3>4. Overall recommendations</h3><ol>" + "".join(f"<li>{c}</li>" for c in rep["cross"]) + "</ol>"
    notes = '<p class="note" style="margin-top:14px"><b>Notes.</b> ' + " ".join(html.escape(n) for n in rep["notes"]) + "</p>"
    return f'<div class="rpt">{summary}{verdicts}{matrix}{detail}{cross}{notes}</div>'


def report_standalone_html(rep: dict) -> str:
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            "<title>CheckList Studio evaluation report</title>"
            '<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600&family=DM+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">'
            f"<style>body{{margin:0;background:#E8F1F4;font-family:'DM Sans',system-ui,sans-serif;color:#0A2E2D}}"
            ".page{max-width:1000px;margin:0 auto;padding:36px 24px 60px}"
            ".page h1{font-family:'Playfair Display',Georgia,serif;font-weight:400;font-size:2.4rem;margin:0 0 4px}"
            f"{REPORT_CSS}@media print{{body{{background:#fff}}.rpt .mrep{{break-inside:avoid}}}}</style></head><body><div class=\"page\">"
            "<h1>Model stress-test evaluation report</h1>"
            f'<p class="rpt meta">CheckList Studio &middot; {html.escape(rep["generated"])} &middot; {len(rep["models"])} model(s) &middot; '
            f'{rep["total_tests"]:,} test pairs evaluated</p>'
            f"{report_html_fragment(rep)}</div></body></html>")


def summary_csv(rep: dict) -> str:
    rows = []
    for m in rep["models"]:
        row = {"model": m["name"], "verdict": m["verdict"], "overall_pass_rate": m["overall"], "test_pairs": m["tests"],
               "failed_pairs": m["failed_tests"], "hard_label_flips": m["critical_flips"],
               "dominant_failure_mode": m["mode"]["failure_mode"] if m["mode"] else "",
               "why": "; ".join(m["reasons"]) if m["reasons"] else "all targets met"}
        for c in m["caps"]:
            row[f"{c['capability']}_pass_rate"] = c["rate"]
        rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False)
