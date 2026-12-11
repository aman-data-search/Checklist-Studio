"""
CheckList Studio - Module 6: Tab 2 (Diagnostic Audit Dashboard)

Public entry point:  render_tab2()
Uses Module 3 (evaluator.evaluate_suite) for all scoring; this file only presents the results:
  upload (one CSV per model, or one CSV with a `model` column) / demo preset
  -> model leaderboard (PASS / FAIL) -> KPI strip -> heatmap + failure taxonomy
  -> model comparison charts -> filterable Before/After diff inspector -> final evaluation report.
Session keys are prefixed with "m6_".
"""
from __future__ import annotations

import html
import re
import textwrap
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from core.evaluator import CAPABILITY_DISPLAY_NAMES, FAILURE_MODES, INPUT_COLUMNS, evaluate_suite
from report import REPORT_CSS, build_report, report_html_fragment, report_standalone_html, summary_csv
from tab1_generator import MAX_UPLOAD_MB, _word_diff, csv_download_button

S = st.session_state
DEMO_DIR = Path(__file__).resolve().parent.parent / "data" / "demo_audits"
DEMOS = {
    "TF-IDF + Logistic Regression": "evaluated_suite_tfidf_lr.csv",
    "TF-IDF (1-2 gram) + Logistic Regression": "evaluated_suite_tfidf_bigram_lr.csv",
}
COMPARE_DEMOS = "Compare both demo models"
ALIASES = {"robustness_noise": "noise_robustness", "entity_fairness": "ner_fairness", "negation": "negation_handling"}
TYPES = ["INV", "DIR", "MFT"]
TYPE_NAMES = {"INV": "INV<br>invariance", "DIR": "DIR<br>directional", "MFT": "MFT<br>min. functionality"}
MODEL_COLS = ("model", "model_name")
MAX_MODELS = 12
PAGE = 8
FONT = "DM Sans, system-ui, sans-serif"
INK, TEAL, DEEP, CORAL, SEA, SAND = "#0A2E2D", "#0F6462", "#074240", "#F2605C", "#3E9190", "#F4E9D6"
MODE_COLORS = {"Hard Label Flip": CORAL, "Confidence Collapse": "#E8A25C",
               "Shortcut / Keyword Anchoring": SEA, "Syntactic / Scope Failure": DEEP}
MODE_HINT = {"Hard Label Flip": "the predicted label flipped under a harmless edit",
             "Confidence Collapse": "label kept, but confidence fell from 0.80+ to below 0.60",
             "Shortcut / Keyword Anchoring": "the model ignored the contradicting clause",
             "Syntactic / Scope Failure": "the model missed negation or temporal structure"}
MODEL_PALETTE = [TEAL, CORAL, "#E8A25C", SEA, DEEP, "#8DBFC5", "#B0342F", "#6C8F3D", "#7B6BA8", "#C2788F", "#4F7CAC", "#9A8C5A"]
SCALE = [[0, CORAL], [.5, SAND], [1, TEAL]]


# ------------------------------------------------------------------ loading
def _init():
    for k, v in (("m6_res", None), ("m6_name", None), ("m6_sig", None), ("m6_page", 1), ("m6_err", None),
                 ("m6_t_overall", 80), ("m6_t_cap", 70)):
        S.setdefault(k, v)


def _reset_filters():
    for k in ("m6_f_cap", "m6_f_stat", "m6_f_mode", "m6_f_q"):
        S.pop(k, None)
    S["m6_page"] = 1


def _clean_name(filename: str) -> str:
    stem = Path(filename).stem
    short = re.sub(r"^(evaluated[_\- ]?suite[_\- ]?|evaluated[_\- ]?)", "", stem, flags=re.I)
    return (short or stem).replace("_", " ").strip() or stem


def _read_eval_csv(src) -> pd.DataFrame:
    """Read only the columns the evaluator needs (plus an optional model column): lighter for 500 MB files."""
    if hasattr(src, "seek"):
        src.seek(0)
    head = pd.read_csv(src, nrows=0, encoding="utf-8-sig")
    keep = [c for c in head.columns if c in set(INPUT_COLUMNS) | set(MODEL_COLS)]
    if hasattr(src, "seek"):
        src.seek(0)
    return pd.read_csv(src, usecols=keep, encoding="utf-8-sig", on_bad_lines="skip")


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "capability" in df.columns:
        df["capability"] = df["capability"].astype(str).str.strip().str.lower().replace(ALIASES)
    return df


def _split_models(df: pd.DataFrame, fallback: str) -> dict[str, pd.DataFrame]:
    """One file can hold several models when it has a `model` column."""
    for col in MODEL_COLS:
        if col in df.columns:
            names = df[col].astype("string").str.strip().fillna("")
            names = names.where(names != "", "Unnamed model")
            return {str(m): g.drop(columns=[col]) for m, g in df.groupby(names, sort=False)}
    return {fallback: df}


def _run(items: list[tuple[str, pd.DataFrame]], label: str):
    results, errors = {}, []
    for fallback, raw in items:
        for model, part in _split_models(raw, fallback).items():
            name, i = model, 2
            while name in results:
                name, i = f"{model} ({i})", i + 1
            if len(results) >= MAX_MODELS:
                errors.append(f"Only the first {MAX_MODELS} models are shown; '{model}' was skipped.")
                continue
            try:
                results[name] = evaluate_suite(_prep(part), as_frame=True)
            except ValueError as e:      # schema / probability problems reported by Module 3
                errors.append(f"{name}: {e}")
    S["m6_res"] = results or None
    S["m6_name"] = label
    S["m6_err"] = "\n\n".join(errors) if errors else None
    S["m6_model"] = next(iter(results), None)
    _reset_filters()


def _load_demo(label: str):
    try:
        names = list(DEMOS) if label == COMPARE_DEMOS else [label]
        _run([(n, pd.read_csv(DEMO_DIR / DEMOS[n])) for n in names],
             "Demo audit: " + " + ".join(names))
    except Exception as e:
        S["m6_res"], S["m6_err"] = None, f"Could not load the demo audit: {e}"


def _process_uploads(ups):
    items = []
    for f in ups:
        items.append((_clean_name(f.name), _read_eval_csv(f)))
    label = ups[0].name if len(ups) == 1 else f"{len(ups)} files"
    _run(items, label)


def _upload_panel():
    with st.container(key="panel_audit"):
        st.markdown('<div class="ptitle">Evaluated suites</div>'
                    '<div class="psub">Upload one <b>evaluated_suite.csv</b> per model (select several files at once), or a single file with a '
                    f'<b>model</b> column. Each file can be up to {MAX_UPLOAD_MB} MB. Or open the ready-made demo audit.</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns([1.3, 1], gap="medium")
        with c1:
            ups = st.file_uploader("Drop evaluated_suite.csv files", type=["csv"], key="m6_up",
                                   accept_multiple_files=True, label_visibility="collapsed")
        with c2:
            pick = st.selectbox("Demo", list(DEMOS) + [COMPARE_DEMOS], key="m6_demo_pick")
            st.button("Load pre-evaluated demo audit", key="m6_demo_btn", type="primary", width="stretch",
                      on_click=_load_demo, args=(pick,))
        if ups:
            sig = tuple((f.name, f.size) for f in ups)
            if S["m6_sig"] != sig:
                S["m6_sig"] = sig
                try:
                    with st.spinner("Evaluating..."):
                        _process_uploads(ups)
                except UnicodeDecodeError:
                    S["m6_res"], S["m6_err"] = None, "A file is not UTF-8 encoded. Please re-save the CSV as UTF-8."
                except pd.errors.EmptyDataError:
                    S["m6_res"], S["m6_err"] = None, "An uploaded CSV is empty."
                except Exception as e:
                    S["m6_res"], S["m6_err"] = None, f"Could not process the file: {e}"
    if S.get("m6_err"):
        st.error(S["m6_err"])


# ------------------------------------------------------------------- charts
def _wrap(label: str, width: int = 13) -> str:
    return "<br>".join(textwrap.wrap(label, width)) or label


def _base_layout(fig, height, **kw):
    fig.update_layout(height=height, font=dict(family=FONT, color=INK, size=13), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", **kw)
    return fig


def _heatmap(rows):
    """Capability x test type. Cells a capability can never use are drawn as labelled grey 'n/a' tiles, never left blank."""
    h = pd.DataFrame(rows)
    order = [c for c in CAPABILITY_DISPLAY_NAMES if c in set(h["capability"])] + \
            [c for c in h["capability"].unique() if c not in CAPABILITY_DISPLAY_NAMES]
    labels = {r["capability"]: r["capability_label"] for r in rows}
    z, text, na_z, na_text = [], [], [], []
    for cap in order:
        zr, tr, nz, nt = [], [], [], []
        for t in TYPES:
            m = h[(h["capability"] == cap) & (h["test_type"] == t)]
            if m.empty:
                zr.append(None); tr.append(""); nz.append(0); nt.append("n/a")
            else:
                r = m.iloc[0]
                zr.append(float(r["pass_rate"])); nz.append(None); nt.append("")
                tr.append(f'<b>{r["pass_rate"]:.0f}%</b><br>{int(r["passed"])}/{int(r["total"])}')
        z.append(zr); text.append(tr); na_z.append(nz); na_text.append(nt)
    ys = [labels[c] for c in order]
    xs = [TYPE_NAMES[t] for t in TYPES]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=z, x=xs, y=ys, text=text, texttemplate="%{text}", textfont=dict(size=13), xgap=4, ygap=4, zmin=0, zmax=100,
        colorscale=SCALE, hoverongaps=False,
        colorbar=dict(title=dict(text="Pass rate (%)", side="right"), thickness=12, len=.85, outlinewidth=0,
                      tickvals=[0, 25, 50, 75, 100]),
        hovertemplate="%{y}<br>%{x}: %{z:.1f}% pass<extra></extra>"))
    fig.add_trace(go.Heatmap(
        z=na_z, x=xs, y=ys, text=na_text, texttemplate="%{text}", textfont=dict(size=12, color="#7A9293"), xgap=4, ygap=4,
        zmin=0, zmax=1, colorscale=[[0, "#E4ECEE"], [1, "#E4ECEE"]], showscale=False, hoverinfo="skip"))
    _base_layout(fig, 380, margin=dict(l=0, r=0, t=10, b=0),
                 yaxis=dict(autorange="reversed", showgrid=False, title=dict(text="Capability"), automargin=True),
                 xaxis=dict(side="top", showgrid=False, title=dict(text="Test type"), automargin=True))
    return fig


def _taxonomy(rows, failed):
    d = pd.DataFrame(rows)
    top = max(int(d["count"].max()), 1)
    fig = go.Figure(go.Bar(
        x=d["count"], y=d["failure_mode"], orientation="h", marker_color=[MODE_COLORS[m] for m in d["failure_mode"]],
        text=[f'{c:,} ({p:.1f}%)' for c, p in zip(d["count"], d["percentage"])], textposition="outside", cliponaxis=False,
        customdata=[MODE_HINT[m] for m in d["failure_mode"]],
        hovertemplate="<b>%{y}</b><br>%{x:,} failed pairs<br>%{customdata}<extra></extra>"))
    _base_layout(fig, 380, margin=dict(l=0, r=20, t=10, b=0), bargap=.4,
                 yaxis=dict(autorange="reversed", showgrid=False, title=dict(text="Failure mode"), automargin=True),
                 xaxis=dict(showgrid=True, gridcolor="rgba(7,66,64,.1)", zeroline=False, range=[0, top * 1.3],
                            title=dict(text="Failed test pairs (count)")))
    if failed == 0:
        fig.add_annotation(text="No failures", x=.5, y=.5, xref="paper", yref="paper", showarrow=False,
                           font=dict(size=18, color=TEAL))
    return fig


def _cap_bars(rep):
    t_cap = rep["t_cap"]
    labels = [_wrap(lbl) for _, lbl in rep["cap_order"]]
    fig = go.Figure()
    for i, m in enumerate(rep["models"]):
        by = {c["capability"]: c for c in m["caps"]}
        ys = [by[c]["rate"] if c in by else None for c, _ in rep["cap_order"]]
        fig.add_trace(go.Bar(
            x=labels, y=ys, name=m["name"], marker_color=MODEL_PALETTE[i % len(MODEL_PALETTE)],
            text=[f"{v:.0f}%" if v is not None else "" for v in ys], textposition="outside", cliponaxis=False,
            hovertemplate="<b>" + html.escape(m["name"]) + "</b><br>%{x}: %{y:.1f}% pass<extra></extra>"))
    fig.add_hline(y=t_cap, line_dash="dash", line_color=CORAL, line_width=1.5,
                  annotation_text=f"target {t_cap:g}%", annotation_position="top right", annotation_font=dict(color=CORAL, size=12))
    _base_layout(fig, 400, margin=dict(l=0, r=0, t=70, b=0), barmode="group", bargap=.25, bargroupgap=.06,
                 legend=dict(orientation="h", y=1.18, x=0, title=dict(text="Model")),
                 yaxis=dict(range=[0, 118], title=dict(text="Pass rate (%)"), gridcolor="rgba(7,66,64,.1)", zeroline=False,
                            tickvals=[0, 25, 50, 75, 100]),
                 xaxis=dict(title=dict(text="Capability"), automargin=True, tickangle=0))
    return fig


def _model_heat(rep):
    """Rows = capabilities (long names fit), columns = models. Every cell is filled."""
    ms = rep["models"]
    ys = ["Overall"] + [lbl for _, lbl in rep["cap_order"]]
    z, text = [], []
    for j, label in enumerate(ys):
        row = []
        for m in ms:
            by = {c["capability"]: c for c in m["caps"]}
            row.append(m["overall"] if j == 0 else (by[rep["cap_order"][j - 1][0]]["rate"] if rep["cap_order"][j - 1][0] in by else None))
        z.append(row)
        text.append([f"<b>{v:.0f}%</b>" if v is not None else "n/a" for v in row])
    fig = go.Figure(go.Heatmap(
        z=z, x=[_wrap(m["name"], 16) for m in ms], y=ys, text=text, texttemplate="%{text}", textfont=dict(size=13), xgap=4, ygap=4,
        zmin=0, zmax=100, colorscale=SCALE, hoverongaps=False,
        colorbar=dict(title=dict(text="Pass rate (%)", side="right"), thickness=12, len=.85, outlinewidth=0, tickvals=[0, 25, 50, 75, 100]),
        hovertemplate="<b>%{x}</b><br>%{y}: %{z:.1f}% pass<extra></extra>"))
    _base_layout(fig, 400, margin=dict(l=0, r=0, t=10, b=0),
                 yaxis=dict(autorange="reversed", showgrid=False, title=dict(text="Capability"), automargin=True),
                 xaxis=dict(side="top", showgrid=False, title=dict(text="Model"), automargin=True, tickangle=0))
    return fig


# --------------------------------------------------------------- components
def _criteria_panel():
    with st.container(key="panel_criteria"):
        st.markdown('<div class="ptitle">Pass / fail criteria</div>'
                    '<div class="psub">A model <b>passes</b> only if its overall pass rate and every capability reach these targets. '
                    'Change them and the verdicts, charts and report update.</div>', unsafe_allow_html=True)
        a, b = st.columns(2, gap="large")
        with a:
            st.slider("Overall pass rate target (%)", 0, 100, key="m6_t_overall", step=1)
        with b:
            st.slider("Minimum pass rate for every capability (%)", 0, 100, key="m6_t_cap", step=1)


def _leaderboard(rep):
    cards = ""
    for i, m in enumerate(rep["models"], 1):
        low = min(m["caps"], key=lambda c: c["rate"]) if m["caps"] else None
        if m["verdict"] == "PASS":
            why = "All targets met." + (f" Weakest: {html.escape(low['label'])} ({low['rate']:.0f}%)." if low else "")
        else:
            bad = [f"{html.escape(c['label'])} {c['rate']:.0f}%" for c in m["weak"][:3]]
            why = ("Breaks on: " + ", ".join(bad) + ".") if bad else f"Overall {m['overall']:.1f}% is below the {rep['t_overall']:g}% target."
        cards += (f'<div class="mcard {m["verdict"].lower()}"><div class="rk"><span>Rank {i}</span>'
                  f'<span class="vd {m["verdict"].lower()}">{m["verdict"]}</span></div>'
                  f'<div class="nm">{html.escape(m["name"])}</div>'
                  f'<div class="v">{m["overall"]:.1f}%<small>{m["tests"]:,} pairs</small></div>'
                  f'<div class="why">{why}</div></div>')
    n_pass = len(rep["passed"])
    st.markdown('<div class="sec" style="margin:34px auto 16px"><h2 style="font-size:clamp(26px,3vw,36px)">Model leaderboard</h2>'
                f'<p>{n_pass} of {len(rep["models"])} model(s) passed.</p></div>'
                f'<div class="mcards">{cards}</div>', unsafe_allow_html=True)


def _kpis(k):
    items = [(f'{k["total_tests"]:,}', "total tests"), (f'{k["overall_pass_rate"]:.1f}%', "overall pass rate"),
             (f'{k["critical_flips"]:,}', "critical label flips"), (f'{k["mean_conf_shift"]:+.3f}', "mean confidence shift")]
    st.markdown('<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in items) + "</div>",
        unsafe_allow_html=True)


def _prob(label, pred, conf, extra=""):
    color = "#0F6462" if pred == "POSITIVE" else CORAL
    return (f'<div class="prow"><span class="pl">{label}</span><span class="pv">{html.escape(str(pred))}</span>'
            f'<div class="pbar"><i style="width:{conf * 100:.0f}%;background:{color}"></i></div>'
            f'<span class="pn">{conf:.2f}</span>{extra}</div>')


def _card(r):
    ok = r["status"] == "PASS"
    o, m = str(r["orig_text"]), str(r["mutated_text"])
    text = (f'<div class="m">{html.escape(o)}</div>' if o == m else
            f'<div class="o">{html.escape(o)}</div><div class="m">{_word_diff(o, m)}</div>')
    exp = f' <span class="tag">expects {html.escape(str(r["expected_label"]))}</span>' if r["test_type"] == "MFT" else ""
    d = float(r["delta_p"])
    dcls = "dn" if d < 0 else "up"
    delta = '<span class="pd ' + dcls + '">&Delta;p ' + format(d, "+.2f") + '</span>'
    status = "PASS" if ok else "FAIL"
    tt = html.escape(str(r["test_type"]))
    return (f'<div class="pc"><div class="h"><span class="tag {tt.lower()}">{tt}</span>'
            f'{html.escape(str(r["capability_label"]))}{exp}'
            f'<span class="p {"pos" if ok else "neg"}" style="margin-left:auto">{status}</span></div>'
            f'{text}<div class="probs">{_prob("Original", r["orig_pred"], float(r["orig_conf"]))}'
            f'{_prob("Mutated", r["mutated_pred"], float(r["mutated_conf"]), delta)}</div>'
            f'<div class="note">{html.escape(str(r["diagnostic_note"]))}</div></div>')


def _inspector(results: pd.DataFrame, model: str):
    st.markdown('<div class="sec" style="margin:46px auto 18px"><h2 style="font-size:clamp(28px,3.4vw,40px)">Before / after inspector</h2>'
                f'<p>Highlighted words are exactly what the perturbation changed. Showing: <b>{html.escape(model)}</b></p></div>',
                unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1.4, 1, 1.2])
    caps = list(dict.fromkeys(results["capability_label"]))
    with f1:
        cap = st.multiselect("Capability", caps, key="m6_f_cap")
    with f2:
        stat = st.radio("Status", ["All", "Fail", "Pass"], horizontal=True, key="m6_f_stat")
    with f3:
        mode = st.multiselect("Failure mode", FAILURE_MODES, key="m6_f_mode")
    q = st.text_input("Search sentences", key="m6_f_q", placeholder="e.g. delayed, John, not bad")
    v = results
    if cap:
        v = v[v["capability_label"].isin(cap)]
    if stat != "All":
        v = v[v["status"] == stat.upper()]
    if mode:
        v = v[v["failure_mode"].isin(mode)]
    if q.strip():
        qq = q.strip().lower()
        v = v[v["orig_text"].astype(str).str.lower().str.contains(qq, regex=False) |
              v["mutated_text"].astype(str).str.lower().str.contains(qq, regex=False)]
    pages = max(1, -(-len(v) // PAGE))
    st.caption(f"{len(v):,} matching test pairs")
    if v.empty:
        st.info("No test pairs match these filters.")
        return
    v = v.assign(_a=v["delta_p"].abs()).sort_values(["status", "_a"], ascending=[True, False])   # FAIL first, biggest shifts first
    S["m6_page"] = min(int(S["m6_page"]), pages)
    page = st.number_input("Page", 1, pages, key="m6_page", step=1) if pages > 1 else 1
    for _, r in v.iloc[(page - 1) * PAGE: page * PAGE].iterrows():
        st.markdown(_card(r), unsafe_allow_html=True)
    cols = ["test_id", "capability_label", "test_type", "orig_text", "mutated_text", "orig_pred", "orig_conf",
            "mutated_pred", "mutated_conf", "delta_p", "status", "failure_mode", "diagnostic_note"]
    csv_download_button("Download diagnostic_report.csv", v[cols], f"diagnostic_report_{re.sub(r'[^A-Za-z0-9]+', '_', model)}.csv",
                        key="m6_dl_diag")


def _report_section(rep):
    st.markdown('<div class="sec" style="margin:56px auto 20px"><h2 style="font-size:clamp(28px,3.6vw,42px)">Evaluation report</h2>'
                '<p>Which models passed, which failed, where each one breaks, and what to do next.</p></div>',
                unsafe_allow_html=True)
    with st.container(key="panel_report"):
        st.markdown(report_html_fragment(rep), unsafe_allow_html=True)
        d1, d2, _ = st.columns([1.3, 1.3, 2])
        with d1:
            st.download_button("Download report (HTML)", report_standalone_html(rep).encode("utf-8"),
                               file_name="checklist_studio_evaluation_report.html", mime="text/html", width="stretch")
        with d2:
            st.download_button("Download model summary (CSV)", summary_csv(rep).encode("utf-8"),
                               file_name="model_summary.csv", mime="text/csv", width="stretch")
        st.caption("Tip: open the HTML report in your browser and press Ctrl+P, then choose Save as PDF.")


# --------------------------------------------------------------------- main
def render_tab2():
    _init()
    _upload_panel()
    models = S["m6_res"]
    if not models:
        st.markdown('<div class="glass" style="text-align:center;margin-top:16px;padding:40px 28px">'
                    '<div class="ptitle">No audit loaded yet</div>'
                    '<div class="psub" style="max-width:560px;margin:6px auto 0">Load the demo audit to explore the dashboard instantly, '
                    'or upload the evaluated_suite.csv of one or more models.</div></div>', unsafe_allow_html=True)
        return

    st.markdown(f"<style>{REPORT_CSS}</style>", unsafe_allow_html=True)
    st.markdown(f'<div class="sec" style="margin:40px auto 20px"><h2 style="font-size:clamp(28px,3.6vw,42px)">Audit results</h2>'
                f'<p>{html.escape(str(S["m6_name"]))}</p></div>', unsafe_allow_html=True)

    _criteria_panel()
    rep = build_report(models, float(S["m6_t_overall"]), float(S["m6_t_cap"]))
    _leaderboard(rep)

    names = list(models)
    if S.get("m6_model") not in names:
        S["m6_model"] = names[0]
    if len(names) > 1:
        st.selectbox("Model to inspect in detail", names, key="m6_model", on_change=_reset_filters)
    sel = S["m6_model"]
    res = models[sel]

    if len(names) > 1:
        st.markdown(f'<div class="cnote"><b>Detail view: {html.escape(sel)}.</b> The charts and the inspector below follow the selected model.</div>',
                    unsafe_allow_html=True)
    _kpis(res["kpis"])
    a, b = st.columns(2, gap="medium")
    with a:
        with st.container(key="panel_heat"):
            st.markdown('<div class="ptitle">Capability &times; test type</div>'
                        '<div class="psub">Pass rate per cell, red means weak. Grey n/a = that capability never uses that test type.</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(_heatmap(res["heatmap"]), width="stretch", config={"displayModeBar": False})
    with b:
        with st.container(key="panel_tax"):
            st.markdown('<div class="ptitle">Failure taxonomy</div>'
                        f'<div class="psub">{res["kpis"]["failed_tests"]:,} failed pairs by root cause</div>', unsafe_allow_html=True)
            st.plotly_chart(_taxonomy(res["failure_breakdown"], res["kpis"]["failed_tests"]), width="stretch",
                            config={"displayModeBar": False})

    st.write("")
    if len(names) > 1:
        c, d = st.columns(2, gap="medium")
        with c:
            with st.container(key="panel_capbars"):
                st.markdown('<div class="ptitle">Pass rate by capability</div>'
                            '<div class="psub">All models side by side. The dashed line is your per-capability target.</div>',
                            unsafe_allow_html=True)
                st.plotly_chart(_cap_bars(rep), width="stretch", config={"displayModeBar": False})
        with d:
            with st.container(key="panel_modelheat"):
                st.markdown('<div class="ptitle">Model &times; capability</div>'
                            '<div class="psub">Every cell is filled: the quickest way to see where each model breaks.</div>',
                            unsafe_allow_html=True)
                st.plotly_chart(_model_heat(rep), width="stretch", config={"displayModeBar": False})
    else:
        with st.container(key="panel_capbars"):
            st.markdown('<div class="ptitle">Pass rate by capability</div>'
                        '<div class="psub">The dashed line is your per-capability target.</div>', unsafe_allow_html=True)
            st.plotly_chart(_cap_bars(rep), width="stretch", config={"displayModeBar": False})

    _inspector(res["results_df"], sel)
    _report_section(rep)
