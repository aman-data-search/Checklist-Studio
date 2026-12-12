"""
CheckList Studio - Module 5: Tab 1 (Test Suite Generator UI)

Public entry point:  render_tab1()
Reads / writes only st.session_state keys prefixed with "m5_" so Module 6 can live beside it.
Exports the file Module 4 expects:  stress_test_suite.csv
"""
from __future__ import annotations

import difflib
import hashlib
import html
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

import engine
from engine import TESTS

MIN_TESTS = 1
MAX_UPLOAD_MB = 500            # keep in sync with .streamlit/config.toml -> server.maxUploadSize
DEFAULT_MAX_ROWS = 10_000      # sentences used when the file is larger (user can raise it)
TABLE_ROWS = 1_000             # rows shown in the on-screen table (the download always has everything)
DIRECT_DOWNLOAD_ROWS = 50_000  # above this, the CSV is built only when the user asks for it
S = st.session_state

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
INFERENCE_TEMPLATE = (Path(__file__).resolve().parent.parent
                      / "inference" / "score_with_your_model.py")
SAMPLE_DATASETS = {
    "Airline reviews": "sample_airline_reviews.csv",
    "Restaurant reviews": "sample_restaurant_reviews.csv",
    "Product reviews": "sample_product_reviews.csv",
}


# ------------------------------------------------------------------ helpers
def _init():
    for k in TESTS:
        S.setdefault(f"chk_{k}", False)
    S.setdefault("chk_all", False)
    for k, v in (("m5_df", None), ("m5_name", None), ("m5_size", 0), ("m5_dsid", 0), ("m5_upload_sig", None),
                 ("m5_suite", None), ("m5_quarantine", None), ("m5_backend", ""), ("m5_sig", None), ("m5_precheck", None)):
        S.setdefault(k, v)


def _toggle_all():
    for k in TESTS:
        S[f"chk_{k}"] = S["chk_all"]


def _sync_all():
    S["chk_all"] = all(S[f"chk_{k}"] for k in TESTS)


def _set_dataset(df: pd.DataFrame, name: str, size: int = 0):
    S["m5_df"], S["m5_name"], S["m5_size"] = df, name, size
    S["m5_dsid"] += 1
    S["m5_suite"], S["m5_quarantine"], S["m5_sig"], S["m5_err"] = None, None, None, None
    try:
        clean, q = engine.clean_dataset(df)
        S["m5_precheck"] = (len(clean), q)
    except ValueError:
        S["m5_precheck"] = None


def _read_csv(up) -> pd.DataFrame:
    """Read only the columns we need (text, expected_label) so a 500 MB file with many columns stays light."""
    up.seek(0)
    head = pd.read_csv(up, nrows=0, encoding="utf-8-sig")
    if "text" not in head.columns:
        raise KeyError("Missing required column **text**. Your columns: " + ", ".join(map(str, head.columns)))
    keep = [c for c in head.columns if c in ("text", "expected_label")]
    up.seek(0)
    return pd.read_csv(up, usecols=keep, dtype=str, encoding="utf-8-sig", on_bad_lines="skip")


def csv_download_button(label: str, df: pd.DataFrame, file_name: str, key: str, **kw):
    """Direct download for normal sizes; for huge tables the CSV is only built after an explicit click."""
    if len(df) <= DIRECT_DOWNLOAD_ROWS:
        st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=file_name, mime="text/csv", key=key, **kw)
        return
    ck = f"{key}_ready"
    content_hash = hashlib.sha256(
        pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
        + "|".join(map(str, df.columns)).encode("utf-8")
    ).hexdigest()
    sig = (len(df), file_name, content_hash)
    if S.get(ck, (None, None))[0] != sig:
        if st.button(f"Prepare {file_name} ({len(df):,} rows)", key=f"{key}_prep", **kw):
            with st.spinner("Building CSV..."):
                S[ck] = (sig, df.to_csv(index=False).encode("utf-8"))
            st.rerun()
        return
    st.download_button(label, S[ck][1], file_name=file_name, mime="text/csv", key=key, **kw)


def _word_diff(a: str, b: str) -> str:
    """Mutated sentence as HTML with changed words highlighted."""
    aw, bw = a.split(), b.split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw).get_opcodes():
        chunk = " ".join(bw[j1:j2])
        if not chunk:
            continue
        out.append(html.escape(chunk) if tag == "equal" else f"<mark>{html.escape(chunk)}</mark>")
    return " ".join(out)


def _steps(has_data: bool, n_sel: int, has_suite: bool) -> str:
    def s(i, text, done, on):
        cls = "done" if done else ("on" if on else "")
        return f'<div class="step {cls}"><b>{"&#10003;" if done else i}</b>{text}</div>'
    return ('<div class="steps">'
            + s(1, "Load sentences", has_data, not has_data)
            + s(2, f"Pick language traps ({n_sel})", n_sel >= MIN_TESTS, has_data and n_sel < MIN_TESTS)
            + s(3, "Generate &amp; export", has_suite, has_data and n_sel >= MIN_TESTS and not has_suite)
            + "</div>")


# -------------------------------------------------------------- dataset panel
def _dataset_panel():
    with st.container(key="panel_data"):
        st.markdown('<div class="ptitle">Your sentences</div>'
                    '<div class="psub">Any CSV with a <b>text</b> column (optionally <b>expected_label</b>), up to '
                    f'{MAX_UPLOAD_MB} MB. One suite can be used to test any number of models.</div>',
                    unsafe_allow_html=True)
        up = st.file_uploader("Drop a CSV here", type=["csv"], label_visibility="collapsed", key="m5_uploader")
        st.markdown('<div class="psub" style="margin:10px 0 6px">Or load a built-in sample dataset:</div>',
                    unsafe_allow_html=True)
        sample_cols = st.columns(len(SAMPLE_DATASETS))
        for col, (label, filename) in zip(sample_cols, SAMPLE_DATASETS.items()):
            with col:
                if st.button(label, key=f"m5_sample_{filename}", width="stretch"):
                    sample_path = SAMPLES_DIR / filename
                    try:
                        sample_df = pd.read_csv(sample_path, dtype=str, encoding="utf-8-sig")
                        _set_dataset(sample_df, filename, sample_path.stat().st_size)
                    except Exception as e:
                        st.error(f"Could not load sample dataset: {e}")
        if up is not None:
            sig = (up.name, up.size)
            if S["m5_upload_sig"] != sig:
                S["m5_upload_sig"] = sig
                try:
                    with st.spinner("Reading file..."):
                        df = _read_csv(up)
                    _set_dataset(df, up.name, up.size)
                except KeyError as e:
                    st.error(str(e.args[0]))
                except UnicodeDecodeError:
                    st.error("This file is not UTF-8 encoded. Please re-save the CSV as UTF-8.")
                except pd.errors.EmptyDataError:
                    st.error("The uploaded CSV is empty.")
                except Exception as e:
                    st.error(f"Could not read the CSV: {e}")

        df = S["m5_df"]
        if df is not None:
            n_clean, q = S["m5_precheck"] or (len(df), pd.DataFrame())
            size = (f'{S["m5_size"] / 1e6:.1f} MB' if S["m5_size"] >= 1e6 else f'{S["m5_size"] / 1e3:.0f} KB') if S["m5_size"] else ""
            st.markdown(
                f'<div class="chips" style="margin:14px 0 4px"><span class="chip d">{html.escape(S["m5_name"])}</span>'
                + (f'<span class="chip">{size}</span>' if size else "")
                + f'<span class="chip">{len(df):,} rows</span><span class="chip">{n_clean:,} usable</span>'
                f'<span class="chip">{len(q):,} to quarantine</span>'
                f'<span class="chip">{"labels found" if "expected_label" in df.columns else "no labels"}</span></div>',
                unsafe_allow_html=True)
            if n_clean > 1:
                st.number_input("Sentences to use (a seeded random sample is taken if the file is larger)",
                                min_value=1, max_value=int(n_clean), value=int(min(n_clean, DEFAULT_MAX_ROWS)), step=100,
                                key=f"m5_max_{S['m5_dsid']}",
                                help="Every sentence becomes several test pairs. Raise this for a bigger suite; "
                                     "generation time grows with the number of sentences.")
            with st.expander("Preview first rows"):
                st.dataframe(df.head(8), width="stretch", hide_index=True)


# ---------------------------------------------------------------- traps panel
def _traps_panel():
    with st.container(key="panel_traps"):
        n = sum(S[f"chk_{k}"] for k in TESTS)
        st.markdown('<div class="ptitle">Language traps</div>'
                    '<div class="psub">Choose one or more. <b>' + str(n) + '</b> selected.</div>', unsafe_allow_html=True)
        st.checkbox("Select all five", key="chk_all", on_change=_toggle_all)
        for k, t in TESTS.items():
            with st.container(key=f"trap_{k}"):
                st.checkbox(t["label"], key=f"chk_{k}", on_change=_sync_all)
                st.markdown(
                    f'<div class="tmeta"><span class="tag {t["type"].lower()}">{t["type"]}</span>'
                    f'{html.escape(t["desc"])}</div>'
                    f'<div class="tex"><s>{html.escape(t["before"])}</s> &rarr; <i>{html.escape(t["after"])}</i></div>',
                    unsafe_allow_html=True)


# ------------------------------------------------------------------- results
def _results():
    suite: pd.DataFrame = S["m5_suite"]
    q = S["m5_quarantine"] if S["m5_quarantine"] is not None else pd.DataFrame()
    sel_now = tuple(k for k in TESTS if S[f"chk_{k}"])
    if S["m5_sig"] is not None and S["m5_sig"][:2] != (S["m5_name"], sel_now):
        st.info("Your dataset or trap selection changed since this suite was generated. Press **Generate** again to refresh it.")

    st.markdown('<div class="sec" style="margin:48px auto 22px"><h2 style="font-size:clamp(30px,4vw,44px)">Your stress suite</h2>'
                f'<p>Generated by: {html.escape(S["m5_backend"])}. Same input and seed always give the same suite.</p></div>',
                unsafe_allow_html=True)

    counts = suite["capability"].value_counts()
    kp = [(len(suite), "test pairs"), (suite["capability"].nunique(), "capabilities"),
          (suite["orig_text"].nunique(), "base sentences"), (len(q), "rows quarantined")]
    st.markdown('<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in kp) + "</div>",
        unsafe_allow_html=True)

    left, right = st.columns([1, 1.25], gap="medium")
    with left:
        with st.container(key="panel_mix"):
            st.markdown('<div class="ptitle">Suite mix</div><div class="psub">Pairs per capability</div>', unsafe_allow_html=True)
            top = max(counts.max(), 1)
            rows = "".join(
                f'<div class="bar"><span>{html.escape(TESTS[c]["label"]) if c in TESTS else html.escape(c)}</span>'
                f'<div class="tr"><div class="fl" style="width:{n / top * 100:.0f}%"></div></div><span class="n">{n}</span></div>'
                for c, n in counts.items())
            st.markdown(f'<div class="bars">{rows}</div>', unsafe_allow_html=True)
            if len(q):
                st.warning(f"{len(q):,} row(s) were quarantined and skipped.")
                with st.expander("View quarantined rows"):
                    st.dataframe(q.head(TABLE_ROWS), width="stretch", hide_index=True)
    with right:
        with st.container(key="panel_pairs"):
            st.markdown('<div class="ptitle">Live pair preview</div><div class="psub">Highlighted words are what changed</div>',
                        unsafe_allow_html=True)
            sample = suite.groupby("capability", sort=False).head(1).head(5)
            for _, r in sample.iterrows():
                cap = TESTS[r["capability"]]["label"] if r["capability"] in TESTS else r["capability"]
                o, m = str(r["orig_text"]), str(r["mutated_text"])
                if o == m:   # MFT: single sentence with a known answer
                    exp = str(r.get("expected_label", "")) or str(r["expected_behavior"]).split("==")[-1].strip()
                    body = (f'<div class="m">{html.escape(o)}</div>'
                            f'<div class="o" style="margin-top:6px">Expected prediction: <b>{html.escape(exp)}</b></div>')
                else:
                    body = f'<div class="o">{html.escape(o)}</div><div class="m">{_word_diff(o, m)}</div>'
                tt = html.escape(str(r["test_type"]))
                st.markdown(f'<div class="pc"><div class="h"><span class="tag {tt.lower()}">{tt}</span>'
                            f'{html.escape(cap)}</div>{body}</div>', unsafe_allow_html=True)

    st.write("")
    pick = st.multiselect("Filter the table by capability", [c for c in TESTS if c in set(suite["capability"])],
                          format_func=lambda c: TESTS[c]["label"])
    view = suite[suite["capability"].isin(pick)] if pick else suite
    st.dataframe(view[["test_id", "orig_text", "mutated_text", "capability", "test_type", "expected_behavior"]].head(TABLE_ROWS),
                 width="stretch", height=360, hide_index=True)
    if len(view) > TABLE_ROWS:
        st.caption(f"Showing the first {TABLE_ROWS:,} of {len(view):,} pairs. The downloaded CSV contains all {len(suite):,}.")

    d1, d2, d3, _ = st.columns([1.2, 1.2, 1, 1.6])
    with d1:
        csv_download_button("Download stress_test_suite.csv", suite, "stress_test_suite.csv", key="m5_dl_suite", width="stretch")
    with d2:
        # Stage 2 helper: the standalone file users edit to plug in their own
        # local model and produce evaluated_suite.csv for Tab 2.
        if INFERENCE_TEMPLATE.is_file():
            st.download_button(
                "Download inference file (.py)",
                INFERENCE_TEMPLATE.read_bytes(),
                file_name="score_with_your_model.py",
                mime="text/x-python",
                key="m5_dl_inference",
                width="stretch",
                help="Edit predict_proba() in this file to call your model, run it on "
                     "stress_test_suite.csv, then upload evaluated_suite.csv in Tab 2.",
            )
    if len(q):
        with d3:
            csv_download_button("Quarantine log", q, "quarantine_report.csv", key="m5_dl_q", width="stretch")
    st.caption(
        "Next step (Stage 2): download the inference file above and run this suite on your "
        "own model locally — edit its `predict_proba()` to call your model, "
        "then upload the `evaluated_suite.csv` it writes in Tab 2. "
        "No model handy? `python -m inference.run_inference` scores it with the bundled baseline."
    )


# --------------------------------------------------------------------- main
def _on_generate():
    df = S["m5_df"]
    selected = [k for k in TESTS if S[f"chk_{k}"]]
    S["m5_err"] = None
    if df is None:
        S["m5_err"] = "Please upload a CSV or load a sample dataset first."
    elif len(selected) < MIN_TESTS:
        S["m5_err"] = "Select at least one language trap to generate a suite."
    else:
        try:
            max_rows = S.get(f"m5_max_{S['m5_dsid']}")
            suite, q, used = engine.generate(df, selected, S["m5_name"], max_rows=max_rows)
            S["m5_suite"], S["m5_quarantine"], S["m5_backend"] = suite, q, used
            S["m5_sig"] = (S["m5_name"], tuple(selected), max_rows)
        except (requests.exceptions.ConnectionError, ConnectionError) as e:
            S["m5_err"] = str(e) or "Backend is not reachable. Start the project with `python run.py`."
        except requests.exceptions.HTTPError as e:
            S["m5_err"] = f"The backend returned an error: {e}"
        except ValueError as e:
            S["m5_err"] = str(e)
        except Exception as e:
            S["m5_err"] = f"Something went wrong: {e}"


def render_tab1():
    _init()
    n_sel = sum(S[f"chk_{k}"] for k in TESTS)
    st.markdown(_steps(S["m5_df"] is not None, n_sel, S["m5_suite"] is not None), unsafe_allow_html=True)

    left, right = st.columns([1, 1.1], gap="medium")
    with left:
        _dataset_panel()
    with right:
        _traps_panel()

    st.write("")
    _, mid, _ = st.columns([1.2, 1, 1.2])
    with mid:
        st.button("Generate test suite", type="primary", width="stretch", key="m5_generate", on_click=_on_generate)
    if S.get("m5_err"):
        st.error(S["m5_err"])
    if S["m5_suite"] is not None and not S["m5_suite"].empty:
        _results()
    elif S["m5_suite"] is not None:
        st.warning("No test pairs could be generated from this data with the selected traps. "
                   "Try another dataset or add more traps.")
