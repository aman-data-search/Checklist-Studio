"""
CheckList Studio - single-page site shell (Module 5 = Tab 1, Module 6 = Tab 2).

Run the whole project from the repository root:  python run.py
(Tab 1 generates via the FastAPI backend, Modules 1 + 2; Tab 2 scores with
Module 3's evaluator from core/.)
"""
import html

import streamlit as st

from engine import TESTS
from tab1_generator import render_tab1
from tab2_dashboard import render_tab2
from theme import CSS, HERO_HTML, NAV_HTML

STACK = ["Python", "FastAPI", "spaCy", "Pandas", "Streamlit", "Plotly"]


def section(anchor: str, title: str, sub: str = ""):
    st.markdown(f'<div id="{anchor}"></div><div class="sec"><h2>{title}</h2>{f"<p>{sub}</p>" if sub else ""}</div>',
                unsafe_allow_html=True)


def render_how():
    section("how", "Three stages, and your model never leaves your laptop",
            "Only plain-text CSV files travel between the steps, so there are no weights to upload and no version clashes.")
    st.markdown("""
    <div class="flow">
      <div class="fc"><div class="n">1</div><h3>Generate</h3>
        <p>Upload a CSV of sentences (or load a built-in sample) and tick the traps. Malformed and duplicate
        rows are quarantined with reasons, labels are standardized, and every clean sentence becomes paired
        original and mutated cases, exported as <i>stress_test_suite.csv</i>. Generation is seeded, so the
        same input always produces the same suite.</p></div>
      <div class="fc"><div class="n">2</div><h3>Run locally</h3>
        <p>Download the inference file beside the suite, plug in your own model — scikit-learn, PyTorch,
        DistilBERT, an LLM API, anything that returns label probabilities — and run it on your machine.
        It fills in the prediction and confidence columns and writes <i>evaluated_suite.csv</i>.
        No weights, checkpoints or endpoints are ever uploaded.</p></div>
      <div class="fc"><div class="n">3</div><h3>Diagnose</h3>
        <p>Upload one evaluated CSV per model (compare up to twelve side by side) for pass/fail verdicts
        against your own targets, a capability &times; test-type heatmap, failure-mode breakdown,
        before/after diff inspection, and a downloadable HTML evaluation report.</p></div>
    </div>""", unsafe_allow_html=True)


def render_why():
    section("why", "Aggregate accuracy tells you the average. Behavior tests tell you the truth.",
            "Inspired by CheckList (Ribeiro et al., ACL 2020): each test checks one linguistic capability, like a unit test checks one function.")
    rows = "".join(
        f'<tr><td><b>{t["label"]}</b></td><td><span class="tag {t["type"].lower()}">{t["type"]}</span></td>'
        f'<td>{TYPE_HINT_TEXT[k]}</td><td><span style="font-size:.9rem">{html.escape(t["before"])} &rarr; {html.escape(t["after"])}</span></td></tr>'
        for k, t in TESTS.items())
    st.markdown(f"""
    <div class="two">
      <div class="glass"><h3>Five capabilities, three test types</h3>
        <table class="cap"><tr><th>Capability</th><th>Type</th><th>What must hold</th><th>Example</th></tr>{rows}</table></div>
      <div class="glass"><h3>Know exactly what to fix</h3>
        <p>Every failed pair is classified into one of four failure modes, so you see why the model
        broke, not just that it did:</p>
        <p><b>Hard label flip</b> — a meaning-preserving edit inverted the prediction.<br>
        <b>Confidence collapse</b> — the label held, but certainty crashed from high to near-random.<br>
        <b>Shortcut anchoring</b> — a contradictory ending failed to move the model off early keywords.<br>
        <b>Syntactic / scope failure</b> — negation or time order was read as bag-of-words, not meaning.</p>
        <p>Swapping a name or a city should never change a prediction. Auditing that supports fairer, more reliable AI
        (UN SDG&nbsp;9 and SDG&nbsp;10).</p></div>
    </div>""", unsafe_allow_html=True)


TYPE_HINT_TEXT = {"noise_robustness": "Prediction unchanged", "ner_fairness": "Prediction unchanged",
                  "sentiment_override": "Confidence drops by 0.25 or more, or the label flips",
                  "negation_handling": "Matches the expected label", "temporal_shift": "The present state wins"}


def render_about():
    section("about", "About CheckList Studio",
            "A model-agnostic behavioral stress-testing and quality-assurance web app for NLP text classifiers.")
    st.markdown("""
    <div class="two">
      <div class="glass"><h3>Why it exists</h3>
        <p>Standard accuracy and F1 scores hide systematic blind spots. A classifier can score over 90%
        on a held-out test set and still flip its prediction over a single typo, change its answer when
        a person's name or city is swapped, misread <i>not bad at all</i>, or ignore a contradictory
        final clause. CheckList Studio adapts the CheckList methodology (Ribeiro et&nbsp;al., ACL 2020)
        into a practical audit anyone can run in minutes: linguistic unit tests for your model,
        each one checking a single capability with a clear pass/fail rule.</p>
        <p>It is built for NLP students and developers auditing a sentiment, toxicity, topic or intent
        classifier before deployment — and for instructors who want a one-click classroom demo,
        with pre-evaluated audits included.</p></div>
      <div class="glass"><h3>Private by design</h3>
        <p>Existing auditing tools often ask you to upload model weights or expose a live endpoint.
        CheckList Studio never does. Test generation and failure diagnosis happen here; your model
        runs on your own machine through a small standalone inference file you download and edit.
        Only plain-text CSV files travel between the three stages, so there are no proprietary
        checkpoints to leak and no framework version clashes to debug.</p>
        <p>By surfacing name/city bias and robustness flaws before deployment, the project supports
        UN SDG&nbsp;9 (Industry, Innovation and Infrastructure) and SDG&nbsp;10 (Reduced Inequalities).</p></div>
    </div>
    <div class="flow" style="margin-top:16px">
      <div class="fc"><div class="n">5</div><h3>Capabilities</h3>
        <p>Noise robustness and named-entity fairness (invariance), sentiment override (directional),
        negation handling and temporal shift (minimum functionality) — generated deterministically
        with spaCy named-entity recognition and seeded linguistic rules.</p></div>
      <div class="fc"><div class="n">4</div><h3>Failure modes</h3>
        <p>Hard label flips, confidence collapse, shortcut anchoring and syntactic/scope failures —
        every broken pair is attributed to a root cause with a plain-language diagnostic note,
        so fixes target the actual weakness.</p></div>
      <div class="fc"><div class="n">6</div><h3>Modules, one command</h3>
        <p>CSV ingestion and validation, perturbation engine, diagnostic evaluator, local inference
        bridge, generator UI and dashboard UI — integrated behind a FastAPI backend and a
        Streamlit + Plotly frontend, launched with a single <i>python run.py</i>.</p></div>
    </div>
    <div class="glass" style="margin-top:16px"><div class="brief">
      <div><h3>Built at Emerson University Multan</h3>
        <p>CheckList Studio is an NLP semester project from the Faculty of Computing and Emerging
        Technologies, BS Data Science (Morning), supervised by Mr. Ahsan. The full source, tests and
        documentation live in the project repository; the demo audits shipped with the app are genuine
        outputs of the same pipeline you are using here.</p></div>
      <div class="chips" style="justify-content:flex-end">""" + "".join(
        f'<span class="chip d">{s}</span>' for s in STACK) + """</div>
    </div></div>""", unsafe_allow_html=True)


def render_footer():
    st.markdown("""
    <div class="foot"><div class="big">Test the behavior, not just the score.</div>
      <nav><a href="#top" target="_self">Home</a><a href="#generator" target="_self">Generator</a>
      <a href="#how" target="_self">How it works</a><a href="#why" target="_self">Why CheckList</a></nav>
      <small>Copyright &copy;2026. All rights reserved. CheckList Studio</small></div>""", unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="CheckList Studio", page_icon="\U0001F9EA", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(NAV_HTML, unsafe_allow_html=True)
    st.markdown(HERO_HTML, unsafe_allow_html=True)

    section("generator", "Build your stress suite", "Load your sentences, choose the traps, and export a ready-to-run test file.")
    tab1, tab2 = st.tabs(["Test Suite Generator", "Diagnostic Audit Dashboard"])
    with tab1:
        render_tab1()
    with tab2:
        render_tab2()

    render_how()
    render_why()
    render_about()
    render_footer()


if __name__ == "__main__":
    main()
