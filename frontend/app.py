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
        <p>Upload sentences and tick the traps. Every sentence becomes paired original and mutated cases, exported as <i>stress_test_suite.csv</i>.</p></div>
      <div class="fc"><div class="n">2</div><h3>Run locally</h3>
        <p>Score both texts with each model you want to test (scikit-learn, DistilBERT or an API) and fill in the prediction and confidence columns.</p></div>
      <div class="fc"><div class="n">3</div><h3>Diagnose</h3>
        <p>Upload one evaluated CSV per model (or one file with a <i>model</i> column) for pass or fail verdicts, heatmaps, failure modes, diffs and a final report.</p></div>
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
        <p>Every failed pair is classified, so you see why the model broke, not just that it did.</p>
        <div class="chips" style="margin-bottom:16px"><span class="chip">Hard label flip</span><span class="chip">Confidence collapse</span>
          <span class="chip">Shortcut anchoring</span><span class="chip">Syntactic / scope failure</span></div>
        <p>Swapping a name or a city should never change a prediction. Auditing that supports fairer, more reliable AI
        (UN SDG&nbsp;9 and SDG&nbsp;10).</p></div>
    </div>""", unsafe_allow_html=True)


TYPE_HINT_TEXT = {"noise_robustness": "Prediction unchanged", "ner_fairness": "Prediction unchanged",
                  "sentiment_override": "Confidence drops by 0.25 or more, or the label flips",
                  "negation_handling": "Matches the expected label", "temporal_shift": "The present state wins"}


def render_brief():
    st.markdown("""
    <div class="glass" style="margin-top:56px"><div class="brief">
      <div><h3>In brief</h3>
        <p>CheckList Studio is a model-agnostic stress-testing app for text classifiers, built as an NLP semester project at
        Emerson University Multan. It follows the CheckList method (Ribeiro et&nbsp;al., ACL 2020) and supports fair, reliable AI
        (UN SDG&nbsp;9 and SDG&nbsp;10). Your model stays on your machine; only CSV files are exchanged.</p></div>
      <div class="chips" style="justify-content:flex-end">""" + "".join(f'<span class="chip d">{s}</span>' for s in STACK) + """</div>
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
    render_brief()
    render_footer()


if __name__ == "__main__":
    main()
