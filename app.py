"""Server Log Incident Summarizer - Streamlit UI.

Upload an application log CSV -> pandas finds error spikes -> similar errors are grouped and
masked -> Groq writes an incident summary, hypotheses and a post-incident report.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import core
import llm

SAMPLE_PATH = Path(__file__).parent / "data" / "server_logs.csv"

st.set_page_config(page_title="Server Log Incident Summarizer", page_icon="🚨", layout="wide")


# --------------------------------------------------------------------------- #
# Cached analysis (pure pandas; no API calls)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Analysing log...")
def run_analysis(file_bytes: bytes, min_errors: int, multiplier: float) -> core.Analysis:
    loaded = core.load_logs(file_bytes)
    return core.analyze(loaded.df, loaded.warnings, min_errors=min_errors, multiplier=multiplier)


def timeline_chart(a: core.Analysis) -> alt.Chart:
    long = a.grid.reset_index().melt(id_vars="window", var_name="service", value_name="errors")
    lines = (
        alt.Chart(long)
        .mark_line(interpolate="step-after", strokeWidth=2)
        .encode(
            x=alt.X("window:T", title="Time (15-minute windows)"),
            y=alt.Y("errors:Q", title="ERROR count"),
            color=alt.Color("service:N", title="Service"),
            tooltip=[alt.Tooltip("window:T", title="Window start"), "service:N", "errors:Q"],
        )
    )
    layers = [lines]
    flagged = a.spikes[a.spikes["is_spike"]]
    if a.incidents:
        bands = pd.DataFrame(
            [{"start": i["start"], "end": i["end"], "incident": f'{i["incident_id"]} {i["service"]}'} for i in a.incidents]
        )
        layers.insert(
            0,
            alt.Chart(bands).mark_rect(opacity=0.10, color="#d62728").encode(
                x="start:T", x2="end:T", tooltip=["incident:N", "start:T", "end:T"]
            ),
        )
    if not flagged.empty:
        layers.append(
            alt.Chart(flagged)
            .mark_point(shape="diamond", size=170, filled=True, color="#d62728", stroke="white", strokeWidth=1)
            .encode(
                x="window:T",
                y="errors:Q",
                tooltip=[
                    alt.Tooltip("window:T", title="Spike window"),
                    "service:N",
                    "errors:Q",
                    alt.Tooltip("baseline:Q", title="Normal (median)"),
                    alt.Tooltip("threshold:Q", title="Spike threshold"),
                ],
            )
        )
    return alt.layer(*layers).properties(height=340)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Settings")
    model = st.text_input("Groq model", value=llm.get_default_model(), help="Any chat model available on your Groq account.")
    prompt_version = st.selectbox(
        "Likely-causes prompt",
        llm.PROMPT_VERSIONS,
        help="v2 adds a grounding rule (the single prompt change tested in test-log.md). v1 is the baseline.",
    )
    st.subheader("Spike detection")
    min_errors = st.number_input("Min errors in a 15-min window", min_value=1, max_value=500, value=core.DEFAULT_MIN_ERRORS)
    multiplier = st.slider("× normal level", 1.5, 10.0, core.DEFAULT_MULTIPLIER, 0.5,
                           help="A window is a spike if errors ≥ max(min errors, this × the service's median).")
    st.caption("Normal level = that service's median errors per 15-min window.")
    api_key = llm.get_api_key()
    st.divider()
    st.write("API key: " + ("✅ found" if api_key else "❌ missing"))
    st.caption("Set `GROQ_API_KEY` in Streamlit secrets or `.env`. It is never shown or stored in code.")

# --------------------------------------------------------------------------- #
# Header + upload
# --------------------------------------------------------------------------- #
st.title("🚨 Server Log Incident Summarizer")
st.write(
    "Upload an application log and get an incident report instead of thousands of lines. "
    "Counts and spikes come from **pandas**; the AI only writes from a **masked sample of at most "
    f"{core.MAX_AI_LINES} grouped error lines**."
)
st.warning("Use synthetic or anonymised data only. Do not upload real personal or confidential logs.", icon="⚠️")

uploaded = st.file_uploader("Upload server log CSV", type=["csv"])
use_sample = st.checkbox(f"Use the bundled sample instead ({SAMPLE_PATH.name}, synthetic)")

if uploaded is not None:
    file_bytes = uploaded.getvalue()
elif use_sample:
    file_bytes = SAMPLE_PATH.read_bytes()
else:
    st.info(
        "Upload a CSV with columns: " + ", ".join(f"`{c}`" for c in core.REQUIRED_COLUMNS)
        + ", or tick the sample box above."
    )
    st.stop()

try:
    analysis = run_analysis(file_bytes, int(min_errors), float(multiplier))
except core.LogValidationError as exc:
    st.error(f"Could not use this file: {exc}")
    st.stop()
except Exception:  # unexpected parsing problem: still a clear message, no stack trace
    st.error("Something went wrong while reading this file. Check that it is a valid CSV with the expected columns.")
    st.stop()

for w in analysis.warnings:
    st.warning(w)

# --------------------------------------------------------------------------- #
# Preview + overview
# --------------------------------------------------------------------------- #
st.subheader("1. Data preview")
f = analysis.facts
c1, c2, c3, c4 = st.columns(4)
c1.metric("Log rows", f"{f['total_log_rows']:,}")
c2.metric("ERROR rows", f"{f['total_error_rows']:,}")
c3.metric("Services", analysis.df["service"].nunique())
c4.metric("Incidents detected", f["incident_count"])
st.caption(f"Log window: {f['log_window']['from']} → {f['log_window']['to']}")
st.dataframe(analysis.df.head(200), width="stretch", hide_index=True)
if len(analysis.df) > 200:
    st.caption(f"Showing the first 200 of {len(analysis.df):,} rows.")

if not analysis.has_errors:
    st.success("No ERROR-level logs found, so there is nothing to summarise. No AI call will be made.")
    st.stop()

# --------------------------------------------------------------------------- #
# Spike detection
# --------------------------------------------------------------------------- #
st.subheader("2. Error timeline and spikes")
st.altair_chart(timeline_chart(analysis), width="stretch")
st.caption("◆ red diamonds = detected spike windows; shaded bands = incidents.")
with st.expander("Error counts per service per 15 minutes (pandas)"):
    st.dataframe(analysis.grid, width="stretch")

st.subheader("3. Incidents")
if analysis.incidents:
    st.dataframe(core.incidents_frame(analysis.incidents), width="stretch", hide_index=True)
else:
    st.info(
        "Errors exist, but no 15-minute window is a spike at the current settings. "
        "Lower the thresholds in the sidebar if you expect one. The AI can still summarise the low-level errors."
    )

# --------------------------------------------------------------------------- #
# What the AI will see
# --------------------------------------------------------------------------- #
st.subheader("4. What the AI will see")
m1, m2, m3 = st.columns(3)
m1.metric("Values masked", analysis.total_masked)
m2.metric("Sampled lines sent", f"{len(analysis.sample_lines)} / {core.MAX_AI_LINES}")
m3.metric("Extra found in final check", analysis.final_check_extra_masked)
detail = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in analysis.mask_counts.items()) or "nothing needed masking"
st.caption(f"Masked before any API call (regex) - {detail}. The full log is never sent.")
with st.expander("Exact payload sent to the AI (besides the instructions)"):
    st.code(analysis.payload_text, language="text")
with st.expander("All grouped ERROR messages in the incident windows (pandas)"):
    st.dataframe(analysis.groups, width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# AI report
# --------------------------------------------------------------------------- #
st.subheader("5. AI incident report")
st.caption("Causes are **hypotheses to investigate**, not confirmed facts.")

payload_key = hashlib.sha256(f"{analysis.payload_text}|{model}|{prompt_version}".encode()).hexdigest()
if not api_key:
    st.warning("No `GROQ_API_KEY` found, so AI features are disabled. Everything above still works.")

if st.button("Generate AI incident report", type="primary", disabled=not api_key):
    try:
        with st.status("Generating report...", expanded=True) as status:
            bundle = llm.generate_incident_report(
                analysis.facts,
                analysis.payload_text,
                api_key=api_key,
                model=model.strip(),
                prompt_version=prompt_version,
                on_step=lambda msg: status.write(msg),
            )
            status.update(label="Report ready", state="complete", expanded=False)
        st.session_state["report"] = {"key": payload_key, "bundle": bundle}
    except llm.LLMError as exc:
        st.session_state.pop("report", None)
        st.error(str(exc))
    except Exception:
        st.session_state.pop("report", None)
        st.error("Unexpected error while generating the report. Please try again.")

stored = st.session_state.get("report")
if stored and stored["key"] == payload_key:
    bundle: llm.ReportBundle = stored["bundle"]
    for note in bundle.notes:
        st.warning(note)

    tab_summary, tab_causes, tab_report = st.tabs(["Incident summary", "Likely causes (hypotheses)", "Post-incident report"])

    with tab_summary:
        if bundle.summary:
            st.markdown(f"**{bundle.summary['headline']}**")
            for item in bundle.summary["incidents"]:
                with st.container(border=True):
                    st.markdown(f"**{item['incident_id']} · {item['service']}**")
                    st.markdown(f"- **What:** {item['what']}\n- **When:** {item['when']}\n- **Impact:** {item['impact']}")
            st.markdown(f"**Overall impact:** {bundle.summary['overall_impact']}")
        else:
            st.info("The incident summary is not available (see warnings above).")

    with tab_causes:
        st.caption("⚠️ Hypotheses only. Verify each one before acting.")
        if bundle.causes:
            for c in bundle.causes:
                with st.container(border=True):
                    st.markdown(f"**Hypothesis · {c['incident_id']} · {c['confidence']} confidence**")
                    st.markdown(f"{c['hypothesis']}\n\n- **Evidence:** {c['evidence']}\n- **How to verify:** {c['how_to_verify']}")
        elif bundle.causes == []:
            st.info("The AI did not return any hypotheses for this log.")
        else:
            st.info("Likely causes are not available (see warnings above).")

    with tab_report:
        st.markdown(bundle.report_md)
        st.download_button(
            "⬇️ Download report (.md)",
            data=bundle.report_md,
            file_name="incident_report.md",
            mime="text/markdown",
        )
        with st.expander("Raw Markdown"):
            st.code(bundle.report_md, language="markdown")
