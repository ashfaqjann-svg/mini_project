# 🚨 Server Log Incident Summarizer

Upload an application log (CSV) and get an incident report instead of thousands of lines.
**pandas** finds the error spikes and computes every number. A **Groq** LLM only writes the summary,
the likely causes (as hypotheses) and the post-incident report, from a **masked sample of at most 20
grouped error lines**. The full log is never sent.

- **Live app:** `<PASTE YOUR STREAMLIT COMMUNITY CLOUD LINK HERE>`  *(not deployed yet, see SUBMISSION_CHECKLIST.md)*
- **Model:** `openai/gpt-oss-120b` via the Groq API (configurable with `GROQ_MODEL` or the sidebar)
- **Stack:** Streamlit · Groq API · pandas · Altair

---

## 1. Problem and dataset source

On-call engineers get paged with thousands of log lines. They need to know **what** failed, **when**,
**which service**, the **impact**, and **what to check first**.

**Dataset:** `data/server_logs.csv` is **synthetic** (418 rows, 141 of them `ERROR`), produced by
`scripts/generate_data.py` (fixed seed, fully reproducible). Emails use `example.com`, IPs use
documentation ranges and the "secrets" are dummy strings, so there is no real personal or confidential data.

| Column | Description |
|---|---|
| `timestamp` | Date and time |
| `service` | auth, payments, search, orders, notifications |
| `level` | INFO / WARN / ERROR |
| `status_code` | HTTP status code |
| `response_ms` | Response time (ms) |
| `message` | Log message text |

The sample contains three planted incidents (payments gateway timeouts 10:15-10:45, a cascading orders
failure in the same window, and auth database errors 11:00-11:30), light background noise, and a few lines
carrying fake emails, IPs, a bearer token, an API key and a password so the masking step has real work to do.
`data/test_inputs/` holds the edge-case files used by the tests.

## 2. How it works

```
CSV upload ─► validate columns ─► mask ERROR messages (regex) ─► errors per service per 15 min (pandas)
                                                                          │
   download .md ◄─ report (fixed template) ◄─ Groq ◄─ facts + ≤20 grouped, masked lines ◄─ spikes ─► incidents
                       ▲                                                  ▲
                       └─ "Key facts" table built by pandas               └─ similar messages grouped, sampled round-robin by service
```

| Requirement | Where |
|---|---|
| Upload with `st.file_uploader`, preview with `st.dataframe` | `app.py` |
| Validate required columns; clear error for wrong/empty file | `core.load_logs` / `validate_logs` |
| Error counts per service per 15 min + spike detection (pandas) | `core.error_counts_by_window`, `core.detect_spikes` |
| Group similar ERROR messages before sampling | `core.group_error_messages` |
| Incident summary, likely causes (hypotheses), post-incident report | `llm.py` + `prompts/` |
| Error timeline chart with spike markers | `app.py` (`timeline_chart`) |
| Report preview and download | `app.py` |
| Max 20 sampled lines; mask IPs / emails / tokens first | `core.select_ai_sample`, `core.mask_text` |
| Key from `st.secrets` or `.env`, never in code | `llm.get_secret` |
| All numbers from pandas, never the LLM | facts block + the report's "Key Facts" table |
| API errors, empty results, invalid AI output handled in the UI | `llm.call_groq`, `llm._json_step`, `app.py` |

### Spike detection

Per service (so a noisy service cannot hide a quiet one), over 15-minute windows with quiet windows counted as zero:

```
baseline  = median errors per window for that service
threshold = max(min_errors, multiplier × max(baseline, 1))      # defaults: 5 errors, 3×
spike     = errors_in_window ≥ threshold
```

Consecutive spiking windows of one service are merged into an **incident** (`INC-001`…). Incidents that overlap in
time are flagged (useful for cascades). Both thresholds are adjustable in the sidebar.
*Limitation:* if an outage covers more than half of the log, the median baseline rises and the spike can be missed;
lower the multiplier in that case.

### Grouping and sampling

Messages are masked first, then reduced to a template (digits → `<N>`, lowercase), so
`Payment gateway timeout … txn_id=TXN714852` and `…TXN102938` become one group with a count. Only errors inside incident
windows are grouped (all errors if there is no incident). At most **20** group lines are sent, picked round-robin across
services so one noisy service cannot crowd out the others. The UI shows the exact payload.

### Masking (before any API call)

Regex masking of emails, IPv4/IPv6 addresses, bearer/basic tokens, JWTs, common key formats (`sk_live_…`, `AKIA…`, `ghp_…`,
`xox…`), `api_key= / token= / secret= / password=` values and long mixed alphanumeric strings. The UI shows how many values
were masked (by type) and runs a **final re-scan of the payload** that must find 0 further values.
Regex masking is best effort: an unusual secret format could slip through, so do not upload real confidential logs.

## 3. AI workflow and prompts

Three Groq calls, each fed the same payload (pandas facts + ≤20 masked grouped lines):

1. **Incident summary** (`prompts/incident_summary.txt`) → JSON: headline, per incident *what / when / service / impact*, overall impact.
2. **Likely causes** (`prompts/likely_causes_v2.txt`) → JSON: hypotheses with evidence, how to verify, confidence. Shown everywhere as *hypotheses*.
3. **Post-incident report** (`prompts/post_incident_report.txt`) → Markdown in a fixed six-section template.

Safeguards: JSON mode, schema validation, one automatic retry on invalid output, invented incident IDs dropped, heading check on
the report with a deterministic fallback if the model breaks the template, and friendly messages for 401 / 429 / 404 / 5xx / timeout / network errors.
The final report's header and "Key Facts" table are built by code from pandas results, not by the model.

<details><summary><b>prompts/incident_summary.txt</b></summary>

```text
---SYSTEM---
You are an SRE assistant writing for an on-call engineer who has 30 seconds to read.

You are given:
1. FACTS: numbers already computed with pandas (counts, times, status codes, response times). Treat every number in FACTS as authoritative. Never recompute, estimate or invent numbers, times, service names or status codes.
2. SAMPLED ERROR MESSAGES: at most 20 grouped, representative ERROR lines. Tokens such as [MASKED_IP], [MASKED_EMAIL] and [MASKED_TOKEN] are intentional redactions; do not try to guess what they hid.

Reply with ONE JSON object and nothing else (no markdown fences, no commentary).

---USER---
Write the incident summary.

{{PAYLOAD}}

Return JSON with exactly this shape:
{
  "headline": "One sentence an on-call engineer can read first.",
  "incidents": [
    {
      "incident_id": "INC-001 (must exist in FACTS)",
      "what": "What failed, in plain words (max 2 sentences).",
      "when": "Start to end time, copied from FACTS.",
      "service": "Affected service, copied from FACTS.",
      "impact": "Impact using only numbers from FACTS (error count, error rate, status codes, response time)."
    }
  ],
  "overall_impact": "1-2 sentences on the combined impact, mentioning any incidents that overlap in time."
}

Rules:
- Include one entry per incident listed in FACTS, in the same order. Use only incident_ids from FACTS.
- If FACTS has no incidents, return "incidents": [] and use "overall_impact" to say that no spike was detected and describe the low-level errors you can see in the samples.
- Describe symptoms only. Do NOT state a root cause here; causes are handled separately.
- Do not invent any number, time, service or status code that is not in FACTS or the samples.
```
</details>

<details><summary><b>prompts/likely_causes_v1.txt</b> (baseline)</summary>

```text
---SYSTEM---
You are an SRE assistant helping an on-call engineer decide what to investigate first.

You are given:
1. FACTS: numbers already computed with pandas. Treat every number in FACTS as authoritative. Never recompute, estimate or invent numbers.
2. SAMPLED ERROR MESSAGES: at most 20 grouped, representative ERROR lines. Tokens such as [MASKED_IP], [MASKED_EMAIL] and [MASKED_TOKEN] are intentional redactions.

You cannot see the full log, the code, the infrastructure or any metrics, so everything you suggest is a HYPOTHESIS to check, never a confirmed fact.

Reply with ONE JSON object and nothing else (no markdown fences, no commentary).

---USER---
Suggest likely causes to investigate.

{{PAYLOAD}}

Return JSON with exactly this shape:
{
  "hypotheses": [
    {
      "incident_id": "INC-001 (must exist in FACTS), or GENERAL if there are no incidents",
      "hypothesis": "A possible cause, phrased as a hypothesis.",
      "evidence": "What in the data points to it.",
      "how_to_verify": "A concrete check the engineer can run.",
      "confidence": "low | medium | high"
    }
  ]
}

Rules:
- Give 1 to 3 hypotheses per incident, most likely first.
- Phrase every cause as a hypothesis ("may be", "possibly"), never as a fact.
```
</details>

<details><summary><b>prompts/likely_causes_v2.txt</b> (final: v1 plus one grounding rule)</summary>

```text
---SYSTEM---
You are an SRE assistant helping an on-call engineer decide what to investigate first.

You are given:
1. FACTS: numbers already computed with pandas. Treat every number in FACTS as authoritative. Never recompute, estimate or invent numbers.
2. SAMPLED ERROR MESSAGES: at most 20 grouped, representative ERROR lines. Tokens such as [MASKED_IP], [MASKED_EMAIL] and [MASKED_TOKEN] are intentional redactions.

You cannot see the full log, the code, the infrastructure or any metrics, so everything you suggest is a HYPOTHESIS to check, never a confirmed fact.

Reply with ONE JSON object and nothing else (no markdown fences, no commentary).

---USER---
Suggest likely causes to investigate.

{{PAYLOAD}}

Return JSON with exactly this shape:
{
  "hypotheses": [
    {
      "incident_id": "INC-001 (must exist in FACTS), or GENERAL if there are no incidents",
      "hypothesis": "A possible cause, phrased as a hypothesis.",
      "evidence": "What in the data points to it.",
      "how_to_verify": "A concrete check the engineer can run.",
      "confidence": "low | medium | high"
    }
  ]
}

Rules:
- Give 1 to 3 hypotheses per incident, most likely first.
- Phrase every cause as a hypothesis ("may be", "possibly"), never as a fact.
- GROUNDING RULE (the only change from v1): every hypothesis must be grounded in the input. The "evidence" field must quote or name a specific error message, service, status code or number that appears in FACTS or in the sampled lines. If the input does not support a cause, do not suggest it; if there is too little to go on, return one hypothesis whose text says "Insufficient evidence in the sampled data" and set its confidence to "low".
```
</details>

<details><summary><b>prompts/post_incident_report.txt</b></summary>

```text
---SYSTEM---
You are an SRE writing the narrative sections of a post-incident report in a FIXED Markdown template.

You are given FACTS (computed with pandas; authoritative; never recompute or invent numbers, times, services or status codes), up to 20 grouped and masked sample ERROR lines, and the incident summary and hypotheses already produced earlier.

Causes are HYPOTHESES, not facts. Never present a cause as confirmed.

Reply with Markdown only: no code fences, no title line, no text before the first heading.

---USER---
Write the report sections.

{{PAYLOAD}}

INCIDENT SUMMARY (JSON from the previous step):
{{SUMMARY}}

HYPOTHESES (JSON from the previous step):
{{CAUSES}}

Use EXACTLY these six headings, in this order, with this exact wording:

## 1. Executive Summary
(2-3 sentences: what happened, which services, how bad.)

## 2. Timeline
(A bullet list in time order. Every time must come from FACTS. If there are no incidents, say so in one bullet.)

## 3. Impact
(Bullets with error counts, error rate, status codes and response times, all from FACTS.)

## 4. Likely Causes (Hypotheses - Unverified)
(A bullet per hypothesis. Start each bullet with "Hypothesis:" and mention the incident id and confidence.)

## 5. Recommended Next Steps
(3-6 numbered, concrete actions for the on-call engineer, based on the hypotheses' "how_to_verify" checks.)

## 6. Open Questions
(2-4 bullets on what cannot be known from sampled logs alone.)

Do not add other headings. Do not state any cause as certain.
```
</details>

## 4. Test results

`pytest` runs **37 offline test cases (32 test inputs, IDs T01-T32)** covering validation, masking, spike detection,
grouping, the 20-line cap, LLM parsing/retry/fallback, API error handling and the Streamlit UI. Groq is replaced by a
scripted stand-in, so these test the application code, not the model. Latest run: **all passed**. The full pass/fail table
is in [`test-log.md`](test-log.md); the two required edge cases are **T07** (log with no errors) and **T08** (message
containing a fake API key, also T29 end-to-end). Re-run with `WRITE_TEST_LOG=1 pytest`.

I also broke the masking and the spike detection on purpose to confirm the tests go red (5 and 11 failures respectively), then restored them.

## 5. Improvement and re-test

**One prompt change:** `likely_causes_v1` → `likely_causes_v2` adds a single "grounding rule" bullet (evidence must cite a specific
message, service, status code or number from the input; otherwise say "insufficient evidence"). Test T24 proves nothing else changed.

**Result:** run `python tests/live_eval.py` with your Groq key. It sends the same masked inputs through both prompts, scores the
hypotheses with objective checks (grounded, hedged, no leak, no invented numbers) and writes the table and an honest verdict into
`test-log.md` section 2. *Not yet run at the time of writing; paste the verdict here after you run it:*

> `<RESULT: helped / did not help / no meaningful difference. Numbers from test-log.md>`

## 6. Responsible AI checks

- **Causes are hypotheses, not facts:** the prompts require hedged wording, the UI and report label them "Hypotheses - Unverified", and each comes with a way to verify it.
- **Masking is visible:** the UI reports how many values were masked, by type, plus the final-scan count.
- **Minimal data to the model:** ≤20 grouped lines + aggregate facts; never the full CSV. The exact payload is shown in the app.
- **Numbers are computed by pandas;** the model is told to treat them as authoritative and the report's facts table is built by code.
- **No real personal or confidential data:** the sample is synthetic and the app warns users not to upload real logs.
- **No secrets in the repo:** key read from `st.secrets` / `.env`; both are git-ignored; only `.env.example` and `secrets.toml.example` are committed.

## 7. Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then put your GROQ_API_KEY in .env
streamlit run app.py
```
Tick **"Use the bundled sample"** to run end to end on `data/server_logs.csv`. Without a key everything except the AI report works.

## 8. Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub (`.env` and `.streamlit/secrets.toml` are git-ignored).
2. On share.streamlit.io choose **New app**, pick the repo, branch `main`, main file `app.py`.
3. **Advanced settings → Secrets**: `GROQ_API_KEY = "your key"` (optional: `GROQ_MODEL = "…"`).
4. Deploy, tick the sample box, click **Generate AI incident report**, then paste the URL at the top of this README.

## 9. Project structure

```
app.py                  Streamlit UI
core.py                 validation, masking, spike detection, grouping, sampling (no LLM)
llm.py                  Groq client, prompts loader, validation, report assembly
prompts/                all prompts (v1 and v2 of the causes prompt)
data/server_logs.csv    synthetic sample (418 rows);  data/test_inputs/ edge-case files
scripts/generate_data.py  reproducible data generator
tests/                  pytest suite + live_eval.py (A/B of the prompt change)
test-log.md             test results         SUBMISSION_CHECKLIST.md  what is left to do
requirements.txt  .env.example  .streamlit/secrets.toml.example  .gitignore
```

## 10. Known limitations

- Regex masking can miss unusual secret formats; it is a safeguard, not a guarantee.
- The AI sees at most 20 lines, so it can miss rarer error types. That is the assignment's privacy trade-off.
- Spike detection is statistical (median-based), so very long outages or very small logs need threshold tuning.
- The default model name can change on Groq's side (the earlier default, `llama-3.3-70b-versatile`, was scheduled for shutdown on 2026-08-16). Check the current list at https://console.groq.com/docs/models and set `GROQ_MODEL` if needed.
