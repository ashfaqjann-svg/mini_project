"""Groq LLM layer: prompts, API call, error handling, output validation, report assembly.

The LLM is only used for writing (summary, hypotheses, report narrative). It receives the
pandas-computed facts plus at most 20 masked, grouped error lines (see core.Analysis).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
# llama-3.3-70b-versatile was scheduled for shutdown on 2026-08-16 (Groq deprecations page);
# openai/gpt-oss-120b is Groq's recommended replacement. Override with GROQ_MODEL.
DEFAULT_MODEL = "openai/gpt-oss-120b"
PROMPT_VERSIONS = ("v2", "v1")
REPORT_HEADINGS = [
    "## 1. Executive Summary",
    "## 2. Timeline",
    "## 3. Impact",
    "## 4. Likely Causes (Hypotheses - Unverified)",
    "## 5. Recommended Next Steps",
    "## 6. Open Questions",
]


class LLMError(Exception):
    """API-level problem (key, rate limit, network...). Message is safe to show in the UI."""


class InvalidAIOutput(Exception):
    """The model answered, but not in the shape we asked for."""


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def get_secret(name: str) -> str | None:
    """Read from st.secrets first, then environment / .env. Never hard-coded."""
    try:
        import streamlit as st

        value = st.secrets.get(name)  # raises if no secrets file exists
        if value:
            return str(value)
    except Exception:
        pass
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    return os.getenv(name) or None


def get_api_key() -> str | None:
    return get_secret("GROQ_API_KEY")


def get_default_model() -> str:
    return get_secret("GROQ_MODEL") or DEFAULT_MODEL


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
def load_prompt(name: str) -> tuple[str, str]:
    """Return (system, user_template) from prompts/<name>.txt."""
    text = (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
    try:
        system_part, user_part = text.split("---USER---", 1)
    except ValueError:
        raise ValueError(f"prompts/{name}.txt must contain a ---USER--- marker") from None
    return system_part.replace("---SYSTEM---", "", 1).strip(), user_part.strip()


def render(template: str, **tokens: str) -> str:
    out = template
    for key, value in tokens.items():
        out = out.replace("{{" + key.upper() + "}}", value)
    return out


# --------------------------------------------------------------------------- #
# Groq call
# --------------------------------------------------------------------------- #
def call_groq(
    system: str,
    user: str,
    *,
    model: str,
    api_key: str,
    json_mode: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 2500,
) -> str:
    """One chat completion through the Groq API. Raises LLMError with a friendly message."""
    import groq

    if not api_key:
        raise LLMError("No GROQ_API_KEY found. Add it to .streamlit/secrets.toml, the app's Secrets, or .env.")

    client = groq.Groq(api_key=api_key, timeout=60.0, max_retries=1)
    kwargs: dict = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if "gpt-oss" in model:
        kwargs["reasoning_effort"] = "low"  # keep reasoning tokens small
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    def _once(kw):
        return client.chat.completions.create(**kw)

    try:
        try:
            resp = _once(kwargs)
        except groq.BadRequestError:
            if not json_mode:
                raise
            kwargs.pop("response_format")  # model may not support JSON mode; we validate anyway
            resp = _once(kwargs)
    except groq.AuthenticationError:
        raise LLMError("Groq rejected the API key (401). Check GROQ_API_KEY.") from None
    except groq.RateLimitError:
        raise LLMError("Groq rate limit reached (429). Wait a minute and try again.") from None
    except groq.NotFoundError:
        raise LLMError(f"Model '{model}' was not found on Groq. Change the model name in the sidebar.") from None
    except groq.APITimeoutError:
        raise LLMError("The request to Groq timed out. Please try again.") from None
    except groq.APIConnectionError:
        raise LLMError("Could not reach Groq (network error). Check your connection and try again.") from None
    except groq.APIStatusError as exc:
        raise LLMError(f"Groq returned an error (HTTP {exc.status_code}). Please try again.") from None
    except groq.GroqError as exc:
        raise LLMError(f"Groq client error: {exc.__class__.__name__}.") from None

    content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    if not content:
        raise InvalidAIOutput("The model returned an empty response.")
    return content


Caller = Callable[..., str]


# --------------------------------------------------------------------------- #
# Parsing + validation
# --------------------------------------------------------------------------- #
def extract_json(text: str) -> dict:
    """Parse a JSON object, tolerating ```json fences or leading/trailing chatter."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise InvalidAIOutput("The model did not return JSON.") from None
        try:
            obj = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            raise InvalidAIOutput("The model returned malformed JSON.") from None
    if not isinstance(obj, dict):
        raise InvalidAIOutput("The model returned JSON, but not a JSON object.")
    return obj


def _text(value, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidAIOutput(f"Field '{field_name}' is missing or empty.")
    return value.strip()


def validate_summary(obj: dict, incident_ids: list[str]) -> dict:
    out = {
        "headline": _text(obj.get("headline"), "headline"),
        "overall_impact": _text(obj.get("overall_impact"), "overall_impact"),
        "incidents": [],
    }
    items = obj.get("incidents")
    if not isinstance(items, list):
        raise InvalidAIOutput("Field 'incidents' must be a list.")
    for item in items:
        if not isinstance(item, dict):
            raise InvalidAIOutput("Each incident must be an object.")
        entry = {k: _text(item.get(k), k) for k in ("incident_id", "what", "when", "service", "impact")}
        if entry["incident_id"] in incident_ids:  # silently drop invented incident ids
            out["incidents"].append(entry)
    return out


def validate_causes(obj: dict, incident_ids: list[str]) -> list[dict]:
    items = obj.get("hypotheses")
    if not isinstance(items, list):
        raise InvalidAIOutput("Field 'hypotheses' must be a list.")
    allowed = set(incident_ids) | {"GENERAL"}
    out = []
    for item in items[:12]:
        if not isinstance(item, dict):
            raise InvalidAIOutput("Each hypothesis must be an object.")
        entry = {k: _text(item.get(k), k) for k in ("incident_id", "hypothesis", "evidence", "how_to_verify")}
        conf = str(item.get("confidence", "")).strip().lower()
        entry["confidence"] = conf if conf in {"low", "medium", "high"} else "low"
        if entry["incident_id"] in allowed:
            out.append(entry)
    return out


def validate_report_sections(text: str) -> str:
    """Return the markdown from the first required heading on, or raise."""
    cleaned = re.sub(r"^```(?:markdown|md)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    positions = []
    for heading in REPORT_HEADINGS:
        idx = cleaned.find(heading)
        if idx == -1:
            raise InvalidAIOutput(f"The report is missing the required heading: {heading}")
        positions.append(idx)
    if positions != sorted(positions):
        raise InvalidAIOutput("The report headings are not in the required order.")
    return cleaned[positions[0] :].strip()


# --------------------------------------------------------------------------- #
# Generation steps (each retries once on invalid output)
# --------------------------------------------------------------------------- #
def _json_step(prompt_name, payload, extras, *, validator, model, api_key, caller: Caller):
    caller = caller or call_groq
    system, user_tpl = load_prompt(prompt_name)
    user = render(user_tpl, payload=payload, **extras)
    last_err = None
    for attempt in range(2):
        prompt = user
        if attempt:
            prompt += (
                f"\n\nYour previous reply was rejected ({last_err}). "
                "Reply again with ONLY the JSON object in the exact shape requested."
            )
        raw = caller(system, prompt, model=model, api_key=api_key, json_mode=True)
        try:
            return validator(extract_json(raw))
        except InvalidAIOutput as exc:
            last_err = str(exc)
    raise InvalidAIOutput(last_err or "invalid output")


def generate_summary(payload: str, incident_ids, *, model, api_key, caller: Caller | None = None) -> dict:
    return _json_step(
        "incident_summary", payload, {},
        validator=lambda o: validate_summary(o, list(incident_ids)),
        model=model, api_key=api_key, caller=caller,
    )


def generate_causes(payload: str, incident_ids, *, version="v2", model, api_key, caller: Caller | None = None) -> list[dict]:
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown prompt version: {version}")
    return _json_step(
        f"likely_causes_{version}", payload, {},
        validator=lambda o: validate_causes(o, list(incident_ids)),
        model=model, api_key=api_key, caller=caller,
    )


def generate_report_sections(payload: str, summary, causes, *, model, api_key, caller: Caller | None = None) -> str:
    caller = caller or call_groq
    system, user_tpl = load_prompt("post_incident_report")
    user = render(
        user_tpl,
        payload=payload,
        summary=json.dumps(summary, indent=2) if summary else "(not available)",
        causes=json.dumps(causes, indent=2) if causes is not None else "(not available)",
    )
    last_err = None
    for attempt in range(2):
        prompt = user
        if attempt:
            prompt += f"\n\nYour previous reply was rejected ({last_err}). Use EXACTLY the six required headings."
        raw = caller(system, prompt, model=model, api_key=api_key, json_mode=False, max_tokens=3000)
        try:
            return validate_report_sections(raw)
        except InvalidAIOutput as exc:
            last_err = str(exc)
    raise InvalidAIOutput(last_err or "invalid output")


# --------------------------------------------------------------------------- #
# Report assembly (fixed template; facts come from pandas, not the model)
# --------------------------------------------------------------------------- #
def _md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def facts_table(facts: dict) -> str:
    incidents = facts.get("incidents", [])
    if not incidents:
        return "_No error spikes were detected in this log._"
    rows = [
        [
            i["incident_id"], i["service"], i["start"], i["end"], i["error_count"],
            f'{i["error_rate_pct_of_service_rows"]}%',
            ", ".join(f"{k}×{v}" for k, v in i["top_status_codes"].items()) or "-",
            i["avg_error_response_ms"] if i["avg_error_response_ms"] is not None else "-",
        ]
        for i in incidents
    ]
    return _md_table(
        ["Incident", "Service", "Start", "End", "Errors", "Error rate", "Top status codes", "Avg resp (ms)"], rows
    )


def fallback_sections(summary: dict | None, causes: list[dict] | None, facts: dict) -> str:
    """Deterministic version of the six sections, used if the model breaks the template."""
    inc = facts.get("incidents", [])
    s = summary or {}
    timeline = "\n".join(f"- {i['start']} to {i['end']}: {i['service']} error spike ({i['incident_id']})" for i in inc) \
        or "- No error spike detected."
    impact = "\n".join(
        f"- {i['incident_id']} ({i['service']}): {i['error_count']} errors, {i['error_rate_pct_of_service_rows']}% of that "
        f"service's log rows in the spike, status codes {i['top_status_codes']}" for i in inc
    ) or "- No spike-level impact detected."
    cause_lines = "\n".join(
        f"- Hypothesis ({c['incident_id']}, {c['confidence']} confidence): {c['hypothesis']} "
        f"Evidence: {c['evidence']} Verify: {c['how_to_verify']}" for c in (causes or [])
    ) or "- No hypotheses were generated."
    steps = "\n".join(f"{n}. {c['how_to_verify']}" for n, c in enumerate(causes or [], start=1)) \
        or "1. Review the error timeline and the sampled messages above."
    exec_text = (s.get("headline", "") + " " + s.get("overall_impact", "")).strip() or "See the key facts above."
    return "\n\n".join([
        "## 1. Executive Summary\n" + exec_text,
        "## 2. Timeline\n" + timeline,
        "## 3. Impact\n" + impact,
        "## 4. Likely Causes (Hypotheses - Unverified)\n" + cause_lines,
        "## 5. Recommended Next Steps\n" + steps,
        "## 6. Open Questions\n- Sampled, masked logs cannot show root cause; confirm each hypothesis with metrics, traces and deploy history.\n"
        "- Were there any deploys or config changes near the start times above?",
    ])


def assemble_report(facts: dict, sections_md: str, *, model: str, prompt_version: str, note: str = "") -> str:
    masked = facts.get("values_masked_before_ai", {})
    masked_total = sum(masked.values())
    masked_detail = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in masked.items()) or "none found"
    window = facts["log_window"]
    header = [
        "# Post-Incident Report",
        "",
        f"- **Generated:** {datetime.now():%Y-%m-%d %H:%M}",
        f"- **Log window:** {window['from']} to {window['to']} "
        f"({facts['total_log_rows']} rows, {facts['total_error_rows']} ERROR rows)",
        f"- **Model:** `{model}` (causes prompt {prompt_version})",
        f"- **Values masked before AI call:** {masked_total} ({masked_detail})",
        "",
        "## Key Facts (computed with pandas, not by the AI)",
        "",
        facts_table(facts),
        "",
        "> **Note:** the narrative below is AI-written from a masked sample of at most 20 grouped error lines. "
        "Causes are hypotheses to investigate, not confirmed facts."
        + (f" {note}" if note else ""),
        "",
    ]
    return "\n".join(header) + "\n" + sections_md.strip() + "\n"


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
@dataclass
class ReportBundle:
    summary: dict | None = None
    causes: list[dict] | None = None
    report_md: str = ""
    used_fallback_report: bool = False
    notes: list[str] = field(default_factory=list)


def generate_incident_report(
    facts: dict,
    payload: str,
    *,
    api_key: str,
    model: str,
    prompt_version: str = "v2",
    caller: Caller | None = None,
    on_step: Callable[[str], None] | None = None,
) -> ReportBundle:
    """Run summary -> hypotheses -> report. API-level errors (LLMError) abort immediately;
    a step that returns invalid output is noted and the report falls back gracefully."""
    step = on_step or (lambda _msg: None)
    ids = [i["incident_id"] for i in facts.get("incidents", [])]
    bundle = ReportBundle()

    step("Writing incident summary...")
    try:
        bundle.summary = generate_summary(payload, ids, model=model, api_key=api_key, caller=caller)
    except InvalidAIOutput as exc:
        bundle.notes.append(f"Incident summary unavailable: invalid AI output ({exc}).")

    step("Suggesting likely causes (hypotheses)...")
    try:
        bundle.causes = generate_causes(payload, ids, version=prompt_version, model=model, api_key=api_key, caller=caller)
    except InvalidAIOutput as exc:
        bundle.notes.append(f"Likely causes unavailable: invalid AI output ({exc}).")

    step("Writing the post-incident report...")
    try:
        sections = generate_report_sections(
            payload, bundle.summary, bundle.causes, model=model, api_key=api_key, caller=caller
        )
    except InvalidAIOutput as exc:
        bundle.used_fallback_report = True
        bundle.notes.append(f"The AI report did not follow the template ({exc}); a standard version was built from the other results.")
        sections = fallback_sections(bundle.summary, bundle.causes, facts)

    bundle.report_md = assemble_report(
        facts, sections, model=model, prompt_version=prompt_version,
        note="(Fallback layout used.)" if bundle.used_fallback_report else "",
    )
    return bundle
