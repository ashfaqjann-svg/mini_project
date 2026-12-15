# Test log

## 1. Automated tests (offline)

<!-- AUTO:START -->
Run: 2026-12-09 15:29. **32 / 32 passed.**

| ID | Input | Expected | Result |
|---|---|---|---|
| T01 | data/server_logs.csv (418 rows) | loads with all 6 columns, >= 300 rows, no warnings | PASS |
| T02 | CSV without the response_ms column | clear error naming response_ms | PASS |
| T03 | CSV with a header but zero rows | clear 'no log rows' error | PASS |
| T04 | Unrelated CSV (columns name, age) | error listing the missing required columns and the columns found | PASS |
| T05 | Completely empty upload (0 bytes) | clear 'file is empty' error, no crash | PASS |
| T06 | 30 rows, 5 with timestamp 'not-a-date' | 5 rows dropped, 25 kept, warning shown | PASS |
| T07 | EDGE CASE: healthy log, zero ERROR rows | no incidents, no AI sample lines, has_errors False | PASS |
| T08 | EDGE CASE: ERROR message with api_key=sk_live_FAKE..., an email and an IP | all three masked, none in the AI payload | PASS |
| T09 | Strings with emails, IPv4/IPv6, Bearer token, JWT, password=, AWS key | each masked and counted; plain prose untouched | PASS |
| T10 | Whole sample CSV through the pipeline | payload has no emails, IPs, bearer/api-key/password values, no INFO/WARN text | PASS |
| T11 | Sample CSV with 3 planted incidents | incidents for payments (10:15), orders (10:15) and auth (11:00); none for search/notifications | PASS |
| T12 | Sample CSV | window grid sums to the ERROR row count; incident counts match a manual filter | PASS |
| T13 | 24 evenly spread search errors (one per ~7 min) | errors exist but zero incidents | PASS |
| T14 | Sample CSV, spike settings changed in the sidebar | min_errors=100 gives no spikes; min_errors=1 at 1.5x gives at least as many incidents as the default | PASS |
| T15 | Payments incident, 56 errors with varying txn ids/hosts | grouped into <= 4 patterns whose counts add up to 56 | PASS |
| T16 | 100 distinct error messages in one spike | exactly 20 sampled lines, never more | PASS |
| T17 | Sample CSV, 3 services in incidents | every incident service appears in the sampled lines | PASS |
| T18 | Levels written 'error' / ' Warning ' / 'INFO' | treated as ERROR / WARN / INFO, no warning | PASS |
| T19 | Scripted valid JSON + valid report (summary also invents INC-099) | full report built, invented incident/hypothesis dropped, confidence normalised | PASS |
| T20 | Model wraps JSON in ```json fences and adds chatter | parsed successfully | PASS |
| T21 | Model returns 'not json' twice for the summary | one retry, summary unavailable with a note, report still produced | PASS |
| T22 | Model fails once (missing field) then answers correctly | retry succeeds, no notes | PASS |
| T23 | Model report missing required headings (twice) | fallback with all six fixed headings, note + flag set | PASS |
| T24 | prompts/likely_causes_v1.txt vs v2 | v2 = v1 plus exactly ONE added bullet (the grounding rule) | PASS |
| T25 | Groq raises 401 / 429 / 404 / 500 / timeout / connection error | LLMError with a readable message (no stack trace text) | PASS (6/6 cases) |
| T26 | No API key supplied | LLMError telling the user where to set GROQ_API_KEY | PASS |
| T27 | Groq returns an empty message | InvalidAIOutput (handled by the retry/note logic), not a crash | PASS |
| T28 | Sample CSV (contains emails, IPs, bearer token, api_key, password) through all 3 AI calls | no raw secret in ANY prompt; <= 20 sample lines; no full log | PASS |
| T29 | EDGE CASE end-to-end: log whose message contains a fake API key | key absent from all prompts, placeholder present | PASS |
| T30 | App started, bundled sample ticked, no GROQ_API_KEY | no exception, 3 incidents shown, clear 'key missing' warning, AI button disabled | PASS |
| T31 | Sample ticked + key set + scripted model, click Generate | report, hypotheses label and download button rendered, no exception | PASS |
| T32 | Key set but Groq raises a rate-limit error | st.error with a friendly message, no exception | PASS |
<!-- AUTO:END -->

How to read this: each row is one test input and what the app must do with it. "Input" is the
log or message fed to the code, "Expected" is the behaviour asserted. Rows T07 and T08 are the two
edge cases required by the assignment (a log with no errors, and a message containing a fake API key).
The LLM is replaced by a scripted stand-in in these tests, so they check our code (parsing, masking,
spike detection, validation, error handling), not the quality of Groq's answers.

## 2. Prompt change and re-test (live Groq model)

One prompt change only: `prompts/likely_causes_v1.txt` -> `prompts/likely_causes_v2.txt`
(v2 adds a single "grounding rule" bullet; nothing else differs. Test T24 checks that).

<!-- LIVE:START -->
**Not run yet.** This needs a real `GROQ_API_KEY`. Run `python tests/live_eval.py` and the results
table will be written here. Do not fill this section in by hand.
<!-- LIVE:END -->

## 3. Honest notes

- The automated suite never calls Groq. Quality of the AI text is only measured in section 2.
