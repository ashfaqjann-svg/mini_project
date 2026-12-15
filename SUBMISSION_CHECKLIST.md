# Before you submit

The code, data, prompts, tests and README are done. These four things need **you** (they need your accounts or API key):

1. **Run the live prompt experiment** (needs your Groq key):
   `python tests/live_eval.py --runs 3`. It fills `test-log.md` section 2 automatically. Copy the verdict line into
   README section 5. Report it honestly even if v2 did not help.
2. **Create a Groq key** at https://console.groq.com and put it in `.env` locally (never commit it).
3. **Push to GitHub with a real commit history.** Suggested sequence (commit as you go, don't squash):
   ```bash
   git init -b main
   git add .gitignore requirements.txt .env.example .streamlit/secrets.toml.example && git commit -m "Project scaffold, dependencies and secret handling"
   git add scripts data && git commit -m "Add synthetic log generator, sample CSV and edge-case inputs"
   git add core.py && git commit -m "Add validation, regex masking, 15-min error counts, spike detection and grouping"
   git add prompts llm.py && git commit -m "Add Groq layer, prompts v1/v2, output validation and report template"
   git add app.py && git commit -m "Add Streamlit UI: upload, timeline with spike markers, report preview and download"
   git add tests test-log.md && git commit -m "Add pytest suite (32 inputs) and test log"
   git add README.md SUBMISSION_CHECKLIST.md && git commit -m "Write README"
   # after step 1:  git add test-log.md README.md && git commit -m "Record live prompt A/B result"
   ```
4. **Deploy on Streamlit Community Cloud** (README section 8), add `GROQ_API_KEY` under Secrets, confirm it runs on the
   sample CSV, then paste the live URL into the README.

Quick check that no secret is committed: `git grep -n "gsk_"` should print nothing.
