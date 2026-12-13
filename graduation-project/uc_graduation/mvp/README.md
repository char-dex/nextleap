# Home Care Planner (AI-native MVP)

An AI agent that helps a household know what their home genuinely needs next. The customer describes their home, who lives there, their appliances, the last service they booked and any upcoming life event (moving, tenant change, guests, a new baby, or a parent's home in another city). The planner returns a 90-day plan: what to do now, what can wait, what is **not needed yet**, and what they can do themselves, with the reason for each. A chat tab triages any problem at home.

It never books, messages Urban Company or professionals, acts on any account, or scrapes Urban Company. It works only from what the customer types plus general public maintenance guidance.

## Agent tools

| Tool | What it does |
| --- | --- |
| `triage_issue` | Classifies a described problem: category, urgency, whether a pro is needed, safe DIY first steps |
| `check_due_status` | When a maintenance service is next due for this home, or that it is not needed yet |
| `get_service_interval` | General interval, reason and DIY tip for a service |
| `get_seasonal_calendar` | Summer, monsoon and festival-cleaning months for the city |
| `life_event_checklist` | Ordered checklist for moving in or out, tenant change, guests, new baby |
| `find_service_category` | Which category to look under (Urban Company or a trusted provider) |
| `create_reminder` | A Google Calendar link the customer adds themselves |

With an LLM key set (Groq Llama 3.3 70B by default, or Claude), the model chooses the tools per question (tool use). Without it, the same tools run on a fixed rule-based router, so the app always works.

## Guardrails against over-nudging

1. Nudge budget: at most 3 items in the next 6 weeks; the rest are moved back and logged.
2. A service booked recently is never re-recommended inside its interval.
3. Personal care (salon) is never pushed as home maintenance.
4. Unknown history goes to "Check first, do not book on a guess", not to "book now".
5. "Not needed yet" items are always shown. No prices, discounts or urgency language.

## Logging for success metrics

The "Agent trace and metrics" tab logs every tool call (mode, tool, input, latency, ok), every guardrail event, plan counts by bucket and category, item feedback (useful, already done, not for me) and reminders added. Download the JSONL to compute tool-choice accuracy against a labelled question set, not-needed-yet rate, useful rate and reminder rate.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub and press **Create app**, then **Deploy a public app from GitHub**.
2. Repository: this repo. Branch: the one holding this folder. Main file path: `uc_graduation/mvp/app.py`.
3. Under **Advanced settings, Secrets**, paste the block from `.streamlit/secrets.toml.example` with your real `GROQ_API_KEY` (or set `MODEL_PROVIDER = "anthropic"` and `ANTHROPIC_API_KEY`). Without a key the rule engine runs.
4. Press **Deploy**. The URL looks like `https://<name>.streamlit.app`.

Run locally: `pip install -r requirements.txt && streamlit run app.py`.
