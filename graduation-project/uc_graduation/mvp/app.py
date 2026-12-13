"""Home Care Planner: Streamlit MVP.

Run locally:  streamlit run app.py
AI mode reads MODEL_PROVIDER, MODEL_NAME, GROQ_API_KEY (or ANTHROPIC_API_KEY) etc. from Streamlit secrets.
Without a key the app runs on the same tools with a rule-based router.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import date

import streamlit as st

import planner_core as pc

st.set_page_config(page_title="Home Care Planner", page_icon="🏠", layout="wide")

# ---------------------------------------------------------------- setup
def secret(name: str, default: str | None = None):
    try:
        return st.secrets[name]
    except Exception:  # noqa: BLE001
        return os.environ.get(name, default)


# Provider: "groq" (default when GROQ_API_KEY is set) or "anthropic". All settings come from Streamlit secrets.
PROVIDER = str(secret("MODEL_PROVIDER", "groq" if secret("GROQ_API_KEY") else "anthropic")).lower()
MODEL = secret("MODEL_NAME", "qwen/qwen3.8-27b" if PROVIDER == "groq" else "claude-sonnet-5-5")
TEMPERATURE = float(secret("MODEL_TEMPERATURE", 0.2))
MAX_TOKENS = int(secret("MAX_TOKENS", 2000))
TIMEOUT = float(secret("MODEL_TIMEOUT_SECONDS", 60))
client = None
try:
    if PROVIDER == "groq" and secret("GROQ_API_KEY"):
        from groq import Groq
        client = Groq(api_key=secret("GROQ_API_KEY"), timeout=TIMEOUT)
    elif PROVIDER == "anthropic" and secret("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic(api_key=secret("ANTHROPIC_API_KEY"), timeout=TIMEOUT)
except Exception:  # noqa: BLE001
    client = None
AI_NAME = {"groq": f"{MODEL} on Groq", "anthropic": f"Claude ({MODEL})"}.get(PROVIDER, MODEL)


def clean(text: str | None) -> str:
    """Strip reasoning blocks some models (e.g. Qwen) emit before the answer."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    if "<think>" in t:  # unclosed block: keep only what follows it, if anything
        t = t.split("</think>")[-1] if "</think>" in t else ""
    return t.strip()


def err_text(e: Exception) -> str:
    """Readable error incl. HTTP status and body from the provider SDK."""
    status = getattr(e, "status_code", None)
    body = ""
    resp = getattr(e, "response", None)
    if resp is not None:
        try:
            body = resp.text
        except Exception:  # noqa: BLE001
            body = ""
    return f"{type(e).__name__}" + (f" HTTP {status}" if status else "") + f": {(body or str(e))[:400]}"


ss = st.session_state
if "log" not in ss:
    ss.log = pc.Log(uuid.uuid4().hex[:8])
    ss.plan = None
    ss.profile = None
    ss.chat = []  # display history
    ss.api_msgs = []  # Claude history
    ss.ai_summary = None
    ss.feedback = {}
log: pc.Log = ss.log
TODAY = date.today()

st.markdown("""
<style>
h1,h2,h3 {letter-spacing:-.01em}
div[data-testid="stMetricValue"] {font-size:2.1rem}
.why {color:#6b645c;font-size:.92rem}
.tag {display:inline-block;font-size:.75rem;padding:0 .5rem;border:1px solid currentColor;border-radius:99px;margin-left:.3rem}
</style>""", unsafe_allow_html=True)

st.title("Home Care Planner")
st.write("Tell it about your home and the last service you booked. It shows what is genuinely due in the next 90 days, "
         "what can wait, and what you can do yourself, with the reason for each. It never books or contacts anyone.")
st.caption((f"AI on: {AI_NAME} chooses which tool to use for each question." if client else
            "Running on the built-in rule engine (no AI key configured). Same tools, fixed routing.")
           + "  Independent course prototype, not affiliated with Urban Company.")

# ---------------------------------------------------------------- inputs
SAMPLE = dict(city="Delhi NCR", whose="mine", home="apt", size="3 BHK", acs=2,
              household={"kids": True, "wfh": True},
              appliances={"ro": True, "chimney": True, "geyser": True, "wm": True, "sofa": True},
              anchor_svc="deep", anchor_month=date(TODAY.year if TODAY.month > 2 else TODAY.year - 1, (TODAY.month - 3) % 12 + 1, 1),
              last={"ac": "270", "ro": "135", "chimney": "450", "pest": "135", "bath": "60", "elec": "450", "wm": "270"}, event="guests")

for _k, _v in {"in_size": "2 BHK", "in_acs": 2, "in_anchor_month": date(TODAY.year, TODAY.month, 1),
               **{f"ap_{k}": k in ("ro", "geyser", "wm") for k in pc.APPLIANCES}}.items():
    ss.setdefault(_k, _v)

def _load_sample():
    for k, v in SAMPLE.items():
        ss[f"in_{k}"] = v
    for k in pc.HOUSEHOLD:
        ss[f"hh_{k}"] = SAMPLE["household"].get(k, False)
    for k in pc.APPLIANCES:
        ss[f"ap_{k}"] = SAMPLE["appliances"].get(k, False)
    for s in pc.SERVICES:
        ss[f"last_{s.id}"] = SAMPLE["last"].get(s.id, "")


# ?demo=1 opens straight onto a filled sample plan (handy for reviewers and screenshots)
demo_now = st.query_params.get("demo") == "1" and not ss.get("demo_done")
if demo_now:
    ss.demo_done = True
    _load_sample()

with st.sidebar:
    st.header("Your home")
    st.caption("No names, phone numbers or addresses needed.")
    if st.button("Fill a sample home", width="stretch"):
        for k, v in SAMPLE.items():
            ss[f"in_{k}"] = v
        for k in pc.HOUSEHOLD:
            ss[f"hh_{k}"] = SAMPLE["household"].get(k, False)
        for k in pc.APPLIANCES:
            ss[f"ap_{k}"] = SAMPLE["appliances"].get(k, False)
        for s in pc.SERVICES:
            ss[f"last_{s.id}"] = SAMPLE["last"].get(s.id, "")
    whose = st.radio("Whose home is this?", ["mine", "parents"], key="in_whose", horizontal=True,
                     format_func=lambda x: "My home" if x == "mine" else "Parents' home (another city)")
    city = st.selectbox("City", list(pc.CITIES), key="in_city")
    c1, c2 = st.columns(2)
    home = c1.selectbox("Home type", ["apt", "apt_top", "house"], key="in_home",
                        format_func={"apt": "Apartment", "apt_top": "Apartment, top floor", "house": "Independent house"}.get)
    size = c2.selectbox("Size", ["1 BHK", "2 BHK", "3 BHK", "4+ BHK"], key="in_size")
    acs = st.select_slider("Number of ACs", options=[0, 1, 2, 3], key="in_acs")
    st.write("**Who lives there**")
    household = {k: st.checkbox(lbl, key=f"hh_{k}") for k, lbl in pc.HOUSEHOLD.items()}
    st.write("**What the home has**")
    appliances = {k: st.checkbox(lbl, key=f"ap_{k}")
                  for k, lbl in pc.APPLIANCES.items()}
    st.write("**Last service you booked**")
    anchor_svc = st.selectbox("Service", list(pc.ANCHOR_OPTIONS), key="in_anchor_svc",
                              format_func=pc.ANCHOR_OPTIONS.get, label_visibility="collapsed")
    anchor_month = st.date_input("Roughly when", key="in_anchor_month", max_value=TODAY)
    event = st.selectbox("Anything coming up?", list(pc.LIFE_EVENTS), key="in_event", format_func=pc.LIFE_EVENTS.get)
    with st.expander("When did you last do these? (optional, sharper plan)"):
        last = {s.id: st.selectbox(s.name, list(pc.LAST_OPTIONS), key=f"last_{s.id}", format_func=pc.LAST_OPTIONS.get)
                for s in pc.SERVICES}
    go = st.button("Build my 90-day plan", type="primary", width="stretch") or demo_now

profile = pc.Profile(city=city, whose=whose, home=home, size=size, acs=acs, household=household,
                     appliances=appliances, anchor_svc=anchor_svc, anchor_month=anchor_month,
                     last={k: v for k, v in last.items() if v}, event=event)

# ---------------------------------------------------------------- AI agent
SYSTEM = """You are Home Care Planner, an assistant for Indian households. You help people know what their home genuinely needs next, across all kinds of home services (cleaning, appliances, pest control, repairs), from what they tell you and general public knowledge.
Hard rules:
- You never book, schedule, message or contact any company or professional, and never claim to.
- Never mention prices, discounts, coupons, offers or memberships.
- Be honest when something is NOT needed yet, or can be done by the person themselves. "You don't need this yet" is a good answer.
- Do not invent urgency. Only safety issues (gas, sparks, shocks) are emergencies; for gas say leave the room and call 1906.
- When a professional is needed, name the kind of service and say they can find it under that category on Urban Company or use a provider they trust.
- Use tools rather than guessing: triage_issue for any problem described; check_due_status for "is it time" questions about a maintenance service; get_service_interval for "how often" questions; get_seasonal_calendar for season or timing questions; life_event_checklist for moving, tenant change, guests, a new baby or parents' home; find_service_category before naming where to get help; create_reminder only if the user asks for a reminder.
- Plain language, under 140 words, short paragraphs. End with one line starting "Next step:"."""

SID_ENUM = {"type": "string", "enum": [s.id for s in pc.SERVICES], "description": "maintenance service id"}
TOOLS = [
    {"name": "triage_issue", "description": "Classify a home problem the user describes: category, urgency, whether a pro is needed, and safe DIY first steps.",
     "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "check_due_status", "description": "When a maintenance service is next due for THIS home, from what the user said, and whether it is not needed yet.",
     "input_schema": {"type": "object", "properties": {"service_id": SID_ENUM}, "required": ["service_id"]}},
    {"name": "get_service_interval", "description": "General recommended interval, reason and DIY tip for a maintenance service.",
     "input_schema": {"type": "object", "properties": {"service_id": SID_ENUM}, "required": ["service_id"]}},
    {"name": "get_seasonal_calendar", "description": "Summer, monsoon and festival-cleaning months for the user's city.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "life_event_checklist", "description": "Ordered checklist of home services for a life event.",
     "input_schema": {"type": "object", "properties": {"event": {"type": "string", "enum": [k for k in pc.LIFE_EVENTS if k != "none"]}}, "required": ["event"]}},
    {"name": "find_service_category", "description": "Which service category to look under. Use before telling the user where to get help.",
     "input_schema": {"type": "object", "properties": {"service_id": {"type": "string"}, "category": {"type": "string"}}}},
    {"name": "create_reminder", "description": "Make a Google Calendar link the user adds themselves. Only when they ask for a reminder.",
     "input_schema": {"type": "object", "properties": {"service_id": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"}}, "required": ["service_id"]}},
]


def run_tool(name: str, inp: dict, p: pc.Profile):
    fns = {
        "triage_issue": lambda: pc.triage_issue(inp.get("text", "")),
        "check_due_status": lambda: pc.check_due_status(inp["service_id"], p, TODAY),
        "get_service_interval": lambda: pc.get_service_interval(inp["service_id"], p),
        "get_seasonal_calendar": lambda: pc.get_seasonal_calendar(p, TODAY),
        "life_event_checklist": lambda: pc.life_event_checklist(inp.get("event", ""), p),
        "find_service_category": lambda: pc.find_service_category(inp.get("service_id"), inp.get("category")),
        "create_reminder": lambda: pc.create_reminder(inp.get("service_id", ""), inp.get("date"), TODAY),
    }
    if name not in fns:
        return {"error": f"unknown tool {name}"}
    return pc.timed(log, "ai", name, fns[name], **inp)


OA_TOOLS = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": t["input_schema"]}} for t in TOOLS]


def ai_answer(question: str, p: pc.Profile) -> str:
    ctx = f"Home profile (from the user): {json.dumps(p.brief())}. Today is {TODAY:%d %b %Y}."
    t0 = time.perf_counter()
    if PROVIDER == "groq":
        msgs = [{"role": "system", "content": SYSTEM + "\n\n" + ctx}, *ss.api_msgs, {"role": "user", "content": question}]
        text = ""
        for _ in range(6):
            r = client.chat.completions.create(model=MODEL, messages=msgs, tools=OA_TOOLS, tool_choice="auto",
                                               temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            m = r.choices[0].message
            if not m.tool_calls:
                text = clean(m.content)
                break
            msgs.append({"role": "assistant", "content": clean(m.content),
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                                        for c in m.tool_calls]})
            for c in m.tool_calls:
                try:
                    args = json.loads(c.function.arguments or "{}") or {}
                except json.JSONDecodeError:
                    args = {}
                out = run_tool(c.function.name, args, p)
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(out, default=str)})
    else:
        msgs = [*ss.api_msgs, {"role": "user", "content": question}]
        for _ in range(6):
            r = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                                       system=SYSTEM + "\n\n" + ctx, tools=TOOLS, messages=msgs)
            msgs.append({"role": "assistant", "content": r.content})
            if r.stop_reason != "tool_use":
                break
            msgs.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(run_tool(b.name, b.input, p), default=str)}
                for b in r.content if b.type == "tool_use"]})
        text = clean("".join(b.text for b in r.content if b.type == "text"))
    if not text:
        raise RuntimeError("empty answer")
    ss.api_msgs += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
    log.add("ai_answer", ok=True, ms=round((time.perf_counter() - t0) * 1000), provider=PROVIDER, model=MODEL)
    return text


def llm_text(prompt: str) -> str:
    if PROVIDER == "groq":
        kw = dict(model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                  messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
        try:
            r = client.chat.completions.create(response_format={"type": "json_object"}, **kw)
        except Exception as e:  # noqa: BLE001  JSON mode 400s (json_validate_failed) when output isn't valid JSON
            log.add("ai_retry", reason=err_text(e))
            r = client.chat.completions.create(**kw)
        return clean(r.choices[0].message.content)
    r = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM, messages=[{"role": "user", "content": prompt}])
    return clean("".join(b.text for b in r.content if b.type == "text"))


def ai_summary(p: pc.Profile, plan: dict) -> dict | None:
    brief = {**p.brief(), "plan": [{"id": i["id"], "name": i["service"], "bucket": i["bucket"], "reason": i["reason"]} for i in plan["items"]]}
    prompt = ("Write a personal summary of this 90-day home plan, tied to this household (city climate, who lives there, appliances, "
              "upcoming event, own or parents' home). You cannot add, remove or move items. Mention at least one item that is not "
              "needed yet if there is one. Return only JSON: {\"summary\": string under 60 words, \"why\": {\"<id>\": string under 25 words}}.\n\n"
              + json.dumps(brief))
    t0 = time.perf_counter()
    try:
        txt = llm_text(prompt)
        data = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
        log.add("ai_personalise", ok=True, ms=round((time.perf_counter() - t0) * 1000), provider=PROVIDER)
        return data if isinstance(data, dict) else None
    except Exception as e:  # noqa: BLE001
        log.add("ai_personalise", ok=False, error=err_text(e))
        return None


# ---------------------------------------------------------------- plan
if go:
    ss.profile = profile
    ss.plan = pc.build_plan(profile, log, TODAY, mode="ai" if client else "rules")
    ss.feedback = {}
    ss.ai_summary = None
    if client:
        with st.spinner("Personalising your plan with AI…"):
            ss.ai_summary = ai_summary(profile, ss.plan)

tab_plan, tab_ask, tab_trace = st.tabs(["Your 90-day plan", "Ask about something at home", "Agent trace and metrics"])

with tab_plan:
    plan = ss.plan
    if not plan:
        st.info("Fill in your home on the left (or press **Fill a sample home**) and press **Build my 90-day plan**.")
    else:
        g = plan["groups"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Worth doing in 6 weeks", len(g["now"]) + len(g["soon"]))
        m2.metric("Due in 90 days", len(g["now"]) + len(g["soon"]) + len(g["later90"]))
        m3.metric("Not needed yet", len(g["notyet"]))
        m4.metric("Check first", len(g["check"]))
        ai = ss.ai_summary or {}
        if ai.get("summary"):
            st.success(ai["summary"])
        if plan["event"]:
            with st.container(border=True):
                st.subheader(f"For your upcoming event: {plan['event']['event'].lower()}")
                for i, step in enumerate(plan["event"]["checklist"], 1):
                    st.write(f"{i}. {step}")
        for key, label in pc.BUCKETS:
            if not g[key]:
                continue
            st.subheader(label)
            for it in g[key]:
                s = pc.SVC[it["id"]]
                with st.container(border=True):
                    a, b = st.columns([3, 2])
                    due = "" if not it.get("due") else (f" · was due {date.fromisoformat(it['due']):%d %b}" if it["days"] < 0
                                                         else f" · due around {date.fromisoformat(it['due']):%d %b}")
                    a.markdown(f"**{s.name}**<span class='tag'>{it['conf']} confidence</span><span class='tag'>{s.group}</span>{due}",
                               unsafe_allow_html=True)
                    a.write(it["reason"])
                    a.markdown(f"<div class='why'>{(ai.get('why') or {}).get(s.id) or s.why}</div>", unsafe_allow_html=True)
                    b.markdown(f"**Do it yourself first:** {s.diy}")
                    if key != "notyet":
                        rem = pc.create_reminder(s.id, it["due"] if it.get("days") and it["days"] > 0 else None, TODAY)
                        b.markdown(f"[Add a reminder to my calendar]({rem['calendar_link']})  \n"
                                   f"<span class='why'>Where to get it: {s.cat} on Urban Company, or a provider you trust.</span>",
                                   unsafe_allow_html=True)
                    fb = st.columns(4)
                    for col, (val, lbl) in zip(fb, [("useful", "Useful"), ("already_done", "Already done"),
                                                     ("not_for_me", "Not for me"), ("reminder", "I added a reminder")]):
                        chosen = ss.feedback.get(s.id) == val
                        if col.button(("✓ " if chosen else "") + lbl, key=f"fb_{s.id}_{val}", width="stretch"):
                            ss.feedback[s.id] = val
                            if val == "reminder":
                                log.add("reminder", service=s.id)
                            else:
                                log.add("feedback", service=s.id, value=val, bucket=key)
                            st.rerun()
        with st.expander("Share this plan (e.g. with a parent or sibling)"):
            txt = pc.plan_text(ss.profile, plan)
            st.code(txt, language=None, wrap_lines=True)
            if st.download_button("Download as text", txt, file_name="home_plan.txt"):
                log.add("plan_shared", how="download")
        st.caption("Items that are not needed yet are shown on purpose: the planner tells you when not to spend money as well as when to. "
                   "Intervals are general guidance; your appliance manual wins.")

with tab_ask:
    st.write("Describe a problem or something you keep putting off. It tells you if you need a professional, if you can fix it "
             "yourself, or if it can wait. It never books or contacts anyone.")
    examples = ["My AC is not cooling properly", "Cockroaches in the kitchen at night", "Is it time to service my water purifier?",
                "My parents live alone in Pune, what should I get checked there?", "We are moving into a new flat next month"]
    ex_cols = st.columns(len(examples))
    picked = None
    for c, ex in zip(ex_cols, examples):
        if c.button(ex, key=f"ex_{ex}", width="stretch"):
            picked = ex
    for who, text in ss.chat:
        with st.chat_message(who):
            st.markdown(text)
    q = st.chat_input("e.g. Kitchen sink drains slowly and smells") or picked
    if q:
        p = ss.profile or profile
        log.turn += 1
        log.add("question", mode="ai" if client else "rules", chars=len(q))
        ss.chat.append(("user", q))
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                ans = None
                if client:
                    try:
                        ans = ai_answer(q, p)
                    except Exception as e:  # noqa: BLE001
                        log.add("ai_answer", ok=False, error=err_text(e))
                        st.caption("AI was unavailable for this answer, so the built-in rule engine answered. "
                                   f"Details: {err_text(e)[:200]}")
                if not ans:
                    ans = pc.rule_answer(q, p, log, TODAY)
            st.markdown(ans)
        ss.chat.append(("assistant", ans))

with tab_trace:
    st.write("Every tool the agent chooses, every guardrail that fired and every piece of feedback is logged here. "
             "These events feed the success metrics (tool-choice accuracy, not-needed-yet rate, useful rate, reminders added).")
    mets = log.metrics()
    cols = st.columns(4)
    for i, (k, v) in enumerate(mets.items()):
        cols[i % 4].metric(k.replace("_", " ").capitalize(), v)
    st.download_button("Download session log (JSONL)", log.jsonl() or "", file_name=f"home_care_log_{log.sid}.jsonl")
    st.dataframe([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in e.items()} for e in log.events[-60:]][::-1],
                 width="stretch", hide_index=True)

st.divider()
st.caption("Gas smell? Leave the room, do not switch anything on or off, and call the LPG emergency helpline 1906. "
           "This prototype stores nothing beyond your browser session.")
