"""Urban Company 90-day repeat: AI discovery engine + AI evidence log (Streamlit).

Run locally:  streamlit run app.py
Optional secrets for live LLM classification: MODEL_PROVIDER ("groq" or "anthropic"), MODEL_NAME,
MODEL_TEMPERATURE, MAX_TOKENS, MODEL_TIMEOUT_SECONDS, GROQ_API_KEY or ANTHROPIC_API_KEY.
Without a key the page still works: stored Claude labels + live lexicon classifier.
"""
import json, os, sys
from collections import Counter
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from corpus import QUANT
from engine import (THEMES, GOLDEN, FIRST_PASS_PRIMARY, CODEBOOK_PROMPT, POP_SENT, SILENT_REASONS,
                    SILENT_BOOST, rows, weights, theme_table, agreement, first_pass_agreement, lexicon)

st.set_page_config(page_title="UC repeat-booking discovery engine", page_icon="🔎", layout="wide")

@st.cache_data
def load():
    rs = weights(rows())
    return rs

RS = load()
CORE = [r for r in RS if r["core"]]
DF = pd.DataFrame(RS)

def secret(k, default=None):
    try:
        return st.secrets.get(k, os.environ.get(k, default))
    except Exception:
        return os.environ.get(k, default)

def _parse(raw):
    raw = raw.strip()
    return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])

def llm_classify(text):
    """Live classification. Provider from secrets: MODEL_PROVIDER = "groq" (default if GROQ_API_KEY set) or "anthropic"."""
    provider = (secret("MODEL_PROVIDER") or ("groq" if secret("GROQ_API_KEY") else "anthropic")).lower()
    temp = float(secret("MODEL_TEMPERATURE", 0.2)); max_tok = min(int(secret("MAX_TOKENS", 2000)), 4000)
    timeout = float(secret("MODEL_TIMEOUT_SECONDS", 60))
    prompt = CODEBOOK_PROMPT + text
    try:
        if provider == "groq":
            key = secret("GROQ_API_KEY")
            if not key:
                return None, "No GROQ_API_KEY in secrets, so only the lexicon classifier ran.", None
            import requests
            model = str(secret("MODEL_NAME", "llama-3.3-70b-versatile")).strip()
            hdr = {"Authorization": f"Bearer {str(key).strip()}", "Content-Type": "application/json",
                   "User-Agent": "uc-discovery-engine/1.0"}
            body = {"model": model, "temperature": temp, "max_tokens": max_tok,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": "You return only valid JSON."},
                                 {"role": "user", "content": prompt}]}
            url = "https://api.groq.com/openai/v1/chat/completions"
            r = requests.post(url, timeout=timeout, headers=hdr, json=body)
            if r.status_code == 400:  # some models/accounts reject JSON mode: retry without it
                body.pop("response_format", None)
                r = requests.post(url, timeout=timeout, headers=hdr, json=body)
            if r.status_code != 200:
                return None, f"Groq returned HTTP {r.status_code}: {r.text[:400]}", None
            return _parse(r.json()["choices"][0]["message"]["content"]), None, f"Groq · {model}"
        key = secret("ANTHROPIC_API_KEY")
        if not key:
            return None, "No API key in secrets (GROQ_API_KEY or ANTHROPIC_API_KEY), so only the lexicon classifier ran.", None
        import anthropic
        model = secret("MODEL_NAME", "claude-sonnet-5-5")
        msg = anthropic.Anthropic(api_key=key, timeout=timeout).messages.create(
            model=model, max_tokens=max_tok, temperature=temp, messages=[{"role": "user", "content": prompt}])
        return _parse(msg.content[0].text), None, f"Anthropic · {model}"
    except Exception as e:
        return None, f"LLM call failed ({type(e).__name__}: {str(e)[:300]}); showing lexicon result only.", None

def cat_group(c):
    if any(x in c for x in ["AC", "repair", "Repair", "Plumb", "Handy", "Appliance", "improvement"]): return "Repairs / AC / appliance"
    if "Clean" in c or "Pest" in c: return "Cleaning / pest"
    if any(x in c for x in ["Salon", "Spa", "Massage"]): return "Salon / spa"
    return "Multi-category"

CLUSTERS = {
 "1. Next need is routed away from UC": ["LOCAL", "NARROW", "REACT", "FOLLOWUP"],
 "2. Life-event and remote-household triggers": ["NEWCITY", "REMOTE"],
 "3. Pro quality feels like a lottery": ["LOTTERY", "CONTEXT"],
 "4. Operational failures (low customer-side control)": ["RELIAB", "SUPPORT", "SAFETY", "COVERAGE", "OFFAPP"],
 "5. Repair diagnosis and parts distrust": ["TRUST_DIAG"],
}

st.title("Why customers don't book Urban Company again within 90 days")
st.caption("AI-powered discovery engine and AI evidence log · NextLeap PM Fellowship graduation project · data collected 13 Dec 2026 from public sources only")

tabs = st.tabs(["Findings", "Try the engine", "Themes & opportunity scoring", "Bias adjustment",
                "Validation (golden set)", "AI corrections", "Corpus & sources", "How it works"])

# ------------------------------------------------------------------ Findings
with tabs[0]:
    t = theme_table(RS)
    barrier = [d for d in t if d["theme"] != "HABIT"]
    S = sum(d["adj_share"] for d in barrier); R = sum(d["raw_share"] for d in barrier)
    share = {d["theme"]: (d["raw_share"] / R, d["adj_share"] / S) for d in barrier}
    cl = [(k, sum(share[x][0] for x in v), sum(share[x][1] for x in v)) for k, v in CLUSTERS.items()]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Public items analysed", len(RS), f"{len(CORE)} in core categories")
    c2.metric("Sources", DF["platform"].nunique(), "+ 11 UC investor data points")
    c3.metric("Top opportunity (bias-adjusted)", f"{cl[0][2]:.0%}", "of barrier mentions")
    c4.metric("Claude vs golden set", "70% → 100%", "primary theme, before → after codebook fix")
    st.subheader("The headline: the next need quietly goes somewhere else")
    st.markdown("""
In raw public posts, failures dominate (no-shows, support, safety and upsell). Once posts are reweighted to the
4.8-star population and the 'nothing went wrong' reasons of silent churners are up-weighted, the largest barrier is
**not a bad experience**. After a good first job, the household treats Urban Company as the place for *that one job*.
When the next need surfaces, usually reactively, it goes to whoever is nearest: the local electrician, the
brand's service centre, the society contact or the maid's contact.
""")
    cdf = pd.DataFrame(cl, columns=["Opportunity area", "Raw share", "Bias-adjusted share"]).set_index("Opportunity area")
    st.bar_chart(cdf, horizontal=True, stack=False)
    st.markdown("""
**Recommended target segment:** first-time customers in metro apartment households (working couples and families,
including people who manage a parents' home) whose anchor booking was a single cleaning or AC/maintenance job.

**Recommended opportunity area:** help the household see what its home needs next, and recall UC for needs outside
the anchor category, before the need turns into an emergency that gets routed to the nearest local provider.

**Evidence that separates returners from lapsers (core categories):**""")
    ret = [r for r in CORE if r["outcome"] == "returned"]; lap = [r for r in CORE if r["outcome"] == "lapsed"]
    a, b = st.columns(2)
    a.markdown(f"**Returned (n={len(ret)})**")
    a.dataframe(pd.DataFrame(Counter(x for r in ret for x in r["llm"]).most_common(6), columns=["theme", "mentions"]), hide_index=True)
    b.markdown(f"**Lapsed (n={len(lap)})**")
    b.dataframe(pd.DataFrame(Counter(x for r in lap for x in r["llm"]).most_common(6), columns=["theme", "mentions"]), hide_index=True)
    st.subheader("Answers to the discovery questions")
    st.markdown("""
| Question | What the engine found (with confidence) |
|---|---|
| What do customers expect once a booking is complete? | Mostly nothing more: no follow-up, no "what's next". The rare praise singles out a pro who "told some quality advice, helpful". Complaints describe having to "chase them" after payment. *Medium.* |
| How do they decide a service is needed, and when? | Reactively, when something breaks ("out of cold weather and family urgency"), or at life events: moving in, a tenant change, guests, festivals, summer for AC. Seasonal needs collide with "fully booked" slots. *High.* |
| Who do they turn to for the same or a different service? | For a repeat of the same job, they go back to UC or the same pro. For a different job, they go to the local guy, the brand service centre (Voltas, LG, O-General), Justdial, a neighbour's maid or a society contact. *High.* |
| Why they did or did not book again, in their own words | Returners: "used it a few times. Electric, plumbing, carpentry – all good"; they keep the same pro. Lapsers: "good only for cleaning rooms and toilets", "get local known electrical guy", "our parents had contact for every type of worker". *High.* |
| What they do outside the app | They keep a personal roster of local workers, take the pro's number ("why didn't you just call him directly"), ask neighbours and society groups, and call brand service centres. *High.* |
| What separates returners from lapsers | Returners use UC across categories and/or keep a known pro. Lapsers have a single-category mental model plus a trusted offline alternative for repairs. *Medium (n=52 with known outcome).* |
| Differences by category / city / household / channel | Repairs/AC: diagnosis distrust plus brand/local alternatives. Cleaning: quality lottery. Salon/spa: pro-anchored habit. Tier-2 users hit coverage gaps. Remote households (NRIs, parents' homes) book for others and hit address and accountability friction. Word of mouth is UC's biggest acquisition source (Q2 FY27 call). City and channel splits are thin in public data, so this is a gap for primary research. |
| Unmet needs across conversations | (1) Knowing what the home needs next and when. (2) A single trusted place for *all* home needs, not one category. (3) Continuity with a known, good pro. (4) Confidence in repair diagnosis. |
""")

# ------------------------------------------------------------------ Try the engine
with tabs[1]:
    st.subheader("Paste any customer feedback and see how the engine classifies it")
    ex = "I got my AC cleaned through UC before summer and it was fine. Last week the geyser stopped working so I just called the plumber our watchman knows."
    txt = st.text_area("Customer text (a review, Reddit comment or interview note)", ex, height=120)
    if st.button("Classify", type="primary"):
        lx = lexicon(txt)
        st.markdown("**Lexicon classifier (deterministic):** " + (", ".join(f"`{x}` {THEMES[x][0]}" for x in lx) or "no theme matched"))
        res, err, used = llm_classify(txt)
        if err: st.info(err)
        if res:
            st.markdown(f"**LLM classifier (codebook prompt, {used}):**")
            st.json(res)
            p = res.get("themes", [None])[0]
            if p in THEMES:
                st.success(f"Primary theme {p}: {THEMES[p][0]}. Funnel stage: {THEMES[p][1]}. Customer-side controllability: {THEMES[p][2]:.0%}")
    with st.expander("The exact codebook prompt sent to the LLM"):
        st.code(CODEBOOK_PROMPT + "<customer text>")

# ------------------------------------------------------------------ Themes & scoring
with tabs[2]:
    st.subheader("Theme table and opportunity scoring")
    st.markdown("Opportunity score = bias-adjusted share × customer-side controllability × metric leverage of the funnel stage × evidence confidence. Adjust the weights to stress-test the ranking.")
    c1, c2 = st.columns(2)
    lev_s2 = c1.slider("Leverage of S2/S3 (noticing and recall)", 0.0, 1.0, 1.0, 0.1)
    lev_s4 = c2.slider("Leverage of S4 (choice vs alternatives)", 0.0, 1.0, 0.8, 0.1)
    t = theme_table(RS)
    for d in t:
        st_ = d["stage"][:2]
        lv = lev_s2 if st_ in ("S2", "S3") else lev_s4 if st_ == "S4" else d["leverage"]
        d["score"] = d["adj_share"] * d["controllability"] * lv * d["confidence"]
    tdf = pd.DataFrame(sorted(t, key=lambda d: -d["score"]))
    st.dataframe(tdf.style.format({"raw_share": "{:.0%}", "adj_share": "{:.0%}", "controllability": "{:.1f}",
                                   "leverage": "{:.1f}", "confidence": "{:.2f}", "score": "{:.3f}"}),
                 hide_index=True, width="stretch")
    st.markdown("**Themes by category group (core categories)**")
    g = pd.DataFrame([(cat_group(r["category"]), x) for r in CORE for x in r["llm"]], columns=["group", "theme"])
    st.dataframe(pd.crosstab(g["theme"], g["group"]), width="stretch")
    st.markdown("**Mapping to the metric decomposition:** Repeat90 = P(need arises, S1) × P(need noticed in time, S2) × P(UC recalled for it, S3) × P(UC chosen over the alternatives, S4) × P(booking completes and qualifies, S5).")

# ------------------------------------------------------------------ Bias
with tabs[3]:
    st.subheader("How the engine corrects for the two biases")
    n = len(RS); cnt = Counter(r["sentiment"] for r in RS)
    st.markdown(f"""
**Bias 1: public posts over-represent bad experiences.** Our sample is {cnt['neg']/n:.0%} negative, while the app has
4.8★ from 2.16M Play reviews and 1.3M App Store ratings. We reweight every item so the sentiment mix matches the rated
population ({POP_SENT['pos']:.0%} positive / {POP_SENT['neu']:.0%} neutral / {POP_SENT['neg']:.0%} negative; an assumption
derived from a 4.8 average).

**Bias 2: silent churners leave no trace.** People who simply never came back rarely post. We (a) up-weight by ×{SILENT_BOOST}
items whose reason is a *non-incident* reason ({', '.join(sorted(SILENT_REASONS))}), because those are the reasons a
silent churner would have; (b) mine indirect traces: "which platform should I use" posts, posts about local alternatives,
and returners describing what they do for *other* needs; (c) calibrate against UC's own disclosures (Y1 NTV retention of
75–89% for recent cohorts means a sizeable share of users never come back, and none of them show up in complaints); and
(d) hand the gap to primary research, which must include non-returners.
""")
    t = theme_table(RS)
    b = pd.DataFrame([(d["name"], d["raw_share"], d["adj_share"]) for d in t if d["theme"] != "HABIT"],
                     columns=["theme", "raw", "adjusted"]).set_index("theme")
    b = b / b.sum()
    st.bar_chart(b, horizontal=True, stack=False)
    st.caption("Share of barrier mentions before and after reweighting. Failures shrink; 'next need goes elsewhere' grows.")
    st.markdown("**Sensitivity check:** with the silent-churner boost set to 1.0 (sentiment reweighting only), cluster 1 is still the top-ranked opportunity, so the ranking does not depend on this assumption.")

# ------------------------------------------------------------------ Validation
with tabs[4]:
    st.subheader("Golden set: 20 hand-adjudicated items")
    fh, fn = first_pass_agreement(RS)
    ag = agreement(RS)
    c1, c2, c3 = st.columns(3)
    c1.metric("Claude first pass, primary theme", f"{fh}/{fn}", f"{fh/fn:.0%}")
    c2.metric("Claude after codebook fix", f"{sum(a['llm_primary_hit'] for a in ag)}/20")
    c3.metric("Lexicon, golden theme in its tags", f"{sum(a['lex_hit'] for a in ag)}/20", "optimistic: rules written on this corpus")
    gdf = pd.DataFrame([dict(id=a["id"], golden=a["golden"], claude_first_pass=FIRST_PASS_PRIMARY.get(a["id"], a["llm_primary"]),
                             claude_final=a["llm_primary"], lexicon=", ".join(a["lex"]), text=a["text"]) for a in ag])
    st.dataframe(gdf, hide_index=True, width="stretch")
    st.markdown("""
**How the golden set was built:** 20 items were stratified across sources, categories and both outcomes. For each one,
a reviewer read the full post and recorded the single reason that best explains the author's next booking decision.

**Failure patterns found:** (1) Claude let overall sentiment decide the primary theme, so positive one-category users
were labelled HABIT instead of NARROW (3 items). (2) It labelled a pro pitching off-app work as a repair-trust issue
(1 item). (3) It mixed up the trigger with the blocker for a "fully booked" new-home post (1 item). (4) The lexicon
missed a quality complaint written without any trigger word ("used sand paper… don't get ladder"), and it over-tags
because any mention of "maid" or "local" fires LOCAL.

**Live re-test:** paste any golden-set text into *Try the engine* (live Groq Llama-3.3-70B classifier when GROQ_API_KEY is set) to re-test the current prompt on a different model family.
""")

# ------------------------------------------------------------------ Corrections
with tabs[5]:
    st.subheader("Documented AI-output corrections")
    st.markdown("""
**Correction 1: sentiment was leaking into the reason.** Claude's first pass tagged *"I have only used Urban Company to
clean my AC, this year was the third time"* (positive, 4★) as HABIT. The author is loyal to *one category* and never
mentions UC for anything else, which is exactly the barrier we care about. The same error affected 2 more items. *Fix:*
we added a codebook rule ("primary = reason for the next booking decision, not mood; one-category loyalty is NARROW") and
re-labelled. *Effect:* the NARROW and FOLLOWUP themes rose into the top 5 opportunities.

**Correction 2: disintermediation was hidden inside 'scam' posts.** A geyser repair post was labelled TRUST_DIAG. On
review, the decisive detail was that the pro "low key pitches his private repair services". Together with "why didn't you
just call him directly", this is a leak to off-app channels (OFFAPP), not only a quality issue. *Fix:* added an explicit
rule for off-app contact.

**Correction 3: scope error on the metric.** The first theme count included InstaHelp and Native complaints (12 items).
The brief excludes InstaHelp from the anchor, and Native is a product, not a service booking. Before the fix, "re-explaining
my home to a new maid every day" (CONTEXT) looked like a top-4 theme. After restricting to core categories it disappeared
from the core ranking. *Fix:* every item now carries a `core` flag, and the scoring uses core items only.

**Correction 4 (rejected AI suggestion):** the first draft of the opportunity list ranked "price is higher than the local
guy" in the top 3 by raw frequency. It was kept as a theme but given zero controllability, because pricing, discounts and
memberships are out of scope for the solution.
""")

# ------------------------------------------------------------------ Corpus
with tabs[6]:
    st.subheader("Corpus (verbatim public excerpts)")
    f1, f2, f3 = st.columns(3)
    pf = f1.multiselect("Platform", sorted(DF["platform"].unique()))
    tf = f2.multiselect("Theme", list(THEMES))
    cf = f3.checkbox("Core categories only", True)
    d = DF.copy()
    if pf: d = d[d["platform"].isin(pf)]
    if tf: d = d[d["llm"].apply(lambda x: any(t in x for t in tf))]
    if cf: d = d[d["core"]]
    st.dataframe(d[["id", "platform", "date", "city", "category", "text", "llm", "stage", "sentiment", "outcome", "alt", "w", "url"]],
                 hide_index=True, width="stretch", column_config={"url": st.column_config.LinkColumn("source")})
    st.markdown("**Volume by source**")
    st.dataframe(DF.groupby("platform").size().rename("items").sort_values(ascending=False), width="stretch")
    st.subheader("Company disclosures used for calibration")
    st.dataframe(pd.DataFrame(QUANT, columns=["source", "url", "data point"]), hide_index=True, width="stretch",
                 column_config={"url": st.column_config.LinkColumn("link")})
    st.caption("Coverage gaps: YouTube comments and X/Twitter could not be collected within the allowed tools; Play Store "
               "exposes only a few review texts without logging in. No logged-in Urban Company pages or app data were used.")

# ------------------------------------------------------------------ How it works
with tabs[7]:
    st.subheader("Pipeline")
    st.markdown("""
1. **Gather.** AI web search and fetch agents (Parallel Search and Claude) ran targeted queries across Play/App Store,
   Reddit city subs (Bengaluru, Hyderabad, Mumbai, Pune, Gurugram, Kolkata, Ahmedabad, Trivandrum and others), MouthShut,
   ConsumerComplaints.in, Facebook community groups, UC's public reviews page, and UC shareholder letters, earnings
   calls and investor decks. Only public pages were used.
2. **Extract.** Verbatim excerpts are kept with source URL, date, city, category, and whether the author returned or lapsed.
3. **Classify.** Claude applies a 16-theme codebook built around the repeat funnel (S1 need arises → S5 booking completes).
   A deterministic lexicon classifier runs alongside as a cross-check.
4. **Correct for bias.** Sentiment is reweighted to the rated population; non-incident reasons are up-weighted for silent churners.
5. **Score.** Bias-adjusted share × customer-side controllability × funnel leverage × evidence confidence.
6. **Validate.** A 20-item golden set gives an agreement rate; failures feed codebook fixes (see AI corrections).
7. **Hand-off.** The top opportunity and segment go to primary research (5–6 interviews with returners and non-returners).

**Limits:** 90 items is a directional sample, not a census. Outcome (returned/lapsed) is inferred from text. The
population sentiment mix is an assumption. City and acquisition-channel cuts are thin, so primary research must close them.
""")
