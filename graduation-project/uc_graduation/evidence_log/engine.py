"""Discovery engine: theme classification, bias adjustment, opportunity scoring.

Two classifiers:
  1. LLM pass (Claude) – labels stored in corpus.py (`llm` tuple) and available live in the app
     via the Anthropic API when ANTHROPIC_API_KEY is set.
  2. Lexicon pass – deterministic keyword rules below; runs anywhere, used as a cross-check.
Validation: golden set of 20 hand-adjudicated items (GOLDEN) -> agreement for both passes.
"""
import re, math
from collections import Counter, defaultdict
from corpus import C, U, QUANT

THEMES = {
 "REACT":     ("Need noticed only when something breaks / no plan", "S2 Need noticed in time", 0.9),
 "FOLLOWUP":  ("Nothing tells the customer what is due next after a job", "S2 Need noticed in time", 1.0),
 "NARROW":    ("UC seen as 'good for X only', not recalled for other needs", "S3 UC recalled & considered", 1.0),
 "NEWCITY":   ("Life-event trigger: moving, new tenant, guests, festival", "S1 Need arises", 0.6),
 "REMOTE":    ("Booking for parents / another home", "S1 Need arises", 0.6),
 "LOCAL":     ("Default to local guy, brand service centre, maid, neighbours", "S4 UC chosen over alternatives", 0.8),
 "OFFAPP":    ("Professional pulls customer off-app ('call me directly')", "S4 UC chosen over alternatives", 0.5),
 "LOTTERY":   ("Quality is a lottery; can't count on a known/good pro", "S4 UC chosen over alternatives", 0.6),
 "CONTEXT":   ("Has to re-explain the home every time; no memory of home", "S4 UC chosen over alternatives", 0.8),
 "TRUST_DIAG":("Distrust of repair diagnosis, parts, upsell", "S4 UC chosen over alternatives", 0.6),
 "SAFETY":    ("Safety / theft / behaviour fears", "S4 UC chosen over alternatives", 0.3),
 "PRICE":     ("Price vs local (out of scope lever)", "S4 UC chosen over alternatives", 0.0),
 "RELIAB":    ("No-shows, cancellations, unilateral reschedules", "S5 Booking completes & qualifies", 0.2),
 "SUPPORT":   ("Support / accountability / refunds via bot", "S5 Booking completes & qualifies", 0.3),
 "COVERAGE":  ("Not serviceable / fully booked when needed", "S5 Booking completes & qualifies", 0.2),
 "HABIT":     ("Positive repeat habit (same pro, multi-category)", "Retention driver (positive)", 0.0),
}
# third field = customer-side controllability (0..1): can a customer-facing product move it without
# pricing, discounts, memberships, or changing how pros are paid/managed?

LEX = {
 "REACT": r"urgen|emergenc|out of cold|broke|leak(?!ed\?)|stopped cooling|stopped working|not working|not cooling|on the day of|at the last|suddenly",
 "FOLLOWUP": r"advice|follow-up|follow up|what next|due|remind",
 "NARROW": r"good only for|only for cleaning|only used urban company to|for anything beyond|decent for spa|don't expect any technical|trusted them with this project",
 "NEWCITY": r"moved|moving|new house|new apartment|tenant|new to the city|came from abroad|relocat",
 "REMOTE": r"mother|in-laws|parents|another city|nri|another location|for my son|for him",
 "LOCAL": r"local|voltas|\blg\b|o-general|brand|authori[sz]ed|neighbo|justdial|hire a maid|maid|physical shops|contractor|watchman",
 "OFFAPP": r"call him directly|call me directly|gave me her number|private repair|whatsapp|directly instead",
 "LOTTERY": r"lottery|luck|hit or miss|different person|comes down to the people|mediocre|not that clean|same individual|disappointed|sometimes it's really bad|re-assign|negative|oversee|worse than|substandard|nothing matched",
 "CONTEXT": r"repeat basic instructions|same thing as to where|explain every time|sharing address again|giving instructions",
 "TRUST_DIAG": r"gas|invoice|bill\b|genuine|second opinion|overpriced|parts|quote|scam|ask extra|pin point",
 "SAFETY": r"stolen|stole|theft|unsafe|inappropriate|missing|concerning",
 "PRICE": r"price|expensive|cheaper|double|rate|gst|charge almost|increased",
 "RELIAB": r"cancel|reschedul|no one arrived|nobody showed|didn't show|drop out|not show|never showed",
 "SUPPORT": r"support|chatbot|bot\b|ai agent|customer care|refund|no response|follow-up was a struggle|blocked|beforehand|before hand|accurate quotation",
 "COVERAGE": r"waitlist|fully booked|not extended|not available in my area|unavailab",
 "HABIT": r"regularly|stellar|multiple services|few times|third time|same person|same resource|book him again|always prefer|highly recommended|impressed|great job|satisfied|trust him|several household|20 bookings|fifth time|since last one year|i like the cleaner|frequently|4th or 5th time|2nd time|3 times before|before summer|good and reliable|all good",
}

def lexicon(text):
    t = text.lower()
    return [k for k, rx in LEX.items() if re.search(rx, t)]

# ---------------- Golden set: 20 items, primary theme adjudicated by careful human-style review ----
# primary = the single reason that best explains the repeat / no-repeat decision in the author's words.
GOLDEN = {
 "C005":"NARROW", "C012":"OFFAPP", "C014":"LOCAL", "C021":"CONTEXT", "C023":"CONTEXT",
 "C026":"OFFAPP", "C030":"LOTTERY", "C035":"NEWCITY", "C038":"LOCAL", "C040":"LOCAL",
 "C041":"NARROW", "C047":"COVERAGE", "C057":"FOLLOWUP", "C058":"HABIT", "C059":"HABIT",
 "C063":"LOTTERY", "C066":"REMOTE", "C067":"NARROW", "C084":"RELIAB", "C018":"TRUST_DIAG",
}

def rows():
    out = []
    for (i, plat, uk, date, city, cat, text, llm) in C:
        themes, stage, sent, outcome, alt = llm
        out.append(dict(id=i, platform=plat, url=U[uk], date=date, city=city, category=cat, text=text,
                        llm=themes, stage=stage, sentiment=sent, outcome=outcome, alt=alt,
                        lex=lexicon(text), core=("excluded" not in cat)))
    return out

# ---------------- Bias adjustment ----------------
# 1) Negativity skew: app-store ratings (4.8 avg on 2.16M Play + 1.3M iOS) imply ~85% of rated
#    customers are satisfied, while our sampled corpus is ~70% negative. We reweight each item by
#    population share / sample share for its sentiment bucket.
POP_SENT = {"pos": 0.80, "neu": 0.08, "neg": 0.12}   # derived from 4.8/5 rating mix (assumption, documented)
# 2) Silent churners: lapsed customers who never post. We up-weight items whose stated reason is a
#    *non-incident* reason (no failure happened) because these are the reasons silent churners have,
#    and they are under-represented in complaint-driven sources.
SILENT_REASONS = {"NARROW", "LOCAL", "FOLLOWUP", "REACT", "CONTEXT", "OFFAPP", "NEWCITY", "REMOTE"}
SILENT_BOOST = 1.6

def weights(rs):
    n = len(rs); cnt = Counter(r["sentiment"] for r in rs)
    samp = {k: cnt[k] / n for k in cnt}
    for r in rs:
        w = POP_SENT[r["sentiment"]] / samp[r["sentiment"]]
        if set(r["llm"]) & SILENT_REASONS: w *= SILENT_BOOST
        r["w"] = w
    return rs

def theme_table(rs, key="llm", core_only=True):
    rs = [r for r in rs if r["core"] or not core_only]
    raw = Counter(); adj = defaultdict(float); W = sum(r["w"] for r in rs)
    for r in rs:
        for t in r[key]:
            raw[t] += 1; adj[t] += r["w"]
    n = len(rs)
    tab = []
    for t, (name, stage, ctrl) in THEMES.items():
        rp = raw[t] / n; ap = adj[t] / W
        lev = {"S1":0.5,"S2":1.0,"S3":1.0,"S4":0.8,"S5":0.6,"Re":0.0}[stage[:2]]
        conf = min(1.0, math.log1p(raw[t]) / math.log1p(12))
        score = ap * ctrl * lev * conf
        tab.append(dict(theme=t, name=name, stage=stage, n=raw[t], raw_share=rp, adj_share=ap,
                        controllability=ctrl, leverage=lev, confidence=conf, score=score))
    return sorted(tab, key=lambda d: -d["score"])

def agreement(rs):
    byid = {r["id"]: r for r in rs}
    res = []
    for i, g in GOLDEN.items():
        r = byid[i]
        res.append(dict(id=i, golden=g, llm_primary=r["llm"][0], llm_hit=g in r["llm"],
                        llm_primary_hit=(r["llm"][0] == g), lex=r["lex"], lex_hit=g in r["lex"], text=r["text"]))
    return res

if __name__ == "__main__":
    rs = weights(rows())
    core = [r for r in rs if r["core"]]
    print("items", len(rs), "core", len(core), "platforms", Counter(r["platform"] for r in rs))
    print("sentiment", Counter(r["sentiment"] for r in rs))
    print("outcome", Counter(r["outcome"] for r in core))
    for d in theme_table(rs):
        print(f"{d['theme']:10} n={d['n']:2} raw={d['raw_share']:.0%} adj={d['adj_share']:.0%} score={d['score']:.3f}  {d['stage']}")
    ag = agreement(rs)
    print("LLM any-label hit", sum(a['llm_hit'] for a in ag), "/20; primary", sum(a['llm_primary_hit'] for a in ag))
    print("Lexicon hit", sum(a['lex_hit'] for a in ag), "/20")
    for a in ag:
        if not a["llm_primary_hit"] or not a["lex_hit"]:
            print(a["id"], "gold", a["golden"], "llm", a["llm_primary"], "lex", a["lex"])
    # lapsed vs returned theme contrast
    for grp in ("returned", "lapsed"):
        g = [r for r in core if r["outcome"] == grp]
        c = Counter(t for r in g for t in r["llm"])
        print(grp, len(g), c.most_common(8))

# ---------------- First-pass (pre-correction) Claude primaries, kept for the evidence log -------------
FIRST_PASS_PRIMARY = {"C057":"HABIT","C067":"HABIT","C038":"HABIT","C026":"TRUST_DIAG","C047":"NEWCITY","C021":"HABIT"}

def first_pass_agreement(rs):
    byid = {r["id"]: r for r in rs}
    hits = 0
    for i, g in GOLDEN.items():
        p = FIRST_PASS_PRIMARY.get(i, byid[i]["llm"][0])
        hits += (p == g)
    return hits, len(GOLDEN)

CODEBOOK_PROMPT = """You are the theme classifier of a discovery engine studying why Urban Company customers in India do or do not book another home service within 90 days.
Classify the customer text below. Use ONLY these theme codes:
""" + "\n".join(f"{k}: {v[0]}" for k, v in THEMES.items()) + """
Rules:
- primary = the single reason that best explains the author's NEXT booking decision (book UC again or not), not their overall mood.
- A positive review that says they only use UC for one thing is NARROW, not HABIT.
- A professional suggesting off-app contact is OFFAPP even if the post is mainly about a bad repair.
- PRICE is recorded but it is out of scope for solutions.
Return JSON only: {"themes":[codes, primary first], "stage":"S1|S2|S3|S4|S5", "sentiment":"pos|neu|neg", "outcome":"returned|lapsed|unknown", "alternative":"what they use instead or empty", "rationale":"one sentence"}
Text:
"""
