"""Home Care Planner: knowledge base, tools, guardrails and logging.

Everything here works from what the customer tells us plus general public
maintenance guidance. Nothing books, messages or contacts anyone, and nothing
reads or scrapes Urban Company.
"""
from __future__ import annotations

import json
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

# ---------------------------------------------------------------- knowledge base
CITIES = {
    "Delhi NCR": "north", "Jaipur": "north", "Lucknow": "north", "Chandigarh": "north",
    "Ahmedabad": "west_dry", "Mumbai": "coastal", "Chennai": "coastal", "Kolkata": "coastal",
    "Bengaluru": "mild", "Pune": "mild", "Hyderabad": "mild", "Other": "mild",
}
HARD_WATER = {"Delhi NCR", "Jaipur", "Chennai", "Bengaluru", "Ahmedabad", "Hyderabad"}
ZONE = {
    "north": dict(summer=[3, 4, 5, 6], monsoon=[7, 8, 9], ac_prep=[2, 3], note="hot dry summers, cold winters"),
    "west_dry": dict(summer=[3, 4, 5, 6], monsoon=[7, 8, 9], ac_prep=[2, 3], note="long hot season"),
    "coastal": dict(summer=[3, 4, 5], monsoon=[6, 7, 8, 9], ac_prep=[2, 3], note="humid most of the year, heavy monsoon"),
    "mild": dict(summer=[3, 4, 5], monsoon=[6, 7, 8, 9, 10], ac_prep=[2], note="mild climate, long monsoon"),
}
FESTIVAL = {"north": [10, 11], "west_dry": [10, 11], "coastal": [9, 10], "mild": [9, 10]}
MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

HOUSEHOLD = {"kids": "Young kids", "elderly": "Elderly", "pets": "Pets", "wfh": "Someone works from home"}
APPLIANCES = {
    "ro": "Water purifier (RO)", "chimney": "Kitchen chimney", "geyser": "Geyser",
    "wm": "Washing machine", "sofa": "Fabric sofa or carpet", "salon": "Uses at-home salon",
    "wood": "Lots of wooden furniture",
}
LIFE_EVENTS = {
    "none": "Nothing in particular",
    "move_in": "Moving into a new home",
    "move_out": "Moving out (deposit or handover)",
    "tenant": "Tenant changing in a home I own",
    "guests": "Guests, a wedding or a festival coming",
    "baby": "New baby or an elderly parent moving in",
}
LAST_OPTIONS = {"": "Not sure", "15": "In the last month", "60": "1 to 3 months ago",
                "135": "3 to 6 months ago", "270": "6 to 12 months ago", "450": "Over a year ago",
                "never": "Never"}


@dataclass
class Service:
    id: str
    name: str
    cat: str  # where to look (category name), not a link into any account
    why: str
    diy: str
    group: str  # Cleaning, Appliances, Pest, Repairs, Personal care


SERVICES = [
    Service("ac", "AC service", "AC & appliance repair",
            "Dust and gas loss cut cooling and raise power bills. A service before peak heat avoids the summer rush and breakdowns.",
            "Rinse the indoor filters every 2 weeks in peak season.", "Appliances"),
    Service("ro", "Water purifier service", "Water purifier service",
            "Filters clog faster in hard-water cities, and taste and TDS drift with an old membrane.",
            "A change in taste or slower flow means it is due early.", "Appliances"),
    Service("chimney", "Chimney deep clean", "Appliance repair (chimney)",
            "Indian cooking loads oil fast. Grease cuts suction and is a fire risk.",
            "Wash the baffle filters monthly in hot soapy water. Book only if suction stays weak.", "Appliances"),
    Service("geyser", "Geyser check and descaling", "Appliance repair (geyser)",
            "Scale builds up in hard water and strains the element. Check before winter use starts.",
            "Rust-coloured water or a rumbling sound means book sooner.", "Appliances"),
    Service("wm", "Washing machine service", "Appliance repair (washing machine)",
            "A yearly check catches drum, belt and inlet problems before they leak.",
            "Run an empty hot tub-clean cycle monthly and wipe the door seal.", "Appliances"),
    Service("deep", "Full home deep clean", "Cleaning (full home)",
            "Grime builds in kitchens, fans and grout that weekly cleaning misses.",
            "Weekly basics keep it manageable. A deep clean is once or twice a year, not monthly.", "Cleaning"),
    Service("bath", "Bathroom and kitchen deep clean", "Cleaning (bathroom & kitchen)",
            "Hard-water scale and mould on grout are slippery and hard to remove at home.",
            "A weekly scrub with a descaler handles most of it.", "Cleaning"),
    Service("sofa", "Sofa or carpet cleaning", "Cleaning (sofa & carpet)",
            "Dust mites and stains settle into fabric, which matters more with kids, pets or allergies.",
            "Vacuum weekly and blot spills at once.", "Cleaning"),
    Service("pest", "General pest control", "Pest control",
            "Pests breed fast in the monsoon. A treatment just before the rains lasts the season.",
            "One or two cockroaches: gel bait from a chemist is enough.", "Pest"),
    Service("termite", "Termite inspection", "Pest control (termite)",
            "Termites do silent damage. Yearly inspection is far cheaper than replacing furniture.",
            "Tap wooden frames: a hollow sound or mud lines on walls mean get it checked.", "Pest"),
    Service("tank", "Water tank cleaning", "Cleaning (water tank)",
            "Sediment and algae build up in overhead tanks within months.",
            "In apartments the society usually does this; ask the society office first.", "Cleaning"),
    Service("damp", "Seepage and waterproofing check", "Painting & waterproofing",
            "Waterproofing must be done in dry weather, before the rains, not after leaks start.",
            "Look for flaking paint or damp patches on ceilings and outer walls now, while it is dry.", "Repairs"),
    Service("elec", "Electrical safety check", "Electrician",
            "Loose wiring and failed earthing are a shock risk, more so in the monsoon and with kids or elderly.",
            "Press the test button on your RCCB monthly. If it does not trip, call an electrician.", "Repairs"),
    Service("salon", "At-home grooming", "Salon at home",
            "A personal routine. The planner only reminds you of your own rhythm.",
            "Most people repeat every 4 to 6 weeks. Book around your plans.", "Personal care"),
]
SVC = {s.id: s for s in SERVICES}
ANCHOR_OPTIONS = {
    "ac": "AC service or repair", "deep": "Home deep clean", "bath": "Bathroom or kitchen clean",
    "sofa": "Sofa or carpet cleaning", "pest": "Pest control", "ro": "Water purifier", "chimney": "Chimney",
    "wm": "Washing machine", "geyser": "Geyser", "salon": "Salon at home", "plumb": "Plumber",
    "elec": "Electrician", "carp": "Carpenter", "paint": "Painting",
}

TRIAGE = [
    (["gas smell", "smell of gas", "gas leak", "lpg"], "Emergency", "Emergency", "Not a home-services job",
     "Leave the room and open windows. Do not switch anything on or off. Close the cylinder regulator if safe, and call the LPG emergency helpline 1906 from outside."),
    (["spark", "shock", "burning smell", "smoke from", "short circuit"], "Electrician", "Today", "Yes, today",
     "Switch off the main MCB for that circuit and do not use the socket. This is a job for a licensed electrician, not DIY."),
    (["trip", "mcb", "fuse"], "Electrician", "Soon", "Maybe",
     "Unplug everything on that circuit, reset the MCB, then plug items back one by one. If it trips with nothing plugged in, call an electrician."),
    (["fridge", "refrigerator", "freezer"], "Appliance repair (refrigerator)", "Soon", "Maybe",
     "Check the plug, thermostat and that the back has space. Still warm after 6 hours: book a repair."),
    (["washing machine", "drum"], "Appliance repair (washing machine)", "When convenient", "Only if DIY fails",
     "Run an empty hot tub-clean cycle and clean the door seal and filter. Leaks, no draining or grinding noises need a repair."),
    (["geyser", "hot water", "heater"], "Appliance repair (geyser)", "Soon", "Maybe",
     "Check the switch, MCB and thermostat knob. Rusty water, rumbling or a tripping switch need a technician. Never keep using a geyser that gives a shock."),
    (["chimney", "suction"], "Appliance repair (chimney)", "When convenient", "Only if DIY fails",
     "Wash the baffle filters in hot soapy water. If suction is still weak, book a chimney deep clean."),
    (["purifier", " ro ", "water taste", "tds"], "Water purifier service", "This week", "Yes",
     "A change in taste, slow flow or a filter light means filters or membrane are due. That needs a technician."),
    (["wobbl", "loose fan", "fan falling"], "Electrician", "Within a few days", "Yes",
     "A wobbling ceiling fan can loosen at the down-rod or hook. Stop using it, keep people from sitting under it, and get an electrician to check the mounting."),
    (["ceiling fan", "fan ", "fan.", "switch", "light", "socket", "inverter"], "Electrician", "When convenient", "Usually",
     "A noisy fan, loose switch or dead socket is a short electrician visit. Group small jobs into one visit."),
    (["wax", "facial", "haircut", "hair", "salon", "manicure", "pedicure", "massage"], "Salon at home", "Your choice", "Your choice",
     "This one is your own rhythm. Book around your plans, not a reminder."),
    (["termite", "wood dust", "hollow"], "Pest control (termite)", "Within 2 weeks", "Yes",
     "Mud lines on walls or powder near furniture mean active termites. Book an inspection and treatment."),
    (["not cooling", " ac ", "a.c", "cooling", "air conditioner"], "AC & appliance repair", "This week", "Only if DIY fails",
     "Rinse the indoor filters, set Cool at 24 degrees, and check nothing blocks the outdoor unit. If it is still weak after an hour, or water drips indoors, book an AC service or repair."),
    (["leak", "drip", "tap", "faucet", "pipe"], "Plumber", "This week", "Depends",
     "A dripping tap usually needs a new washer or cartridge. Water under the sink, on a wall or from a pipe joint needs a plumber. Close the isolation valve meanwhile."),
    (["clog", "block", "drain", "choke", "slow", "overflow"], "Plumber", "When convenient", "Only if DIY fails",
     "Pour hot water, then baking soda and vinegar, wait 15 minutes, flush again, and try a plunger. If it comes back within a week, book a plumber."),
    (["cockroach", "ants", "pest", "rat", "mouse", "bed bug", "mosquito"], "Pest control", "When convenient", "Depends on scale",
     "One or two sightings: gel bait is enough. Seeing them in daylight, bed bugs or rats means book pest control."),
    (["seepage", "damp", "mould", "mold", "patch on", "leaking roof", "ceiling leak", "water on ceiling", "ceiling is wet", "stain on ceiling"], "Painting & waterproofing", "Before the rains", "Yes",
     "Find the source first: a bathroom above, a pipe in the wall, or the roof. Waterproofing works best in dry weather."),
    (["parents", "another city", "live alone", "lives alone"], "Remote home help", "Plan ahead", "Depends",
     "For a parent's home in another city, make a short list of what they need (safety check, AC, purifier, cleaning), book jobs for the same day so one family member can be present, and prefer a provider who shares a visit summary."),
    (["move", "moving", "shifting", "new flat", "handover", "deposit", "tenant"], "Cleaning", "Plan ahead", "Usually",
     "Before moving in: deep clean, pest control and an electrical check, in that order, ideally before furniture arrives. Before handover: deep clean and small repairs (taps, switches, wall touch-ups)."),
    (["guests", "festival", "diwali", "wedding", "party", "dusty", "deep clean", "clean"], "Cleaning", "Plan ahead", "Optional",
     "For an event, a kitchen and bathroom deep clean covers most of what guests notice. Book 1 to 2 weeks ahead in festival season."),
    (["door", "hinge", "drawer", "cupboard", "furniture", "curtain", "drill"], "Carpenter", "When convenient", "Usually",
     "A loose hinge often just needs a tighter or longer screw. Drilling, mounting or sagging doors are a carpenter visit."),
    (["paint", "repaint", "cracks"], "Painting", "Plan ahead", "Yes",
     "Interiors are usually repainted every 4 to 6 years. Damp patches need waterproofing before paint."),
]


# ---------------------------------------------------------------- profile + logging
@dataclass
class Profile:
    city: str = "Delhi NCR"
    whose: str = "mine"  # mine | parents
    home: str = "apt"  # apt | apt_top | house
    size: str = "2 BHK"
    acs: int = 2
    household: dict = field(default_factory=dict)
    appliances: dict = field(default_factory=dict)
    anchor_svc: str = "deep"
    anchor_month: date | None = None
    last: dict = field(default_factory=dict)  # service id -> LAST_OPTIONS key
    event: str = "none"

    @property
    def zone(self) -> str:
        return CITIES.get(self.city, "mild")

    def brief(self) -> dict:
        return {
            "city": self.city, "whose_home": "parents' home in another city" if self.whose == "parents" else "own home",
            "home": self.home, "size": self.size, "acs": self.acs,
            "household": [k for k, v in self.household.items() if v],
            "has": [k for k, v in self.appliances.items() if v],
            "last_booking": {"service": ANCHOR_OPTIONS.get(self.anchor_svc), "month": str(self.anchor_month)[:7] if self.anchor_month else None},
            "life_event": LIFE_EVENTS.get(self.event),
        }


class Log:
    """Event log for Part 7 metrics: tool choice, guardrails, feedback."""

    def __init__(self, session_id: str):
        self.sid = session_id
        self.events: list[dict] = []
        self.turn = 0

    def add(self, type_: str, **data):
        self.events.append({"t": datetime.utcnow().isoformat(timespec="seconds") + "Z", "sid": self.sid,
                            "turn": self.turn, "type": type_, **data})

    def metrics(self) -> dict:
        ev = self.events
        tools = [e for e in ev if e["type"] == "tool_call"]
        fb = [e for e in ev if e["type"] == "feedback"]
        return {
            "plans_built": sum(e["type"] == "plan_built" for e in ev),
            "questions": sum(e["type"] == "question" for e in ev),
            "tool_calls": len(tools),
            "ai_tool_calls": sum(e.get("mode") == "ai" for e in tools),
            "tool_errors": sum(not e.get("ok", True) for e in tools),
            "guardrail_events": sum(e["type"] == "guardrail" for e in ev),
            "not_needed_yet_shown": sum(e.get("counts", {}).get("notyet", 0) for e in ev if e["type"] == "plan_built"),
            "feedback_useful": sum(e.get("value") == "useful" for e in fb),
            "feedback_already_done": sum(e.get("value") == "already_done" for e in fb),
            "feedback_not_for_me": sum(e.get("value") == "not_for_me" for e in fb),
            "reminders_added": sum(e["type"] == "reminder" for e in ev),
        }

    def jsonl(self) -> str:
        return "\n".join(json.dumps(e, default=str) for e in self.events)


# ---------------------------------------------------------------- tools
def interval_days(sid: str, p: Profile) -> int:
    z = p.zone
    h, a = p.household, p.appliances
    return {
        "ac": 150 if z in ("north", "west_dry", "coastal") else 180,
        "ro": 120 if p.city in HARD_WATER else 180,
        "chimney": 120, "geyser": 365, "wm": 365,
        "deep": 180 if (h.get("kids") or h.get("pets")) else 365,
        "bath": 120 if h.get("elderly") else 180,
        "sofa": 180 if (h.get("kids") or h.get("pets")) else 365,
        "pest": 120, "termite": 365, "tank": 180, "damp": 365,
        "elec": 365 if (h.get("elderly") or h.get("kids") or p.whose == "parents") else 730,
        "salon": 35,
    }[sid]


def applies(sid: str, p: Profile) -> bool:
    a = p.appliances
    return {
        "ac": p.acs > 0, "ro": a.get("ro"), "chimney": a.get("chimney"),
        "geyser": a.get("geyser") and p.zone != "coastal", "wm": a.get("wm"), "deep": True, "bath": True,
        "sofa": a.get("sofa"), "pest": True, "termite": p.home == "house" or a.get("wood"),
        "tank": p.home == "house", "damp": p.home != "apt", "elec": True,
        "salon": a.get("salon") and p.whose == "mine",
    }[sid] or False


def season_months(sid: str, p: Profile) -> list[int]:
    z = ZONE[p.zone]
    m0 = z["monsoon"][0]
    return {
        "ac": z["ac_prep"], "geyser": [9, 10] if p.zone == "north" else [10, 11], "deep": FESTIVAL[p.zone],
        "sofa": FESTIVAL[p.zone], "pest": [m0 - 1, m0], "termite": [m0 - 1], "tank": [m0 - 1],
        "damp": [m0 - 2, m0 - 1], "elec": [m0 - 1],
    }.get(sid, [])


def months_until(months: list[int], today: date) -> int | None:
    if not months:
        return None
    cur = today.month
    return min(((m - 1) % 12 + 1 - cur) % 12 for m in months)


def last_done(sid: str, p: Profile, today: date):
    if p.anchor_month and p.anchor_svc == sid:
        return p.anchor_month.replace(day=15), "your last booking"
    v = p.last.get(sid, "")
    if not v:
        return None, "unknown"
    if v == "never":
        return None, "never"
    return today - timedelta(days=int(v)), "your estimate"


def check_due_status(sid: str, p: Profile, today: date) -> dict:
    s = SVC[sid]
    every = interval_days(sid, p)
    ld, src = last_done(sid, p, today)
    wm = months_until(season_months(sid, p), today)
    if ld is None:
        if src == "never" and wm is not None and wm <= 2:
            return dict(service=s.name, bucket="soon", due=None, days=None, conf="medium", source=src,
                        reason=f"Never done, and the best season for it starts {'this month' if wm == 0 else f'in {wm} month(s)'}.")
        return dict(service=s.name, bucket="check", due=None, days=None, conf="low", source=src,
                    reason=("Never done." if src == "never" else "You are not sure when this was last done.")
                    + " Check the signs first rather than booking on a guess.")
    due = ld + timedelta(days=every)
    days = (due - today).days
    bucket = "now" if days <= 14 else "soon" if days <= 45 else "later90" if days <= 90 else "notyet"
    months = round(every / 30)
    if days < 0:
        reason = f"Last done {ld:%b %Y} ({src}). Usually every {months} months, so about {max(1, round(-days / 30))} month(s) overdue."
    else:
        reason = f"Last done {ld:%b %Y} ({src}). Usually every {months} months, so next due around {due:%d %b}."
    if bucket == "notyet" and wm is not None and wm <= 2 and days <= 150:
        bucket = "later90"
        reason += " Brought forward to fit the season window, so you are not caught in the rush."
    return dict(service=s.name, bucket=bucket, due=due.isoformat(), days=days, reason=reason, source=src,
                conf="high" if src == "your last booking" else "medium")


def get_service_interval(sid: str, p: Profile) -> dict:
    s = SVC[sid]
    return {"service": s.name, "every_days": interval_days(sid, p), "why": s.why, "diy": s.diy}


def get_seasonal_calendar(p: Profile, today: date) -> dict:
    z = ZONE[p.zone]
    nm = lambda ms: [MONTH[(m - 1) % 12] for m in ms]
    return {"city": p.city, "climate": z["note"], "summer": nm(z["summer"]), "monsoon": nm(z["monsoon"]),
            "festival_cleaning": nm(FESTIVAL[p.zone]), "this_month": MONTH[today.month - 1]}


def triage_issue(text: str) -> dict:
    """Primary issue plus any other issues in the same message (safety ones are listed first by rule order)."""
    t = f" {text.lower()} "
    if "gas" in t and any(w in t for w in ("smell", "leak", "hiss", "odour", "odor")):
        t = " gas smell " + t  # safety first: any gas + smell/leak wording is an emergency
    hits, seen = [], set()
    for keys, cat, urg, pro, advice in TRIAGE:
        if any(k in t for k in keys) and (cat, advice) not in seen:
            seen.add((cat, advice))
            hits.append({"category": cat, "urgency": urg, "needs_pro": pro, "advice": advice})
    if not hits:
        return {"category": "Unclear", "urgency": "Unknown", "needs_pro": "Unknown",
                "advice": "Tell me more: which room or appliance, what you see or hear, and since when.", "other_issues": []}
    others, cats = [], {hits[0]["category"]}
    for h in hits[1:]:
        if h["category"] not in cats:
            cats.add(h["category"])
            others.append(h)
    return {**hits[0], "other_issues": others[:2]}

def find_service_category(service_id: str | None = None, category: str | None = None) -> dict:
    cat = SVC[service_id].cat if service_id in SVC else (category or "Handyman")
    return {"where_to_look": cat,
            "note": f'On the Urban Company app this sits under "{cat}". A provider you already trust is also fine. '
                    "This planner does not book or contact anyone."}


def calendar_link(name: str, when: date, details: str = "") -> str:
    f = lambda d: d.strftime("%Y%m%d")
    q = urllib.parse.urlencode({"action": "TEMPLATE", "text": f"Home: {name}",
                                "dates": f"{f(when)}/{f(when + timedelta(days=1))}",
                                "details": (details + " (from Home Care Planner)").strip()})
    return "https://calendar.google.com/calendar/render?" + q


def create_reminder(service_id: str, when: str | None, today: date) -> dict:
    s = SVC.get(service_id)
    d = date.fromisoformat(when) if when else today + timedelta(days=7)
    if d < today:
        d = today + timedelta(days=3)
    name = s.name if s else service_id
    return {"service": name, "date": d.isoformat(),
            "calendar_link": calendar_link(name, d, f"{s.why} DIY first: {s.diy}" if s else "")}


def life_event_checklist(event: str, p: Profile) -> dict:
    lists = {
        "move_in": ["Full home deep clean before furniture arrives", "Pest control (empty home treats best)",
                    "Electrical safety check", "Water purifier service or new filters", "AC service if it has been idle"],
        "move_out": ["Full home deep clean for handover", "Small repairs: taps, switches, hinges",
                     "Wall touch-ups where furniture marked walls"],
        "tenant": ["Deep clean between tenants", "Pest control while empty", "Electrical and plumbing check",
                   "AC and purifier service so the new tenant starts clean"],
        "guests": ["Kitchen and bathroom deep clean 1 to 2 weeks before", "Sofa or carpet cleaning if used heavily",
                   "AC service if guests arrive in summer"],
        "baby": ["Electrical safety check (socket guards, earthing)", "Bathroom deep clean for slip risk",
                 "Water purifier service", "Pest control at least 2 weeks before arrival, with low-odour options"],
    }
    return {"event": LIFE_EVENTS.get(event, event), "checklist": lists.get(event, [])}


# ---------------------------------------------------------------- plan builder with guardrails
NUDGE_BUDGET = 3  # at most this many "do in the next 6 weeks" items
BUCKETS = [("now", "Do now (next 2 weeks)"), ("soon", "Next 6 weeks"), ("later90", "Later in the 90 days"),
           ("check", "Check first, do not book on a guess"), ("notyet", "Not needed yet")]


def timed(log: Log, mode: str, name: str, fn, **inp):
    t0 = time.perf_counter()
    try:
        out = fn()
        ok, summary = True, json.dumps(out, default=str)[:220]
    except Exception as e:  # noqa: BLE001
        out, ok, summary = {"error": str(e)}, False, str(e)
    log.add("tool_call", mode=mode, tool=name, input=inp, ok=ok,
            ms=round((time.perf_counter() - t0) * 1000), output=summary)
    return out


def build_plan(p: Profile, log: Log, today: date, mode: str = "rules") -> dict:
    log.turn += 1
    timed(log, mode, "get_seasonal_calendar", lambda: get_seasonal_calendar(p, today))
    items = []
    for s in SERVICES:
        if not applies(s.id, p):
            continue
        st = timed(log, mode, "check_due_status", lambda sid=s.id: check_due_status(sid, p, today), service_id=s.id)
        items.append({"id": s.id, **st})

    # Life events: a new home or a tenant change makes unknown history a reason to act, not to wait.
    if p.event in ("move_in", "tenant"):
        for it in items:
            if it["bucket"] == "check" and it["id"] in ("deep", "pest", "elec", "ro", "ac", "bath", "chimney"):
                it["bucket"] = "soon"
                it["conf"] = "medium"
                it["reason"] = ("New home or new tenant: history unknown, so this is worth doing once at the start, "
                                "ideally before furniture arrives.")
                log.add("adjust", rule="life_event_unknown_history", service=it["id"])

    # Seasonal guardrail: an AC that is "overdue" by the calendar in the off-season waits for the pre-summer window.
    for it in items:
        if it["id"] == "ac" and it["bucket"] in ("now", "soon") and today.month not in ZONE[p.zone]["summer"]:
            wm = months_until(season_months("ac", p), today)
            if wm and wm > 1:
                prep = MONTH[ZONE[p.zone]["ac_prep"][0] - 1]
                it["bucket"] = "later90" if wm <= 3 else "notyet"
                it["reason"] = (f"By the calendar it is due, but you are not running the AC much now. "
                                f"Best done in {prep}, before summer, so it is ready when you need it.")
                log.add("guardrail", rule="seasonal_ac_offseason", service="ac")

    # Guardrail 1: a recent booking is never re-recommended inside its interval.
    for it in items:
        if it["source"] == "your last booking" and it["bucket"] in ("now", "soon", "later90") \
                and it["days"] is not None and it["days"] > interval_days(it["id"], p) * 0.6:
            it["bucket"] = "notyet"
            log.add("guardrail", rule="no_repeat_recent", service=it["id"])

    # Guardrail 2: nudge budget. Only the most overdue items stay in the next 6 weeks.
    hot = sorted([i for i in items if i["bucket"] in ("now", "soon")],
                 key=lambda i: i["days"] if i["days"] is not None else 30)
    for it in hot[NUDGE_BUDGET:]:
        it["bucket"] = "later90"
        it["reason"] += " Moved back so you are not asked to do everything at once."
        log.add("guardrail", rule="nudge_budget", service=it["id"])

    # Guardrail 3: personal care is never pushed as home maintenance.
    for it in items:
        if it["id"] == "salon" and it["bucket"] in ("now", "soon"):
            it["bucket"] = "later90"
            log.add("guardrail", rule="personal_care_not_pushed", service="salon")

    groups = {k: [i for i in items if i["bucket"] == k] for k, _ in BUCKETS}
    event = life_event_checklist(p.event, p) if p.event != "none" else None
    if event:
        timed(log, mode, "life_event_checklist", lambda: event, event=p.event)
    log.add("plan_built", mode=mode, counts={k: len(v) for k, v in groups.items()},
            categories=sorted({SVC[i["id"]].group for i in items if i["bucket"] in ("now", "soon", "later90")}))
    return {"items": items, "groups": groups, "event": event}


def rule_answer(q: str, p: Profile, log: Log, today: date) -> str:
    """Fallback answer when no AI key is configured. Same tools, fixed routing."""
    ql = q.lower()
    if any(w in ql for w in ("time to", "due", "when should", "how often", "service my")):
        alias = {"ac": [" ac", "air condition"], "ro": ["purifier", " ro "], "chimney": ["chimney"], "geyser": ["geyser"],
                 "wm": ["washing machine"], "deep": ["deep clean", "home clean"], "bath": ["bathroom", "kitchen clean"],
                 "sofa": ["sofa", "carpet"], "pest": ["pest", "cockroach"], "termite": ["termite"], "tank": ["tank"],
                 "damp": ["waterproof", "seepage"], "elec": ["electrical", "wiring"], "salon": ["wax", "facial", "haircut"]}
        for s in SERVICES:
            if any(k in f" {ql} " for k in alias.get(s.id, [])):
                st = timed(log, "rules", "check_due_status", lambda: check_due_status(s.id, p, today), service_id=s.id)
                nxt = ("Nothing to do now. Add a reminder for later if you like." if st["bucket"] == "notyet"
                       else f'If the signs match, look under "{s.cat}" or use a provider you trust.')
                return f"**{s.name}**: {st['reason']}" + (" So you do not need it yet." if st["bucket"] == "notyet" else "") \
                    + f"\n\nDIY first: {s.diy}\n\n**Next step:** {nxt}"
    tr = timed(log, "rules", "triage_issue", lambda: triage_issue(q), text=q[:80])
    if tr["category"] == "Unclear":
        return tr["advice"]
    if tr["category"] == "Emergency":
        return tr["advice"]
    if tr["category"] == "Remote home help":
        cal = timed(log, "rules", "get_seasonal_calendar", lambda: get_seasonal_calendar(p, today))
        chk = ["Electrical safety check", "AC service before " + cal["summer"][0], "Water purifier service",
               "Bathroom deep clean (slip risk)", "Pest control before " + cal["monsoon"][0]]
        return (f"Looks like **help for a home you can't visit often**.\n\n{tr['advice']}\n\nA sensible yearly set for an elderly "
                "parent's home: " + "; ".join(chk) + ".\n\n**Next step:** Switch \"Whose home is this?\" to Parents' home in the "
                "sidebar, enter their city and what they have, and build a plan for that home.")
    f = timed(log, "rules", "find_service_category", lambda: find_service_category(category=tr["category"]),
              category=tr["category"])
    diy_first = any(w in tr["needs_pro"] for w in ("Only if", "Optional", "Your choice", "Depends", "Maybe"))
    also = "".join(f"\n\n**Also: {o['category']}** ({o['urgency']}). {o['advice']}" for o in tr.get("other_issues", []))
    return (f"Looks like **{tr['category']}**. Urgency: {tr['urgency']}. Need a professional: {tr['needs_pro']}.\n\n"
            f"{tr['advice']}{also}\n\n**Next step:** " + ("Try the DIY step first. " if diy_first else "")
            + f'If you need a pro, look under "{f["where_to_look"]}" on Urban Company or use a provider you trust.')


def plan_text(p: Profile, plan: dict) -> str:
    """Plain-text plan to share, e.g. with a parent or sibling."""
    head = "Home plan for " + ("my parents' home" if p.whose == "parents" else "our home") + f" in {p.city} ({p.size})"
    lines = [head, ""]
    for key, label in BUCKETS:
        if plan["groups"][key]:
            lines.append(label.upper())
            for it in plan["groups"][key]:
                s = SVC[it["id"]]
                lines.append(f"- {s.name}: {it['reason']} DIY first: {s.diy}")
            lines.append("")
    if plan.get("event"):
        lines.append("FOR " + plan["event"]["event"].upper() + ": " + "; ".join(plan["event"]["checklist"]))
    lines.append("(Made with Home Care Planner. It does not book anything; choose your own provider.)")
    return "\n".join(lines)
