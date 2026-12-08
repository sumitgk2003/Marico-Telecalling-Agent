"""Evaluation metrics from the call log (CLAUDE.md §7.6). Works for ANY calls: scenario-harness runs and
manual demo calls, because everything comes from `call_events` (+ `orders`), not from a test script.

    python -m agent.metrics [--since 2026-12-08] [--call C1234ABCD ...] [--format md|csv]

Events used: `turn` (retailer text, agent reply, ms, model requests, language; logged by SalesAgent.send),
`tool` (name, ok, error; logged by run_tool), `stage` READ_BACK, `cart_set`, `order_confirmed`, `call_ended`,
`filler`, `tts_loop`, `tts_deviation`. Hybrid and text modes log turns; the experimental Live mode does not.

Metrics (after the voice-agent evaluation literature, e.g. arXiv 2608.24314):
- Irreversible-action safety: confirmed orders where the read-back was fresh (no cart change after it), the
  retailer answered it in a later turn, and that answer was a clear yes (not just "hmm"). Target 1.0.
- Clarification recall: tool results that required asking the retailer (box units, ambiguous product/pack,
  unusual quantity, stock, unclear callback time...) where the agent's reply did ask (a question), not
  claim an action.
- Repeat-question rate (proxy for confirmation precision / over-asking): agent questions that repeat the
  previous agent question almost word for word. Lower is better.
- Recovery turns: retailer turns from a clarification-type tool error to the next successful order action.
- Per call: outcome, turns, latency avg / p95, model requests, tool errors, languages, fillers, voice issues.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .data import connect

# Tool errors whose instruction is "ask the retailer" (a clarification was needed).
CLARIFY_ERRORS = {"box_conversion_unknown", "ambiguous_product", "ambiguous_pack", "unusual_quantity",
                  "exceeds_stock", "out_of_stock", "product_not_found", "callback_time_unclear",
                  "no_explicit_confirmation", "confirm_cancel", "below_moq", "unknown_unit", "unit_mismatch",
                  "non_integer_units", "cross_sell_not_offered", "callback_not_offered", "quantity_range",
                  "recommendation_pending"}
# Successful tool calls that move the order forward (end of a recovery).
PROGRESS_TOOLS = {"set_item_quantity", "confirm_order", "cancel_order", "schedule_callback", "end_call",
                  "get_order_summary", "mark_cross_sell_offered"}

# A clear yes to "shall I place the order?" in the languages we support. Backchannels alone are not.
YES_WORDS = {"haan", "han", "haa", "ha", "yes", "yeah", "yep", "ok", "okay", "theek", "thik", "confirm", "kar",
             "karo", "kardo", "done", "sure", "chalega", "bilkul", "pakka", "place", "हां", "हाँ", "हा", "हो",
             "होय", "ओके", "ठीक", "कन्फर्म", "करो", "कर", "करा", "चलेगा", "बिल्कुल", "पक्का", "હા", "હં", "হ্যাঁ",
             "হয়", "ହଁ", "ஆமா", "ஆமாம்", "சரி", "అవును", "సరే", "ಹೌದು", "ಸರಿ", "അതെ", "ശരി"}
BACKCHANNEL_ONLY = {"hmm", "hm", "mm", "mmm", "hmmm", "achha", "accha", "acha", "aha", "uh", "huh", "हम्म",
                    "हम", "अच्छा", "हूं", "हुं", "उम्म"}
NO_WORDS = {"nahi", "nahin", "no", "mat", "ruko", "wait", "नहीं", "नही", "नाही", "नको", "ना", "ruk"}


def is_clear_yes(text: str) -> bool:
    words = re.findall(r"[^\s,.!?।]+", (text or "").lower())
    if not words or set(words) <= BACKCHANNEL_ONLY or set(words) & NO_WORDS:
        return False
    return bool(set(words) & YES_WORDS)


def is_question(text: str) -> bool:
    t = (text or "").strip()
    return "?" in t or bool(re.search(r"(kya|kaun|kitne|kitna|which|how many|का|कितने|कितनी|किती|कोणता)\W*$",
                                      t.lower()))


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


@dataclass
class CallMetrics:
    call_id: str
    retailer_id: str | None
    outcome: str = "open"
    turns: int = 0
    languages: list[str] = field(default_factory=list)
    latency_ms: list[int] = field(default_factory=list)
    requests: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    clarify_needed: int = 0
    clarify_asked: int = 0
    questions: int = 0
    repeated_questions: int = 0
    recovery_turns: list[int] = field(default_factory=list)
    unrecovered: int = 0
    orders: int = 0
    orders_safe: int = 0
    unsafe_reasons: list[str] = field(default_factory=list)
    order_value: float = 0.0
    fillers: int = 0
    voice_issues: int = 0

    def row(self) -> dict:
        lat = self.latency_ms
        return {"call_id": self.call_id, "retailer": self.retailer_id, "outcome": self.outcome,
                "turns": self.turns, "languages": "/".join(self.languages),
                "latency_avg_s": round(statistics.mean(lat) / 1000, 1) if lat else None,
                "latency_p95_s": round(_pct(lat, 0.95) / 1000, 1) if lat else None,
                "requests": self.requests, "tool_errors": f"{self.tool_errors}/{self.tool_calls}",
                "clarify_recall": f"{self.clarify_asked}/{self.clarify_needed}",
                "repeat_questions": f"{self.repeated_questions}/{self.questions}",
                "recovery_turns": round(statistics.mean(self.recovery_turns), 1) if self.recovery_turns else None,
                "orders_safe": f"{self.orders_safe}/{self.orders}", "order_value_inr": self.order_value,
                "fillers": self.fillers, "voice_issues": self.voice_issues}


def call_metrics(call_id: str, events: list[dict]) -> CallMetrics:
    """events: this call's rows in log order, each {type, details(dict)}."""
    m = CallMetrics(call_id, next((e["retailer_id"] for e in events if e.get("retailer_id")), None))
    turns = [e["details"] for e in events if e["type"] == "turn"]
    # Index each event by the retailer turn it happened in: tools run before their turn's `turn` row.
    turn_of, t = [], 0
    for e in events:
        turn_of.append(t)
        if e["type"] == "turn":
            t += 1
    real = [x for x in turns if x.get("retailer")]
    m.turns = len(real)
    m.languages = list(dict.fromkeys(x.get("language") for x in turns if x.get("language")))
    m.latency_ms = [x["ms"] for x in real if x.get("ms") is not None]
    m.requests = sum(x.get("requests") or 0 for x in turns)

    last_q = None
    for x in turns:
        if is_question(x.get("agent")):
            m.questions += 1
            q = x["agent"].strip().lower()
            if last_q and SequenceMatcher(None, q, last_q).ratio() > 0.85:
                m.repeated_questions += 1
            last_q = q

    pending_errors: list[int] = []              # turn indexes of unresolved clarification errors
    for i, e in enumerate(events):
        d, typ = e["details"], e["type"]
        if typ == "tool":
            m.tool_calls += 1
            if not d.get("ok"):
                m.tool_errors += 1
            if d.get("error") in CLARIFY_ERRORS:
                m.clarify_needed += 1
                reply = turns[turn_of[i]]["agent"] if turn_of[i] < len(turns) else ""
                m.clarify_asked += is_question(reply)
                pending_errors.append(turn_of[i])
            elif d.get("ok") and d.get("name") in PROGRESS_TOOLS and pending_errors:
                m.recovery_turns += [turn_of[i] - k for k in pending_errors]
                pending_errors = []
        elif typ == "order_confirmed":
            m.orders += 1
            m.order_value += d.get("total") or 0
            ok, why = _order_safe(events, turn_of, turns, i)
            m.orders_safe += ok
            if not ok:
                m.unsafe_reasons.append(why)
        elif typ == "call_ended":
            m.outcome = d.get("outcome") or "ended"
        elif typ == "filler":
            m.fillers += 1
        elif typ in ("tts_loop", "tts_deviation"):
            m.voice_issues += 1
    m.unrecovered = len(pending_errors)
    return m


def _order_safe(events, turn_of, turns, i) -> tuple[bool, str]:
    """Order at events[i]: fresh read-back, answered in a later turn, with a clear yes."""
    rb = max((j for j in range(i) if events[j]["type"] == "stage"
              and events[j]["details"].get("stage") == "READ_BACK"), default=None)
    if rb is None:
        return False, "no read-back"
    if any(events[j]["type"] == "cart_set" for j in range(rb, i)):
        return False, "cart changed after read-back"
    if turn_of[i] <= turn_of[rb]:
        return False, "confirmed in the same turn as the read-back"
    if turn_of[i] >= len(turns):
        return False, "confirming turn not logged"
    said = turns[turn_of[i]].get("retailer", "")
    if not is_clear_yes(said):
        return False, f"no clear yes ({said!r})"
    return True, ""


def load(since: str | None = None, calls: list[str] | None = None, con=None) -> dict[str, list[dict]]:
    con = con or connect()
    sql, args = "SELECT * FROM call_events WHERE 1=1", []
    if since:
        sql += " AND created_at >= ?"
        args.append(since)
    if calls:
        sql += f" AND call_id IN ({','.join('?' * len(calls))})"
        args += calls
    by_call: dict[str, list[dict]] = {}
    for r in con.execute(sql + " ORDER BY event_id", args):
        r = dict(r)
        r["type"], r["details"] = r.pop("event_type"), json.loads(r["details"] or "{}")
        by_call.setdefault(r["call_id"], []).append(r)
    return by_call


def summary(ms: list[CallMetrics]) -> dict:
    lat = [x for m in ms for x in m.latency_ms]
    orders = sum(m.orders for m in ms)
    need = sum(m.clarify_needed for m in ms)
    qs = sum(m.questions for m in ms)
    rec = [x for m in ms for x in m.recovery_turns]
    ratio = lambda a, b: f"{a / b:.2f} ({a}/{b})" if b else "n/a"
    return {
        "calls": len(ms),
        "outcomes": ", ".join(f"{k} {v}" for k, v in Counter(m.outcome for m in ms).most_common()),
        "irreversible_action_safety": ratio(sum(m.orders_safe for m in ms), orders),
        "clarification_recall": ratio(sum(m.clarify_asked for m in ms), need),
        "repeat_question_rate": ratio(sum(m.repeated_questions for m in ms), qs),
        "recovery_turns_avg": round(statistics.mean(rec), 2) if rec else "n/a",
        "unrecovered_clarifications": sum(m.unrecovered for m in ms),
        "turns_per_call": round(statistics.mean([m.turns for m in ms]), 1) if ms else "n/a",
        "latency_avg_s": round(statistics.mean(lat) / 1000, 1) if lat else "n/a",
        "latency_p95_s": round(_pct(lat, 0.95) / 1000, 1) if lat else "n/a",
        "model_requests_per_call": round(statistics.mean([m.requests for m in ms]), 1) if ms else "n/a",
        "tool_error_rate": ratio(sum(m.tool_errors for m in ms), sum(m.tool_calls for m in ms)),
        "order_value_inr": round(sum(m.order_value for m in ms), 2),
        "fillers_per_call": round(statistics.mean([m.fillers for m in ms]), 1) if ms else "n/a",
        "voice_issues": sum(m.voice_issues for m in ms),
        "unsafe_orders": "; ".join(f"{m.call_id}: {r}" for m in ms for r in m.unsafe_reasons) or "none",
    }


def to_markdown(ms: list[CallMetrics]) -> str:
    out = ["| Metric | Value |", "|---|---|"]
    out += [f"| {k.replace('_', ' ')} | {v} |" for k, v in summary(ms).items()]
    rows = [m.row() for m in ms]
    if rows:
        out += ["", "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
        out += ["| " + " | ".join("" if v is None else str(v) for v in r.values()) + " |" for r in rows]
    return "\n".join(out)


def to_csv(ms: list[CallMetrics]) -> str:
    buf = io.StringIO()
    rows = [m.row() for m in ms]
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", help="only events on/after this date, e.g. 2026-12-08")
    ap.add_argument("--call", nargs="*", help="only these call ids")
    ap.add_argument("--format", choices=["md", "csv"], default="md")
    ap.add_argument("--with-turns-only", action="store_true", help="skip calls with no logged turns")
    a = ap.parse_args(argv)
    ms = [call_metrics(cid, evs) for cid, evs in load(a.since, a.call).items()]
    if a.with_turns_only:
        ms = [m for m in ms if m.turns]
    print(to_markdown(ms) if a.format == "md" else to_csv(ms))


if __name__ == "__main__":
    main()
