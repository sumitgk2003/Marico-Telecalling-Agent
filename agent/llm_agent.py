"""Gemini text agent: conversation by the LLM, decisions by `SalesTools`.

`TOOL_DECLARATIONS` is plain JSON Schema so the same list can be reused by the
Gemini Live (voice) session later.
"""
from __future__ import annotations

import json
import re
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from .data import ROOT
from .prompts import CALL_CONNECTED, build_system_prompt
from .language import is_english, is_indic, fix_stt, reply_language_problem
from .tools import LLM_TOOLS, SalesTools

load_dotenv(ROOT / ".env")
log = logging.getLogger("llm")

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_TOOL_ROUNDS = 8          # tool-call rounds allowed inside one retailer turn
RETRY_DELAYS = (2, 5, 10, 20, 40)


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


TOOL_DECLARATIONS = [
    {"name": "verify_identity",
     "description": "Record whether the person on the phone confirmed they are from the named shop. "
                    "Call this right after they confirm or deny. Required before any history or order tool.",
     "parameters": _obj({
         "is_correct_retailer": {"type": "boolean", "description": "true if they confirmed they are from the shop."},
         "note": {"type": "string", "description": "Optional short note, e.g. what they said."}},
         ["is_correct_retailer"])},
    {"name": "get_recommendations",
     "description": "Products this retailer is due to reorder, with last order quantity, suggested "
                    "quantity (already capped by stock), regularly bought items that are out of stock, "
                    "and at most one cross-sell candidate.",
     "parameters": _obj({"top_n": {"type": "integer", "description": "How many items (default 3)."}})},
    {"name": "search_products",
     "description": "Find catalogue products by spoken name, brand or pack size (e.g. 'parachute 500', "
                    "'saffola gold 1 litre'). Returns all best matches with sku_id, price and available stock.",
     "parameters": _obj({"query": {"type": "string"}}, ["query"])},
    {"name": "set_item_quantity",
     "description": "Add or change one product in the order: SETS the quantity (replaces, never adds); "
                    "0 removes it. Call this directly whenever the retailer names a product and quantity; "
                    "it finds the product itself. Pass the unit the retailer actually said; the tool "
                    "converts or rejects it. Nothing is in the order unless this returns ok=true.",
     "parameters": _obj({
         "product": {"type": "string", "description": "sku_id if you have it, otherwise the product as the "
                                                      "retailer said it, with brand and pack size "
                                                      "(e.g. 'Parachute 500 ml')."},
         "quantity": {"type": "number", "description": "The number the retailer said."},
         "unit": {"type": "string", "description": "Unit as said: piece, bottle, pack, dozen, litre, kg, "
                                                   "box, carton, peti, etc. Default piece."},
         "confirmed_unusual": {"type": "boolean", "description": "true only after the tool returned "
                                                                 "unusual_quantity and the retailer confirmed "
                                                                 "the number."}},
         ["product", "quantity"])},
    {"name": "view_cart",
     "description": "Current order lines and total value. Use for your own reference.",
     "parameters": _obj({})},
    {"name": "get_order_summary",
     "description": "Get the final read-back. Read every line and the total to the retailer, then ask "
                    "for a clear yes. Must be called again after any change.",
     "parameters": _obj({})},
    {"name": "confirm_order",
     "description": "Place the order with the distributor. Only after get_order_summary was read out and the "
                    "retailer explicitly said yes to it.",
     "parameters": _obj({"retailer_said_yes": {"type": "boolean"}}, ["retailer_said_yes"])},
    {"name": "mark_cross_sell_offered",
     "description": "Record that you offered the one cross-sell product, and whether they accepted.",
     "parameters": _obj({"accepted": {"type": "boolean"}}, ["accepted"])},
    {"name": "schedule_callback",
     "description": "Schedule a callback when the retailer is busy or asks to be called later.",
     "parameters": _obj({
         "when": {"type": "string", "description": "When to call back, as specific as they said, "
                                                   "e.g. 'tomorrow 5 PM'."},
         "reason": {"type": "string"}}, ["when"])},
    {"name": "log_complaint",
     "description": "Record a complaint about a previous order, delivery, product or price. Escalates to a sales rep.",
     "parameters": _obj({
         "description": {"type": "string", "description": "What went wrong, in English."},
         "related_sku": {"type": "string", "description": "sku_id if a product is involved."},
         "order_reference": {"type": "string", "description": "Order or invoice reference if given."}},
         ["description"])},
    {"name": "escalate_to_human",
     "description": "Hand a question about Marico business (order, delivery, restock, scheme, payment) to a "
                    "human sales rep, or when the retailer asks for a person, is angry, or speech is unclear "
                    "twice. Never for off-topic questions (general knowledge, technology, personal): answer "
                    "those yourself in one polite sentence and return to the order.",
     "parameters": _obj({"reason": {"type": "string"}}, ["reason"])},
    {"name": "request_discount",
     "description": "Record a discount or scheme request. You can never approve discounts.",
     "parameters": _obj({"details": {"type": "string"}}, ["details"])},
    {"name": "set_do_not_call",
     "description": "The retailer asked not to be called again.",
     "parameters": _obj({"reason": {"type": "string"}})},
    {"name": "log_market_insight",
     "description": "Record market information the retailer shares, e.g. competitor offers or demand changes.",
     "parameters": _obj({"insight": {"type": "string"}}, ["insight"])},
    {"name": "cancel_order",
     "description": "The retailer wants to cancel the whole order. Never empty the order by setting items "
                    "to 0 one by one. First call: the tool tells you to check once and ask why; call again "
                    "with retailer_confirmed=true only after they clearly confirm.",
     "parameters": _obj({"reason": {"type": "string", "description": "Why, in a few words."},
                         "retailer_confirmed": {"type": "boolean"}})},
    {"name": "get_call_state",
     "description": "Where the call stands: stage, cart, cross-sell status and open items. Call it after a "
                    "complaint, an escalation or a language switch, before you continue.",
     "parameters": _obj({})},
    {"name": "suggest_products",
     "description": "The retailer asks what else to stock / what sells well / for new products. Returns "
                    "products they have never bought, in stock, ranked by what similar shops buy, with the "
                    "exact evidence to quote and a trial quantity.",
     "parameters": _obj({"top_n": {"type": "integer"}})},
    {"name": "end_call",
     "description": "Close the call. Always call this once the conversation is over.",
     "parameters": _obj({"outcome": {"type": "string", "enum": [
         "order_placed", "no_order", "order_cancelled", "callback", "escalated", "wrong_person",
         "do_not_call"]}},
         ["outcome"])},
]
assert [d["name"] for d in TOOL_DECLARATIONS] == LLM_TOOLS, "declarations out of sync with LLM_TOOLS"


def to_schema(js: dict) -> types.Schema:
    """JSON Schema dict -> Gemini Schema. The Live API ignores `parameters_json_schema` (the model then
    guesses argument names), so voice sessions must declare tools with `parameters=`."""
    out = {"type": js["type"].upper()}
    for k in ("description", "enum", "required"):
        if js.get(k):
            out[k] = js[k]
    if "properties" in js:
        out["properties"] = {k: to_schema(v) for k, v in js["properties"].items()}
    return types.Schema(**out)


def function_declarations() -> list[types.FunctionDeclaration]:
    return [types.FunctionDeclaration(name=d["name"], description=d["description"],
                                      parameters=to_schema(d["parameters"])) for d in TOOL_DECLARATIONS]


def run_tool(tools: SalesTools, name: str, args: dict) -> dict:
    """Execute one LLM tool call. Never raises: errors go back to the model as data."""
    result = _run_tool(tools, name, args)
    try:                                    # every tool call is logged for agent/metrics.py
        tools._log("tool", {"name": name, "args": args, "ok": bool(result.get("ok")),
                            "error": result.get("error")})
    except Exception:
        pass
    return result


def _run_tool(tools: SalesTools, name: str, args: dict) -> dict:
    if name not in LLM_TOOLS:
        return {"ok": False, "error": "unknown_tool"}
    try:
        return getattr(tools, name)(**args)
    except TypeError as e:
        return {"ok": False, "error": "bad_arguments", "detail": str(e)}
    except Exception as e:  # keep the call alive; the app logs, the model apologises
        return {"ok": False, "error": "internal_error", "detail": str(e),
                "agent_instruction": "Apologise briefly; a sales rep will follow up."}


RPM_LIMIT = int(os.environ.get("GEMINI_RPM", "14"))   # free tier: 15 requests/min for flash-lite
_request_times: deque[float] = deque()
_rpm_lock = threading.Lock()


QUOTA_STATS = {"requests": 0, "wait_s": 0.0, "api_s": 0.0}   # for latency breakdown in the UI


def _throttle():
    """Block until another request fits in the per-minute quota (shared by all calls in the process)."""
    t0 = time.monotonic()
    try:
        _throttle_inner()
    finally:
        QUOTA_STATS["wait_s"] += time.monotonic() - t0


def _throttle_inner():
    with _rpm_lock:
        while True:
            now = time.monotonic()
            while _request_times and now - _request_times[0] > 60:
                _request_times.popleft()
            if len(_request_times) < RPM_LIMIT:
                _request_times.append(now)
                return
            time.sleep(60 - (now - _request_times[0]) + 0.1)


HEDGE_AFTER = float(os.environ.get("GEMINI_HEDGE_AFTER", "1.8"))   # s before firing a backup request
MAX_ROUNDS = 4                                                       # hedged attempts before giving up
_pool = ThreadPoolExecutor(max_workers=8)
RETRYABLE = (429, 500, 502, 503, 504)


def _timed(fn):
    """One request, throttled and counted."""
    _throttle()
    t0 = time.monotonic()
    try:
        return fn()
    except (errors.ServerError, errors.ClientError) as e:
        log.warning("gemini request failed (%s) after %.2fs: %s", getattr(e, "code", None),
                    time.monotonic() - t0, str(e)[:160])
        raise
    finally:
        QUOTA_STATS["requests"] += 1
        QUOTA_STATS["api_s"] += time.monotonic() - t0
        log.info("gemini request %.2fs", time.monotonic() - t0)


def _hedged(fn):
    """Free-tier flash-lite latency is spiky (0.3-12 s for the same request) and it 503s under load.
    Fire the request; if it has not answered within HEDGE_AFTER s, or fails retryably, fire an identical
    backup and take whichever succeeds first. `fn` must be stateless (it is: history is passed in)."""
    last_err = None
    for round_ in range(MAX_ROUNDS):
        if round_:
            time.sleep(RETRY_DELAYS[min(round_ - 1, len(RETRY_DELAYS) - 1)])
        pending = {_pool.submit(_timed, fn)}
        backups = 1
        while pending:
            done, pending = wait(pending, timeout=HEDGE_AFTER, return_when=FIRST_COMPLETED)
            for f in done:
                err = f.exception()
                if err is None:
                    return f.result()
                last_err = err
                if isinstance(err, errors.APIError) and getattr(err, "code", None) not in RETRYABLE:
                    raise err                                 # e.g. 400: retrying won't help
                if is_daily_quota_error(err):
                    raise err                                 # free-tier daily cap: retrying won't help today
            if backups and (not done or not pending):    # slow, or the only request failed: back it up
                pending.add(_pool.submit(_timed, fn))
                backups -= 1
    raise last_err


def is_daily_quota_error(err) -> bool:
    """429 for the per-day free-tier cap (500 requests/day for flash-lite), as opposed to per-minute."""
    return getattr(err, "code", None) == 429 and "PerDay" in str(err)


def _model_content(resp) -> types.Content:
    """The model turn to keep in history (keeps thought signatures, which function calling needs)."""
    if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
        return resp.candidates[0].content
    return types.Content(role="model", parts=[types.Part(text=resp.text or "...")])


# Replies that claim an action. If no tool did it this turn, the reply is not spoken (R009, Dec 8: the tool
# refused Saffola Gold 5 L, the agent said "Saffola Gold 5 litre चे 2 पीस ॲड केले आहेत", the cart was empty).
CLAIMS = {
    "cart": re.compile(
        r"add kar di|add kar d[iy]|add ho ga|added|jod di|jod d[iy]|daal di|daal d[iy]|update kar di|"
        r"[ऍॲ]ड केल|अ‍ॅड केल|[ऍऐएॲ]ड कर दि|ऐड हो ग|जोडल|जोड़ दि|डाल दि|टाकल|add केल|[ऍॲ]ड झाल|"
        r"சேர்த்துட்டேன்|சேர்த்தேன்|యాడ్ చేశా|చేర్చాను|ಸೇರಿಸಿದ್ದೇನೆ|ಆಡ್ ಮಾಡಿದ್ದೀ|ചേർത്തു|ઉમેર્યા|એડ કર્યા|"
        r"যোগ করেছি|অ্যাড করেছি|ଯୋଗ କଲି|যোগ কৰিলোঁ", re.I),
    "order": re.compile(
        r"order (?:place|confirm) ho ga|order (?:has been )?placed|order (?:is )?confirmed|"
        r"ऑर्डर (?:प्लेस|कन्फर्म|कंफर्म) (?:हो ग|झाल|केल)|नोंदवली गेली|place ho ga|confirm ho ga", re.I),
    "cancel": re.compile(r"cancel kar di|cancel ho ga|cancelled|canceled|कॅन्सल (?:केल|झाल)|कैंसल (?:कर दि|हो ग)|"
                         r"रद्द (?:केल|कर दि|झाल|हो ग)", re.I),
}


def claim_problem(reply: str, before: dict, s) -> str | None:
    """What the reply claims that no tool did this turn, or None. `before`: session facts at turn start."""
    cancelled = sum(e["type"] == "order_cancelled" for e in s.events)
    done = {"cart": s.cart_version != before["cart_version"],
            "order": bool(s.order_id),
            "cancel": cancelled > before["cancelled"] or (before["cancelled"] > 0)}
    for kind, rx in CLAIMS.items():
        if rx.search(reply or "") and not done[kind]:
            return kind
    return None


def thinking_for(model: str) -> types.ThinkingConfig | None:
    """gemini-3.x flash (not lite) thinks by default (+1-2 s a request); a sales turn needs no deliberation.
    GEMINI_THINKING overrides (minimal/low/medium/high). Lite models: left as they are."""
    level = os.environ.get("GEMINI_THINKING", "minimal")
    if model.startswith("gemini-3") and "lite" not in model and level:
        return types.ThinkingConfig(thinking_level=level)
    return None


class SalesAgent:
    """One phone call: conversation history + the SalesTools session. History is kept here (not in an SDK
    chat object) so a request can be safely re-sent or hedged."""

    def __init__(self, tools: SalesTools, model: str = DEFAULT_MODEL, client: genai.Client | None = None,
                 on_tool: Callable[[str, dict, dict], None] | None = None):
        if not tools.s.retailer:
            raise ValueError("call tools.start_call(retailer_id) first")
        self.tools = tools
        self.model = model
        self.on_tool = on_tool or (lambda *a: None)
        # retries are ours (hedged); the SDK's own silent retries made slow turns slower
        self.client = client or genai.Client(
            http_options={"retry_options": {"attempts": 1}, "timeout": 20_000})
        self.config = types.GenerateContentConfig(
            system_instruction=build_system_prompt(tools.s.retailer),
            tools=[types.Tool(function_declarations=function_declarations())],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.4,
            thinking_config=thinking_for(model),
        )
        self.history: list[types.Content] = []
        self.ended = False
        self.current_language = tools.s.retailer["Preferred_Language"]

    def open(self) -> str:
        """Agent's first line once the retailer picks up."""
        return self.send(CALL_CONNECTED)

    def inject_opening(self, text: str):
        """Gemini was down at pick-up: a fixed greeting was spoken instead; make it part of the conversation."""
        self.history = [types.Content(role="user", parts=[types.Part(text=CALL_CONNECTED)]),
                        types.Content(role="model", parts=[types.Part(text=text)])]
        self.tools.s.agent_said += text + "\n"
        self.tools._log("turn", {"retailer": "", "agent": text, "ms": 0, "requests": 0,
                                 "language": self.current_language, "fallback": True})

    def _generate(self, new: types.Content):
        contents = self.history + [new]
        resp = _hedged(lambda: self.client.models.generate_content(
            model=self.model, contents=contents, config=self.config))
        self.history = contents + [_model_content(resp)]
        return resp

    def _state_note(self) -> str:
        """After a language switch: where the call stands, inline (no extra get_call_state round trip)."""
        if not self.tools.s.identity_verified:
            return ""
        st = self.tools.get_call_state()
        pending = " ".join(st.get("pending", []))
        return f" Call stage: {st.get('stage')}. {pending}".rstrip()

    def _language_note(self, text: str, preferred: str) -> str | None:
        """Track a mid-call switch to English (Chrome writes it in Devanagari on hi-IN/mr-IN) and back."""
        if text == CALL_CONNECTED or preferred == "English":
            return None
        if is_english(text):
            switched, self.current_language = self.current_language != "English", "English"
            return ("(The retailer is now speaking English; speech recognition wrote it in Indian script. "
                    "Reply in simple Indian English, Latin letters, until they switch back. Keep the cart."
                    + (self._state_note() if switched else "") + ")")
        if self.current_language == "English" and is_indic(text):
            self.current_language = preferred
            return (f"(The retailer switched back to {preferred}. Reply in {preferred} again"
                    f"{'' if preferred == 'Hindi' else ', not Hindi'}." + self._state_note() + ")")
        if self.current_language == "English":
            return "(The retailer is speaking English. Keep replying in simple Indian English.)"
        return None

    def send(self, retailer_text: str) -> str:
        """Send what the retailer said; run tool calls until the model replies with speech. Each turn is
        logged (`turn` event) for agent/metrics.py."""
        t0, q0 = time.monotonic(), QUOTA_STATS["requests"]
        if retailer_text != CALL_CONNECTED:
            retailer_text = fix_stt(retailer_text)
        history = list(self.history)
        try:
            reply = self._send(retailer_text)
        except Exception:
            # Gemini failed mid-turn: drop the half-finished turn (a function call without its response
            # would make every later request fail). Tool effects stay; tools are idempotent (SET quantity).
            self.history = history
            raise
        said = "" if retailer_text == CALL_CONNECTED else re.sub(r"\[[^\]]*\]\s*", "", retailer_text).strip()
        self.tools._log("turn", {"retailer": said,
                                 "agent": reply, "ms": int((time.monotonic() - t0) * 1000),
                                 "requests": QUOTA_STATS["requests"] - q0, "language": self.current_language})
        return reply

    def _send(self, retailer_text: str) -> str:
        if retailer_text != CALL_CONNECTED:
            self.tools.heard(retailer_text)
        parts = [types.Part(text=retailer_text)]
        lang = self.tools.s.retailer["Preferred_Language"]
        note = self._language_note(retailer_text, lang)
        if note:
            parts.append(types.Part(text=note))
        elif lang not in ("Hindi", "English"):
            # After a tool call the model drifted into Hindi on Marathi calls (Dec 8); a per-turn reminder
            # holds the language while still letting it follow a retailer who switches.
            parts.append(types.Part(text=f"(Reply in the language of the retailer's last message. This "
                                         f"retailer's language is {lang}; do not switch to Hindi unless "
                                         f"they spoke Hindi.)"))
        s = self.tools.s
        before = {"cart_version": s.cart_version, "cancelled": sum(e["type"] == "order_cancelled" for e in s.events)}
        last_error, corrected, relanguaged = None, False, False
        resp = self._generate(types.Content(role="user", parts=parts))
        for _ in range(MAX_TOOL_ROUNDS):
            calls = resp.function_calls or []
            if not calls:
                reply = (resp.text or "").strip()
                problem = claim_problem(reply, before, s)
                if problem and not corrected:
                    corrected = True
                    what = {"cart": "an item was added or changed", "order": "the order was placed",
                            "cancel": "the order was cancelled"}[problem]
                    self.tools._log("false_claim", {"reply": reply, "kind": problem, "last_error": last_error})
                    note = (f"(System check, not from the retailer: your reply says {what}, but no tool did that "
                            f"in this turn" + (f" (last tool error: {last_error})" if last_error else "") +
                            ". That reply was NOT spoken. Do not claim it. Follow the last tool instruction, or "
                            "ask the retailer, and write the reply again.)")
                    resp = self._generate(types.Content(role="user", parts=[types.Part(text=note)]))
                    continue
                wrong = reply_language_problem(reply, self.current_language)
                if wrong and not relanguaged:
                    # R008 Dec 9: a Marathi call got "पिछ्ली बार आपने … भेज दूँ?" (Hindi). Rewritten once.
                    relanguaged = True
                    self.tools._log("language_drift", {"reply": reply, "wrote": wrong,
                                                       "call_language": self.current_language})
                    note = (f"(System check, not from the retailer: that reply is in {wrong}, but this "
                            f"conversation is in {self.current_language}. It was NOT spoken. Write the same "
                            f"reply again in {self.current_language}"
                            + (", in Devanagari, Marathi words (आहे, होते, पाठवू), no Hindi."
                               if self.current_language == "Marathi" else ".") + ")")
                    resp = self._generate(types.Content(role="user", parts=[types.Part(text=note)]))
                    continue
                s.agent_said += reply + "\n"
                return reply
            parts = []
            for fc in calls:
                args = dict(fc.args or {})
                result = run_tool(self.tools, fc.name, args)
                if not result.get("ok") and result.get("error"):
                    last_error = f"{fc.name}: {result['error']}"
                if fc.name == "end_call" and result.get("ok"):
                    self.ended = True
                self.on_tool(fc.name, args, result)
                parts.append(types.Part.from_function_response(
                    name=fc.name, response=json.loads(json.dumps(result, default=str))))
            resp = self._generate(types.Content(role="user", parts=parts))
        # Model kept calling tools without speaking: fail safe rather than loop forever.
        self.tools.escalate_to_human("agent_tool_loop")
        return "Maaf kijiye, ek technical dikkat aa gayi. Hamare sales representative aapko jaldi call karenge."
