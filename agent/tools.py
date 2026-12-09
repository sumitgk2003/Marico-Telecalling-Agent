"""Deterministic business tools the LLM calls during a sales call.

Design rule: the LLM handles language and conversation; everything with a
right answer (stock, price, units, order state, confirmation) lives here.
Every tool returns a plain dict. On failure it returns ok=False plus an
`agent_instruction` telling the LLM what to ask or say next.
"""
from __future__ import annotations

import json
import re
import statistics
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .data import ROOT, connect
from .language import confirms_number, heard_numbers, is_clear_yes, spoken_ranges
from .matching import match_products

ORDERS_DIR = ROOT / "orders"

# Units the retailer may say. Pack-type units map 1:1 to sellable units.
UNUSUAL_MIN_UNITS = 10      # quantities up to this never need a 'did you mean' check

UNIT_ALIASES = {
    "piece": "piece", "pieces": "piece", "pc": "piece", "pcs": "piece",
    "unit": "piece", "units": "piece", "nag": "piece", "bottle": "piece",
    "bottles": "piece", "packet": "piece", "packets": "piece", "pack": "piece",
    "packs": "piece", "jar": "piece", "jars": "piece", "tube": "piece",
    "sachet": "piece", "sachets": "piece", "can": "piece", "tin": "piece",
    "dozen": "dozen", "darjan": "dozen",
    "litre": "litre", "litres": "litre", "liter": "litre", "liters": "litre", "l": "litre",
    "kg": "kg", "kilo": "kg", "kilos": "kg",
    # No conversion supplied in the data -> must be clarified, never guessed.
    "box": "box", "boxes": "box", "carton": "box", "cartons": "box",
    "case": "box", "cases": "box", "peti": "box", "patti": "box", "dabba": "box",
}

# Cross_Sell_Opportunity label -> candidate SKUs, in priority order.
CROSS_SELL_MAP = {
    "Saffola Gold replenishment": ["P006", "P007"],
    "Parachute 200 ml to 500 ml trade-up": ["P001"],
    "Livon / Set Wet personal care cross-sell": ["P012", "P013", "P014", "P015"],
    "Saffola Oats cross-sell": ["P009", "P010", "P011"],
}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _pack_volume(pack_size: str):
    """'500 ml' -> ('litre', 0.5); '1 kg' -> ('kg', 1.0); '40 g' -> ('kg', 0.04)."""
    m = re.match(r"\s*([\d.]+)\s*(ml|litre|l|g|kg)\s*$", pack_size.lower())
    if not m:
        return None, None
    n, u = float(m.group(1)), m.group(2)
    return {"ml": ("litre", n / 1000), "litre": ("litre", n), "l": ("litre", n),
            "g": ("kg", n / 1000), "kg": ("kg", n)}[u]


# set_item_quantity errors that leave the retailer's request waiting on an answer
OPEN_ERRORS = {"ambiguous_pack", "ambiguous_product", "unusual_quantity", "unusual_not_confirmed",
               "box_conversion_unknown", "quantity_range", "quantity_not_heard", "exceeds_stock",
               "unit_mismatch", "non_integer_units", "unknown_unit"}

# Words that greet, fill or invite ("hello", "namaskar", "boliye", "kaun?") but do NOT confirm who the
# person is. If a reply contains nothing else, verify_identity(True) is refused (CS15: never share
# purchase history with an unconfirmed person). Covers the 11 languages in the data.
NON_CONFIRMING = {
    # English / Hinglish (Latin)
    "hello", "helo", "hallo", "hi", "hey", "namaste", "namaskar", "namaskaram", "namskar", "vanakkam",
    "ji", "sir", "madam", "boliye", "bolo", "bola", "boliyega", "haan?", "kaun", "kon", "who", "is", "this",
    "speaking", "yes?", "ha?", "ram", "jai", "shri", "krishna", "salaam", "adaab", "good", "morning",
    "afternoon", "evening", "anyone", "anybody", "there", "can", "you", "hear", "me", "koi", "hai", "kya",
    "awaaz", "aa", "rahi",
    # Devanagari (Hindi, Marathi)
    "नमस्ते", "नमस्कार", "हेलो", "हॅलो", "हलो", "हाय", "जी", "बोलिए", "बोलो", "बोला", "बोलिये", "कौन", "कोण",
    "सर", "राम", "जय", "श्री",
    # "is anyone there?" (R009, Dec 8: "हॅलो कोणी आहे" passed as a confirmation)
    "कोणी", "आहे", "आहेत", "आहात", "का", "कोई", "है", "हैं", "क्या", "आवाज", "येतोय", "आ", "रहा", "रही",
    # Gujarati, Bengali/Assamese, Odia, Tamil, Telugu, Kannada, Malayalam greetings
    "નમસ્તે", "નમસ્કાર", "હેલો", "બોલો", "નમસ্কার", "নমস্কার", "নমস্কাৰ", "হ্যালো", "হেলো", "বলুন", "কোন",
    "ନମସ୍କାର", "ହେଲୋ", "କୁହନ୍ତୁ", "வணக்கம்", "ஹலோ", "சொல்லுங்க", "யாரு", "నమస్కారం", "నమస్తే", "హలో",
    "చెప్పండి", "ఎవరు", "ನಮಸ್ಕಾರ", "ಹಲೋ", "ಹೇಳಿ", "ಯಾರು", "നമസ്കാരം", "ഹലോ", "പറയൂ", "ആരാ",
}


# A "no" or a correction in the reply ("पाटील जनरल स्टोअर आहे, पटेल नाही", R008 Dec 9) is not a yes, even with
# other words around it. "ना" is left out: Marathi "बोला ना" is an invitation, not a no.
DENIES = {"nahi", "nahin", "no", "not", "wrong", "galat", "नहीं", "नही", "नाही", "नको", "गलत", "चुकीचे",
          "चुकीचा", "चूक", "नॉट", "रॉंग", "रॉन्ग"}


def denies_identity(text: str) -> bool:
    text = re.sub(r"\[[^\]]*\]", " ", text or "")
    return any(w in DENIES for w in re.split(r"[\s,.!?।॥;:\"'()-]+", text.lower()))


def confirms_identity(text: str) -> bool:
    """True if the retailer said something beyond a greeting / filler (e.g. "haan", "yes", "ho, mich",
    "Patel store se bol raha hoon"). The LLM still judges the meaning; this only blocks the case where
    nothing confirming was said at all."""
    text = re.sub(r"\[[^\]]*\]", " ", text or "")          # drop app notes like "[You were interrupted]"
    words = [w for w in re.split(r"[\s,.!?।॥;:\"'()-]+", text.lower()) if w]
    return any(w not in NON_CONFIRMING for w in words)


@dataclass
class CallSession:
    """State of one call. The cart is the single source of truth."""
    call_id: str = field(default_factory=lambda: "C" + uuid.uuid4().hex[:8].upper())
    retailer: dict | None = None
    identity_verified: bool = False
    cart: dict = field(default_factory=dict)          # sku_id -> qty units
    last_retailer_text: str = ""
    agent_said: str = ""                         # everything the agent has said (cross-sell check)
    turn_cart_size: int = 0                      # cart lines when the retailer's current turn began
    cancel_asked: bool = False                   # cancel_order asked "cancel the whole order?" once
    turns: int = 0                               # retailer utterances so far
    retailer_said: list = field(default_factory=list)   # every retailer utterance, in order
    cancelled_at_turn: int = -1                  # retailer turn in which the order was cancelled
    cancel_reason: str = ""
    escalated: bool = False                      # set by the app each turn; checked by verify_identity
    escalation_reasons: list = field(default_factory=list)   # one ticket per call; later reasons are added to it
    suggested: list = field(default_factory=list)            # SKUs offered via suggest_products
    open_requests: list = field(default_factory=list)        # asked for, but a question is still open
    open_nudged: bool = False
    cart_version: int = 0
    summary_version_read: int = -1
    cross_sell_offered: bool = False
    cross_sell_nudged: bool = False              # read-back refused once because the cross-sell was skipped
    recs_nudged: bool = False
    summary_turn: int = -1                       # retailer turn in which the last read-back was produced
    readback_interrupted: bool = False           # the app reports the read-back was cut off (barge-in)                    # ... because a recommended item was never mentioned
    recommended: list = field(default_factory=list)   # sku_ids recommended at verify_identity
    pack: dict = field(default_factory=dict)     # call pack loaded before dialling (history + catalogue)
    order_id: str | None = None
    outcome: str | None = None
    events: list = field(default_factory=list)


class SalesTools:
    def __init__(self, con=None, session: CallSession | None = None):
        self.con = con or connect()
        self.s = session or CallSession()

    # ---------------- helpers ----------------
    def _q(self, sql, args=()):
        return [dict(r) for r in self.con.execute(sql, args).fetchall()]

    def _product(self, sku_id):
        rows = self._q("SELECT * FROM products WHERE SKU_ID=?", (sku_id.upper(),))
        return rows[0] if rows else None

    def _stock(self, sku_id):
        if not self.s.retailer:
            return None
        rows = self._q("SELECT * FROM inventory WHERE Distributor_ID=? AND SKU_ID=?",
                       (self.s.retailer["Distributor_ID"], sku_id))
        return rows[0] if rows else {"Available_Stock_Units": 0, "Stock_Status": "Not listed"}

    def _log(self, event_type, details):
        rid = self.s.retailer["Retailer_ID"] if self.s.retailer else None
        self.con.execute(
            "INSERT INTO call_events(call_id,retailer_id,event_type,details,created_at) VALUES(?,?,?,?,?)",
            (self.s.call_id, rid, event_type, json.dumps(details, ensure_ascii=False), _now()))
        self.con.commit()
        self.s.events.append({"type": event_type, **details})

    def heard(self, text: str):
        """The app calls this with each retailer utterance (before the agent acts on it)."""
        self.s.last_retailer_text = text
        self.s.turn_cart_size = len(self.s.cart)
        self.s.turns += 1
        self.s.retailer_said.append(text)

    def _usual_units(self, sku: str) -> tuple[int, int]:
        """(usual units for this SKU, threshold above which a quantity must be confirmed)."""
        h = self._q("SELECT * FROM purchase_history WHERE Retailer_ID=? AND SKU_ID=?",
                    (self.s.retailer["Retailer_ID"], sku))
        if h:
            usual = h[0]["Last_Order_Quantity_Units"]
            return usual, max(3 * h[0]["Average_Monthly_Quantity_Units"], 3 * usual, UNUSUAL_MIN_UNITS)
        lines = [r["Last_Order_Quantity_Units"] for r in self._q(
            "SELECT Last_Order_Quantity_Units FROM purchase_history WHERE Retailer_ID=?",
            (self.s.retailer["Retailer_ID"],))]
        usual = round(statistics.median(lines)) if lines else UNUSUAL_MIN_UNITS
        return usual, max(3 * usual, UNUSUAL_MIN_UNITS)

    def _need_retailer(self):
        if not self.s.retailer:
            return {"ok": False, "error": "no_retailer",
                    "agent_instruction": "Identify the retailer first."}
        if not self.s.identity_verified:
            return {"ok": False, "error": "identity_not_verified",
                    "agent_instruction": "Confirm you are speaking to the named retailer/owner "
                                         "before discussing orders or history."}
        return None

    def _line(self, sku, qty):
        p = self._product(sku)
        price = p["Distributor_Billing_Price_INR"]
        return {"sku_id": sku, "brand": p["Brand"], "product": p["Product_Name"],
                "pack_size": p["Pack_Size"], "quantity_units": qty,
                "selling_unit": p["Selling_Unit"], "unit_price_inr": price,
                "line_value_inr": round(price * qty, 2)}

    def _alternatives(self, sku_id, limit=2):
        p = self._product(sku_id)
        cands = self._q("SELECT * FROM products WHERE Category=? AND SKU_ID<>?", (p["Category"], sku_id))
        cands.sort(key=lambda c: (c["Brand"] != p["Brand"], c["Product_Name"] != p["Product_Name"]))
        out = []
        for c in cands:
            st = self._stock(c["SKU_ID"])
            if st["Available_Stock_Units"] > 0:
                out.append({"sku_id": c["SKU_ID"], "product": c["Product_Name"],
                            "pack_size": c["Pack_Size"], "available_units": st["Available_Stock_Units"],
                            "price_inr": c["Distributor_Billing_Price_INR"]})
            if len(out) >= limit:
                break
        return out

    # ---------------- call opening ----------------
    def start_call(self, retailer_id: str):
        """Load retailer context before dialling. Blocks Do-Not-Call retailers."""
        rows = self._q("""SELECT r.*, p.Preferred_Calling_Window, p.Preferred_Brands,
                          p.Purchase_Frequency_Days, p.Typical_Order_Value_INR,
                          p.Cross_Sell_Opportunity, p.Do_Not_Call_Flag
                          FROM retailers r JOIN preferences p USING(Retailer_ID)
                          WHERE r.Retailer_ID=? OR r.Synthetic_Contact_ID=?""",
                       (retailer_id.upper(), retailer_id.upper()))
        if not rows:
            return {"ok": False, "error": "unknown_retailer"}
        r = rows[0]
        if r["Do_Not_Call_Flag"] == "Yes":
            return {"ok": False, "error": "do_not_call",
                    "agent_instruction": "This retailer is on the do-not-call list. Do not call."}
        self.s.retailer = r
        self.s.pack = self._build_pack()
        self._log("call_started", {"retailer_id": r["Retailer_ID"]})
        return {"ok": True, "retailer_name": r["Retailer_Name"], "city": r["City"],
                "preferred_language": r["Preferred_Language"],
                "calling_window": r["Preferred_Calling_Window"]}

    def _build_pack(self) -> dict:
        """Everything the agent may need about this retailer, read once before dialling (~3 ms), so the
        model can answer "Parachute 500 ml hai? kitne ka?" or "pichhli baar kitna liya tha?" without a tool
        round trip (each round trip = one more Gemini request, 1-30 s on the free tier). Handed to the model
        only inside a successful verify_identity (CS15: nothing before the person is confirmed). Cart changes
        still go through set_item_quantity, which re-checks live stock."""
        r = self.s.retailer
        stock = {x["SKU_ID"]: x for x in self._q("SELECT * FROM inventory WHERE Distributor_ID=?",
                                                  (r["Distributor_ID"],))}
        catalogue = []
        for p in self._q("SELECT * FROM products ORDER BY SKU_ID"):
            st = stock.get(p["SKU_ID"], {"Available_Stock_Units": 0, "Stock_Status": "Not listed"})
            catalogue.append({"sku_id": p["SKU_ID"], "product": p["Product_Name"], "pack": p["Pack_Size"],
                              "price_inr": p["Distributor_Billing_Price_INR"], "mrp_inr": p["MRP_INR"],
                              "moq_units": p["MOQ_Units"], "stock_units": st["Available_Stock_Units"],
                              "in_stock": st["Available_Stock_Units"] > 0})
        names = {c["sku_id"]: f'{c["product"]} {c["pack"]}' for c in catalogue}
        history = [{"sku_id": h["SKU_ID"], "product": names.get(h["SKU_ID"], h["SKU_ID"]),
                    "last_order_units": h["Last_Order_Quantity_Units"],
                    "previous_order_units": h["Previous_Order_Quantity_Units"],
                    "avg_monthly_units": h["Average_Monthly_Quantity_Units"],
                    "days_since_last_order": h["Days_Since_Last_Order"]}
                   for h in self._q("SELECT * FROM purchase_history WHERE Retailer_ID=? "
                                    "ORDER BY Days_Since_Last_Order DESC", (r["Retailer_ID"],))]
        return {"catalogue": catalogue, "purchase_history": history,
                "stock_snapshot": max((x["Last_Updated"] for x in stock.values()), default=None)}

    def verify_identity(self, is_correct_retailer: bool, note: str = ""):
        """Call after the person confirms (or denies) they are the named retailer."""
        if not self.s.retailer:
            return self._need_retailer()
        if not is_correct_retailer:
            self._log("wrong_person", {"note": note})
            self.s.outcome = "wrong_person"
            return {"ok": True, "agent_instruction": "Apologise, do NOT share any order history, "
                                                     "and end the call politely."}
        if not confirms_identity(self.s.last_retailer_text):
            self._log("identity_not_confirmed", {"heard": self.s.last_retailer_text, "note": note})
            shop = self.s.retailer["Retailer_Name"]
            return {"ok": False, "error": "no_explicit_confirmation",
                    "agent_instruction": f"The retailer has not confirmed who they are (they only said "
                                         f"\"{self.s.last_retailer_text or 'nothing yet'}\"). Do not share "
                                         f"anything. Ask clearly, in their language, whether you are speaking "
                                         f"with someone from {shop}, and call verify_identity again after "
                                         f"they say yes."}
        if denies_identity(self.s.last_retailer_text):
            self._log("identity_not_confirmed", {"heard": self.s.last_retailer_text, "note": note, "why": "denial"})
            r = self.s.retailer
            return {"ok": False, "error": "identity_unclear",
                    "agent_instruction": f"Not confirmed: the reply \"{self.s.last_retailer_text}\" contains a "
                                         f"'no' or a correction. Share nothing yet. If they corrected the shop "
                                         f"or owner name, apologise and ask once whether this is the shop in "
                                         f"{r['City']} that orders Marico products through its distributor. "
                                         f"Yes -> verify_identity(true); no -> verify_identity(false)."}
        self.s.identity_verified = True
        # Recommendations come back in the same call: the voice model does not reliably chain a
        # second tool call, and must never talk about history it has not been given.
        recs = self.get_recommendations(top_n=2)
        self._log("stage", {"stage": "REPLENISH"})
        return {"ok": True, "recommendations": recs,
                "purchase_history": self.s.pack.get("purchase_history", []),
                "catalogue": self.s.pack.get("catalogue", []),
                "catalogue_note": "Prices are distributor billing prices per piece; stock is the distributor's. "
                                  "Answer product, price and stock questions from this catalogue (no "
                                  "search_products needed). Every order change still goes through "
                                  "set_item_quantity, which re-checks live stock.",
                "agent_instruction": "Use ONLY the purchase history in `recommendations`. Lead with the "
                                     "top item: its last order quantity, offering `offer_units` (if less "
                                     "than last time, say only that many are in stock). Suggest at most "
                                     "these 2 items, each once; if declined, drop it. Do not call "
                                     "get_recommendations again."}

    # ---------------- sales stage (CLAUDE.md §7.5) ----------------
    def stage(self) -> str:
        """Where the call is, derived from what actually happened (so it can never drift from the cart):
        GREET -> VERIFY -> REPLENISH -> CROSS_SELL -> READ_BACK -> CONFIRMED, or an exit
        (CALLBACK / ESCALATED / NO_ORDER / CANCELLED / DNC / WRONG_PERSON)."""
        exits = {"order_placed": "CONFIRMED", "callback": "CALLBACK", "escalated": "ESCALATED",
                 "do_not_call": "DNC", "wrong_person": "WRONG_PERSON", "no_order": "NO_ORDER",
                 "order_cancelled": "CANCELLED", "retailer_hung_up": "NO_ORDER"}
        if self.s.outcome in exits:
            return exits[self.s.outcome]
        if not self.s.identity_verified:
            return "VERIFY" if self.s.last_retailer_text else "GREET"
        if self.s.cancelled_at_turn >= 0 and not self.s.cart:
            return "CANCELLED"
        if self.s.cart and self.s.summary_version_read == self.s.cart_version:
            return "READ_BACK"
        cand = self._cross_sell_candidate()
        if self.s.cross_sell_offered or (self.s.cart and cand and self._agent_mentioned(cand["product"])):
            return "CROSS_SELL"
        return "REPLENISH"

    def _pending(self) -> list[str]:
        """Open items the agent must not forget after a complaint / escalation / language switch."""
        out, types_ = [], [e["type"] for e in self.s.events]
        if "complaint" in types_:
            out.append("A complaint is logged and a rep will follow up; resume today's order.")
        if "escalation" in types_ and "complaint" not in types_:
            out.append("A question was handed to the sales rep; continue with today's order.")
        for sku in self.s.recommended:
            p = self._product(sku)
            if sku not in self.s.cart and p and not self._agent_mentioned(p["Product_Name"]):
                out.append(f"Recommended item not discussed yet: {p['Product_Name']} {p['Pack_Size']} ({sku}).")
        cand = self._cross_sell_candidate()
        if self.s.cart and cand and not self.s.cross_sell_offered:
            out.append(f"Cross-sell not offered yet: {cand['product']} {cand['pack_size']} "
                       f"(Rs {cand['price_inr']}), offer it once by name.")
        for o in self.s.open_requests:
            out.append(f"Open request: the retailer asked for {o['label']} ({o['asked']}) and your question "
                       f"({o['question']}) is not answered yet; ask again.")
        if self.s.cart and self.s.summary_version_read != self.s.cart_version:
            out.append("The order has not been read back since the last change.")
        return out

    def _state_brief(self) -> dict:
        """Stage + open items, returned inline by tools that interrupt the sales flow (complaint, escalation)
        so the agent resumes where it was without an extra get_call_state round trip."""
        return {"stage": self.stage(), "pending": self._pending() if self.s.identity_verified else []}

    def get_call_state(self):
        """Where the call stands: stage, cart, cross-sell status and open items. Use it to get back on
        track after a complaint, an escalation or a language switch."""
        err = self._need_retailer()
        if err:
            return err
        stage, cand = self.stage(), self._cross_sell_candidate() if self.s.identity_verified else None
        next_step = {
            "GREET": "Greet and ask if they are the retailer.",
            "VERIFY": "Confirm who you are speaking with, then call verify_identity.",
            "REPLENISH": "Continue with the recommended items / what they want to order.",
            "CROSS_SELL": "Finish the cross-sell answer, then call get_order_summary and read it back.",
            "READ_BACK": "Ask for a clear yes to the order you read back, then confirm_order.",
        }.get(stage, "The call is finished: say goodbye and call end_call if not done.")
        return {"ok": True, "stage": stage, "cart": self.view_cart(),
                "cross_sell_offered": self.s.cross_sell_offered,
                "cross_sell_candidate": None if self.s.cross_sell_offered else cand,
                "pending": self._pending(), "agent_instruction": next_step}

    # ---------------- personalisation ----------------
    def get_recommendations(self, top_n: int = 2):
        """SKUs due for reorder + suggested quantity (capped by stock) + one cross-sell."""
        err = self._need_retailer()
        if err:
            return err
        r = self.s.retailer
        cycle = r["Purchase_Frequency_Days"] or 30
        pref = [b.strip().lower() for b in (r["Preferred_Brands"] or "").split(",")]
        hist = self._q("""SELECT h.*, p.Brand, p.Product_Name, p.Pack_Size, p.Selling_Unit,
                          p.Distributor_Billing_Price_INR AS price
                          FROM purchase_history h JOIN products p USING(SKU_ID)
                          WHERE h.Retailer_ID=?""", (r["Retailer_ID"],))
        recs = []
        for h in hist:
            due = h["Days_Since_Last_Order"] / cycle
            st = self._stock(h["SKU_ID"])
            avail = st["Available_Stock_Units"]
            base = round(h["Average_Monthly_Quantity_Units"] * cycle / 30)
            suggested = max(1, round(0.6 * base + 0.4 * h["Last_Order_Quantity_Units"]))
            score = due + (0.3 if h["Brand"].lower() in pref else 0) + min(h["price"] * suggested, 5000) / 20000
            recs.append({
                "sku_id": h["SKU_ID"], "product": h["Product_Name"], "pack_size": h["Pack_Size"],
                "last_order_units": h["Last_Order_Quantity_Units"],
                # what to offer: last time's quantity, or all the stock if less is available
                "offer_units": min(h["Last_Order_Quantity_Units"], avail),
                "previous_order_units": h["Previous_Order_Quantity_Units"],
                "days_since_last_order": h["Days_Since_Last_Order"],
                "suggested_units": min(suggested, avail), "available_units": avail,
                "stock_status": st["Stock_Status"], "due_ratio": round(due, 2), "_score": score})
        in_stock = [x for x in recs if x["available_units"] > 0]
        in_stock.sort(key=lambda x: -x["_score"])
        top = [{k: v for k, v in x.items() if k != "_score"} for x in in_stock[:top_n]]
        self.s.recommended = [x["sku_id"] for x in top]     # the cross-sell must be something else
        oos = [x["product"] + " " + x["pack_size"] for x in recs if x["available_units"] == 0]
        return {"ok": True, "reorder_cycle_days": cycle,
                "typical_order_value_inr": r["Typical_Order_Value_INR"],
                "recommended": top, "regularly_bought_but_out_of_stock": oos,
                "cross_sell": self._cross_sell_candidate(),
                "agent_instruction": "Lead with the top 1-2 items: mention the last order quantity and "
                                     "offer `offer_units` (if that is less than last time, say only that "
                                     "many are in stock). Offer the cross-sell only once, after the main "
                                     "order."}

    def _discussed(self, sku: str) -> bool:
        """Was this product actually talked about just now? In the cart, or named in the retailer's last two
        utterances or the agent's last two lines (any script, via the §7.4 matcher). R002, Dec 8: offered
        Saffola Active 1 L, retailer said "नहीं 5 लीटर के दो पीस", agent silently ordered Saffola Gold 5 L."""
        if sku in self.s.cart:
            return True
        if any(sku in o["skus"] for o in self.s.open_requests):
            # still settling this product's quantity (R010 Dec 9: "30" after "30 piece சேர்த்துடவா?" was refused
            # because the product had been named 3 lines earlier)
            return True
        p = self._product(sku)
        lines = self.s.retailer_said[-2:] + [l for l in self.s.agent_said.strip().split("\n") if l][-2:]
        words = set(re.findall(r"[a-z0-9]+", p["Product_Name"].lower()))
        rows = self._q("SELECT * FROM products")
        for line in lines:
            if words <= set(re.findall(r"[a-z0-9]+", line.lower())):
                return True
            if sku in match_products(line, rows).skus:
                return True
        return False

    def _agent_mentioned(self, product: str) -> bool:
        said = self.s.agent_said.lower()
        return all(w in said for w in product.lower().split())

    def _cross_sell_candidate(self):
        """A product the retailer does not already buy, so it is stable through the call. Seen Dec 8 (R004):
        the candidate was Livon Serum 50 ml, also their top reorder item; once ordered, the candidate
        silently became Set Wet Gel and the agent, still told 'Livon Serum', invented a Saffola offer."""
        label = self.s.retailer["Cross_Sell_Opportunity"]
        bought = {h["SKU_ID"] for h in self._q("SELECT SKU_ID FROM purchase_history WHERE Retailer_ID=?",
                                                (self.s.retailer["Retailer_ID"],))}
        skus = CROSS_SELL_MAP.get(label, [])
        for sku in [x for x in skus if x not in bought] + [x for x in skus if x in bought]:
            if sku in self.s.cart or sku in self.s.recommended:
                continue
            st = self._stock(sku)
            if st["Available_Stock_Units"] > 0:
                p = self._product(sku)
                cand = {"reason": label, "sku_id": sku, "product": p["Product_Name"],
                        "pack_size": p["Pack_Size"], "price_inr": p["Distributor_Billing_Price_INR"],
                        "available_units": st["Available_Stock_Units"], "new_for_retailer": sku not in bought}
                return {**cand, **self._growth_pitch(label, cand, bought)}
        return None

    def _growth_pitch(self, label: str, cand: dict, bought: set) -> dict:
        """The data's 'Cross_Sell_Opportunity' holds three different offers; each is pitched its own way.
        Numbers in the pitch come from here, never from the model."""
        name = f"{cand['product']} {cand['pack_size']}"
        if "trade-up" in label.lower():
            small = next((self._product(s) for s in ("P002", "P004", "P005") if s in bought), self._product("P002"))
            big_ml = _pack_volume(cand["pack_size"])[1] * 1000
            small_ml = _pack_volume(small["Pack_Size"])[1] * 1000
            same_oil = round(big_ml / small_ml * small["Distributor_Billing_Price_INR"])
            saving = same_oil - cand["price_inr"]
            if saving > 0:
                return {"kind": "trade_up", "how_to_offer":
                        f"Trade-up, not a new product: they buy {small['Product_Name']} {small['Pack_Size']} at "
                        f"Rs {small['Distributor_Billing_Price_INR']}. The same oil in {name} costs Rs "
                        f"{cand['price_inr']} instead of Rs {same_oil} for {big_ml / small_ml:g} small bottles: "
                        f"Rs {saving} ({round(100 * saving / same_oil)}%) cheaper. Say that in one sentence and "
                        f"ask if they want to try some {cand['pack_size']} bottles."}
            return {"kind": "trade_up", "how_to_offer": f"Suggest the bigger pack, {name}, in one sentence."}
        if "replenishment" in label.lower():
            return {"kind": "replenishment", "how_to_offer":
                    f"Restock reminder: ask in one sentence whether to add {name} (Rs {cand['price_inr']}) so they "
                    f"don't run out" + ("." if not cand["new_for_retailer"] else "; they have not ordered it "
                                                                                 "recently.")}
        return {"kind": "cross_sell", "how_to_offer":
                f"New product for this shop: offer {name} (Rs {cand['price_inr']}) once, in one sentence, as "
                f"something their shop has not stocked yet. It is NOT a new launch: never say it 'just came' "
                f"or is 'newly arrived'. Suggest a few pieces (never 'a box': we have no box sizes). Do not "
                f"claim demand or margins."}

    def suggest_products(self, top_n: int = 2):
        """Retailer asks "what else sells?" (R008 Dec 8: the agent, with no data, claimed Saffola Honey "is in
        great demand"). Products they have never bought, in stock at their distributor, ranked by how many
        similar shops (same outlet type) we supply buy them and how much. The evidence sentence is computed
        here, so every claim the agent makes is a real number."""
        err = self._need_retailer()
        if err:
            return err
        r = self.s.retailer
        bought = {h["SKU_ID"] for h in self._q("SELECT SKU_ID FROM purchase_history WHERE Retailer_ID=?",
                                                (r["Retailer_ID"],))}
        peers = self._q("SELECT Retailer_ID FROM retailers WHERE Outlet_Type=? AND Retailer_ID!=?",
                        (r["Outlet_Type"], r["Retailer_ID"]))
        kind = r["Outlet_Type"].lower()
        if len(peers) < 10:
            peers, kind = self._q("SELECT Retailer_ID FROM retailers WHERE Retailer_ID!=?",
                                  (r["Retailer_ID"],)), "shop"
        ids = [p["Retailer_ID"] for p in peers]
        rows = self._q(f"""SELECT SKU_ID, COUNT(DISTINCT Retailer_ID) AS shops,
                           AVG(Average_Monthly_Quantity_Units) AS monthly
                           FROM purchase_history WHERE Retailer_ID IN ({",".join("?" * len(ids))})
                           GROUP BY SKU_ID""", tuple(ids))
        cand = self._cross_sell_candidate() if not self.s.cross_sell_offered else None
        known = {self._product(x)["Product_Name"] for x in bought | set(self.s.cart)}
        out, names = [], set()
        # products they have never bought in any pack first; a new pack of a known product only after
        for row in sorted(rows, key=lambda x: (self._product(x["SKU_ID"])["Product_Name"] in known,
                                               -x["shops"], -x["monthly"])):
            sku = row["SKU_ID"]
            name = self._product(sku)["Product_Name"]
            if sku in bought or sku in self.s.cart or name in names:      # one pack per product
                continue
            avail = self._stock(sku)["Available_Stock_Units"]
            if avail <= 0:
                continue
            p = self._product(sku)
            monthly = round(row["monthly"])
            trial = min(avail, max(p["MOQ_Units"], round(monthly / 2)))     # half a month of a peer's sales
            plural = kind if kind.endswith("s") else kind + "s"
            names.add(name)
            out.append({"sku_id": sku, "product": p["Product_Name"], "pack_size": p["Pack_Size"],
                        "new_product_for_shop": name not in known,
                        "price_inr": p["Distributor_Billing_Price_INR"], "mrp_inr": p["MRP_INR"],
                        "margin_inr": p["MRP_INR"] - p["Distributor_Billing_Price_INR"],
                        "available_units": avail, "trial_units": trial,
                        "is_cross_sell": bool(cand and cand["sku_id"] == sku),
                        "evidence": f"{row['shops']} of the {len(ids)} {plural} we supply stock it, selling "
                                    f"about {monthly} a month each"})
        out.sort(key=lambda x: not x["is_cross_sell"])        # the planned cross-sell first, if it qualifies
        out = out[:max(1, min(top_n, 3))]
        self.s.suggested += [o["sku_id"] for o in out if o["sku_id"] not in self.s.suggested]
        self._log("suggestion", {"skus": [o["sku_id"] for o in out]})
        if not out:
            return {"ok": True, "suggestions": [],
                    "agent_instruction": "Nothing new is in stock for them right now; say so in one sentence "
                                         "and go back to the order."}
        return {"ok": True, "suggestions": out,
                "agent_instruction": "Offer one or two of these, one short sentence each: name + pack, price, "
                                     "and the evidence exactly as given (you may mention margin_inr = MRP minus "
                                     "their price). Suggest trial_units as a first order. Never claim demand, "
                                     "popularity or margins beyond these numbers. If the first is the "
                                     "is_cross_sell item, call mark_cross_sell_offered after they answer."}

    def mark_cross_sell_offered(self, accepted: bool):
        """One cross-sell per call, and only the candidate from get_recommendations."""
        if not self.s.retailer or not self._cross_sell_candidate() and not self.s.cross_sell_offered:
            return {"ok": False, "error": "no_cross_sell_this_call",
                    "agent_instruction": "There is no cross-sell for this retailer. Do not offer any other "
                                         "product. If they are done, call get_order_summary and read it back."}
        if not self.s.cart:
            return {"ok": False, "error": "cart_empty",
                    "agent_instruction": "The cross-sell comes after the main order. First settle what they "
                                         "want to order; if they want nothing, do not push another product."}
        if self.s.cross_sell_offered:
            return {"ok": False, "error": "cross_sell_already_offered",
                    "agent_instruction": "Already offered once. Do not offer more products. Call "
                                         "get_order_summary and read it back."}
        cand = self._cross_sell_candidate()
        if cand and not self._agent_mentioned(cand["product"]):
            # Seen Dec 8: agent asked "anything else?", heard "no" and logged the Livon cross-sell as declined.
            return {"ok": False, "error": "cross_sell_not_offered",
                    "agent_instruction": f"You have not offered {cand['product']} {cand['pack_size']} "
                                         f"(Rs {cand['price_inr']}) yet; a general 'anything else?' is not an "
                                         f"offer. Offer it now in one short sentence, by name, and call "
                                         f"mark_cross_sell_offered only after they answer."}
        self.s.cross_sell_offered = True
        self._log("cross_sell", {"accepted": accepted, "product": cand and cand["product"]})
        if accepted:
            return {"ok": True, "agent_instruction": "Ask how many pieces, add it with set_item_quantity, "
                                                     "then call get_order_summary and read it back."}
        # Declined: the read-back is always next, so return it here (saves one Gemini round trip).
        summary = self.get_order_summary()
        if summary.get("ok"):
            return {"ok": True, "order_summary": summary,
                    "agent_instruction": "Accept the no in a few words, then read back `order_summary` now: "
                                         "EVERY line (product, pack, quantity) and the exact total of "
                                         f"{summary['total_value_inr']:g} rupees, and ask for explicit "
                                         "confirmation. Do not call get_order_summary again."}
        return {"ok": True, "agent_instruction": "Accept the no. Do not offer any more products. Call "
                                                 "get_order_summary now and read it back."}

    # ---------------- catalogue ----------------
    def search_products(self, query: str):
        """Product lookup by spoken name in any script, with misspellings and spoken sizes (§7.4, see
        agent/matching.py). Returns ALL remaining candidates so the agent can disambiguate (CS12)."""
        rows = self._q("SELECT * FROM products")
        m = match_products(query, rows)
        if not m.skus:
            return {"ok": True, "matches": [], "agent_instruction": "No product matched; ask the retailer to "
                                                                    "say the brand and pack size again."}
        by_id = {p["SKU_ID"]: p for p in rows}
        out = []
        for p in (by_id[s] for s in m.skus):
            st = self._stock(p["SKU_ID"]) if self.s.retailer else None
            out.append({"sku_id": p["SKU_ID"], "product": p["Product_Name"], "pack_size": p["Pack_Size"],
                        "price_inr": p["Distributor_Billing_Price_INR"], "mrp_inr": p["MRP_INR"],
                        "selling_unit": p["Selling_Unit"],
                        "available_units": st["Available_Stock_Units"] if st else None})
            if st and st["Available_Stock_Units"] == 0:
                out[-1]["out_of_stock"] = True
                out[-1]["alternatives"] = self._alternatives(p["SKU_ID"])
        res = {"ok": True, "matches": out}
        if m.note:
            res["agent_instruction"] = m.note
        elif len(out) > 1:
            res["agent_instruction"] = "Several SKUs match. Ask which pack size/variant before adding."
        elif out and out[0].get("out_of_stock"):
            res["agent_instruction"] = ("Out of stock at their distributor. Say so plainly and offer at most the "
                                        "first listed alternative, once, without pressure. Never suggest "
                                        "a product that is not in `alternatives`.")
        return res

    # ---------------- cart ----------------
    def _resolve_product(self, product: str):
        """sku_id or spoken product name -> (product row, error dict). Never picks among several matches."""
        p = self._product(product)
        if p:
            return p, None
        matches = self.search_products(product)["matches"]
        if len(matches) == 1:
            return self._product(matches[0]["sku_id"]), None
        if not matches:
            return None, {"ok": False, "error": "product_not_found",
                          "agent_instruction": f"No product matches '{product}'. Ask the retailer to say the "
                                               "brand and pack size again."}
        found = self.search_products(product)
        return None, {"ok": False, "error": "ambiguous_product",
                      "matches": [{k: m[k] for k in ("sku_id", "product", "pack_size", "available_units")}
                                  for m in matches],
                      "agent_instruction": (found.get("agent_instruction", "") + " " if len(matches) else "")
                                           + "Several products match. Ask which one (variant / pack size), "
                                           "then call set_item_quantity again with its sku_id. Nothing was added."}

    def set_item_quantity(self, product: str, quantity: float, unit: str = "piece",
                          confirmed_unusual: bool = False):
        """Set (not add) the quantity for a product (sku_id or spoken name). quantity=0 removes it.
        A request that ends in a question (which pack? how many pieces? really 50?) stays open until the
        product is set or removed (R002 Dec 9: Saffola Gold 5 L was forgotten after an interruption)."""
        r = self._set_item_quantity(product, quantity, unit, confirmed_unusual)
        if r.get("ok"):
            sku = r.get("removed") or (r.get("line") or {}).get("sku_id") or (self._product(product) or {}).get("SKU_ID")
            self.s.open_requests = [o for o in self.s.open_requests if sku not in o["skus"]]
        elif r.get("error") in OPEN_ERRORS and self.s.retailer and self.s.identity_verified:
            p, _ = self._resolve_product(product)
            if p:
                skus = [x["SKU_ID"] for x in self._q("SELECT SKU_ID FROM products WHERE Product_Name=?",
                                                     (p["Product_Name"],))]
                label = p["Product_Name"]
            else:
                skus = [m["sku_id"] for m in r.get("matches", [])]
                label = str(product)
            if skus:
                self.s.open_requests = [o for o in self.s.open_requests if o["label"] != label]
                self.s.open_requests.append({"label": label, "skus": skus, "asked": f"{quantity:g} {unit}",
                                             "question": r["error"]})
        return r

    def _set_item_quantity(self, product: str, quantity: float, unit: str = "piece",
                           confirmed_unusual: bool = False):
        err = self._need_retailer()
        if err:
            return err
        p, err = self._resolve_product(product)
        if err:
            return err
        sku = p["SKU_ID"]
        if self.s.retailer_said and not self._discussed(sku):
            self._log("product_check", {"sku_id": sku, "heard": self.s.last_retailer_text})
            packs = [f"{x['Product_Name']} {x['Pack_Size']}" for x in self._q(
                "SELECT * FROM products WHERE Brand=? ORDER BY SKU_ID", (p["Brand"],))]
            return {"ok": False, "error": "product_not_discussed", "sku_id": sku,
                    "agent_instruction": f"Nothing was added. Nobody named {p['Product_Name']} {p['Pack_Size']} "
                                         f"(the retailer said: \"{self.s.last_retailer_text}\"). Never switch to "
                                         f"another product on your own. If they asked for a size the product "
                                         f"you were discussing does not come in, say which packs it does come in "
                                         f"and ask which product they mean (e.g. 'Kya aap {p['Product_Name']} "
                                         f"{p['Pack_Size']} ki baat kar rahe hain?'). {p['Brand']} packs: "
                                         + "; ".join(packs) + "."}
        for a, b in spoken_ranges(self.s.last_retailer_text):
            if quantity in (a, b):
                # "पंधरा-वीस" (15-20): a range, or Chrome writing "पंधरा पीस" (15 pieces) as "पंधरा वीस"
                # (R009, Dec 8: agent picked 20 when the retailer had said 15 pieces). Never pick.
                self._log("range_check", {"heard": self.s.last_retailer_text, "options": [a, b]})
                return {"ok": False, "error": "quantity_range", "options": [a, b],
                        "agent_instruction": f"Nothing was added. The retailer's words \"{self.s.last_retailer_text}\" "
                                             f"contain two numbers, {a} and {b}: either a range, or speech "
                                             f"recognition heard 'piece/पीस' as '{b}'. Ask which one, saying both "
                                             f"numbers (e.g. '{a} piece ki {b}?'), then set the number they say."}
        if self.s.retailer_said and quantity:
            window = self.s.retailer_said[-2:] + [l for l in self.s.agent_said.strip().split("\n") if l][-2:]
            said, dozens, sizes = set(), set(), set()
            for line in window:
                a, b, c = heard_numbers(line, with_sizes=True)
                said, dozens, sizes = said | a, dozens | b, sizes | c
            unit_kind = UNIT_ALIASES.get(unit.strip().lower())
            allowed = said if unit_kind == "dozen" else said | dozens
            if unit_kind in ("litre", "kg"):
                allowed = allowed | sizes                     # "10 litre Saffola Gold": the amount itself
            said = said | sizes
            # R002 Dec 9: "वन डाजेन" (one dozen) became quantity=12 unit=dozen = 144. Only judged when some
            # number was recognised (number words of every language are not listed).
            if said and quantity not in allowed:
                self._log("quantity_check", {"sku_id": sku, "quantity": quantity, "unit": unit,
                                             "heard": self.s.last_retailer_text})
                return {"ok": False, "error": "quantity_not_heard", "numbers_heard": sorted(said),
                        "agent_instruction": f"Nothing was added. Nobody said {quantity:g} {unit} (the retailer "
                                             f"said: \"{self.s.last_retailer_text}\"). Use the number exactly as "
                                             f"said with its own unit (e.g. 'one dozen' = quantity 1, unit dozen; "
                                             f"'12 piece' = quantity 12, unit piece). If unsure, ask how many "
                                             f"pieces."}
        u = UNIT_ALIASES.get(unit.strip().lower())
        if u is None:
            return {"ok": False, "error": "unknown_unit",
                    "agent_instruction": f"Unit '{unit}' not understood. Ask the retailer how many pieces."}
        if u == "box":
            return {"ok": False, "error": "box_conversion_unknown",
                    "agent_instruction": f"Nothing was added. We have no box/carton size for {p['Product_Name']} "
                                         f"{p['Pack_Size']}. Ask for the TOTAL number of pieces, e.g. 'Kul kitne "
                                         "piece bhejun?'. Do not ask how many pieces are in a box, and never "
                                         "multiply anything yourself."}
        if u == "dozen":
            units = quantity * 12
        elif u in ("litre", "kg"):
            base_u, vol = _pack_volume(p["Pack_Size"])
            if base_u != u or not vol:
                return {"ok": False, "error": "unit_mismatch",
                        "agent_instruction": f"{p['Product_Name']} is sold as {p['Pack_Size']} {p['Selling_Unit']}. Ask for number of packs."}
            # "5 litre" of Saffola Gold = five 1 L bottles OR one 5 L can (R008, Dec 8: retailer meant two
            # 5 L cans and got five 1 L). Several packs fit -> ask, never pick.
            options = []
            for sib in self._q("SELECT * FROM products WHERE Product_Name=?", (p["Product_Name"],)):
                su, sv = _pack_volume(sib["Pack_Size"])
                n = quantity / sv if su == u and sv else 0
                if n >= 1 and abs(n - round(n)) < 1e-6:
                    options.append({"sku_id": sib["SKU_ID"], "pack_size": sib["Pack_Size"], "packs": int(round(n)),
                                    "price_inr": sib["Distributor_Billing_Price_INR"] * int(round(n))})
            if len(options) > 1:
                said = " or ".join(f"{o['packs']} x {o['pack_size']}" for o in options)
                return {"ok": False, "error": "ambiguous_pack", "options": options,
                        "agent_instruction": f"Nothing was added. {quantity:g} {unit} of {p['Product_Name']} could be "
                                             f"{said}. Ask which they mean. If they mentioned a number of cans/"
                                             f"bottles of one size (e.g. 'do 5 litre ke can'), use that pack's "
                                             f"sku_id with that number and unit 'piece'."}
            units = quantity / vol
        else:
            units = quantity
        if abs(units - round(units)) > 1e-6:
            return {"ok": False, "error": "non_integer_units",
                    "agent_instruction": f"{quantity} {unit} is not a whole number of {p['Pack_Size']} packs. Clarify."}
        units = int(round(units))
        if units < 0:
            return {"ok": False, "error": "negative_quantity"}
        if units == 0:
            if sku in self.s.cart and len(self.s.cart) == 1 and self.s.turn_cart_size >= 2:
                # emptying a multi-item order item by item = cancelling it (R008: one "cancel" wiped ₹1,824)
                return {"ok": False, "error": "use_cancel_order",
                        "agent_instruction": "This would empty the whole order. Call cancel_order instead "
                                             "(it asks the retailer once to be sure). The last item is still "
                                             "in the order."}
            self.s.cart.pop(sku, None)
            self.s.cart_version += 1
            self._log("cart_remove", {"sku_id": sku})
            return {"ok": True, "removed": sku, "cart": self.view_cart()["lines"]}
        if units < p["MOQ_Units"]:
            return {"ok": False, "error": "below_moq", "moq_units": p["MOQ_Units"]}
        usual, limit = self._usual_units(sku)
        if units > limit and not confirmed_unusual:
            # speech recognition mixes up numbers (pandrah/pachaas, saath/sattar): confirm before it counts
            self._log("unusual_quantity_check", {"sku_id": sku, "requested_units": units, "usual_units": usual})
            return {"ok": False, "error": "unusual_quantity", "requested_units": units, "usual_units": usual,
                    "agent_instruction": f"Nothing was added. {units} is far above their usual {usual} for "
                                         f"{p['Product_Name']} {p['Pack_Size']}. Confirm the number once, in "
                                         f"words and digits, mentioning the usual (e.g. 'pachaas, yaani 50 "
                                         f"piece? Aap usually {usual} lete hain'). If they confirm, call "
                                         f"set_item_quantity again with confirmed_unusual=true."}
        if units > limit and confirmed_unusual and self.s.retailer_said \
                and not confirms_number(self.s.last_retailer_text, units):
            self._log("confirmation_refused", {"what": "unusual_quantity", "sku_id": sku, "units": units,
                                               "heard": self.s.last_retailer_text})
            return {"ok": False, "error": "unusual_not_confirmed", "requested_units": units, "usual_units": usual,
                    "agent_instruction": f"Nothing was added. The retailer has not clearly confirmed {units} "
                                         f"(they said: \"{self.s.last_retailer_text}\"). Ask once more, plainly: "
                                         f"{units} piece, or their usual {usual}?"}
        st = self._stock(sku)
        avail = st["Available_Stock_Units"]
        if avail == 0:
            return {"ok": False, "error": "out_of_stock", "alternatives": self._alternatives(sku),
                    "agent_instruction": "Say it is out of stock at their distributor. Offer at most one "
                                         "relevant in-stock alternative, without pressure."}
        if units > avail:
            return {"ok": False, "error": "exceeds_stock", "requested_units": units, "available_units": avail,
                    "agent_instruction": f"Nothing was changed. Only {avail} units are in stock at their "
                                         f"distributor right now. Ask whether to send {avail} instead. We have "
                                         "no restock date: never promise when more will come; if asked, say "
                                         "the sales rep will confirm (escalate_to_human) and continue."}
        self.s.cart[sku] = units
        self.s.cart_version += 1
        self._log("cart_set", {"sku_id": sku, "units": units})
        return {"ok": True, "line": self._line(sku, units), "cart_total_inr": self.view_cart()["total_value_inr"]}

    def view_cart(self):
        lines = [self._line(s, q) for s, q in self.s.cart.items()]
        return {"ok": True, "lines": lines, "total_value_inr": round(sum(l["line_value_inr"] for l in lines), 2)}

    def get_order_summary(self):
        """Read-back text. Must be called (and read out) after the last cart change before confirming."""
        c = self.view_cart()
        if not c["lines"]:
            return {"ok": False, "error": "empty_cart"}
        if self.s.open_requests and not self.s.open_nudged:
            self.s.open_nudged = True
            o = self.s.open_requests[0]
            return {"ok": False, "error": "open_request_pending",
                    "agent_instruction": f"Before the read-back: the retailer asked for {o['label']} "
                                         f"({o['asked']}) and that was never settled ({o['question']}). Ask once, "
                                         f"briefly, whether they still want it and how many. If they don't, "
                                         f"call get_order_summary again."}
        missed = [self._product(s) for s in self.s.recommended
                  if s not in self.s.cart and not self._agent_mentioned(self._product(s)["Product_Name"])]
        if missed and not self.s.recs_nudged:
            # R009, Dec 8: the second recommendation (Parachute Hair Cream, 11 last time) was never offered;
            # the agent asked a generic "anything else?" and went to the read-back. Asked once.
            self.s.recs_nudged = True
            p = missed[0]
            last = next((h["last_order_units"] for h in self.s.pack.get("purchase_history", [])
                         if h["sku_id"] == p["SKU_ID"]), None)
            return {"ok": False, "error": "recommendation_pending", "sku_id": p["SKU_ID"],
                    "agent_instruction": f"Before the read-back, offer the other recommended item once, by name: "
                                         f"{p['Product_Name']} {p['Pack_Size']}"
                                         + (f" (last time {last} pieces)" if last else "")
                                         + ". One short question. If they decline, call get_order_summary."}
        cand = self._cross_sell_candidate() if self.s.retailer else None
        if cand and not self.s.cross_sell_offered and not self.s.cross_sell_nudged:
            # Seen Dec 8 (R008 replay): agent went from the replenishment straight to "anything else?" and the
            # read-back. Asked once; a second call reads back anyway (retailer in a hurry is fine).
            self.s.cross_sell_nudged = True
            return {"ok": False, "error": "cross_sell_pending",
                    "agent_instruction": f"Before the read-back, offer the cross-sell once, by name: "
                                         f"{cand['product']} {cand['pack_size']} at Rs {cand['price_inr']} "
                                         f"(reason: {cand['reason']}). One short sentence. After their answer "
                                         f"call mark_cross_sell_offered, then get_order_summary."}
        self.s.summary_version_read = self.s.cart_version
        self.s.summary_turn, self.s.readback_interrupted = self.s.turns, False
        self._log("stage", {"stage": "READ_BACK"})
        return {**c, "agent_instruction": f"Read back EVERY line (product, pack, quantity) and the exact "
                                          f"total of {c['total_value_inr']:g} rupees (never 'about' / "
                                          f"'lagbhag': it is exact), then ask for explicit confirmation."}

    def confirm_order(self, retailer_said_yes: bool):
        """Finalise only after a fresh read-back and an explicit yes."""
        err = self._need_retailer()
        if err:
            return err
        if not self.s.cart:
            return {"ok": False, "error": "empty_cart"}
        if self.stage() != "READ_BACK":            # same as: cart changed since the last read-back
            return {"ok": False, "error": "summary_stale",
                    "agent_instruction": "The order changed after the last read-back. Call get_order_summary, "
                                         "read it out again, and get confirmation."}
        if not retailer_said_yes:
            return {"ok": False, "error": "not_confirmed"}
        if self.s.retailer_said:                  # §7.2: a backchannel is not a confirmation
            ask = ("Ask the confirmation question again, in their language (e.g. 'Kya main yeh order place kar "
                   "doon?'), and wait for a clear yes. Nothing was placed.")
            if self.s.readback_interrupted:
                self._log("confirmation_refused", {"why": "read-back interrupted"})
                return {"ok": False, "error": "readback_interrupted",
                        "agent_instruction": "Your read-back was cut off, so they did not hear the whole order. "
                                             "Call get_order_summary, read it again in full, then ask."}
            if self.s.turns <= self.s.summary_turn:
                self._log("confirmation_refused", {"why": "no answer after read-back"})
                return {"ok": False, "error": "no_clear_confirmation",
                        "agent_instruction": "They have not answered the read-back yet. " + ask}
            if not is_clear_yes(self.s.last_retailer_text):
                self._log("confirmation_refused", {"why": "not a clear yes", "heard": self.s.last_retailer_text})
                return {"ok": False, "error": "no_clear_confirmation",
                        "agent_instruction": f"\"{self.s.last_retailer_text}\" is not a clear yes to the order. "
                                             + ask}
        for sku, q in self.s.cart.items():  # re-validate stock at commit time
            if q > self._stock(sku)["Available_Stock_Units"]:
                return {"ok": False, "error": "stock_changed", "sku_id": sku}
        r = self.s.retailer
        cart = self.view_cart()
        order_id = "ORD-" + datetime.now().strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()
        payload = {
            "order_id": order_id, "call_id": self.s.call_id, "created_at": _now(),
            "retailer_id": r["Retailer_ID"], "retailer_name": r["Retailer_Name"],
            "distributor_id": r["Distributor_ID"], "channel": "AI_TELECALL",
            "lines": cart["lines"], "total_value_inr": cart["total_value_inr"],
            "pricing_basis": "Distributor_Billing_Price_INR",
            "confirmation_status": "CONFIRMED_BY_RETAILER",
        }
        self.con.execute("INSERT INTO orders VALUES(?,?,?,?,?,?,?,?)",
                         (order_id, self.s.call_id, r["Retailer_ID"], r["Distributor_ID"], payload["created_at"],
                          payload["total_value_inr"], "CONFIRMED", json.dumps(payload, ensure_ascii=False)))
        self.con.commit()
        ORDERS_DIR.mkdir(exist_ok=True)
        (ORDERS_DIR / f"{order_id}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        self.s.order_id, self.s.outcome = order_id, "order_placed"
        self._log("order_confirmed", {"order_id": order_id, "total": payload["total_value_inr"]})
        return {"ok": True, "order": payload,
                "agent_instruction": "Tell them the order is placed with their distributor, thank them in one "
                                     "sentence, and call end_call with outcome 'order_placed'."}

    # ---------------- exceptions ----------------
    def schedule_callback(self, when: str, reason: str = ""):
        """A callback needs a clock time ("kal shaam 6 baje", "tomorrow 11 am"); "kal" alone is not enough."""
        if not re.search(r"\d", when or ""):
            return {"ok": False, "error": "callback_time_unclear",
                    "agent_instruction": "Ask what time suits them for the callback (e.g. 'kal kitne baje "
                                         "call karoon?'). Then call schedule_callback again with that time."}
        prior = [e for e in self.s.events if e["type"] == "callback"]
        self._log("callback", {"when": when, "reason": reason, "rescheduled": bool(prior)})
        self.s.outcome = self.s.outcome or "callback"
        return {"ok": True, "agent_instruction": "Repeat the callback time, close politely in one sentence, and call end_call with outcome 'callback'. Do not push an order."}

    def log_complaint(self, description: str, related_sku: str = "", order_reference: str = ""):
        self._log("complaint", {"description": description, "sku_id": related_sku, "order_ref": order_reference})
        self._log("escalation", {"reason": "complaint", "route_to": "distributor_sales_rep"})
        return {"ok": True, "call_state": self._state_brief(), "agent_instruction": "Apologise, confirm the complaint is recorded and that a sales "
                                                 "rep will follow up within 24 hours. Then ask if they still want "
                                                 "to place today's order."}

    def escalate_to_human(self, reason: str):
        """Hand a question or problem to a human sales rep. The call itself carries on: an open question
        (delivery date, restock, scheme) is no reason to drop today's order."""
        self.s.escalated = True
        if self.s.escalation_reasons:
            # R008 Dec 8: three escalations in one call = three tickets for one shop. One rep, one call back.
            self.s.escalation_reasons.append(reason)
            self._log("escalation_update", {"reason": reason, "all_reasons": self.s.escalation_reasons})
            return {"ok": True, "merged": True, "call_state": self._state_brief(),
                    "agent_instruction": "Added to the same follow-up the sales rep already has. Say in a few "
                                         "words that the rep will cover this too, then CONTINUE the call."}
        self.s.escalation_reasons.append(reason)
        self._log("escalation", {"reason": reason, "route_to": "human_sales_rep"})
        return {"ok": True, "call_state": self._state_brief(), "agent_instruction": "Tell the retailer, in one sentence, that a sales representative "
                                                 "will call them back about this. Then CONTINUE the call: go back "
                                                 "to the open question or today's order (e.g. the items still "
                                                 "pending). Only end the call if the retailer says they want to "
                                                 "stop or asked to talk to a person instead of you."}

    def request_discount(self, details: str):
        """Agent cannot authorise discounts; it records the request instead."""
        self._log("discount_request", {"details": details})
        return {"ok": True, "authorised": False,
                "agent_instruction": "Say you cannot offer extra discounts; the request is noted for the sales rep."}

    def set_do_not_call(self, reason: str = ""):
        self._log("do_not_call", {"reason": reason})
        if self.s.retailer:
            self.con.execute("UPDATE preferences SET Do_Not_Call_Flag='Yes' WHERE Retailer_ID=?",
                             (self.s.retailer["Retailer_ID"],))
            self.con.commit()
        self.s.outcome = "do_not_call"
        return {"ok": True, "agent_instruction": "Acknowledge, apologise for the disturbance, end the call."}

    def log_market_insight(self, insight: str):
        self._log("market_insight", {"insight": insight})
        return {"ok": True}

    def cancel_order(self, reason: str = "", retailer_confirmed: bool = False):
        """Cancel the whole order. First call asks the agent to check once; the second (after a clear yes)
        clears the cart and records what was lost and why."""
        err = self._need_retailer()
        if err:
            return err
        if not self.s.cart:
            return {"ok": False, "error": "empty_cart",
                    "agent_instruction": "There is no order to cancel. Do not ask about a new order."}
        if not (retailer_confirmed and self.s.cancel_asked):
            self.s.cancel_asked = True
            return {"ok": False, "error": "confirm_cancel", "cart": self.view_cart(),
                    "agent_instruction": "Nothing was cancelled. Ask once, gently: cancel the WHOLE order? "
                                         "And ask why (price, stock, timing, a problem?). Offer the simple "
                                         "fix if there is one (change a quantity, a callback later). If they "
                                         "still want to cancel, call cancel_order again with "
                                         "retailer_confirmed=true and the reason."}
        c = self.view_cart()
        self._log("order_cancelled", {"lines": [{"sku_id": l["sku_id"], "units": l["quantity_units"]}
                                                for l in c["lines"]],
                                      "value_inr": c["total_value_inr"], "reason": reason})
        self.s.cart.clear()
        self.s.cart_version += 1
        self.s.cancelled_at_turn, self.s.cancel_reason = self.s.turns, (reason or "").strip()
        return {"ok": True, "cancelled_value_inr": c["total_value_inr"],
                "agent_instruction": "Acknowledge the cancellation politely. Do NOT ask whether they want a "
                                     "new order. If the reason was price/discount, say the sales rep will "
                                     "follow up (escalate_to_human with the reason). Then ask once whether "
                                     "a callback later would suit them, and wait for the answer. Only after "
                                     "that say goodbye, and call end_call (outcome 'order_cancelled', or "
                                     "'callback' after schedule_callback) in the SAME turn as the goodbye."}

    def end_call(self, outcome: str):
        """Close the call (LLM tool). Right after a cancellation the retailer must first get the chance to
        say why and to take a callback: seen 2 of 2 runs (Dec 8), the agent said goodbye at once."""
        just_cancelled = self.s.cancelled_at_turn == self.s.turns and self.s.cancelled_at_turn >= 0
        if just_cancelled and not any(e["type"] == "callback" for e in self.s.events):
            ask_why = "" if self.s.cancel_reason else "ask briefly why they cancelled (price, stock, timing?) and "
            return {"ok": False, "error": "callback_not_offered",
                    "agent_instruction": f"Do not say goodbye yet. Acknowledge the cancellation, {ask_why}ask "
                                         f"once whether a callback later would suit them. Then wait for their "
                                         f"answer; end_call after it (or schedule_callback if they agree)."}
        return self.close_call(outcome)

    def close_call(self, outcome: str):
        """Close the call from the app (hang-up, disconnect) or after end_call's checks."""
        if outcome == "no_order" and self.s.cancelled_at_turn >= 0 and not self.s.cart:
            outcome = "order_cancelled"
        if not self.s.outcome and self.s.escalated and outcome == "no_order":
            outcome = "escalated"           # nothing ordered, but a rep has something to follow up
        self.s.outcome = self.s.outcome or outcome
        self._log("call_ended", {"outcome": self.s.outcome})
        return {"ok": True, "outcome": self.s.outcome, "order_id": self.s.order_id}


# Tool names exposed to the LLM (function-calling schema is built from these).
LLM_TOOLS = ["verify_identity", "get_recommendations", "search_products", "set_item_quantity",
             "view_cart", "get_order_summary", "confirm_order", "mark_cross_sell_offered",
             "schedule_callback", "log_complaint", "escalate_to_human", "request_discount",
             "set_do_not_call", "log_market_insight", "cancel_order", "get_call_state", "suggest_products",
             "end_call"]
