"""Unit tests for the deterministic tools, mapped to Call_Scenarios IDs."""
import pytest

from agent.data import build_db, connect
from agent.tools import CallSession, SalesTools


@pytest.fixture
def con(tmp_path):
    db = tmp_path / "t.db"
    build_db(db=db)
    return connect(db)


def tools_for(con, rid):
    t = SalesTools(con, CallSession())
    assert t.start_call(rid)["ok"]
    t.s.last_retailer_text = "haan ji, main hi hoon"
    assert t.verify_identity(True)["ok"]
    t.s.recs_nudged = True      # these tests don't speak the recommendations; the nudge has its own test
    return t


def find(con, sql):
    return con.execute(sql).fetchone()


def test_dnc_retailer_blocked(con):  # R001 Sharma Traders is DNC=Yes
    r = SalesTools(con).start_call("R001")
    assert not r["ok"] and r["error"] == "do_not_call"


def test_identity_required_before_history(con):  # CS15
    t = SalesTools(con)
    t.start_call("R002")
    assert t.get_recommendations()["error"] == "identity_not_verified"
    assert t.verify_identity(False)["ok"]
    assert t.get_recommendations()["ok"] is False


def test_recommendations_in_stock_and_capped(con):
    t = tools_for(con, "R002")
    rec = t.get_recommendations()
    assert rec["ok"] and rec["recommended"]
    for x in rec["recommended"]:
        assert 0 < x["suggested_units"] <= x["available_units"]


def test_quantity_change_sets_not_adds(con):  # CS04
    t = tools_for(con, "R002")
    sku = "P001"
    avail = t._stock(sku)["Available_Stock_Units"]
    if avail >= 15:
        t.set_item_quantity(sku, 10, confirmed_unusual=True)
        t.set_item_quantity(sku, 15, confirmed_unusual=True)
        assert t.s.cart[sku] == 15


def test_box_needs_clarification(con):  # CS07
    t = tools_for(con, "R002")
    r = t.set_item_quantity("P001", 2, "boxes")
    assert r["error"] == "box_conversion_unknown" and not t.s.cart


def test_litres_convert_for_1l_pack(con):
    t = tools_for(con, "R002")
    avail = t._stock("P006")["Available_Stock_Units"]
    r = t.set_item_quantity("P006", 3, "litre")            # only 1 L bottles make 3 litres
    if avail >= 3:
        assert r["ok"] and t.s.cart["P006"] == 3


def test_ambiguous_parachute_small(con):  # CS12
    t = tools_for(con, "R002")
    r = t.search_products("Parachute 200 ml")
    assert len(r["matches"]) > 1 and "agent_instruction" in r


def test_out_of_stock_rejected_with_alternative(con):  # CS03
    row = find(con, """SELECT r.Retailer_ID, i.SKU_ID FROM inventory i JOIN retailers r USING(Distributor_ID)
                       JOIN preferences p USING(Retailer_ID)
                       WHERE i.Available_Stock_Units=0 AND p.Do_Not_Call_Flag='No' LIMIT 1""")
    t = tools_for(con, row[0])
    r = t.set_item_quantity(row[1], 5)
    assert r["error"] == "out_of_stock" and row[1] not in t.s.cart
    assert all(a["available_units"] > 0 for a in r["alternatives"])


def test_exceeds_stock(con):  # CS13
    t = tools_for(con, "R002")
    avail = t._stock("P001")["Available_Stock_Units"]
    r = t.set_item_quantity("P001", avail + 1, confirmed_unusual=True)
    assert r["error"] == "exceeds_stock" and r["available_units"] == avail


def test_confirm_requires_fresh_readback(con):  # CS17
    t = tools_for(con, "R002")
    t.set_item_quantity("P002", 2)
    assert t.confirm_order(True)["error"] == "summary_stale"
    t.get_order_summary()
    t.set_item_quantity("P002", 3)                  # correction after read-back
    assert t.confirm_order(True)["error"] == "summary_stale"
    t.get_order_summary()
    r = t.confirm_order(True)
    assert r["ok"] and r["order"]["lines"][0]["quantity_units"] == 3
    assert r["order"]["total_value_inr"] == 3 * 84


def test_no_order_without_yes(con):  # CS09
    t = tools_for(con, "R002")
    t.set_item_quantity("P002", 2)
    t.get_order_summary()
    assert not t.confirm_order(False)["ok"]
    assert find(con, "SELECT COUNT(*) FROM orders")[0] == 0


def test_dnc_and_callback_and_complaint_logged(con):  # CS02, CS06, CS16
    t = tools_for(con, "R002")
    assert t.schedule_callback("kal")["error"] == "callback_time_unclear"
    assert t.schedule_callback("after 5 PM")["ok"]
    t.log_complaint("last order wrong quantity", "P001")
    t.set_do_not_call("retailer asked")
    types = [e["type"] for e in t.s.events]
    assert {"callback", "complaint", "escalation", "do_not_call"} <= set(types)
    assert find(con, "SELECT Do_Not_Call_Flag FROM preferences WHERE Retailer_ID='R002'")[0] == "Yes"


def test_discount_never_authorised(con):  # CS08
    t = tools_for(con, "R002")
    assert t.request_discount("5% extra")["authorised"] is False


def test_search_flags_oos_with_same_category_alternatives(con):  # CS03
    t = tools_for(con, "R002")                      # D001 has Livon Serum 100 ml (P012) at 0 stock
    r = t.search_products("Livon Serum 100 ml")
    m = r["matches"][0]
    assert m["sku_id"] == "P012" and m["out_of_stock"]
    assert m["alternatives"] and all(a["available_units"] > 0 for a in m["alternatives"])
    assert m["alternatives"][0]["sku_id"] == "P013"  # same product, other pack first


def test_set_item_by_spoken_name(con):  # one call per item: voice model can't chain search -> set
    t = tools_for(con, "R002")
    assert t.set_item_quantity("Parachute 500 ml", 6)["ok"] and t.s.cart == {"P001": 6}
    r = t.set_item_quantity("Parachute 200 ml", 5)               # CS12: 3 variants, never guess
    assert r["error"] == "ambiguous_product" and len(r["matches"]) > 1 and "P002" not in t.s.cart
    assert t.set_item_quantity("Parachute Aloe Vera 200 ml", 5)["ok"] and t.s.cart["P005"] == 5
    assert t.set_item_quantity("Fair and Lovely", 5)["error"] == "product_not_found"
    assert t.set_item_quantity("Parachute 500 ml", 10, "box")["error"] == "box_conversion_unknown"


def test_verify_identity_returns_recommendations(con):  # voice model must not invent history
    t = SalesTools(con)
    t.start_call("R002")
    t.s.last_retailer_text = "haan ji"
    r = t.verify_identity(True)
    assert r["recommendations"]["ok"] and r["recommendations"]["recommended"]
    skus = {x["sku_id"] for x in r["recommendations"]["recommended"]}
    hist = {row[0] for row in con.execute("SELECT SKU_ID FROM purchase_history WHERE Retailer_ID='R002'")}
    assert skus <= hist


def test_cross_sell_once_and_only_when_available(con):  # CS14
    t = tools_for(con, "R002")                       # R002: "No clear opportunity"
    assert t.mark_cross_sell_offered(False)["error"] == "no_cross_sell_this_call"
    rid = find(con, """SELECT Retailer_ID FROM preferences WHERE Do_Not_Call_Flag='No'
                       AND Cross_Sell_Opportunity='Livon / Set Wet personal care cross-sell'""")[0]
    t = tools_for(con, rid)
    cand = t.get_recommendations()["cross_sell"]
    assert t.mark_cross_sell_offered(False)["error"] == "cart_empty"          # §7.5: after the main order
    t.s.cart["P001"] = 1
    t.s.agent_said += f"Kuch aur lena hai?\n"           # a general question is not an offer (Dec 8, R003)
    r = t.mark_cross_sell_offered(False)
    assert r["error"] == "cross_sell_not_offered" and cand["product"] in r["agent_instruction"]
    assert not t.s.cross_sell_offered
    t.s.agent_said += f"Naya {cand['product']} {cand['pack_size']} bhi rakh lijiye, bahut chal raha hai.\n"
    r = t.mark_cross_sell_offered(False)
    assert r["ok"] and "get_order_summary" in r["agent_instruction"]
    assert t.mark_cross_sell_offered(True)["error"] == "cross_sell_already_offered"


def test_recommendations_top2_and_offer_capped_by_stock(con):
    t = tools_for(con, "R003")
    recs = t.get_recommendations()["recommended"]
    assert len(recs) == 2
    for x in recs:
        assert x["offer_units"] == min(x["last_order_units"], x["available_units"])
    oats = next(x for x in recs if x["sku_id"] == "P009")     # last time 15, only 13 in stock (Dec 8 call)
    assert oats["offer_units"] == oats["available_units"] < oats["last_order_units"]


def test_summary_states_exact_total(con):
    t = tools_for(con, "R002")
    sku = t.get_recommendations()["recommended"][0]["sku_id"]
    t.set_item_quantity(sku, 2)
    r = t.get_order_summary()
    assert f"{r['total_value_inr']:g} rupees" in r["agent_instruction"] and "lagbhag" in r["agent_instruction"]



@pytest.mark.parametrize("said", ["नमस्कार", "Hello?", "hello ji", "Namaste sir", "boliye", "kaun?", "வணக்கம்",
                                  "[You were interrupted mid-sentence.] नमस्कार", ""])
def test_greeting_is_not_identity_confirmation(con, said):  # CS15
    t = SalesTools(con)
    t.start_call("R008")
    t.s.last_retailer_text = said
    r = t.verify_identity(True)
    assert r["error"] == "no_explicit_confirmation" and not t.s.identity_verified
    assert t.get_recommendations()["error"] == "identity_not_verified"     # nothing leaks


@pytest.mark.parametrize("said", ["हो", "haan ji", "yes", "हो, बोला", "Patel store se bol raha hoon", "ஆமா"])
def test_real_confirmation_accepted(con, said):
    t = SalesTools(con)
    t.start_call("R008")
    t.s.last_retailer_text = said
    assert t.verify_identity(True)["ok"] and t.s.identity_verified



def test_escalation_keeps_call_going(con):  # open question -> rep follows up, order continues
    t = tools_for(con, "R002")
    r = t.escalate_to_human("asked restock date")
    assert r["ok"] and "CONTINUE" in r["agent_instruction"] and t.s.outcome is None
    assert t.set_item_quantity("P002", 2)["ok"]                      # can still order after escalating
    assert t.end_call("no_order")["outcome"] == "escalated"           # no order, but rep follow-up flagged


def test_exceeds_stock_makes_no_restock_promise(con):  # CS13
    t = tools_for(con, "R002")
    avail = t._stock("P001")["Available_Stock_Units"]
    r = t.set_item_quantity("P001", avail + 1, confirmed_unusual=True)
    assert "never promise" in r["agent_instruction"] and "follow up on the rest" not in r["agent_instruction"]


def test_litres_matching_two_pack_sizes_are_asked_not_guessed(con):  # R008 Dec 8: 2 x 5 L became 5 x 1 L
    t = tools_for(con, "R008")
    r = t.set_item_quantity("P006", 5, "litre")
    assert r["error"] == "ambiguous_pack" and not t.s.cart
    assert {(o["sku_id"], o["packs"]) for o in r["options"]} == {("P006", 5), ("P007", 1)}
    assert t.set_item_quantity("P007", 2, "piece")["ok"] and t.s.cart == {"P007": 2}   # "do 5 litre ke can"


def test_unusual_quantity_needs_confirmation(con):  # 7.3: pachaas (50) heard, usual is 8
    t = tools_for(con, "R008")
    usual, limit = t._usual_units("P006")
    r = t.set_item_quantity("P006", 50)
    assert r["error"] == "unusual_quantity" and r["usual_units"] == usual and not t.s.cart
    assert "50" in r["agent_instruction"]
    assert any(e["type"] == "unusual_quantity_check" for e in t.s.events)
    r = t.set_item_quantity("P006", 50, confirmed_unusual=True)
    assert r["error"] == "exceeds_stock"              # confirmed: now the normal stock rules apply
    assert t.set_item_quantity("P006", usual + 2)["ok"]   # close to usual: straight in


def test_cancel_whole_order_asks_once_and_is_recorded(con):  # R008 Dec 8: one "cancel" wiped the cart
    t = tools_for(con, "R008")
    t.set_item_quantity("P006", 5)
    t.set_item_quantity("P003", 3)
    t.heard("ऑर्डर कॅन्सल करा")
    assert t.set_item_quantity("P006", 0)["ok"]                 # removing one item is fine
    r = t.set_item_quantity("P003", 0)                          # ...but not emptying the order this way
    assert r["error"] == "use_cancel_order" and t.s.cart == {"P003": 3}
    r = t.cancel_order("price", retailer_confirmed=True)        # not asked yet -> must ask first
    assert r["error"] == "confirm_cancel" and t.s.cart
    t.heard("हो, रद्द करा")
    r = t.cancel_order("discount refused", retailer_confirmed=True)
    assert r["ok"] and not t.s.cart and "new order" in r["agent_instruction"]
    ev = [e for e in t.s.events if e["type"] == "order_cancelled"][0]
    assert ev["value_inr"] == r["cancelled_value_inr"] > 0 and ev["reason"] == "discount refused"
    r = t.end_call("order_cancelled")                         # same turn: offer a callback first
    assert r["error"] == "callback_not_offered" and "why" not in r["agent_instruction"]   # reason known
    t.heard("नको, नंतर बघू")
    assert t.end_call("order_cancelled")["outcome"] == "order_cancelled"


def test_cancel_without_reason_asks_why_and_callback_allows_close(con):
    t = tools_for(con, "R002")
    t.s.cart["P001"] = 2
    t.heard("cancel kar do")
    t.cancel_order()
    t.heard("haan poora cancel")
    assert t.cancel_order(retailer_confirmed=True)["ok"]
    assert "why" in t.end_call("order_cancelled")["agent_instruction"]
    assert t.stage() == "CANCELLED"
    t.schedule_callback("kal 11 baje", "after cancel")
    assert t.end_call("callback")["ok"]


def test_app_close_skips_checks(con):
    t = tools_for(con, "R002")
    t.s.cart["P001"] = 2
    t.heard("cancel"); t.cancel_order(); t.heard("haan"); t.cancel_order("x", retailer_confirmed=True)
    assert t.close_call("no_order")["outcome"] == "order_cancelled"   # hang-up always closes, keeps the fact


# ---------------- §7.5 sales stages ----------------
def _livon_retailer(con):
    return find(con, """SELECT Retailer_ID FROM preferences WHERE Do_Not_Call_Flag='No'
                        AND Cross_Sell_Opportunity='Livon / Set Wet personal care cross-sell'""")[0]


def test_stage_flow_greet_to_confirmed(con):
    t = SalesTools(con)
    t.start_call(_livon_retailer(con))
    assert t.stage() == "GREET"
    t.heard("haan ji bolo, main hi hoon")
    assert t.stage() == "VERIFY"
    recs = t.verify_identity(True)["recommendations"]["recommended"]
    assert t.stage() == "REPLENISH" and t.s.recommended == [x["sku_id"] for x in recs]
    sku = recs[0]["sku_id"]
    t.s.agent_said += (f"Pichhli baar {recs[0]['product']} {recs[0]['pack_size']} ke {recs[0]['offer_units']} "
                       f"piece liye the, utne bhej doon?\n")
    assert t.set_item_quantity(sku, recs[0]["offer_units"], confirmed_unusual=True)["ok"]
    assert t.stage() == "REPLENISH"                     # cross-sell not offered yet
    cand = t._cross_sell_candidate()
    t.s.agent_said += f"{cand['product']} {cand['pack_size']} bhi try karenge?\n"
    assert t.stage() == "CROSS_SELL"
    assert t.mark_cross_sell_offered(False)["ok"]
    assert t.get_order_summary()["ok"] and t.stage() == "READ_BACK"
    t.heard("ek hi kar do")
    assert t.set_item_quantity(sku, 1)["ok"]
    assert t.stage() == "CROSS_SELL"                    # changed after read-back: summary stale
    assert t.confirm_order(True)["error"] == "summary_stale"
    t.get_order_summary()
    t.heard("haan kar do")
    assert t.confirm_order(True)["ok"] and t.stage() == "CONFIRMED"


def test_read_back_refused_once_when_cross_sell_skipped(con):
    t = tools_for(con, _livon_retailer(con))
    t.s.cart["P001"] = 1
    r = t.get_order_summary()
    assert r["error"] == "cross_sell_pending" and t._cross_sell_candidate()["product"] in r["agent_instruction"]
    assert t.get_order_summary()["ok"]                  # second time: the retailer is in a hurry, read back


def test_no_cross_sell_nudge_without_candidate(con):
    t = tools_for(con, "R002")                          # "No clear opportunity"
    t.s.cart["P001"] = 1
    assert t.get_order_summary()["ok"]


def test_exit_stages(con):
    t = tools_for(con, "R002")
    t.schedule_callback("kal shaam 6 baje", "busy")
    assert t.stage() == "CALLBACK"
    t = tools_for(con, "R002")
    t.end_call("no_order")
    assert t.stage() == "NO_ORDER"


def test_call_state_lists_pending_items(con):
    t = tools_for(con, _livon_retailer(con))
    t.s.recommended = ["P001"]
    t.log_complaint("last order had a leaking bottle")
    st = t.get_call_state()
    assert st["ok"] and st["stage"] == "REPLENISH"
    assert any("complaint" in p for p in st["pending"])
    assert any("Recommended item not discussed" in p for p in st["pending"])
    t.s.cart["P001"] = 1
    st = t.get_call_state()
    assert st["cross_sell_candidate"] and any("Cross-sell not offered" in p for p in st["pending"])
    assert any("not been read back" in p for p in st["pending"])


def test_complaint_and_escalation_return_call_state(con):
    t = tools_for(con, "R002")
    t.s.cart["P001"] = 1
    r = t.log_complaint("wrong item last time")
    assert r["call_state"]["stage"] == "REPLENISH" and r["call_state"]["pending"]
    assert t.escalate_to_human("delivery date")["call_state"]["stage"] == "REPLENISH"


def test_cross_sell_is_not_a_recommended_or_regular_item(con):
    t = tools_for(con, "R004")                       # Livon Serum 50 ml is a top reorder item for R004
    cand = t._cross_sell_candidate()
    assert cand["sku_id"] not in t.s.recommended
    t.s.cart[t.s.recommended[0]] = 5
    assert t._cross_sell_candidate()["sku_id"] == cand["sku_id"]      # stable through the call


# ---------------- call pack (loaded before dialling) ----------------
def test_call_pack_loaded_at_start_but_shared_only_after_verify(con):
    t = SalesTools(con, CallSession())
    started = t.start_call("R004")
    assert len(t.s.pack["catalogue"]) == 20 and len(t.s.pack["purchase_history"]) == 10
    assert "catalogue" not in started and "purchase_history" not in started       # nothing before verify
    t.heard("hello?")
    refused = t.verify_identity(True)                       # bare greeting: CS15 gate holds
    assert not refused["ok"] and "catalogue" not in refused
    assert "catalogue" not in t.verify_identity(False)      # wrong person: nothing shared
    t2 = tools_for(con, "R004")
    r = t2.s.events and t2.verify_identity(True)
    assert len(r["catalogue"]) == 20 and len(r["purchase_history"]) == 10
    p = next(c for c in r["catalogue"] if c["sku_id"] == "P001")
    stock = t2._stock("P001")["Available_Stock_Units"]
    assert p["price_inr"] == t2._product("P001")["Distributor_Billing_Price_INR"] and p["stock_units"] == stock


def test_declined_cross_sell_returns_the_read_back(con):
    t = tools_for(con, _livon_retailer(con))
    t.s.cart["P001"] = 2
    cand = t._cross_sell_candidate()
    t.s.agent_said += f"{cand['product']} {cand['pack_size']} bhi rakhenge?\n"
    r = t.mark_cross_sell_offered(False)
    assert r["order_summary"]["lines"][0]["sku_id"] == "P001" and t.stage() == "READ_BACK"
    t.heard("haan confirm karo")
    assert t.confirm_order(True)["ok"]                      # no separate get_order_summary needed


# ---------------- R009 call review (Dec 8) ----------------
def test_range_or_misheard_piece_is_asked(con):
    t = tools_for(con, "R009")
    t.s.agent_said += "Parachute Hair Cream 100 g ke 11 piece the, is baar bhi?\n"
    t.heard("[Your previous reply was NOT heard] पंधरा-वीस पाहिजे")     # retailer said "पंधरा पीस"
    r = t.set_item_quantity("P016", 20)
    assert r["error"] == "quantity_range" and r["options"] == [15, 20] and "P016" not in t.s.cart
    t.heard("पंधरा")
    assert t.set_item_quantity("P016", 15)["ok"]
    t.heard("10 se 15 bhej do")
    assert t.set_item_quantity("P016", 10)["error"] == "quantity_range"
    t.heard("bhej do 15 piece")                                         # "do" is not a number here
    assert t.set_item_quantity("P016", 15)["ok"]


def test_read_back_refused_once_when_a_recommendation_was_never_offered(con):
    t = tools_for(con, "R009")
    t.s.recs_nudged = False
    first, second = t.s.recommended
    t.s.agent_said += f"{t._product(first)['Product_Name']} ke 5 piece bhej doon?\n"
    t.s.cart[first] = 5
    r = t.get_order_summary()
    assert r["error"] == "recommendation_pending" and r["sku_id"] == second
    assert t._product(second)["Product_Name"] in r["agent_instruction"]
    assert t.get_order_summary()["ok"]                                  # once only


def test_stt_water_after_number_is_bottle():
    from agent.language import fix_stt
    assert fix_stt("पाच लिटरच्या दहा वॉटर") == "पाच लिटरच्या दहा बॉटल"
    assert fix_stt("मला वॉटर नको") == "मला वॉटर नको"


# ---------------- R002 call review (Dec 8): no silent product switch; offer kinds ----------------
def test_agent_cannot_switch_to_a_product_nobody_named(con):
    t = tools_for(con, "R002")
    t.s.agent_said += "Aur Saffola Active 1 litre ke pichhli baar 2 piece the, is baar 2 bhej doon?\n"
    t.heard("नहीं 5 लीटर के दो पीस चाहिए")
    r = t.set_item_quantity("P007", 2)                    # Saffola Gold 5 L: never mentioned
    assert r["error"] == "product_not_discussed" and not t.s.cart
    assert "Saffola Gold 5 litre" in r["agent_instruction"] and "Saffola Active 1 litre" in r["agent_instruction"]
    t.s.agent_said += "Saffola Active sirf 1 litre mein aata hai. Kya aap Saffola Gold 5 litre ki baat kar rahe hain?\n"
    t.heard("हां सफोला गोल्ड पांच लीटर")
    assert t.set_item_quantity("P007", 2)["ok"]
    t.heard("nahi 3 kar do")                              # already in the cart: a change is fine
    assert t.set_item_quantity("P007", 3)["ok"]


def test_offered_or_named_products_pass(con):
    t = tools_for(con, "R002")
    t.s.agent_said += "Pichhli baar Parachute Advansed Aloe Vera 200 ml ke 9 piece liye the?\n"
    t.heard("nahi mujhe 15 piece chahiye")
    assert t.set_item_quantity("P005", 15)["ok"]          # offered by the agent
    t.heard("aur पैराशूट 500 ml ke 6")
    assert t.set_item_quantity("P001", 6)["ok"]           # named by the retailer, native script


def _retailer_with(con, label):
    return find(con, f"""SELECT Retailer_ID FROM preferences WHERE Do_Not_Call_Flag='No'
                         AND Cross_Sell_Opportunity='{label}'""")[0]


def test_growth_offer_kinds(con):
    t = tools_for(con, _retailer_with(con, "Parachute 200 ml to 500 ml trade-up"))
    c = t._cross_sell_candidate()
    if c:                                                  # P001 in stock at this distributor
        assert c["kind"] == "trade_up" and c["sku_id"] == "P001"
        assert "Rs 176" in c["how_to_offer"] and "cheaper" in c["how_to_offer"]
    t = tools_for(con, _livon_retailer(con))
    c = t._cross_sell_candidate()
    assert c["kind"] == "cross_sell" and "New product" in c["how_to_offer"]
    t = tools_for(con, _retailer_with(con, "Saffola Gold replenishment"))
    c = t._cross_sell_candidate()
    assert c is None or c["kind"] == "replenishment"


def test_is_anyone_there_is_not_a_confirmation(con):
    t = SalesTools(con, CallSession())
    t.start_call("R009")
    for heard in ["हॅलो कोणी आहे", "hello koi hai kya", "hello can you hear me", "आवाज येतोय का"]:
        t.heard(heard)
        assert t.verify_identity(True)["error"] == "no_explicit_confirmation", heard
    t.heard("हो, मीच बोलतोय")
    assert t.verify_identity(True)["ok"]


# ---------------- §7.2 a backchannel is not a confirmation ----------------
def _read_back(con):
    t = tools_for(con, "R002")
    t.s.agent_said += "Parachute Coconut Oil 500 ml ke 6 piece bhej doon?\n"
    t.heard("haan 6 bhej do")
    t.set_item_quantity("P001", 6)
    assert t.get_order_summary()["ok"]
    return t


def test_confirm_needs_an_answer_after_the_read_back(con):
    t = _read_back(con)
    assert t.confirm_order(True)["error"] == "no_clear_confirmation"       # same turn as the read-back
    t.heard("haan, kar do")
    assert t.confirm_order(True)["ok"]


@pytest.mark.parametrize("said", ["hmm", "achha", "संपली", "nahi ruko"])
def test_backchannel_or_unclear_answer_is_refused(con, said):
    t = _read_back(con)
    t.heard(said)
    r = t.confirm_order(True)
    assert r["error"] == "no_clear_confirmation" and said in r["agent_instruction"] and not t.s.order_id


@pytest.mark.parametrize("said", ["हां कर दीजिए ऑर्डर कंफर्म", "हो, करा", "हो पाठवा", "yes confirm", "ठीक आहे"])
def test_clear_yes_places_the_order(con, said):
    t = _read_back(con)
    t.heard(said)
    assert t.confirm_order(True)["ok"]


def test_interrupted_read_back_must_be_read_again(con):
    t = _read_back(con)
    t.s.readback_interrupted = True                     # the app saw a barge-in during the read-back
    t.heard("haan haan")
    assert t.confirm_order(True)["error"] == "readback_interrupted"
    t.get_order_summary()
    t.heard("haan theek hai, kar do")
    assert t.confirm_order(True)["ok"]


def test_unusual_quantity_needs_a_real_yes(con):  # Dec 8 replay: "nahi aur kuch nahi", "hmm" put 12 (usual 3) in
    t = tools_for(con, "R008")
    t.heard("saffola gold 1 litre 50 bottle")
    assert t.set_item_quantity("P006", 50)["error"] == "unusual_quantity"
    ask = "Saffola Gold 1 litre ke pachaas, yaani 50 bottle? Aap usually kam lete hain."
    for said in ("hmm", "nahi aur kuch nahi"):
        t.s.agent_said += "\n" + ask
        t.heard(said)
        r = t.set_item_quantity("P006", 50, confirmed_unusual=True)
        assert r["error"] == "unusual_not_confirmed" and not t.s.cart
    assert any(e["type"] == "confirmation_refused" for e in t.s.events)
    for said in ("haan ji", "पन्नास बॉटल", "50 hi bhejo"):
        t.s.agent_said += "\n" + ask
        t.heard(said)
        assert t.set_item_quantity("P006", 50, confirmed_unusual=True)["error"] == "exceeds_stock"  # past the gate


def test_suggest_products_gives_real_evidence(con):  # R008 Dec 8: agent claimed "great demand" with no data
    t = tools_for(con, "R008")
    bought = {h["SKU_ID"] for h in t._q("SELECT SKU_ID FROM purchase_history WHERE Retailer_ID='R008'")}
    r = t.suggest_products(3)
    assert r["ok"] and len(r["suggestions"]) == 3
    names = [s["product"] for s in r["suggestions"]]
    assert len(set(names)) == 3                                  # one pack per product
    for s in r["suggestions"]:
        assert s["sku_id"] not in bought and s["available_units"] > 0
        assert "kiranas we supply stock it" in s["evidence"]
        assert 1 <= s["trial_units"] <= s["available_units"]
    shops = [int(s["evidence"].split()[0]) for s in r["suggestions"]]
    assert shops == sorted(shops, reverse=True)                  # most-stocked first
    assert any(e["type"] == "suggestion" for e in t.s.events)


def test_suggest_products_puts_cross_sell_first(con):
    t = tools_for(con, "R004")
    cand = t._cross_sell_candidate()
    assert t.suggest_products(2)["suggestions"][0]["sku_id"] == cand["sku_id"]


def test_suggest_products_needs_identity(con):
    t = SalesTools(con)
    t.start_call("R008")
    assert t.suggest_products()["error"] == "identity_not_verified"


def test_escalations_merge_into_one_ticket(con):  # R008 Dec 8: three tickets for one shop in one call
    t = tools_for(con, "R008")
    assert "merged" not in t.escalate_to_human("restock date for Saffola Gold 5 L")
    r = t.escalate_to_human("wants to talk to the sales rep")
    assert r["merged"] and t.s.escalation_reasons == ["restock date for Saffola Gold 5 L",
                                                      "wants to talk to the sales rep"]
    types_ = [e["type"] for e in t.s.events]
    assert types_.count("escalation") == 1 and types_.count("escalation_update") == 1


def test_identity_correction_is_not_a_yes(con):  # R008 Dec 9: "…पाटील जनरल स्टोअर आहे पटेल नाही" leaked history
    t = SalesTools(con)
    t.start_call("R008")
    t.heard("आई माझ्या दुकानाचं नाव पाटील जनरल स्टोअर आहे पटेल नाही")
    r = t.verify_identity(True)
    assert r["error"] == "identity_unclear" and "Pune" in r["agent_instruction"]
    assert "recommendations" not in r and not t.s.identity_verified
    t.heard("हो बोला ना")                                   # "ना" here is not a no
    assert t.verify_identity(True)["ok"]


def test_quantity_must_have_been_said(con):  # R002 Dec 9: "वन डाजेन" became 12 dozen = 144
    t = tools_for(con, "R002")
    t.s.agent_said += "Saffola Gold 5 litre ka 1 can chahiye ya 1 litre waale 5 packet?\n"
    t.heard("saffola gold 1 litre वन डाजेन")
    r = t.set_item_quantity("P006", 12, "dozen")
    assert r["error"] == "quantity_not_heard" and not t.s.cart
    ok = lambda *a: t.set_item_quantity("P006", *a, confirmed_unusual=True)   # 12+ is unusual for R002
    assert ok(1, "dozen")["ok"] and t.s.cart["P006"] == 12
    assert ok(12, "piece")["ok"]                                  # one dozen said as 12 pieces: fine
    t.heard("टेन पीस")
    assert ok(10)["ok"]
    from agent.language import heard_numbers
    assert 24 in heard_numbers("ट्वेंटी फोर पीस")[0] and heard_numbers("आधा दर्जन")[1] == {6}
    t.heard("haan theek hai")                                     # no number now: agent line + earlier words
    assert ok(7)["error"] == "quantity_not_heard"


def test_open_request_is_not_forgotten(con):  # R002 Dec 9: Saffola Gold 5 L lost after an interruption
    t = tools_for(con, "R002")
    t.heard("5 litre ka saffola gold oil")
    assert t.set_item_quantity("Saffola Gold 5 litre", 5, "litre")["error"] == "ambiguous_pack"
    assert any("Saffola Gold" in p for p in t._pending())
    assert any("Saffola Gold" in p for p in t.escalate_to_human("abusive language")["call_state"]["pending"])
    t.s.agent_said += "Saffola Active 1 litre ke 2 piece le lein?\n"
    t.heard("no i want 5 piece saffola active")
    assert t.set_item_quantity("P008", 5)["ok"]
    r = t.get_order_summary()
    assert r["error"] == "open_request_pending" and "Saffola Gold" in r["agent_instruction"]
    t.s.agent_said += "Aur Saffola Gold 5 litre ke kitne can bhejun?\n"
    t.heard("ek can")
    assert t.set_item_quantity("P007", 1)["ok"]
    assert not t.s.open_requests and not any("Open request" in p for p in t._pending())


def test_pack_size_is_not_a_count(con):  # R002 replay Dec 9: "5 एल का सफोला गोल्ड" became 5 × 5 L cans
    t = tools_for(con, "R002")
    t.s.agent_said += "Pichhli baar Parachute Advansed Aloe Vera 200 ml ke 9 piece liye the?\n"
    t.heard("नो दिस टाइम आई रिक्वायर 5 एल का सफोला गोल्ड ऑयल")
    r = t.set_item_quantity("Saffola Gold 5 litre", 5, "piece")
    assert r["error"] == "quantity_not_heard"
    assert t.set_item_quantity("Saffola Gold 5 litre", 5, "litre")["error"] == "ambiguous_pack"   # amount: ask


@pytest.mark.parametrize("said", ["ஆ பண்ணிருங்க", "பண்ணிடலாம்", "கன்பார்ம் பண்ணிடலாம்", "எஸ் எஸ்"])
def test_tamil_yes_confirms_order(con, said):  # R010 Dec 9: six Tamil yeses refused, order lost
    t = tools_for(con, "R010")
    t.heard("saffola oats 500 g 2 piece")
    t.s.agent_said += "Saffola Oats 500 g 2 piece சேர்த்துக்கலாமா?\n"
    assert t.set_item_quantity("P009", 2)["ok"]
    t.s.cross_sell_nudged = True
    assert t.get_order_summary()["ok"]
    t.heard(said)
    assert t.confirm_order(True)["ok"], said


def test_tamil_unusual_quantity_and_bare_number(con):  # R010 Dec 9: "போடுங்க", "30", "ஆ" all refused
    t = tools_for(con, "R010")
    t.s.agent_said += "Parachute Coconut Oil 1 litre கடந்த முறை 5 piece, இந்த முறையும் 5 piece போட்டுடலாமா?\n"
    t.heard("30 பீஸ்")
    assert t.set_item_quantity("P003", 30)["error"] == "unusual_quantity"
    t.s.agent_said += "முன்னாடி 5 piece தான், இப்போ 30 piece. சரியா 30 piece சேர்த்துடலாமா?\n"
    t.s.agent_said += "30 piece போட்டுடலாமா இல்ல வழக்கம் போல 5 piece?\n"       # product no longer named
    t.heard("30")
    r = t.set_item_quantity("P003", 30, confirmed_unusual=True)
    assert r.get("error") != "product_not_discussed"                     # same product, still being settled
    t.heard("போடுங்க")
    assert t.set_item_quantity("P003", 30, confirmed_unusual=True).get("error") not in (
        "unusual_not_confirmed", "product_not_discussed")


def test_every_language_has_yes_and_no_words():
    from agent.language import is_clear_yes
    yes = {"Hindi": "हां भेज दो", "Marathi": "हो पाठवा", "Tamil": "சரி போடுங்க", "Telugu": "సరే పంపండి",
           "Kannada": "ಹೌದು ಕಳುಹಿಸಿ", "Malayalam": "ശരി അയക്കൂ", "Gujarati": "હા મોકલો", "Bengali": "হ্যাঁ পাঠান",
           "Assamese": "হয় পঠিয়াই দিয়ক", "Odia": "ହଁ ପଠାନ୍ତୁ", "English": "yes confirm"}
    no = {"Tamil": "வேண்டாம்", "Telugu": "వద్దు", "Kannada": "ಬೇಡ", "Malayalam": "വേണ്ട", "Gujarati": "ના",
          "Bengali": "না", "Odia": "ନା", "Hindi": "नहीं", "Marathi": "नको"}
    assert all(is_clear_yes(v) for v in yes.values()), [k for k, v in yes.items() if not is_clear_yes(v)]
    assert not any(is_clear_yes(v) for v in no.values())
