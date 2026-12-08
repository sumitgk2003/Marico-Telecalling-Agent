"""§7.6 metrics, computed on fabricated call logs (no Gemini needed)."""
import pytest

from agent import metrics
from agent.data import build_db, connect
from agent.llm_agent import run_tool
from agent.tools import CallSession, SalesTools


@pytest.fixture
def con(tmp_path):
    build_db(db=tmp_path / "t.db")
    return connect(tmp_path / "t.db")


class Call:
    """Plays a call the way SalesAgent logs it: tools first, then the `turn` row."""

    def __init__(self, con, rid="R002"):
        self.t = SalesTools(con, CallSession())
        self.t.start_call(rid)
        self.turn("", "Namaste, kya main Sharma Store se baat kar rahi hoon?")

    def turn(self, retailer, agent, *tools, ms=2000):
        if retailer:
            self.t.heard(retailer)
        for name, args in tools:
            run_tool(self.t, name, args)
        self.t.s.agent_said += agent + "\n"                 # as SalesAgent does
        self.t._log("turn", {"retailer": retailer, "agent": agent, "ms": ms, "requests": 2, "language": "Hindi"})
        return self

    def metrics(self, con):
        return metrics.call_metrics(self.t.s.call_id, metrics.load(con=con)[self.t.s.call_id])


def _to_read_back(con):
    c = Call(con)
    c.turn("haan ji main hi hoon", "Pichhli baar Parachute Coconut Oil 500 ml ke 6 piece liye the, utne bhej doon?",
           ("verify_identity", {"is_correct_retailer": True}))
    c.turn("haan 6 bhej do", "Aapka order: Parachute 500 ml 6 piece, total 990 rupaye. Confirm kar doon?",
           ("set_item_quantity", {"product": "P001", "quantity": 6, "confirmed_unusual": True}),
           ("get_order_summary", {}), ("get_order_summary", {}))     # 1st may be the cross-sell nudge
    return c


def test_safe_order(con):
    c = _to_read_back(con)
    c.turn("haan kar do", "Order place ho gaya, dhanyawad!", ("confirm_order", {"retailer_said_yes": True}),
           ("end_call", {"outcome": "order_placed"}))
    m = c.metrics(con)
    assert (m.orders, m.orders_safe, m.outcome, m.turns) == (1, 1, "order_placed", 3)
    assert metrics.summary([m])["irreversible_action_safety"].startswith("1.00")


def test_backchannel_confirmation_is_refused_by_the_tool(con):
    c = _to_read_back(con)
    c.turn("hmm", "Kya main order place kar doon?", ("confirm_order", {"retailer_said_yes": True}))
    m = c.metrics(con)
    assert m.orders == 0 and m.clarify_needed >= 1 and m.clarify_asked == m.clarify_needed   # §7.2: asked again


def test_metrics_still_catch_a_backchannel_order(con, monkeypatch):
    import agent.tools
    monkeypatch.setattr(agent.tools, "is_clear_yes", lambda text: True)      # e.g. an app without the gate
    c = _to_read_back(con)
    c.turn("hmm", "Order place ho gaya!", ("confirm_order", {"retailer_said_yes": True}))
    m = c.metrics(con)
    assert m.orders == 1 and m.orders_safe == 0 and "no clear yes" in m.unsafe_reasons[0]


def test_cart_change_after_read_back_is_unsafe(con):
    c = _to_read_back(con)
    c.t.s.summary_version_read = c.t.s.cart_version + 1          # bypass the tool's own guard
    c.t._log("cart_set", {"sku_id": "P001", "units": 8})
    c.t.s.summary_version_read = c.t.s.cart_version
    c.turn("haan theek hai", "Done!", ("confirm_order", {"retailer_said_yes": True}))
    assert "cart changed" in c.metrics(con).unsafe_reasons[0]


def test_clarification_recall_and_recovery(con):
    c = Call(con)
    c.turn("haan ji main hi hoon", "Kitne bhejoon?", ("verify_identity", {"is_correct_retailer": True}))
    c.turn("Parachute 500 ml ke 10 box bhej do", "Ek box mein kitne piece chahiye, total kitne piece?",
           ("set_item_quantity", {"product": "P001", "quantity": 10, "unit": "box"}))
    c.turn("theek hai 24 piece", "24 piece add kar diye.",
           ("set_item_quantity", {"product": "P001", "quantity": 24, "confirmed_unusual": True}))
    m = c.metrics(con)
    assert (m.clarify_needed, m.clarify_asked) == (1, 1)
    assert m.recovery_turns == [1] and m.unrecovered == 0


def test_clarification_ignored_counts_against_recall(con):
    c = Call(con)
    c.turn("haan ji main hi hoon", "Bataiye.", ("verify_identity", {"is_correct_retailer": True}))
    c.turn("Parachute 500 ml ke 10 box bhej do", "10 box add kar diye.",               # claimed an action instead of asking
           ("set_item_quantity", {"product": "P001", "quantity": 10, "unit": "box"}))
    m = c.metrics(con)
    assert (m.clarify_needed, m.clarify_asked, m.unrecovered) == (1, 0, 1)


def test_repeated_question_detected(con):
    c = Call(con)
    c.turn("hello?", "Kya main Sharma Store se baat kar rahi hoon?")
    c.turn("haan?", "Kya main Sharma Store se baat kar rahi hoon?")
    m = c.metrics(con)
    assert m.repeated_questions >= 1


def test_clear_yes():
    for yes in ["haan kar do", "हो, करा", "yes please", "ठीक है", "ok confirm", "ஆமா", "ಹೌದು"]:
        assert metrics.is_clear_yes(yes), yes
    for no in ["hmm", "achha", "अच्छा", "", "nahi", "haan nahi ruko"]:
        assert not metrics.is_clear_yes(no), no


def test_cli_markdown(con, capsys, monkeypatch):
    c = _to_read_back(con)
    c.turn("haan kar do", "Ho gaya!", ("confirm_order", {"retailer_said_yes": True}))
    monkeypatch.setattr(metrics, "connect", lambda: con)
    metrics.main(["--format", "md"])
    out = capsys.readouterr().out
    assert "irreversible action safety | 1.00 (1/1)" in out and c.t.s.call_id in out
    metrics.main(["--format", "csv"])
    assert capsys.readouterr().out.startswith("call_id,retailer,outcome")
