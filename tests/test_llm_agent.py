"""Offline tests for the agent loop (no API key needed): a fake Gemini chat
returns scripted function calls, and we check they hit the real SalesTools."""
import inspect
import threading
import time
from types import SimpleNamespace as NS

from google.genai import errors, types

import pytest

from agent.data import build_db, connect
import agent.llm_agent as llm_agent
from agent.llm_agent import TOOL_DECLARATIONS, SalesAgent, run_tool
from agent.prompts import build_system_prompt
from agent.tools import LLM_TOOLS, CallSession, SalesTools


@pytest.fixture
def tools(tmp_path):
    db = tmp_path / "t.db"
    build_db(db=db)
    t = SalesTools(connect(db), CallSession())
    assert t.start_call("R002")["ok"]
    return t


def fc(name, **args):
    return types.FunctionCall(name=name, args=args)


class FakeModels:
    """Stands in for client.models: returns scripted turns (str = speech, list = function calls)."""

    def __init__(self, script):
        self.script, self.sent = list(script), []

    def generate_content(self, model, contents, config):
        self.sent.append(list(contents))
        step = self.script.pop(0)
        if callable(step):                       # lets a test inject delays / errors
            step = step()
        if isinstance(step, str):
            content = types.Content(role="model", parts=[types.Part(text=step)])
            return NS(function_calls=None, text=step, candidates=[NS(content=content)])
        content = types.Content(role="model", parts=[types.Part(function_call=c) for c in step])
        return NS(function_calls=step, text=None, candidates=[NS(content=content)])


def agent_with(tools, script):
    models = FakeModels(script)
    client = NS(models=models)
    log = []
    agent = SalesAgent(tools, client=client, on_tool=lambda n, a, r: log.append((n, r)))
    return agent, models, log


def test_declarations_match_tool_signatures():
    for d in TOOL_DECLARATIONS:
        params = inspect.signature(getattr(SalesTools, d["name"])).parameters
        names = [p for p in params if p != "self"]
        assert set(d["parameters"]["properties"]) == set(names), d["name"]
        for r in d["parameters"]["required"]:
            assert params[r].default is inspect.Parameter.empty, (d["name"], r)
    assert [d["name"] for d in TOOL_DECLARATIONS] == LLM_TOOLS


def test_run_tool_never_raises(tools):
    assert run_tool(tools, "drop_tables", {})["error"] == "unknown_tool"
    assert run_tool(tools, "set_item_quantity", {"bogus": 1})["error"] == "bad_arguments"


def test_full_order_through_agent_loop(tools):
    agent, chat, log = agent_with(tools, [
        [fc("verify_identity", is_correct_retailer=True)],
        "Namaste ji!",
        [fc("set_item_quantity", product="P002", quantity=10.0, unit="piece")],
        [fc("set_item_quantity", product="P002", quantity=15.0)],      # CS04 change midway
        [fc("get_order_summary")],
        "Parachute 15 piece, theek hai?",
        [fc("confirm_order", retailer_said_yes=True), fc("end_call", outcome="order_placed")],
        "Dhanyavaad!",
    ])
    assert agent.send("haan main hi hoon") == "Namaste ji!"
    tools.s.recs_nudged = True              # the recommended items are not spoken in this script
    assert agent.send("10 parachute... nahi 15 kar do") == "Parachute 15 piece, theek hai?"
    assert agent.send("haan confirm") == "Dhanyavaad!"
    assert agent.ended and tools.s.order_id and tools.s.cart == {"P002": 15}
    # tool results were sent back to the model as function responses, in one growing history
    assert all(p.function_response for p in chat.sent[1][-1].parts)
    assert [c.role for c in agent.history][:3] == ["user", "model", "user"]


def test_box_error_reaches_model(tools):  # CS07
    agent, chat, log = agent_with(tools, [
        [fc("verify_identity", is_correct_retailer=True),
         fc("set_item_quantity", product="P002", quantity=10, unit="boxes")],
        "Ek box mein kitne piece chahiye?",
    ])
    agent.send("Parachute 200 ml ke 10 box bhej do")
    assert log[-1][1]["error"] == "box_conversion_unknown" and not tools.s.cart
    resp = chat.sent[1][-1].parts[-1].function_response.response
    assert "agent_instruction" in resp


def test_tool_loop_fails_safe(tools):
    agent, _, _ = agent_with(tools, [[fc("view_cart")]] * 20)
    reply = agent.send("hello")
    assert "sales representative" in reply
    assert any(e["type"] == "escalation" for e in tools.s.events)


def test_prompt_has_retailer_context(tools):
    p = build_system_prompt(tools.s.retailer)
    assert "Modern Kirana Store" in p and "Hindi" in p and "verify_identity" in p


def test_slow_request_is_hedged(tools, monkeypatch):
    monkeypatch.setattr(llm_agent, "HEDGE_AFTER", 0.05)
    calls = []

    def slow():
        calls.append("slow"); time.sleep(0.5); return "slow reply"

    def fast():
        calls.append("fast"); return "fast reply"
    agent, _, _ = agent_with(tools, [slow, fast])
    t0 = time.monotonic()
    assert agent.send("hello") == "fast reply" and time.monotonic() - t0 < 0.4
    assert len(agent.history) == 2                          # one user turn, one model turn


def test_503_retried_immediately(tools, monkeypatch):
    monkeypatch.setattr(llm_agent, "HEDGE_AFTER", 5)

    def overloaded():
        raise errors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
    agent, _, _ = agent_with(tools, [overloaded, "ok now"])
    t0 = time.monotonic()
    assert agent.send("hello") == "ok now" and time.monotonic() - t0 < 1


def test_non_retryable_error_raises(tools):
    def bad():
        raise errors.ClientError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})
    agent, _, _ = agent_with(tools, [bad])
    with pytest.raises(errors.ClientError):
        agent.send("hello")


def test_prompt_language_rules(tools):
    from agent.prompts import build_system_prompt
    r = dict(tools.s.retailer)
    hindi = build_system_prompt(r)
    assert "Hinglish" in hindi and "NOT Hindi" not in hindi
    r["Preferred_Language"] = "Marathi"
    marathi = build_system_prompt(r)
    assert "speak Marathi, NOT Hindi" in marathi and "Devanagari" in marathi and "Hinglish, as a" not in marathi
    r["Preferred_Language"] = "Tamil"
    assert "Tamil script" in build_system_prompt(r)


def test_prompt_has_script_anchor_for_regional_languages(tools):
    from agent.prompts import ANCHORS, build_system_prompt
    r = dict(tools.s.retailer)
    for lang, sentence in ANCHORS.items():
        r["Preferred_Language"] = lang
        assert sentence in build_system_prompt(r)


def test_daily_quota_fails_fast(tools, monkeypatch):
    monkeypatch.setattr(llm_agent, "HEDGE_AFTER", 5)
    calls = []

    def exhausted():
        calls.append(1)
        raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message":
            "Quota exceeded ... quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"}})
    agent, _, _ = agent_with(tools, [exhausted] * 10)
    t0 = time.monotonic()
    with pytest.raises(errors.ClientError):
        agent.send("hello")
    assert time.monotonic() - t0 < 1 and len(calls) == 1


def test_mid_call_switch_to_english_and_back(tools):
    agent, models, _ = agent_with(tools, ["ok", "ok", "ok", "ok"])
    notes = lambda: " ".join(p.text for p in models.sent[-1][-1].parts[1:])
    agent.send("haan ji main hi hoon")
    assert "English" not in notes() and agent.current_language == "Hindi"
    agent.send("आई वांट 10 पीसेस")
    assert "now speaking English" in notes() and agent.current_language == "English"
    agent.send("ओके")                                  # ambiguous: stays in English
    assert "Keep replying in simple Indian English" in notes()
    agent.send("नहीं, अभी नहीं चाहिए")
    assert "switched back to Hindi" in notes() and agent.current_language == "Hindi"


def test_agent_speech_is_recorded_for_cross_sell_check(tools):
    agent, _, _ = agent_with(tools, ["Livon Serum 50 ml bhi rakhenge?"])
    agent.send("haan ji main hi hoon")
    assert "Livon Serum 50 ml" in tools.s.agent_said


def test_language_switch_note_carries_call_state(tools):
    agent, models, _ = agent_with(tools, ["ok", "ok"])
    notes = lambda: " ".join(p.text for p in models.sent[-1][-1].parts[1:])
    tools.s.identity_verified = True
    tools.s.cart["P001"] = 1
    agent.send("आई वांट 10 पीसेस")
    assert "Call stage: " in notes() and "not been read back" in notes()


def test_false_added_claim_is_not_spoken(tools):
    """R009, Dec 8: tool refused Saffola Gold 5 L, agent said it was added anyway."""
    agent, models, _ = agent_with(tools, [
        [fc("verify_identity", is_correct_retailer=True)],
        "Pichhli baar Saffola Active 1 litre ke 5 piece liye the, utne bhej doon?",
        [fc("set_item_quantity", product="P007", quantity=2)],          # product_not_discussed
        "Saffola Gold 5 litre चे 2 पीस ॲड केले आहेत.",                     # false: not spoken
        "Saffola Active फक्त 1 litre मध्ये येतं. तुम्हाला Saffola Gold 5 litre हवं आहे का?",
    ])
    agent.send("हो, मीच बोलतोय")
    reply = agent.send("नाही, पाच लिटरचे दोन पॅकेट पाहिजे")
    assert "ॲड केले" not in reply and "Saffola Gold 5 litre हवं" in reply and not tools.s.cart
    assert "ॲड केले" not in tools.s.agent_said
    ev = [e for e in tools.s.events if e["type"] == "false_claim"][0]
    assert ev["kind"] == "cart" and "product_not_discussed" in ev["last_error"]
    assert "System check" in models.sent[-1][-1].parts[0].text


def test_true_added_claim_passes(tools):
    agent, models, _ = agent_with(tools, [
        [fc("verify_identity", is_correct_retailer=True)],
        "Parachute Coconut Oil 500 ml ke 6 piece bhej doon?",
        [fc("set_item_quantity", product="P001", quantity=6)],
        "6 piece add kar diye.",
    ])
    agent.send("haan main hi hoon")
    assert agent.send("haan 6 bhej do") == "6 piece add kar diye."
    assert not [e for e in tools.s.events if e["type"] == "false_claim"]


def _fail():
    from google.genai import errors
    raise errors.ClientError(400, {"error": {"code": 400, "message": "simulated failure", "status": "X"}})


def test_failed_turn_rolls_back_history(tools):
    agent, models, _ = agent_with(tools, [
        [fc("verify_identity", is_correct_retailer=True)],
        "Parachute Coconut Oil 500 ml ke 6 piece bhej doon?",
        [fc("set_item_quantity", product="P001", quantity=6)],
        _fail,                                            # Gemini dies after the tool call
        [fc("set_item_quantity", product="P001", quantity=6)],   # retried turn: the model calls it again
        "Ji, 6 piece add kar diye.",
    ])
    agent.send("haan main hi hoon")
    before = list(agent.history)
    with pytest.raises(Exception):
        agent.send("haan 6 bhej do")
    assert agent.history == before                        # no dangling function call in history
    assert tools.s.cart == {"P001": 6}                    # tool effect kept (SET is idempotent)
    assert agent.send("haan 6 bhej do") == "Ji, 6 piece add kar diye."


def test_injected_opening_becomes_history(tools):
    from agent.fallback_lines import fallback_line
    agent, models, _ = agent_with(tools, ["Bataiye, kya bhejoon?"])
    line = fallback_line("Hindi", "greet", shop="Modern Kirana Store")
    agent.inject_opening(line)
    assert "Modern Kirana Store" in line and agent.history[1].parts[0].text == line
    agent.send("haan bolo")
    assert models.sent[0][1].parts[0].text == line          # the model sees what was said


def test_fallback_lines_cover_every_language():
    from agent.fallback_lines import FALLBACK
    from agent.prompts import SCRIPTS
    assert set(SCRIPTS) <= set(FALLBACK)
    for lang, lines in FALLBACK.items():
        assert set(lines) == {"greet", "repeat", "bye"} and "{shop}" in lines["greet"], lang


def test_model_specific_settings():
    from agent.llm_agent import thinking_for
    from agent.voice_server import live_setup
    assert thinking_for("gemini-3.5-flash").thinking_level is not None     # 3.x flash thinks by default
    assert thinking_for("gemini-3.5-flash-lite") is None
    assert live_setup("gemini-4-live")[0] == "v1beta" and live_setup("gemini-4-live")[1].thinking_level
    v, t = live_setup("gemini-2.5-flash-native-audio-preview-12-2025")
    assert v == "v1alpha" and t.thinking_budget == 0


def test_filler_bank_uses_old_voice_until_rerecorded(tmp_path):
    from agent.fillers import ALL_LINES, FillerBank
    line = ALL_LINES[0]
    old = FillerBank("old", cache_dir=tmp_path)
    pcm = b"\0" * int(48000 * 0.4 * len(line.split()))
    assert old.store(line, pcm)
    new = FillerBank("new", cache_dir=tmp_path, fallback_voice="old")
    assert new.audio[line] == pcm                      # plays the old take meanwhile
    assert line in new.missing() and line not in new.uncovered()
    assert new.store(line, pcm) and line not in new.missing()


def test_gemini4_transcript_quirks():  # Dec 8 R008 call with the gemini-4-live voice
    from agent.voice_server import is_looping, tts_fidelity
    line = "ऑर्डर पाठवायला थोडा वेळ लागतोय, एक क्षण."
    assert tts_fidelity(line, f"<<{line}>>") == 1.0                       # wrapper echoed: still the line
    assert tts_fidelity(line, f"<speaker:Priya/>{line}") == 1.0          # speaker tag: not spoken
    assert tts_fidelity(line, "<speaker_text>पूर्णपणे वेगळं वाक्य") < 0.5   # a real deviation still counts
    assert not is_looping(20, 0, 5.0, 0.0)          # no transcript at all (~20% of lines): not a loop
    assert is_looping(20, 2, 5.0, 0.5)              # transcript stuck at 2 words while audio runs: loop


def test_english_question_in_devanagari():
    from agent.language import is_english
    assert is_english("व्हॉट इस डू यू हॅव")
    assert not is_english("इस बार 10 पीस भेजो")


def test_reply_language_drift_detection():  # R008 Dec 9: Hindi reply in a Marathi call
    from agent.language import reply_language_problem as wrong
    assert wrong("माफ करा, पाटील जनरल Store जी. पिछ्ली बार आपने Saffola Gold 1 litre के 8 piece लिए थे, इस "
                 "बार भी उतने भेज दूँ?", "Marathi") == "Hindi"
    assert wrong("मागील वेळी आपण Saffola Gold 1 litre चे 8 पीस घेतले होते, या वेळी सुद्धा ते पाठवून देऊ का?",
                 "Marathi") is None
    assert wrong("Got it, 10 pieces of Parachute Hair Cream added.", "English") is None
    assert wrong("आमच्याकडे Parachute Coconut Oil आणि Saffola Gold आहे, तुम्हाला हवे आहे का?", "English")
    assert wrong("ગયા વખતે તમે Saffola Gold ના 8 પીસ લીધા હતા", "Gujarati") is None
    assert wrong("पिछली बार आपने 8 पीस लिए थे, फिर से भेज दूँ?", "Gujarati")


def test_reply_glitches_in_regional_calls():  # R010 replay Dec 9
    from agent.language import reply_language_problem as wrong
    assert wrong("பின்ன Parachute Coconut Oil 1 litre 5 piece pichhli baar liye the, is baar bhi 5 piece "
                 "bhej doon?", "Tamil")
    assert wrong("உங்க ஆர்டர் டிஸ்ட்ரி뷰ட்டருக்கு அனுப்பியாச்சு", "Tamil")
    assert wrong("கடந்த முறை Saffola Oats 500 g 2 piece எடுத்திருந்தீங்க, இந்த முறையும் சேர்க்கலாமா?",
                 "Tamil") is None
    assert wrong("Pichhli baar aapne 9 piece liye the, is baar bhi bhej doon?", "Hindi") is None
