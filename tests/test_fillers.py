"""§7.1 filler lines: only on really slow turns, never two turns running, at most a few per call,
and "let me check" only while something is being looked up."""
import asyncio

from agent.fillers import ALL_LINES, FILLERS, TOPICS, FillerBank, FillerPolicy, audio_ok, run_with_filler, topic_for
from agent.prompts import SCRIPTS


def _run(work_s, policy_allows=True, delay=0.1, still_after=0.5):
    async def main():
        played = []

        async def play():
            played.append("filler")

        async def still():
            played.append("still")
        task = asyncio.ensure_future(asyncio.sleep(work_s, result="reply"))
        got = await run_with_filler(task, play if policy_allows else None, still, delay=delay,
                                    still_after=still_after)
        assert await task == "reply" and got == played
        return played
    return asyncio.run(main())


def test_slow_agent_gets_exactly_one_filler():
    assert _run(0.3) == ["filler"]


def test_fast_agent_gets_no_filler():
    assert _run(0.01) == []


def test_very_slow_turn_gets_apology_even_when_policy_says_no():
    assert _run(0.8) == ["filler", "still"]
    assert _run(0.8, policy_allows=False) == ["still"]


def test_policy_never_two_turns_running_and_capped():
    p, got = FillerPolicy(min_gap=2, max_per_call=3), []
    for turn in range(1, 11):                    # every turn is slow
        p.new_turn()
        if p.allowed():
            p.used()
            got.append(turn)
    assert got == [1, 3, 5]


def test_topic_from_tools_and_results():
    ok, bad = {"ok": True}, {"ok": False}
    assert topic_for([("set_item_quantity", {}, bad)]) == "stock"            # exceeds_stock: still "checking"
    assert topic_for([("verify_identity", {}, ok)]) == "history"
    assert topic_for([("get_order_summary", {}, ok)]) == "summary"
    assert topic_for([("confirm_order", {}, ok), ("end_call", {}, ok)]) == "order"
    assert topic_for([("confirm_order", {}, bad)]) == "hold"                 # refused: not "sending your order"
    assert topic_for([("cancel_order", {}, bad)]) == "hold"                  # first call only asks
    assert topic_for([("set_item_quantity", {}, ok), ("log_complaint", {}, ok)]) == "complaint"
    assert topic_for([("mark_cross_sell_offered", {}, ok)]) == "hold"


def test_topic_from_words_when_no_tool_yet():
    assert topic_for([], "हो मला पंधरा बॉटल पाहिजे") == "stock"            # R008 call
    assert topic_for([], "पाच लिटरच्या दहा वॉटर") == "stock"
    assert topic_for([], "Parachute 500 ml bhej do") == "stock"
    assert topic_for([], "15 pieces") == "stock"
    assert topic_for([], "हो तेरा पाठवा") == "stock"
    assert topic_for([], "हो") == "hold"                                     # plain yes: no "checking stock"
    assert topic_for([], "haan ji bolo") == "hold"
    assert topic_for([], "नाही") == "hold"


def test_every_language_has_every_topic_and_apologies():
    assert set(SCRIPTS) <= set(FILLERS)
    for lang, table in FILLERS.items():
        assert set(TOPICS) <= set(table), lang
        assert len(table["still"]) >= 2, lang
    for lang in ("Hindi", "English", "Marathi"):                             # demo languages: variants
        assert all(len(FILLERS[lang][t]) >= 2 for t in ("hold", "stock", "history", "summary", "order")), lang


def test_fillers_never_claim_a_result():
    claims = ["added", "available", "placed", "done", "kar diya", "kar di", "ho gaya", "ho gayi", "उपलब्ध",
              "केली", "केला", "झाली", "झाला", "ऍड"]
    for lang in ("Hindi", "English", "Marathi"):
        for topic in TOPICS:
            for line in FILLERS[lang][topic]:
                assert not any(c in line.lower() for c in claims), line


def test_no_line_repeats_in_a_call_while_variants_remain(tmp_path):
    bank, policy = FillerBank("Kore", cache_dir=tmp_path), FillerPolicy()
    got = [bank.pick("Hindi", "stock", policy)[0] for _ in range(3)]
    assert len(set(got)) == 3
    assert FillerBank("Kore", cache_dir=tmp_path).pick("Hindi", "stock", FillerPolicy())[0] == got[0]  # new call


def test_still_line_is_topic_specific_where_available(tmp_path):
    bank, policy = FillerBank("Kore", cache_dir=tmp_path), FillerPolicy()
    assert bank.pick("Marathi", "stock", policy, still=True)[0] in FILLERS["Marathi"]["still_stock"]
    assert bank.pick("Tamil", "stock", policy, still=True)[0] in FILLERS["Tamil"]["still"]
    got = [bank.pick("Marathi", "hold", policy, still=True)[0] for _ in range(2)]
    assert got[0] != got[1]


def test_still_lines_capped_per_call():
    p = FillerPolicy(max_still=3)
    for _ in range(3):
        assert p.still_allowed()
        p.still_used()
    assert not p.still_allowed()


def test_length_limits_fit_long_words():
    assert audio_ok("ഒന്ന് കാത്തിരിക്കൂ, ഏകദേശം കഴിഞ്ഞു.", b"\0" * int(2.4 * 48000))   # real good take
    assert not audio_ok("थोडंसं थांबा, झालंच.", b"\0" * int(10.7 * 48000))
    assert len(ALL_LINES) == len(set(ALL_LINES))


def test_bank_picks_caches_and_rejects_stalled_audio(tmp_path):
    bank = FillerBank("Kore", cache_dir=tmp_path)
    assert bank.pick("Marathi") == (FILLERS["Marathi"]["hold"][0], None)   # no audio yet -> browser voice
    assert bank.pick("Klingon")[0] == FILLERS["Hindi"]["hold"][0]
    assert not bank.store("Ji, ek second.", b"\0" * 100)               # voice stalled: not cached
    assert bank.store("Ji, ek second.", b"\0" * 48000)
    assert FillerBank("Kore", cache_dir=tmp_path).audio["Ji, ek second."] == b"\0" * 48000


def test_looped_filler_audio_rejected_and_dropped_from_cache(tmp_path):
    line = "थोडंसं थांबा, झालंच."
    looped = b"\0" * int(10.7 * 48000)                  # the real bad take: 10.7 s for 3 words
    assert not bank_store(tmp_path, line, looped)
    assert bank_store(tmp_path, line, b"\0" * int(1.6 * 48000))
    bad = FillerBank("Kore", cache_dir=tmp_path)._path(line)
    bad.write_bytes(looped)                              # cached by an older version
    assert line not in FillerBank("Kore", cache_dir=tmp_path).audio
    assert not bad.exists()                              # removed, so the next fill re-records it


def bank_store(tmp_path, line, pcm):
    return FillerBank("Kore", cache_dir=tmp_path).store(line, pcm)


def test_complaint_words_beat_stock_words():
    assert topic_for([], "pichhli baar ek bottle leak thi") == "complaint"      # R004 replay, Dec 8
    assert topic_for([], "मागच्या वेळी दोन बॉटल फुटलेल्या होत्या") == "complaint"


def test_hindi_imperative_do_is_not_a_number():
    assert topic_for([], "order cancel kar do") == "hold"        # R004 replay: got "stock check"
    assert topic_for([], "haan bhej do") == "hold"
    assert topic_for([], "दो बोतल भेज दो") == "stock"            # the unit still marks a quantity
