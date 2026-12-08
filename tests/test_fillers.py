"""§7.1 filler lines: only on really slow turns, never two turns running, at most a few per call,
and "let me check" only while something is being looked up."""
import asyncio

from agent.fillers import FILLERS, FillerBank, FillerPolicy, run_with_filler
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


def test_check_line_only_during_lookups():
    assert FillerPolicy.kind([]) == "hold"
    assert FillerPolicy.kind(["confirm_order", "end_call"]) == "hold"     # "let me check" after "yes" sounded wrong
    assert FillerPolicy.kind(["search_products"]) == "check"


def test_every_language_has_all_kinds():
    assert set(SCRIPTS) <= set(FILLERS)
    assert all(set(v) == {"hold", "check", "still"} for v in FILLERS.values())


def test_bank_picks_caches_and_rejects_stalled_audio(tmp_path):
    bank = FillerBank("Kore", cache_dir=tmp_path)
    assert bank.pick("Marathi") == (FILLERS["Marathi"]["hold"], None)    # no audio yet -> browser voice
    assert bank.pick("Marathi", "check")[0] == "थांबा हं, बघते."
    assert bank.pick("Klingon")[0] == FILLERS["Hindi"]["hold"]
    assert not bank.store("Ji, ek second.", b"\0" * 100)               # voice stalled: not cached
    assert bank.store("Ji, ek second.", b"\0" * 48000)
    assert FillerBank("Kore", cache_dir=tmp_path).audio["Ji, ek second."] == b"\0" * 48000
