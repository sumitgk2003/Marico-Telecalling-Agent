from agent.voice_server import tts_fidelity


def test_tts_fidelity_flags_answered_lines():
    assert tts_fidelity("Aur kuch chahiye?", "Aur kuch chahiye.") == 1.0
    assert tts_fidelity("Kal kitne baje call karoon?", "Kal subah 10 baje theek rahega?") < 0.75   # answered
    assert tts_fidelity("Theek hai, 24 piece add kar diye hain.", "Perfect, 24 pieces added.") < 0.75  # translated
    assert tts_fidelity("anything", "") == 1.0            # no transcript: can't judge, don't flag


def test_loop_detection():
    from agent.voice_server import is_looping
    # R008 Dec 8: 22-word line, transcript stuck at 2 words while audio ran on
    assert is_looping(22, 2, 5.5, 1.0)
    # normal read: transcript keeps pace (measured timelines)
    assert not is_looping(22, 15, 6.0, 5.6)
    # transcript cut off near the end while audio finishes: not a loop
    assert not is_looping(22, 18, 9.5, 6.0)
    # short stall early on: not yet
    assert not is_looping(22, 2, 3.5, 1.0)
