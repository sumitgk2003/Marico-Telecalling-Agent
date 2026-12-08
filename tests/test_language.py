"""Mid-call language switch detection (live-demo scenario 1: Hindi -> English)."""
import pytest

from agent.language import is_english, is_indic


@pytest.mark.parametrize("text", [
    "आय डोन्ट वॉन्ट दॅट",            # Chrome mr-IN writing "I don't want that"
    "आई वांट 10 पीसेस",             # hi-IN: "I want 10 pieces"
    "I want 10 pieces",
    "can you send it tomorrow please",
    "प्लीज सेंड इट टुमॉरो",
    "नो आई डॉन'टी वांट एनीथिंग",     # R003 Dec 8: missed before (apostrophe split, unknown spellings)
    "येस कन्फर्म थिस ऑर्डर",
    "no I don't want anything",
])
def test_english_detected(text):
    assert is_english(text)


@pytest.mark.parametrize("text", [
    "मला पंधरा पाहिजे आहेत", "haan 9 bhej do", "ओके", "ठीक है ऑर्डर कर दो", "हाँ जी मैं ही हूँ",
    "mujhe 10 piece chahiye", "नमस्कार", "", "[You were interrupted] ओके",
    "ऑर्डर कॅन्सल करा", "ऑर्डर कैंसल कर दो", "प्लीज ऑर्डर भेज दो",   # code-mixed, not English
    "नो", "ओके हेलो", "आई", "ओके ऑर्डर", "दस बॉक्स भेज दो", "मी बोलतोय", "स्टॉक में है क्या",
])
def test_not_english(text):
    assert not is_english(text)


def test_indic_back():
    assert is_indic("मला पंधरा पाहिजे")
    assert is_indic("haan theek hai bhej do")
    assert not is_indic("I want 10 pieces")
    assert not is_indic("ओके") and not is_indic("ऑर्डर ओके")
