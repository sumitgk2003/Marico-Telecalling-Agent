"""Detect a retailer switching to English mid-call (brief: live-demo scenario "Hindi -> English", CS05).

Chrome's recogniser runs in the retailer's language (hi-IN, mr-IN, ...). When they switch to English it
writes the English in Devanagari ("आय डोन्ट वॉन्ट दॅट", "आई वांट 10 पीसेस"), so the text model sees
Indian script and keeps answering in Hindi/Marathi. This module spots English in either script.
Deterministic and cheap; the LLM still decides how to phrase the reply.
"""
from __future__ import annotations

import re

# English words as Chrome writes them in Devanagari. Words that are also everyday Hindi/Marathi
# (ओके, ऑर्डर, सॉरी, पीस, आई = "mother"/"came", मी = Marathi "I", हॅलो) are left out on purpose.
EN_IN_DEVANAGARI = {
    "आय", "आयम", "आइ", "डोन्ट", "डोंट", "डोण्ट", "वॉन्ट", "वांट", "वाँट", "वॉण्ट", "दॅट", "दैट", "दिस", "यस",
    "प्लीज", "प्लीज़", "थँक्स", "थैंक्स", "थँक्यू", "थैंक्यू", "नीड", "सेंड", "कॅन", "कैन", "यू", "व्हाट", "वॉट",
    "हाऊ", "हाउ", "मच", "मेनी", "व्हेन", "वेन", "विल", "इज", "वी", "माय", "नॉट", "गिव", "गिव्ह", "टेल",
    "ऑल", "ओन्ली", "जस्ट", "इट", "इट्स", "टुडे", "टुमॉरो", "लेटर", "नाउ", "नाऊ", "फाइन", "राइट", "मोर",
    "लेस", "पीसेस", "बॉक्सेस", "बॉटल्स", "पैकेट्स", "डू", "डोन्ट्", "शुड", "वुड", "कुड", "द", "एंड", "अँड",
    "फॉर", "विथ", "अबाउट", "इंग्लिश", "स्पीक", "प्लीझ", "नो", "यूअर", "योर", "ओनली", "ऍड", "ऐड", "ऍड",
    "रिमूव", "चेंज", "कॅन्सल", "कैंसल", "कन्फर्म्ड", "दैन", "दॅन", "देन", "वेट", "हियर", "देयर",
    # seen Dec 8 (R003, hi-IN): "नो आई डॉन'टी वांट एनीथिंग", "येस कन्फर्म थिस ऑर्डर"
    "येस", "यैस", "कन्फर्म", "कंफर्म", "थिस", "डॉनटी", "डॉन्ट", "डोन्ट", "एनीथिंग", "एनी", "एनिथिंग",
    "नथिंग", "समथिंग", "एल्स", "ऑल्सो", "ओनली", "प्लेस", "डन", "दैट्स", "इट्स", "आईएम", "आयएम", "वुड",
    "लाइक", "थैंक", "यू", "प्लीस", "गुड", "बट", "बिकॉज", "सो", "हैव", "हॅव", "डोंट", "वांटेड", "वन", "टू",
    "थ्री", "फाइव", "टेन", "ट्वेंटी", "बॉक्स", "पीसिस", "क्वांटिटी", "प्राइस", "स्टॉक",
}
# Words that are English in an English sentence but also everyday Hindi/Marathi ("आई" = mother/came,
# "नो"/"ओके"/"ऑर्डर" are used in Hindi too). They count as English only next to clearer English words.
EN_WEAK = {"आई", "आय", "नो", "ओके", "ऑर्डर", "आर्डर", "सॉरी", "पीस", "हेलो", "हॅलो", "मी", "i", "no", "ok", "okay",
           "order", "sorry", "hello", "piece"}
# Common English function words in Latin script, for when the recogniser writes English as English.
EN_LATIN = {
    "i", "i'm", "im", "want", "don't", "dont", "need", "please", "send", "can", "you", "what", "how", "much",
    "many", "when", "will", "is", "are", "the", "that", "this", "it", "my", "not", "give", "tell", "only",
    "just", "today", "tomorrow", "later", "now", "fine", "more", "less", "pieces", "and", "for", "with",
    "about", "english", "speak", "yes", "no", "your", "add", "remove", "change", "cancel", "do", "should",
    "would", "could", "than", "then", "wait", "here", "there", "we", "have", "has", "be", "of", "to", "a",
}
# Romanised Hindi/Marathi markers: Latin text containing these is Hinglish, not English.
HINGLISH = {
    "hai", "hain", "nahi", "nahin", "chahiye", "haan", "kya", "bhej", "bhejo", "bhejna", "mujhe", "aur",
    "theek", "kar", "karo", "kijiye", "dena", "do", "de", "wala", "wali", "ke", "ka", "ki", "ko", "se",
    "mein", "bhi", "abhi", "kal", "aahe", "ahe", "nako", "pahije", "pathva", "ho", "bas", "itna", "utna",
}

# Loanwords shared by English and Indian speech: on their own they say nothing about the language.
NEUTRAL = {"ओके", "ओक", "ऑर्डर", "आर्डर", "सॉरी", "पीस", "हॅलो", "हेलो", "हलो", "थैंक", "बाय", "ठीक", "ok", "okay",
           "hello", "hi", "sorry", "order", "piece", "bye", "hmm", "हम्म", "अच्छा", "achha", "acha"}

_WORDS = re.compile(r"[^\s,.!?।॥;:\"'()\-]+")


def _words(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", " ", text or "")          # drop app notes like "[You were interrupted]"
    text = re.sub(r"['’`]", "", text)                        # "डॉन'टी" -> "डॉनटी", "don't" -> "dont"
    return [w.lower() for w in _WORDS.findall(text) if not w.isdigit()]


def is_english(text: str) -> bool:
    """True if the utterance is English, written in Latin or (by the recogniser) in Devanagari."""
    words = _words(text)
    if not words:
        return False
    strong = sum((w in EN_IN_DEVANAGARI or w in EN_LATIN) and w not in EN_WEAK for w in words)
    weak = sum(w in EN_WEAK for w in words)
    hinglish = sum(w in HINGLISH for w in words)
    english = strong + weak if strong else 0
    # A real Hindi/Marathi word ("करा", "पाहिजे", "भेज") means code-mixing, not English: "ऑर्डर कॅन्सल करा"
    # is Marathi (R008, Dec 8). Only a long, almost all-English sentence survives one native word.
    native = sum(bool(re.search("[\u0900-\u0DFF]", w)) and w not in EN_IN_DEVANAGARI and w not in EN_WEAK
                 and w not in NEUTRAL for w in words)
    if native and not (english >= 4 and native * 4 <= english):
        return False
    return strong >= 1 and english >= 2 and english / len(words) >= 0.5 and hinglish <= english / 3


def is_indic(text: str) -> bool:
    """True if the utterance is clearly the retailer's own language again (not English, has real words)."""
    words = _words(text)
    native = [w for w in words if re.search("[ऀ-෿]", w)
              and w not in NEUTRAL and w not in EN_IN_DEVANAGARI]
    return not is_english(text) and (bool(native) or sum(w in HINGLISH for w in words) >= 2)


# ---------------------------------------------------------------- spoken numbers (quantity checks)
_NUM_WORDS = {
    # Hindi / Hinglish
    "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "che": 6, "saat": 7, "aath": 8,
    "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "baarah": 12, "terah": 13, "chaudah": 14, "pandrah": 15,
    "solah": 16, "satrah": 17, "atharah": 18, "unnees": 19, "bees": 20, "pachees": 25, "pachchis": 25,
    "tees": 30, "chalis": 40, "chalees": 40, "pachaas": 50, "pachas": 50, "saath": 60, "sattar": 70,
    "assi": 80, "nabbe": 90,
    "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "सोलह": 16, "सत्रह": 17, "अठारह": 18,
    "उन्नीस": 19, "बीस": 20, "पच्चीस": 25, "तीस": 30, "चालीस": 40, "पचास": 50, "साठ": 60, "सत्तर": 70,
    "अस्सी": 80, "नब्बे": 90,
    # Marathi
    "दोन": 2, "पाच": 5, "सहा": 6, "नऊ": 9, "दहा": 10, "अकरा": 11, "बारा": 12, "तेरा": 13, "चौदा": 14,
    "पंधरा": 15, "सोळा": 16, "सतरा": 17, "अठरा": 18, "एकोणीस": 19, "वीस": 20, "पंचवीस": 25, "चाळीस": 40,
    "पन्नास": 50, "ऐंशी": 80, "नव्वद": 90,
    # English
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}
# "ek"/"do"/"एक"/"दो" left out on purpose: "bhej do 15", "ek second" are not ranges.
_JOIN = {"se", "ya", "or", "to", "से", "या", "किंवा", "ते", "वा"}
_HUNDREDS = {"sau", "सौ", "शे", "शंभर", "hundred"}


def _num(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)
    if re.fullmatch(r"[०-९]+", tok):
        return int(tok.translate(str.maketrans("०१२३४५६७८९", "0123456789")))
    return _NUM_WORDS.get(tok)


def spoken_ranges(text: str) -> list[tuple[int, int]]:
    """Two numbers side by side: "पंधरा-वीस", "10 se 15", "15/20" -> [(15, 20)]. Either a real range or a
    mishearing: Chrome wrote "पंधरा पीस" (15 pieces) as "पंधरा-वीस" (Dec 8, R009)."""
    toks = re.findall(r"[^\s\-–,/]+", re.sub(r"\[[^\]]*\]", " ", (text or "").lower()))
    out = []
    for i, tok in enumerate(toks):
        a = _num(tok)
        if a is None:
            continue
        j = i + 1
        if j < len(toks) and toks[j] in _JOIN:
            j += 1
        if j < len(toks) and toks[j] not in _HUNDREDS:
            b = _num(toks[j])
            if b is not None and b != a and not (j + 1 < len(toks) and toks[j + 1] in _HUNDREDS):
                out.append((a, b))
    return out


def fix_stt(text: str) -> str:
    """Safe repairs of known Chrome mishearings. "दहा वॉटर" (R008) was "दहा बॉटल": we sell no water, so
    water right after a number is a bottle."""
    return re.sub(r"(\d+|[^\s]+)(\s+)(वॉटर|वाटर|water|वॉटर्स)(?=\s|$|[,.?!])",
                  lambda m: f"{m.group(1)}{m.group(2)}{'bottle' if m.group(3) == 'water' else 'बॉटल'}"
                  if _num(m.group(1).lower()) or m.group(1) in ("एक", "दो", "ek", "do") else m.group(0), text)
