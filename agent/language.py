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
    # Dec 8 (R008, mr-IN): "व्हॉट इस डू यू हॅव" was answered in Marathi
    # ...and in Tamil / Telugu / Kannada / Malayalam / Gujarati / Bengali script (R010 Dec 9)
    "ஸ்பீக்", "இன்", "இங்கிலீஷ்", "இங்கிலிஷ்", "எஸ்", "யெஸ்", "வாட்", "வாஸ்து", "சேம்", "கொஸ்டின்",
    "கொஸ்டீன்", "வான்ட்", "வாண்ட்", "ப்ளீஸ்", "டோன்ட்", "திஸ்", "தட்", "ஐ", "யூ", "ஹவ்", "டென்", "ஃபைவ்",
    "స్పీక్", "ఇంగ్లీష్", "ఇంగ్లిష్", "ఎస్", "యస్", "ಸ್ಪೀಕ್", "ಇಂಗ್ಲಿಷ್", "ಎಸ್", "സ്പീക്ക്", "ഇംഗ്ലീഷ്",
    "യെസ്", "સ્પીક", "ઇંગ્લિશ", "યસ", "স্পিক", "ইংলিশ", "ইয়েস",
    "व्हॉट", "व्हॉट्स", "व्हाट्स", "दॅट्स", "दॅट", "देट्स", "हॅज", "अदर", "न्यू", "शो", "रेकमेंड", "सजेस्ट", "बेस्ट", "सेल", "सेलिंग",
}
# Words that are English in an English sentence but also everyday Hindi/Marathi ("आई" = mother/came,
# "नो"/"ओके"/"ऑर्डर" are used in Hindi too). They count as English only next to clearer English words.
EN_WEAK = {"इस", "आई", "आय", "नो", "ओके", "ऑर्डर", "आर्डर", "सॉरी", "पीस", "हेलो", "हॅलो", "मी", "i", "no", "ok", "okay",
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


# Words _NUM_WORDS leaves out (range detection must not see "bhej do" as 2), plus English said in
# Devanagari ("वन डाजेन" = one dozen, R002 Dec 9). Used only to check that a quantity was really said.
_MORE_NUMS = {"ek": 1, "do": 2, "one": 1, "एक": 1, "दो": 2, "वन": 1, "टू": 2, "थ्री": 3, "फोर": 4, "फाइव": 5,
              "फाईव": 5, "सिक्स": 6, "सेवन": 7, "एट": 8, "नाइन": 9, "टेन": 10, "इलेवन": 11, "ट्वेल्व": 12,
              "ट्वेल्व्ह": 12, "फिफ्टीन": 15, "ट्वेंटी": 20, "थर्टी": 30, "फोर्टी": 40, "फिफ्टी": 50,
              "sixteen": 16, "eighteen": 18, "twenty-four": 24, "sixty": 60, "hundred": 100}
_DOZEN = {"dozen", "darjan", "darjen", "दर्जन", "डझन", "डजन", "डाजेन", "डोजन", "डझनभर", "डज़न"}
_HALF = {"aadha", "adha", "half", "आधा", "आधे", "अर्धा", "अर्धी", "हाफ"}
# A number right before one of these is a pack size, not a count: "5 एल का सफोला गोल्ड" = the 5 L can
# (R002 replay Dec 9: became 5 pieces of it).
_SIZE_UNITS = {"l", "ltr", "litre", "liter", "litres", "लीटर", "लिटर", "लिटरचे", "एल", "ml", "एमएल", "मिली",
               "g", "gm", "gram", "grams", "ग्राम", "kg", "केजी", "किलो", "kilo"}


def heard_numbers(text: str, with_sizes: bool = False):
    """(counts said, piece counts implied by 'dozen'). "वन डाजेन" -> ({1}, {12}); "ट्वेंटी फोर" -> 24 too;
    "आधा दर्जन" -> 6 pieces. Pack sizes ("5 एल", "500ml", "200 g") are not counts; with_sizes=True also
    returns them as a third set (a quantity in litre/kg may be one)."""
    text = re.sub(r"\[[^\]]*\]", " ", (text or "").lower())
    toks = re.findall(r"[^\s,.!?।\-–/]+", text)
    nums: list[int] = []
    for t in toks:
        n = _num(t) if _num(t) is not None else _MORE_NUMS.get(t)
        if n is None:
            m = re.match(r"^(\d+)", t.translate(str.maketrans("०१२३४५६७८९", "0123456789")))
            n = int(m.group(1)) if m else None
        nums.append(n)
    sizes = {n for i, n in enumerate(nums) if n is not None and (
        (i + 1 < len(toks) and toks[i + 1] in _SIZE_UNITS)
        or re.fullmatch(r"\d+(ml|l|ltr|g|gm|kg)", toks[i]))}
    said = {n for i, n in enumerate(nums) if n is not None and not (
        (i + 1 < len(toks) and toks[i + 1] in _SIZE_UNITS) or re.fullmatch(r"\d+(ml|l|ltr|g|gm|kg)", toks[i]))}
    for i in range(len(nums) - 1):
        a, b = nums[i], nums[i + 1]
        if a and b and a % 10 == 0 and 20 <= a <= 90 and 1 <= b <= 9:      # twenty four
            said.add(a + b)
        if a and toks[i + 1] in _HUNDREDS:
            said.add(a * 100)
    dozens: set[int] = set()
    if any(t in _DOZEN for t in toks):
        dozens = {12 * n for n in said}
        if any(t in _HALF for t in toks):
            dozens.add(6)
            said |= {6, 0.5}                     # "aadha darjan": 6 pieces or 0.5 dozen
    return (said, dozens, sizes) if with_sizes else (said, dozens)


# Hindi creeping into a Marathi reply (R008, Dec 9: "पिछ्ली बार आपने … भेज दूँ?"). Words that are Hindi-only
# vs Marathi-only, so shared words (का, की, ऑर्डर, पीस) decide nothing.
_HINDI_ONLY = {"है", "हैं", "था", "थे", "थी", "लिए", "आपने", "आपको", "आपका", "आपकी", "भेज", "भेजूं", "भेजूँ",
               "दूँ", "दूं", "चाहिए", "नहीं", "में", "बार", "उतने", "पिछली", "पिछ्ली", "क्या", "और", "कितने",
               "करूँ", "करूं", "लेंगे", "हूँ", "हूं", "रही", "रहा", "गया", "दिया"}
_MARATHI_ONLY = {"आहे", "आहेत", "चे", "ची", "च्या", "होते", "घेतले", "पाठवून", "पाठवू", "मी", "तुम्ही", "आपण",
                 "हवेत", "हवे", "करू", "देऊ", "नाही", "वेळी", "मागील", "मागच्या", "सुद्धा", "झाले", "केले",
                 "बोलतेय", "तुमच्या", "तुमची", "एकूण"}
# Hinglish words that never appear in a Tamil/Telugu/... reply (product names are English, not these)
_HINGLISH_REPLY = {"pichhli", "pichli", "baar", "liye", "the", "thi", "bhej", "bhejun", "doon", "dun", "hai",
                   "hain", "kya", "aap", "aapne", "aapka", "aapko", "ji", "karoon", "karun", "kar", "dijiye",
                   "chahiye", "nahi", "aur", "bhi", "mein", "ke", "ka", "ki"}
_SCRIPTS = {"Gujarati": "\u0A80-\u0AFF", "Bengali": "\u0980-\u09FF", "Assamese": "\u0980-\u09FF",
            "Odia": "\u0B00-\u0B7F", "Tamil": "\u0B80-\u0BFF", "Telugu": "\u0C00-\u0C7F",
            "Kannada": "\u0C80-\u0CFF", "Malayalam": "\u0D00-\u0D7F"}


def reply_language_problem(reply: str, language: str) -> str | None:
    """Name of the wrong language a reply drifted into, or None. Deterministic and conservative: only
    flags clear cases (Hindi in a Marathi call, Devanagari in a call in another script, Indian script
    when the retailer is speaking English)."""
    words = re.findall(r"[^\s,.!?।]+", reply or "")
    # R010 Dec 9: "டிஸ்ட்ரி뷰ட்டருக்கு" — a Korean syllable inside a Tamil word (model glitch; the voice reads it)
    if re.search("[\u1100-\u11FF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]", reply or ""):
        return "a garbled mix (Chinese/Japanese/Korean characters slipped in)"
    hinglish = sum(w.lower() in _HINGLISH_REPLY for w in words)
    if language not in ("Hindi", "English") and hinglish >= 3:
        # R010 Dec 9 (Tamil): "…5 piece pichhli baar liye the, is baar bhi 5 piece bhej doon?"
        return "Hinglish (Hindi in Latin letters)"
    if language == "Marathi":
        hi = sum(w in _HINDI_ONLY for w in words)
        mr = sum(w in _MARATHI_ONLY for w in words)
        return "Hindi" if hi >= 2 and hi > mr else None
    deva = len(re.findall("[\u0900-\u097F]", reply or ""))
    if language in _SCRIPTS:
        own = len(re.findall(f"[{_SCRIPTS[language]}]", reply or ""))
        return "Hindi/Marathi (Devanagari)" if deva > 10 and deva > own else None
    if language == "English":
        indic = len(re.findall("[\u0900-\u0D7F]", reply or ""))
        latin = len(re.findall("[A-Za-z]", reply or ""))
        return "an Indian language" if indic > 10 and indic > latin else None
    return None


def fix_stt(text: str) -> str:
    """Safe repairs of known Chrome mishearings. "दहा वॉटर" (R008) was "दहा बॉटल": we sell no water, so
    water right after a number is a bottle."""
    return re.sub(r"(\d+|[^\s]+)(\s+)(वॉटर|वाटर|water|वॉटर्स)(?=\s|$|[,.?!])",
                  lambda m: f"{m.group(1)}{m.group(2)}{'bottle' if m.group(3) == 'water' else 'बॉटल'}"
                  if _num(m.group(1).lower()) or m.group(1) in ("एक", "दो", "ek", "do") else m.group(0), text)


# ---------------------------------------------------------------- confirmation (§7.2)
# A clear yes to "shall I place the order?" in the languages we support. Backchannels alone are not.
YES_WORDS = {"haan", "han", "haa", "ha", "yes", "yeah", "yep", "ok", "okay", "theek", "thik", "confirm", "kar",
             "karo", "kardo", "done", "sure", "chalega", "bilkul", "pakka", "place", "bhej", "bhejo", "send",
             "correct", "sahi", "पाठवा", "पाठव", "भेज", "भेजो", "बरोबर", "सही", "प्लेस", "कंफर्म", "करून",
             "कीजिए", "दीजिए", "कर दीजिए", "हां", "हाँ", "हा", "हो",
             "होय", "ओके", "ठीक", "कन्फर्म", "करो", "कर", "करा", "चलेगा", "बिल्कुल", "पक्का", "હા", "હં", "হ্যাঁ",
             "হয়", "ହଁ", "ஆமா", "ஆமாம்", "சரி", "అవును", "సరే", "ಹೌದು", "ಸರಿ", "അതെ", "ശരി"}
# The other nine languages: yes, "send / put / do it", and English said in that script. R010 (Tamil, Dec 9)
# lost two orders: "ஆ பண்ணிருங்க", "போடுங்க", "சேத்துரு சேத்துரு", "எஸ் எஸ்" were all refused as unclear.
YES_WORDS |= {
    # Tamil
    "ஆ", "ஆம்", "ஆமாங்க", "சரிங்க", "ஓகே", "ஓக்கே", "ஓகேங்க", "எஸ்", "யெஸ்", "கன்ஃபார்ம்", "கன்பார்ம்",
    "கன்ஃபர்ம்", "போடுங்க", "போட்டுருங்க", "போட்டுடுங்க", "போட்டுடலாம்", "போடலாம்", "போடு", "பண்ணுங்க",
    "பண்ணிருங்க", "பண்ணிடுங்க", "பண்ணிடலாம்", "பண்ணலாம்", "அனுப்புங்க", "அனுப்பிடுங்க", "அனுப்பலாம்",
    "சேருங்க", "சேர்த்துடுங்க", "சேர்த்துக்கலாம்", "சேர்த்துருங்க", "சேத்துரு", "சேத்துருங்க", "சேர்த்துடு",
    "தாராளமா", "கண்டிப்பா", "நிச்சயமா", "ப்ளேஸ்",
    # Telugu
    "ఔను", "సరేనండి", "ఓకే", "ఎస్", "యస్", "కన్ఫర్మ్", "చేయండి", "చెయ్యండి", "పంపండి", "పంపించండి", "వేయండి",
    "వెయ్యండి", "పెట్టండి", "తప్పకుండా", "అలాగే",
    # Kannada
    "ಓಕೆ", "ಎಸ್", "ಕನ್ಫರ್ಮ್", "ಮಾಡಿ", "ಕಳುಹಿಸಿ", "ಕಳಿಸಿ", "ಹಾಕಿ", "ಆಯ್ತು", "ಖಂಡಿತ",
    # Malayalam
    "ഓക്കെ", "ഓകെ", "യെസ്", "എസ്", "കൺഫേം", "ചെയ്യൂ", "ചെയ്തോളൂ", "അയക്കൂ", "അയച്ചോളൂ", "ഇട്ടോളൂ",
    "ആയിക്കോട്ടെ", "തീർച്ചയായും",
    # Gujarati
    "હાં", "બરાબર", "ઓકે", "યસ", "કન્ફર્મ", "મોકલો", "મોકલી", "કરો", "નાખો", "ચોક્કસ", "ભલે",
    # Bengali / Assamese
    "হ্যা", "হাঁ", "ঠিক", "ওকে", "ইয়েস", "কনফার্ম", "পাঠান", "পাঠিয়ে", "করুন", "নিশ্চয়ই", "হয়", "বাৰু",
    "পঠিয়াই", "কৰক", "দিয়ক", "নিশ্চয়",
    # Odia
    "ହଉ", "ଠିକ", "ଓକେ", "ଯେସ", "କନଫର୍ମ", "ପଠାନ୍ତୁ", "ପଠାଇ", "କରନ୍ତୁ", "ଦିଅନ୍ତୁ", "ନିଶ୍ଚୟ",
}
BACKCHANNEL_ONLY = {"hmm", "hm", "mm", "mmm", "hmmm", "achha", "accha", "acha", "aha", "uh", "huh", "हम्म",
                    "हम", "अच्छा", "हूं", "हुं", "उम्म"}
NO_WORDS = {"nahi", "nahin", "no", "mat", "ruko", "wait", "नहीं", "नही", "नाही", "नको", "ना", "ruk",
            # Tamil ("வேணா" left out: "வேணா போட்டுருங்க" = "put some if you like"), Telugu, Kannada,
            # Malayalam, Gujarati, Bengali/Assamese, Odia
            "வேண்டாம்", "வேணாம்", "இல்லை", "இல்ல", "வேண்டா", "பண்ணாதீங்க", "போடாதீங்க", "கேன்சல்", "நோ",
            "వద్దు", "లేదు", "వద్దండి", "కాదు", "ಬೇಡ", "ಇಲ್ಲ", "ಬೇಡಾ", "വേണ്ട", "ഇല്ല", "വേണ്ടാ", "ના", "નહીં",
            "નથી", "નહિ", "না", "নাহ", "নালাগে", "নহয়", "নাই", "ନା", "ନାହିଁ"}


def is_clear_yes(text: str) -> bool:
    words = re.findall(r"[^\s,.!?।]+", (text or "").lower())
    if not words or set(words) <= BACKCHANNEL_ONLY or set(words) & NO_WORDS:
        return False
    return bool(set(words) & YES_WORDS)


def confirms_number(text: str, n: int) -> bool:
    """Retailer's answer to "pachaas, yaani 50?": a clear yes, or the number said again. "hmm" or "nahi" is not
    (Dec 8 replay: "nahi aur kuch nahi" then "hmm" put 12 instead of the usual 3 into the cart)."""
    said, dozens = heard_numbers(text)
    return is_clear_yes(text) or n in said or n in dozens          # "वन डाजेन" confirms 12


def is_backchannel(text: str) -> bool:
    """"hmm", "haan haan", "achha": listening noises, not an answer (≤ 2 words, all backchannel/yes-ish)."""
    words = re.findall(r"[^\s,.!?।]+", (text or "").lower())
    listening = BACKCHANNEL_ONLY | {"haan", "han", "ha", "हां", "हाँ", "हा", "हो", "ji", "जी", "ok", "ओके"}
    return 0 < len(words) <= 2 and all(w in listening for w in words)
