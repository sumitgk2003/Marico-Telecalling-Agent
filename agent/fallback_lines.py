"""Fixed lines for when Gemini (the text model) fails after its retries, so the call carries on instead of
ending (Dec 8: three 503 "high demand" errors on the greeting ended calls as "escalated").

greet  = the opening, which needs no model ({shop} is filled in);
repeat = "sorry, network trouble, please say that again" (history is rolled back, nothing is lost);
bye    = after MAX_LLM_FAILURES in a row: apologise, a sales rep calls back, end the call.
Priya is female (बोलतेय, बोल रही हूँ).
"""

MAX_LLM_FAILURES = 3

FALLBACK: dict[str, dict[str, str]] = {
    "Hindi": {
        "greet": "Namaskar, main Marico se Priya bol rahi hoon. Kya meri baat {shop} se ho rahi hai? Kya aapke paas do minute hain?",
        "repeat": "Maaf kijiye, network mein thodi dikkat aa gayi. Kya aap ek baar phir bata sakte hain?",
        "bye": "Maaf kijiye, abhi network ki dikkat hai. Hamare sales representative aapko jaldi call karenge. Dhanyavaad!",
    },
    "English": {
        "greet": "Hello, this is Priya calling from Marico. Am I speaking with {shop}? Do you have two minutes?",
        "repeat": "Sorry, the line had a problem. Could you please say that again?",
        "bye": "Sorry, we're having network trouble. Our sales representative will call you back soon. Thank you!",
    },
    "Marathi": {
        "greet": "नमस्कार, मी Marico कडून Priya बोलतेय. {shop} मधून बोलताय का? दोन मिनिटं बोलू शकतो का?",
        "repeat": "माफ करा, नेटवर्कमध्ये थोडी अडचण आली. पुन्हा एकदा सांगाल का?",
        "bye": "माफ करा, सध्या नेटवर्कची अडचण आहे. आमचे सेल्स प्रतिनिधी तुम्हाला लवकरच फोन करतील. धन्यवाद!",
    },
    "Gujarati": {
        "greet": "નમસ્તે, હું Marico માંથી Priya બોલું છું. શું {shop} સાથે વાત થઈ રહી છે? બે મિનિટ વાત કરી શકીએ?",
        "repeat": "માફ કરજો, નેટવર્કમાં થોડી તકલીફ આવી. ફરી એક વાર કહેશો?",
        "bye": "માફ કરજો, હાલ નેટવર્કની તકલીફ છે. અમારા સેલ્સ પ્રતિનિધિ તમને જલ્દી ફોન કરશે. આભાર!",
    },
    "Bengali": {
        "greet": "নমস্কার, আমি Marico থেকে Priya বলছি। {shop} থেকে বলছেন? দুই মিনিট কথা বলা যাবে?",
        "repeat": "দুঃখিত, নেটওয়ার্কে একটু সমস্যা হয়েছে। আরেকবার বলবেন?",
        "bye": "দুঃখিত, এখন নেটওয়ার্কে সমস্যা হচ্ছে। আমাদের সেলস প্রতিনিধি শীঘ্রই আপনাকে ফোন করবেন। ধন্যবাদ!",
    },
    "Assamese": {
        "greet": "নমস্কাৰ, মই Marico ৰ পৰা Priya কৈছোঁ। {shop} ৰ পৰা কৈছে নেকি? দুমিনিট কথা পাতিব পাৰিমনে?",
        "repeat": "ক্ষমা কৰিব, নেটৱৰ্কত অলপ সমস্যা হ'ল। আকৌ এবাৰ ক'ব নেকি?",
        "bye": "ক্ষমা কৰিব, এতিয়া নেটৱৰ্কৰ সমস্যা হৈছে। আমাৰ ছেলছ প্ৰতিনিধিয়ে সোনকালে আপোনালৈ ফোন কৰিব। ধন্যবাদ!",
    },
    "Odia": {
        "greet": "ନମସ୍କାର, ମୁଁ Marico ରୁ Priya କହୁଛି। {shop} ରୁ କହୁଛନ୍ତି କି? ଦୁଇ ମିନିଟ କଥା ହୋଇପାରିବା କି?",
        "repeat": "କ୍ଷମା କରିବେ, ନେଟୱର୍କରେ ଟିକେ ଅସୁବିଧା ହେଲା। ଆଉ ଥରେ କହିବେ କି?",
        "bye": "କ୍ଷମା କରିବେ, ବର୍ତ୍ତମାନ ନେଟୱର୍କ ଅସୁବିଧା ଅଛି। ଆମ ସେଲ୍ସ ପ୍ରତିନିଧି ଶୀଘ୍ର ଆପଣଙ୍କୁ ଫୋନ କରିବେ। ଧନ୍ୟବାଦ!",
    },
    "Tamil": {
        "greet": "வணக்கம், நான் Marico-விலிருந்து Priya பேசுகிறேன். {shop}-ல இருந்து பேசுறீங்களா? ரெண்டு நிமிஷம் பேசலாமா?",
        "repeat": "மன்னிக்கவும், நெட்வொர்க்கில் கொஞ்சம் பிரச்சனை. இன்னொரு முறை சொல்ல முடியுமா?",
        "bye": "மன்னிக்கவும், இப்போ நெட்வொர்க் பிரச்சனை இருக்கு. எங்க சேல்ஸ் பிரதிநிதி சீக்கிரம் உங்களுக்கு கால் பண்ணுவாங்க. நன்றி!",
    },
    "Telugu": {
        "greet": "నమస్కారం, నేను Marico నుండి Priya మాట్లాడుతున్నాను. {shop} నుండి మాట్లాడుతున్నారా? రెండు నిమిషాలు మాట్లాడవచ్చా?",
        "repeat": "క్షమించండి, నెట్‌వర్క్‌లో కొంచెం సమస్య వచ్చింది. మళ్ళీ ఒకసారి చెప్తారా?",
        "bye": "క్షమించండి, ఇప్పుడు నెట్‌వర్క్ సమస్య ఉంది. మా సేల్స్ ప్రతినిధి త్వరలో మీకు కాల్ చేస్తారు. ధన్యవాదాలు!",
    },
    "Kannada": {
        "greet": "ನಮಸ್ಕಾರ, ನಾನು Marico ಇಂದ Priya ಮಾತಾಡ್ತಿದ್ದೀನಿ. {shop} ಇಂದ ಮಾತಾಡ್ತಿದ್ದೀರಾ? ಎರಡು ನಿಮಿಷ ಮಾತಾಡಬಹುದಾ?",
        "repeat": "ಕ್ಷಮಿಸಿ, ನೆಟ್‌ವರ್ಕ್‌ನಲ್ಲಿ ಸ್ವಲ್ಪ ತೊಂದರೆ ಆಯ್ತು. ಇನ್ನೊಮ್ಮೆ ಹೇಳ್ತೀರಾ?",
        "bye": "ಕ್ಷಮಿಸಿ, ಈಗ ನೆಟ್‌ವರ್ಕ್ ತೊಂದರೆ ಇದೆ. ನಮ್ಮ ಸೇಲ್ಸ್ ಪ್ರತಿನಿಧಿ ಬೇಗ ನಿಮಗೆ ಕರೆ ಮಾಡ್ತಾರೆ. ಧನ್ಯವಾದಗಳು!",
    },
    "Malayalam": {
        "greet": "നമസ്കാരം, ഞാൻ Marico-യിൽ നിന്ന് Priya ആണ് വിളിക്കുന്നത്. {shop}-ൽ നിന്നാണോ സംസാരിക്കുന്നത്? രണ്ട് മിനിറ്റ് സംസാരിക്കാമോ?",
        "repeat": "ക്ഷമിക്കണം, നെറ്റ്‌വർക്കിൽ ചെറിയ പ്രശ്നം ഉണ്ടായി. ഒന്നുകൂടി പറയാമോ?",
        "bye": "ക്ഷമിക്കണം, ഇപ്പോൾ നെറ്റ്‌വർക്ക് പ്രശ്നമുണ്ട്. ഞങ്ങളുടെ സെയിൽസ് പ്രതിനിധി ഉടൻ നിങ്ങളെ വിളിക്കും. നന്ദി!",
    },
}


def fallback_line(language: str, kind: str, shop: str = "") -> str:
    lines = FALLBACK.get(language) or FALLBACK["Hindi"]
    return lines[kind].format(shop=shop)
