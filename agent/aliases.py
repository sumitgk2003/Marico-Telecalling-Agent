"""How retailers (and Chrome speech recognition) say Marico products (CLAUDE.md §7.4).

Chrome's hi-IN/mr-IN/ta-IN... recognisers write brand names in the native script ("पैराशूट", "சபோலா") and
mangle Latin ones ("Saffola Gol", "set vet"). Every alias maps to the canonical Latin words used in the
catalogue. Roadmap: learn new aliases from call logs (Bizom x SquadStack kirana ordering: retailers order by
slang, price point and pack, "35 rupees wala").
"""

# canonical words -> spoken / written variants (any script). Multi-word variants are matched first.
WORD_ALIASES: dict[str, list[str]] = {
    "parachute": ["पैराशूट", "पॅराशूट", "पेराशूट", "पैराशुट", "पॅराशुट", "पैराचूट", "પેરાશૂટ", "પેરાશુટ",
                  "প্যারাসুট", "প্যারাশুট", "ପାରାଚୁଟ", "ପାରାସୁଟ", "பாராசூட்", "பாராச்சூட்", "పారాచూట్",
                  "పారాషూట్", "ಪ್ಯಾರಾಚೂಟ್", "ಪ್ಯಾರಾಶೂಟ್", "പാരച്യൂട്ട്", "parashoot", "parashut", "parachut",
                  "parachoot", "parasut", "parachyut"],
    "saffola": ["सफोला", "सफ़ोला", "सफोल", "सॅफोला", "सैफोला", "सफ्फोला", "સફોલા", "সাফোলা", "সফোলা", "ସଫୋଲା",
                "சஃபோலா", "சபோலா", "సఫోలా", "ಸಫೋಲಾ", "സഫോള", "safola", "saffolla", "safoola", "safolla"],
    "livon": ["लिवॉन", "लिव्हॉन", "लिवोन", "लिवन", "लीवोन", "લિવોન", "লিভন", "ଲିଭନ", "லிவான்", "லிவோன்",
              "లివాన్", "ಲಿವಾನ್", "ലിവോൺ", "liwon", "leevon", "livan", "lewon"],
    "set wet": ["सेट वेट", "सेटवेट", "सेट वेट्", "સેટ વેટ", "সেট ওয়েট", "ସେଟ ୱେଟ", "செட் வெட்", "సెట్ వెట్",
                "ಸೆಟ್ ವೆಟ್", "സെറ്റ് വെറ്റ്", "set vet", "setwet", "set wett", "sat wet"],
    "nihar": ["निहार", "નિહાર", "নিহার", "ନିହାର", "நிஹார்", "నిహార్", "ನಿಹಾರ್", "നിഹാർ", "nihaar", "neehar"],
    "coconut oil": ["nariyal tel", "nariyal ka tel", "नारियल तेल", "नारियल का तेल", "नारळ तेल", "खोबरेल तेल",
                    "खोबरेल", "तेंगिन एण्णे", "தேங்காய் எண்ணெய்", "కొబ్బరి నూనె", "ತೆಂಗಿನ ಎಣ್ಣೆ", "വെളിച്ചെണ്ണ",
                    "নারকেল তেল", "নাৰিকল তেল", "ନଡ଼ିଆ ତେଲ", "નાળિયેર તેલ", "coconut", "nariyal", "नारियल",
                    "नारळ", "naral"],
    "oil": ["tel", "तेल", "ତେଲ", "তেল", "તેલ", "எண்ணெய்", "నూనె", "ಎಣ್ಣೆ", "എണ്ണ"],
    "gold": ["गोल्ड", "ગોલ્ડ", "গোল্ড", "ଗୋଲ୍ଡ", "கோல்ட்", "గోల్డ్", "ಗೋಲ್ಡ್", "ഗോൾഡ്"],
    "active": ["एक्टिव", "ऍक्टिव्ह", "एक्टिव्ह", "ॲक्टिव्ह", "એક્ટિવ", "অ্যাক্টিভ", "ஆக்டிவ்", "యాక్టివ్",
               "ಆಕ್ಟಿವ್", "ആക്ടീവ്"],
    "oats": ["ओट्स", "ओट", "ઓટ્સ", "ওটস", "ଓଟସ", "ஓட்ஸ்", "ఓట్స్", "ಓಟ್ಸ್", "ഓട്സ്"],
    "masala": ["मसाला", "મસાલા", "মশলা", "ମସଲା", "மசாலா", "మసాలా", "ಮಸಾಲಾ", "മസാല"],
    "serum": ["सीरम", "सिरम", "સીરમ", "সিরাম", "ସିରମ", "சீரம்", "సీరం", "ಸೀರಮ್", "സീറം", "seerum"],
    "gel": ["जेल", "जैल", "જેલ", "জেল", "ଜେଲ", "ஜெல்", "జెల్", "ಜೆಲ್", "ജെൽ"],
    "hair": ["हेयर", "हेअर", "હેર", "হেয়ার", "ஹேர்", "హెయిర్", "ಹೇರ್", "ഹെയർ"],
    "deodorant": ["deo", "dio", "डियो", "डिओ", "डीओ", "डिओडरंट", "डियोड्रेंट", "ડીઓ", "ডিও", "டியோ", "డియో",
                  "ಡಿಯೋ", "ഡിയോ", "spray", "स्प्रे"],
    "cream": ["क्रीम", "क्रिम", "ક્રીમ", "ক্রিম", "କ୍ରିମ", "க்ரீம்", "క్రీమ్", "ಕ್ರೀಮ್", "ക്രീം", "creem"],
    "honey": ["shahad", "shahed", "शहद", "मध", "हनी", "મધ", "মধু", "ମହୁ", "தேன்", "తేనె", "ಜೇನು", "തേൻ"],
    "peanut butter": ["पीनट बटर", "मूंगफली मक्खन", "शेंगदाणा बटर", "પીનટ બટર", "পিনাট বাটার", "பீனட் பட்டர்",
                      "పీనట్ బటర్", "ಪೀನಟ್ ಬಟರ್", "പീനട്ട് ബട്ടർ", "peanut", "moongfali"],
    "jasmine": ["जैस्मिन", "जास्मिन", "चमेली", "chameli", "jasmin", "jesmine", "मोगरा", "mogra"],
    "aloe vera": ["एलोवेरा", "एलो वेरा", "ऍलोवेरा", "aloevera", "alovera", "aloe"],
    "advansed": ["advanced", "advance", "एडवांस्ड", "एडवांस", "ऍडव्हान्स"],
    "naturals": ["नेचुरल्स", "नॅचरल्स", "natural"],
}

# spoken pack sizes -> written size (applied before size parsing)
SIZE_PHRASES: dict[str, list[str]] = {
    "500 ml": ["aadha litre", "aadha liter", "adha litre", "adha liter", "half litre", "half liter",
               "आधा लीटर", "आधा लिटर", "अर्धा लिटर", "अर्धा लीटर", "આધો લિટર", "আধা লিটার"],
    "250 g": ["paav kilo", "pav kilo", "पाव किलो"],
    "500 g": ["aadha kilo", "adha kilo", "half kilo", "आधा किलो", "अर्धा किलो"],
}

# number words that occur in pack sizes (longest phrases first when applied)
NUMBER_WORDS: dict[str, list[str]] = {
    "500": ["paanch sau", "panch sau", "पांच सौ", "पाँच सौ", "पाच सौ", "पाचशे", "five hundred"],
    "340": ["teen sau chalis", "तीन सौ चालीस", "तीनशे चाळीस"],
    "250": ["dhai sau", "ढाई सौ", "अडीचशे", "two fifty"],
    "200": ["do sau", "दो सौ", "दोनशे", "two hundred"],
    "150": ["dedh sau", "डेढ़ सौ", "डेढ सौ", "दीडशे", "one fifty"],
    "100": ["sau", "सौ", "शंभर", "hundred"],
    "50": ["pachaas", "pachas", "पचास", "पन्नास", "fifty"],
    "40": ["chalis", "chaalis", "चालीस", "चाळीस", "forty"],
    "5": ["paanch", "panch", "पांच", "पाँच", "पाच", "five"],
    "1": ["ek", "एक", "one"],
}

UNIT_WORDS: dict[str, list[str]] = {
    "ml": ["ml", "mls", "एमएल", "मिली", "मिलि", "मिलीलीटर", "এমএল", "மிலி", "ఎంఎల్"],
    "g": ["g", "gm", "gms", "gram", "grams", "ग्राम", "ग्रॅम", "ગ્રામ", "গ্রাম", "கிராம்", "గ్రాము", "ಗ್ರಾಂ"],
    "kg": ["kg", "kilo", "kgs", "किलो", "केजी", "કિલો", "কেজি", "கிலோ", "కిలో", "ಕಿಲೋ"],
    "litre": ["l", "ltr", "litre", "liter", "litres", "liters", "लीटर", "लिटर", "ली", "લિટર", "লিটার", "லிட்டர்",
              "లీటర్", "ಲೀಟರ್", "ലിറ്റർ"],
}

SMALL_WORDS = {"chhota", "chota", "chhoti", "choti", "small", "छोटा", "छोटी", "छोटे", "लहान", "નાનું", "ছোট"}
BIG_WORDS = {"bada", "badi", "bara", "big", "large", "बड़ा", "बड़ी", "बडा", "बडी", "मोठा", "मोठी", "મોટું", "বড়"}
BOTTLE_WORDS = {"bottle", "botal", "bottal", "बॉटल", "बोतल", "बाटली", "बॉटल्स", "બોટલ", "বোতল"}

# words that never name a product (quantity talk, fillers)
STOPWORDS = {"ka", "ki", "ke", "the", "of", "and", "a", "wala", "wali", "wale", "vala", "vali", "piece", "pieces",
             "pack", "packet", "dabba", "de", "do", "dena", "chahiye", "bhej", "bhejo", "aur", "bhi", "hai", "kya",
             "wo", "woh", "ye", "yeh", "please", "ji", "haan", "nahi", "वाला", "वाली", "वाले", "का", "की", "के",
             "चा", "ची", "चे", "भी", "और", "पीस", "पॅक", "पैक", "डबा", "दो", "दे", "भेजो", "पाहिजे", "चाहिए"}
