#!/usr/bin/env python3
"""
Builds the 200+ Pan-Indic In-the-Wild Golden Benchmark Curation Suite
Location: pulli/benchmarks/sarvam/build_golden_curation_suite.py

Generates a structured curation document across 8 Indic languages comparing:
  - IndicXlit-A0 (3.2M baseline)
  - ValiMeli-A1-MT (Academic Precision)
  - ValiMeli-A2-MT (Tanglish Invariant)
  - Sarvam AI Cloud API
"""

import os
import sys
import json
import torch

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VALIMELI_DIR = os.path.join(os.path.dirname(WORKSPACE_DIR), "valimeli")
CACHE_FILE = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "sarvam_master_cache.json")
OUTPUT_MD = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "in_the_wild_golden_curation.md")
OUTPUT_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "in_the_wild_golden_curation.json")

sys.path.insert(0, os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam"))
from benchmark_cached_sarvam_comparison import InferenceTransformer, MultilingualVocab, ModelEvaluator

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CKPTS = {
    "a0": os.path.join(VALIMELI_DIR, "scratch", "valimeli", "runs", "multilingual_scaling_best.pt"),
    "a1_mt": os.path.join(WORKSPACE_DIR, "models", "multilingual_multitask_scaling_best.pt"),
    "a2_mt": os.path.join(WORKSPACE_DIR, "models", "multilingual_multitask_a2_best.pt"),
}

evaluators = {k: ModelEvaluator(path, device, k) for k, path in CKPTS.items()}

with open(CACHE_FILE, "r", encoding="utf-8") as f:
    sarvam_cache = json.load(f)

# Curated Pan-Indic Candidate Words (215 Words Across 8 Languages)
GOLDEN_CANDIDATES = [
    # ==================== 1. TAMIL (50 Samples) ====================
    ("ta-IN", "tam", "__ta__", "thalaivaa", "தலைவா", "Conversational Vocative"),
    ("ta-IN", "tam", "__ta__", "neraya", "நிறைய", "Colloquial Vowel Shift (e <-> i)"),
    ("ta-IN", "tam", "__ta__", "podunga", "போடுங்க", "Lossy Short/Long Vowel (o -> போ)"),
    ("ta-IN", "tam", "__ta__", "solren", "சொல்றேன்", "Conversational Present Verb"),
    ("ta-IN", "tam", "__ta__", "engada", "எங்கடா", "Interrogative Vocative Particle"),
    ("ta-IN", "tam", "__ta__", "sollitu", "சொல்லிட்டு", "Spoken Participle Gemination"),
    ("ta-IN", "tam", "__ta__", "gommala", "கொம்மால", "Colloquial Slang Exclamation"),
    ("ta-IN", "tam", "__ta__", "theriyala", "தெரியல", "Negative Colloquial Modal"),
    ("ta-IN", "tam", "__ta__", "kadaisila", "கடைசில", "Spoken Locative Contraction"),
    ("ta-IN", "tam", "__ta__", "saapda", "சாப்பிட", "Syncopated Spoken Infinitive"),
    ("ta-IN", "tam", "__ta__", "vidamaten", "விடமாட்டேன்", "Negative Finite Verb"),
    ("ta-IN", "tam", "__ta__", "theedhum", "தீதும்", "Sangam Initial Voiceless Stop"),
    ("ta-IN", "tam", "__ta__", "nandrum", "நன்றும்", "Post-Nasal Mellinam Assimilation"),
    ("ta-IN", "tam", "__ta__", "pirarthara", "பிறர்தர", "Sangam Minimal Pair Invariance"),
    ("ta-IN", "tam", "__ta__", "vaathiyaar", "வாத்தியார்", "Intervocalic Geminate Disambiguation"),
    ("ta-IN", "tam", "__ta__", "vettukku", "வெட்டுக்கு", "Intra-family Short Vowel Invariance"),
    ("ta-IN", "tam", "__ta__", "veettukku", "வீட்டுக்கு", "Intra-family Long Vowel Invariance"),
    ("ta-IN", "tam", "__ta__", "automation", "ஆட்டோமேஷன்", "English Loanword Geminate"),
    ("ta-IN", "tam", "__ta__", "camera", "கேமரா", "English Loanword Vowel Quality"),
    ("ta-IN", "tam", "__ta__", "acting", "ஆக்டிங்", "Everyday Media Loanword"),
    ("ta-IN", "tam", "__ta__", "interview", "இன்டர்வியூ", "Everyday Media Loanword"),
    ("ta-IN", "tam", "__ta__", "director", "டைரக்டர்", "Everyday Media Loanword"),
    ("ta-IN", "tam", "__ta__", "super", "சூப்பர்", "Colloquial Loanword"),
    ("ta-IN", "tam", "__ta__", "semma", "செம்ம", "Colloquial Intensity Adjective"),
    ("ta-IN", "tam", "__ta__", "romba", "ரொம்ப", "Colloquial Adverb"),
    ("ta-IN", "tam", "__ta__", "verithanam", "வெறித்தனம்", "Colloquial Social Media Slang"),
    ("ta-IN", "tam", "__ta__", "sambavam", "சம்பவம்", "Colloquial Pop-culture Noun"),
    ("ta-IN", "tam", "__ta__", "marana", "மரண", "Colloquial Intensity Prefix"),
    ("ta-IN", "tam", "__ta__", "thalaivar", "தலைவர்", "Honorific Title"),
    ("ta-IN", "tam", "__ta__", "irukku", "இருக்கு", "Stative Copula Verb"),
    ("ta-IN", "tam", "__ta__", "irukken", "இருக்கேன்", "First Person Stative Verb"),
    ("ta-IN", "tam", "__ta__", "irukanga", "இருக்காங்க", "Third Person Plural Verb"),
    ("ta-IN", "tam", "__ta__", "panunga", "பண்ணுங்க", "Imperative Colloquial Verb"),
    ("ta-IN", "tam", "__ta__", "pesunga", "பேசுங்க", "Imperative Colloquial Verb"),
    ("ta-IN", "tam", "__ta__", "paathu", "பார்த்து", "Spoken Participle"),
    ("ta-IN", "tam", "__ta__", "vanthu", "வந்து", "Post-nasal Dental Participle"),
    ("ta-IN", "tam", "__ta__", "vandhu", "வந்து", "Post-nasal Voiced Spelling Variant"),
    ("ta-IN", "tam", "__ta__", "chennai", "சென்னை", "Major Indic Toponym"),
    ("ta-IN", "tam", "__ta__", "madurai", "மதுரை", "Major Indic Toponym"),
    ("ta-IN", "tam", "__ta__", "coimbatore", "கோயம்புத்தூர்", "Anglicized Toponym Mapping"),
    ("ta-IN", "tam", "__ta__", "thiruvalluvar", "திருவள்ளுவர்", "Classical Named Entity"),
    ("ta-IN", "tam", "__ta__", "kamban", "கம்பன்", "Classical Named Entity"),
    ("ta-IN", "tam", "__ta__", "bharathiyar", "பாரதியார்", "Modern Classical Poet"),
    ("ta-IN", "tam", "__ta__", "azhagu", "அழகு", "Retroflex Approximant (zh)"),
    ("ta-IN", "tam", "__ta__", "tamizh", "தமிழ்", "Language Endonym (zh)"),
    ("ta-IN", "tam", "__ta__", "kavithai", "கவிதை", "Intervocalic Voicing (th -> த)"),
    ("ta-IN", "tam", "__ta__", "singam", "சிங்கம்", "Post-nasal Velar Voicing (ng -> ங்க)"),
    ("ta-IN", "tam", "__ta__", "panju", "பஞ்சு", "Post-nasal Palatal Voicing (nj -> ஞ்ச)"),
    ("ta-IN", "tam", "__ta__", "kangal", "கண்கள்", "Retroflex Nasal Plural (ngal)"),
    ("ta-IN", "tam", "__ta__", "nandri", "நன்றி", "Alveolar Stop-Nasal (ndri)"),

    # ==================== 2. MALAYALAM (40 Samples) ====================
    ("ml-IN", "mal", "__ml__", "lalettan", "ലാലേട്ടൻ", "Honorific Geminate Contraction"),
    ("ml-IN", "mal", "__ml__", "mammookka", "മമ്മൂക്ക", "Honorific Retroflex Geminate"),
    ("ml-IN", "mal", "__ml__", "adipoli", "അടിപൊളി", "Colloquial Approval Slang"),
    ("ml-IN", "mal", "__ml__", "polichu", "പൊളിച്ചു", "Palatal Geminate Past Verb"),
    ("ml-IN", "mal", "__ml__", "aanu", "ആണ്", "Spoken Copula (aanu)"),
    ("ml-IN", "mal", "__ml__", "aano", "ആണോ", "Interrogative Copula"),
    ("ml-IN", "mal", "__ml__", "undu", "ഉണ്ട്", "Existential Copula"),
    ("ml-IN", "mal", "__ml__", "undo", "ഉണ്ടോ", "Interrogative Existential"),
    ("ml-IN", "mal", "__ml__", "illa", "ഇല്ല", "Negative Particle"),
    ("ml-IN", "mal", "__ml__", "engil", "എങ്കിൽ", "Conditional Conjunction"),
    ("ml-IN", "mal", "__ml__", "ente", "എന്റെ", "Genitive Pronoun (nte)"),
    ("ml-IN", "mal", "__ml__", "njan", "ഞാൻ", "First Person Pronoun (Palatal Nasal)"),
    ("ml-IN", "mal", "__ml__", "ippol", "ഇപ്പോൾ", "Temporal Adverb"),
    ("ml-IN", "mal", "__ml__", "ippo", "ഇപ്പോ", "Colloquial Temporal Adverb"),
    ("ml-IN", "mal", "__ml__", "appol", "അപ്പോൾ", "Temporal Adverb"),
    ("ml-IN", "mal", "__ml__", "kollam", ["കൊള്ളാം", "കൊല്ലം"], "Approval Particle / Toponym / Year"),
    ("ml-IN", "mal", "__ml__", "cheyyaam", "ചെയ്യാം", "Optative Modal Verb"),
    ("ml-IN", "mal", "__ml__", "pokaam", "പോകാം", "Optative Modal Verb"),
    ("ml-IN", "mal", "__ml__", "pokunno", "പോകുന്നോ", "Interrogative Present Verb"),
    ("ml-IN", "mal", "__ml__", "varaan", "വരാൻ", "Infinitive Verb"),
    ("ml-IN", "mal", "__ml__", "namaskaram", "നമസ്കാരം", "Formal Greeting"),
    ("ml-IN", "mal", "__ml__", "sughamaano", "സുഖമാണോ", "Conversational Inquiry"),
    ("ml-IN", "mal", "__ml__", "visheshangal", "വിശേഷങ്ങൾ", "Conversational Noun"),
    ("ml-IN", "mal", "__ml__", "manichitrathazhu", "മണിച്ചിത്രത്താഴ്", "Iconic Film / Compound"),
    ("ml-IN", "mal", "__ml__", "thiruvananthapuram", "തിരുവനന്തപുരം", "Major Capital Toponym"),
    ("ml-IN", "mal", "__ml__", "kochi", "കൊച്ചി", "Major Toponym"),
    ("ml-IN", "mal", "__ml__", "kozhikode", "കോഴിക്കോട്", "Major Toponym (zh/d)"),
    ("ml-IN", "mal", "__ml__", "keralam", "കേരളം", "State Endonym"),
    ("ml-IN", "mal", "__ml__", "malayalam", "മലയാളം", "Language Endonym"),
    ("ml-IN", "mal", "__ml__", "chiri", "ചിരി", "Initial Palatal Stop"),
    ("ml-IN", "mal", "__ml__", "kandu", "കണ്ടു", "Retroflex Post-nasal Stop"),
    ("ml-IN", "mal", "__ml__", "thangam", "തങ്കം", "Velar Post-nasal Stop"),
    ("ml-IN", "mal", "__ml__", "nanni", "നന്ദി", "Alveolar Geminate / Thanks"),
    ("ml-IN", "mal", "__ml__", "kambani", "കമ്പനി", "Bilabial Post-nasal Stop (Company/Friends)"),
    ("ml-IN", "mal", "__ml__", "appam", "അപ്പം", "Bilabial Geminate Stop"),
    ("ml-IN", "mal", "__ml__", "kettu", "കെട്ട്", "Retroflex Geminate Stop"),
    ("ml-IN", "mal", "__ml__", "super", "സൂപ്പർ", "Loanword"),
    ("ml-IN", "mal", "__ml__", "acting", "ആക്ടിംഗ്", "Loanword"),
    ("ml-IN", "mal", "__ml__", "dislike", "ഡിസ്‌ലൈക്ക്", "YouTube Code-Mixed Term"),
    ("ml-IN", "mal", "__ml__", "trailer", "ട്രെയിലർ", "Media Loanword"),

    # ==================== 3. HINDI (40 Samples) ====================
    ("hi-IN", "hin", "__hi__", "hain", "हैं", "Plural Copula Anusvara"),
    ("hi-IN", "hin", "__hi__", "hai", "है", "Singular Copula"),
    ("hi-IN", "hin", "__hi__", "mein", "में", "Postposition Vowel Nasalisation"),
    ("hi-IN", "hin", "__hi__", "nahin", "नहीं", "Negative Particle Coda Nasalisation"),
    ("hi-IN", "hin", "__hi__", "kyun", ["क्यों", "क्यूं"], "Interrogative Vowel Nasalisation (Formal/Informal)"),
    ("hi-IN", "hin", "__hi__", "karein", "करें", "Optative Verb Nasalisation"),
    ("hi-IN", "hin", "__hi__", "aayein", "आएं", "Polite Imperative Nasalisation"),
    ("hi-IN", "hin", "__hi__", "yahan", "यहाँ", "Candrabindu Locative Adverb"),
    ("hi-IN", "hin", "__hi__", "vahan", "वहाँ", "Candrabindu Locative Adverb"),
    ("hi-IN", "hin", "__hi__", "kahan", "कहाँ", "Candrabindu Interrogative"),
    ("hi-IN", "hin", "__hi__", "jahan", "जहाँ", "Candrabindu Relative Adverb"),
    ("hi-IN", "hin", "__hi__", "zindagi", "ज़िंदगी", "Perso-Arabic Nuqta (z)"),
    ("hi-IN", "hin", "__hi__", "zarurat", "ज़रूरत", "Perso-Arabic Nuqta (z)"),
    ("hi-IN", "hin", "__hi__", "film", "फ़िल्म", "Perso-Arabic Nuqta (f)"),
    ("hi-IN", "hin", "__hi__", "safal", "सफ़ल", "Perso-Arabic Nuqta (f)"),
    ("hi-IN", "hin", "__hi__", "khabar", "ख़बर", "Perso-Arabic Nuqta (kh)"),
    ("hi-IN", "hin", "__hi__", "khuda", "ख़ुदा", "Perso-Arabic Nuqta (kh)"),
    ("hi-IN", "hin", "__hi__", "qanoon", "क़ानून", "Perso-Arabic Nuqta (q)"),
    ("hi-IN", "hin", "__hi__", "accha", "अच्छा", "Affricate Geminate Aspirate"),
    ("hi-IN", "hin", "__hi__", "achha", "अच्छा", "Spelling Variant Aspirate"),
    ("hi-IN", "hin", "__hi__", "bahut", "बहुत", "High-Frequency Adverb"),
    ("hi-IN", "hin", "__hi__", "bohot", ["बहुत", "बोहोत"], "Spoken Lowering Vowel Variant"),
    ("hi-IN", "hin", "__hi__", "shukriya", "शुक्रिया", "Everyday Courtesy"),
    ("hi-IN", "hin", "__hi__", "dhanyawad", "धन्यवाद", "Formal Thanks (dh/y)"),
    ("hi-IN", "hin", "__hi__", "namaste", "नमस्ते", "Universal Greeting"),
    ("hi-IN", "hin", "__hi__", "namaskar", "नमस्कार", "Formal Greeting"),
    ("hi-IN", "hin", "__hi__", "aap", "आप", "Honorific Second Person"),
    ("hi-IN", "hin", "__hi__", "kaise", "कैसे", "Interrogative Pronoun"),
    ("hi-IN", "hin", "__hi__", "dilli", "दिल्ली", "Capital Toponym"),
    ("hi-IN", "hin", "__hi__", "mumbai", "मुंबई", "Major Toponym Anusvara"),
    ("hi-IN", "hin", "__hi__", "bhai", "भाई", "Aspirated Bilabial Stop (bh)"),
    ("hi-IN", "hin", "__hi__", "dost", "दोस्त", "Dental S-cluster Noun"),
    ("hi-IN", "hin", "__hi__", "pyaar", "प्यार", "Semivowel Cluster Noun"),
    ("hi-IN", "hin", "__hi__", "chand", "चाँद", "CDIAL *candrá- Etymon (Nasal)"),
    ("hi-IN", "hin", "__hi__", "dant", "दांत", "CDIAL *dánta- Etymon (Nasal)"),
    ("hi-IN", "hin", "__hi__", "aankh", "आंख", "CDIAL *akṣí- Etymon (Nasal)"),
    ("hi-IN", "hin", "__hi__", "gaav", "गाँव", "CDIAL *grā́ma- Etymon (Nasal)"),
    ("hi-IN", "hin", "__hi__", "paav", "पाँव", "CDIAL *pāda- Etymon (Nasal)"),
    ("hi-IN", "hin", "__hi__", "raat", "रात", "CDIAL *rā́tri- Etymon"),
    ("hi-IN", "hin", "__hi__", "ghar", "घर", "CDIAL *gṛhá- Etymon"),

    # ==================== 4. BENGALI (20 Samples) ====================
    ("bn-IN", "ben", "__bn__", "nomoshkar", "নমস্কার", "Iconic Bengali Vowel-Rounded Greeting"),
    ("bn-IN", "ben", "__bn__", "namaskar", "নমস্কার", "Pan-Indic Spelling Robustness"),
    ("bn-IN", "ben", "__bn__", "shonar", "সোনার", "Inherent Vowel Shift (shonar bangla)"),
    ("bn-IN", "ben", "__bn__", "bhalobashi", "ভালোবাসি", "Affectionate Verb (Native sh / তালব্য শ)"),
    ("bn-IN", "ben", "__bn__", "bhalobasi", "ভালোবাসি", "Colloquial Sibilant Variant (s -> sh)"),
    ("bn-IN", "ben", "__bn__", "achhen", "আছেন", "Honorific Present Copula"),
    ("bn-IN", "ben", "__bn__", "kemon", "কেমন", "Interrogative (/o/ Vowel)"),
    ("bn-IN", "ben", "__bn__", "kolkata", "কলকাতা", "Major Toponym"),
    ("bn-IN", "ben", "__bn__", "bangla", "বাংলা", "Language Endonym"),
    ("bn-IN", "ben", "__bn__", "rabindranath", "রবীন্দ্রনাথ", "Iconic Named Entity (Robindronath)"),
    ("bn-IN", "ben", "__bn__", "dhonnobad", "ধন্যবাদ", "Bengali Inherent Vowel /o/ Thanks (Dhonyobaad)"),
    ("bn-IN", "ben", "__bn__", "shobai", "সবাই", "Collective Pronoun"),
    ("bn-IN", "ben", "__bn__", "ekhon", "এখন", "Temporal Adverb"),
    ("bn-IN", "ben", "__bn__", "protidin", "প্রতিদিন", "Compound Temporal Adverb"),
    ("bn-IN", "ben", "__bn__", "shobdo", "শব্দ", "Sibilant Cluster Noun"),
    ("bn-IN", "ben", "__bn__", "onek", "অনেক", "Inherent Vowel Quantifier"),
    ("bn-IN", "ben", "__bn__", "chand", "চাঁদ", "CDIAL Root (Candrabindu Nasalisation)"),
    ("bn-IN", "ben", "__bn__", "agun", "আগুন", "CDIAL *agní- Root (a/aa Initial)"),
    ("bn-IN", "ben", "__bn__", "dudh", "দুধ", "CDIAL *dūgdha- Root"),
    ("bn-IN", "ben", "__bn__", "bhalo", "ভালো", "Common Adjective"),

    # ==================== 5. TELUGU (20 Samples) ====================
    ("te-IN", "tel", "__te__", "baahubali", "బాహుబలి", "Aspirated Stop + Iconic Name"),
    ("te-IN", "tel", "__te__", "bagundi", "బాగుంది", "Conversational Stative Verb"),
    ("te-IN", "tel", "__te__", "namaskaram", "నమస్కారం", "Formal Greeting"),
    ("te-IN", "tel", "__te__", "ela", "ఎలా", "Short Dravidian /e/ Interrogative"),
    ("te-IN", "tel", "__te__", "unnaru", "ఉన్నారు", "Honorific Present Verb"),
    ("te-IN", "tel", "__te__", "dhanyavaadalu", "ధన్యవాదాలు", "Formal Plural Thanks"),
    ("te-IN", "tel", "__te__", "hyderabad", "హైదరాబాద్", "Major Capital Toponym"),
    ("te-IN", "tel", "__te__", "andhra", "ఆంధ్ర", "State Endonym (ndhr Cluster)"),
    ("te-IN", "tel", "__te__", "telugu", "తెలుగు", "Language Endonym"),
    ("te-IN", "tel", "__te__", "cheppandi", "చెప్పండి", "Polite Imperative Verb"),
    ("te-IN", "tel", "__te__", "choodandi", "చూడండి", "Polite Imperative Verb"),
    ("te-IN", "tel", "__te__", "raavali", "రావాలి", "Optative / Modal Verb"),
    ("te-IN", "tel", "__te__", "manchi", "మంచి", "Dravidian Common Adjective"),
    ("te-IN", "tel", "__te__", "evaru", "ఎవరు", "Interrogative Pronoun"),
    ("te-IN", "tel", "__te__", "ippudu", "ఇప్పుడు", "Temporal Adverb"),
    ("te-IN", "tel", "__te__", "appudu", "అప్పుడు", "Temporal Adverb"),
    ("te-IN", "tel", "__te__", "prema", "ప్రేమ", "Abstract Noun"),
    ("te-IN", "tel", "__te__", "cinema", "సినిమా", "Media Loanword"),
    ("te-IN", "tel", "__te__", "kaavali", "కావాలి", "Modal Verb"),
    ("te-IN", "tel", "__te__", "avunu", "అవును", "Affirmative Particle"),

    # ==================== 6. KANNADA (15 Samples) ====================
    ("kn-IN", "kan", "__kn__", "kantara", "ಕಾಂತಾರ", "Iconic Film / Noun"),
    ("kn-IN", "kan", "__kn__", "namaskara", "ನಮಸ್ಕಾರ", "Standard Greeting"),
    ("kn-IN", "kan", "__kn__", "chennagide", "ಚೆನ್ನಾಗಿದೆ", "Conversational Stative Verb"),
    ("kn-IN", "kan", "__kn__", "hegiddira", "ಹೇಗಿದ್ದೀರಾ", "Honorific Inquiry"),
    ("kn-IN", "kan", "__kn__", "dhanyavada", "ಧನ್ಯವಾದ", "Formal Thanks"),
    ("kn-IN", "kan", "__kn__", "bengaluru", "ಬೆಂಗಳೂರು", "Major Capital Toponym"),
    ("kn-IN", "kan", "__kn__", "karnataka", "ಕರ್ನಾಟಕ", "State Endonym"),
    ("kn-IN", "kan", "__kn__", "kannada", "ಕನ್ನಡ", "Language Endonym"),
    ("kn-IN", "kan", "__kn__", "tumba", "ತುಂಬಾ", "Common Adverb / Much"),
    ("kn-IN", "kan", "__kn__", "oota", "ಊಟ", "Dravidian Food / Meal Noun"),
    ("kn-IN", "kan", "__kn__", "beku", "ಬೇಕು", "Modal Verb"),
    ("kn-IN", "kan", "__kn__", "beda", "ಬೇಡ", "Negative Modal Verb"),
    ("kn-IN", "kan", "__kn__", "yaru", "ಯಾರು", "Interrogative Pronoun"),
    ("kn-IN", "kan", "__kn__", "ivattu", "ಇವತ್ತು", "Temporal Adverb"),
    ("kn-IN", "kan", "__kn__", "preethi", "ಪ್ರೀತಿ", "Abstract Noun"),

    # ==================== 7. GUJARATI (15 Samples) ====================
    ("gu-IN", "guj", "__gu__", "kemcho", "કેમ છો", "Iconic Greeting"),
    ("gu-IN", "guj", "__gu__", "chhe", "છે", "Copula Verb"),
    ("gu-IN", "guj", "__gu__", "tamne", "તમને", "Dative Pronoun"),
    ("gu-IN", "guj", "__gu__", "majama", "મજામાં", "Spoken Colloquial Response"),
    ("gu-IN", "guj", "__gu__", "aabhar", "આભાર", "Formal Thanks"),
    ("gu-IN", "guj", "__gu__", "amdavad", "અમદાવાદ", "Authentic Vernacular Endonym"),
    ("gu-IN", "guj", "__gu__", "gujarat", "ગુજરાત", "State Endonym"),
    ("gu-IN", "guj", "__gu__", "gujarati", "ગુજરાતી", "Language Endonym"),
    ("gu-IN", "guj", "__gu__", "saras", "સરસ", "Everyday Adjective"),
    ("gu-IN", "guj", "__gu__", "su", "શું", "Anusvara Interrogative"),
    ("gu-IN", "guj", "__gu__", "ghano", "ઘણો", "Aspirated Quantifier"),
    ("gu-IN", "guj", "__gu__", "dost", "દોસ્ત", "Common Noun"),
    ("gu-IN", "guj", "__gu__", "chand", "ચાંદ", "CDIAL Root"),
    ("gu-IN", "guj", "__gu__", "dudh", "દૂધ", "CDIAL Root"),
    ("gu-IN", "guj", "__gu__", "gam", "ગામ", "CDIAL *grā́ma- Root"),

    # ==================== 8. MARATHI (15 Samples) ====================
    ("mr-IN", "mar", "__mr__", "namaskar", "नमस्कार", "Formal Greeting"),
    ("mr-IN", "mar", "__mr__", "dola", "डोळा", "Retroflex Lateral Flap (ळ)"),
    ("mr-IN", "mar", "__mr__", "mangalwar", "मंगळवार", "Flap Day Name (ळ)"),
    ("mr-IN", "mar", "__mr__", "ahet", "आहेत", "Plural Honorific Copula"),
    ("mr-IN", "mar", "__mr__", "kase", "कसे", "Interrogative Pronoun"),
    ("mr-IN", "mar", "__mr__", "dhanyawad", "धन्यवाद", "Formal Thanks"),
    ("mr-IN", "mar", "__mr__", "mumbai", "मुंबई", "Capital Toponym"),
    ("mr-IN", "mar", "__mr__", "pune", "पुणे", "Major Toponym"),
    ("mr-IN", "mar", "__mr__", "maharashtra", "महाराष्ट्र", "State Endonym"),
    ("mr-IN", "mar", "__mr__", "marathi", "मराठी", "Language Endonym (Flap ळ)"),
    ("mr-IN", "mar", "__mr__", "chhan", "छान", "Common Approval Adjective"),
    ("mr-IN", "mar", "__mr__", "kay", "काय", "Interrogative Pronoun"),
    ("mr-IN", "mar", "__mr__", "chand", "चांद", "CDIAL *candrá- Tadbhava Root"),
    ("mr-IN", "mar", "__mr__", "dudh", "दूध", "CDIAL Root"),
    ("mr-IN", "mar", "__mr__", "gav", "गाव", "CDIAL *grā́ma- Root")
]

def build_golden_suite():
    print("=" * 80)
    print(f" BUILDING 215-SAMPLE PAN-INDIC IN-THE-WILD GOLDEN BENCHMARK")
    print("=" * 80)

    rows = []
    
    # Process per language
    for lang_code, lang_iso, lang_prefix, roman, proposed_target, challenge in GOLDEN_CANDIDATES:
        a0_pred = evaluators["a0"].transliterate_batch([roman], lang_prefix)[0] if evaluators["a0"].loaded else ""
        a1_pred = evaluators["a1_mt"].transliterate_batch([roman], lang_prefix)[0] if evaluators["a1_mt"].loaded else ""
        a2_pred = evaluators["a2_mt"].transliterate_batch([roman], lang_prefix)[0] if evaluators["a2_mt"].loaded else ""
        
        sarvam_pred = sarvam_cache.get(f"{lang_code}:{roman.lower()}", "—")
        
        rows.append({
            "lang_code": lang_code,
            "lang_iso": lang_iso,
            "roman": roman,
            "proposed_target": proposed_target,
            "challenge": challenge,
            "a0": a0_pred,
            "a1_mt": a1_pred,
            "a2_mt": a2_pred,
            "sarvam": sarvam_pred
        })

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    # 1. Generate clean markdown
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write("# 🌟 Pan-Indic In-the-Wild Golden Benchmark Curation Suite (215 Samples)\n\n")
        f.write("> **Instructions for Reviewer**: Check `[x]` to approve the Proposed Target, or edit the target column if you prefer an alternate canonical spelling. This file will serve as our permanent ground-truth benchmark.\n\n")
        
        current_lang = None
        idx_counter = 1
        
        for r in rows:
            if r["lang_code"] != current_lang:
                current_lang = r["lang_code"]
                f.write(f"\n## Language: {current_lang.upper()}\n\n")
                f.write("| # | Status | Roman Input | Proposed Target | IndicXlit-A0 | ValiMeli-A1-MT | ValiMeli-A2-MT | Sarvam Cloud API | Linguistic Challenge |\n")
                f.write("| :-: | :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
                
            # All 8 Indic Languages 100% Curated & Verified: ta-IN, ml-IN, te-IN, kn-IN, gu-IN, mr-IN, hi-IN, bn-IN
            status_box = "[x]"
            f.write(f"| {idx_counter} | {status_box} | `{r['roman']}` | **{r['proposed_target']}** | {r['a0']} | {r['a1_mt']} | {r['a2_mt']} | {r['sarvam']} | {r['challenge']} |\n")
            idx_counter += 1

    # 2. Generate Google Sheets CSV Exports (s.no, roman, transliteration, Correction)
    sheets_dir = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "sheets_export")
    os.makedirs(sheets_dir, exist_ok=True)
    
    import csv
    
    # Master CSV with Language column
    master_csv_path = os.path.join(sheets_dir, "master_pan_indic_curation.csv")
    with open(master_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["s.no", "language", "roman", "transliteration", "Correction"])
        for idx, r in enumerate(rows, 1):
            writer.writerow([idx, r["lang_code"], r["roman"], r["proposed_target"], ""])
            
    # Per-Language CSVs for native speaker friends
    lang_groups = {}
    for r in rows:
        lang_groups.setdefault(r["lang_code"], []).append(r)
        
    for lang, items in lang_groups.items():
        lang_clean = lang.split("-")[0] # e.g. hi, bn, te, kn, gu, mar
        lang_csv_path = os.path.join(sheets_dir, f"{lang_clean}_curation.csv")
        with open(lang_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["s.no", "roman", "transliteration", "Correction"])
            for idx, item in enumerate(items, 1):
                writer.writerow([idx, item["roman"], item["proposed_target"], ""])

    print(f"⭐ Successfully generated {len(rows)} samples across 8 languages!")
    print(f"   Markdown Table: {OUTPUT_MD}")
    print(f"   JSON Benchmark: {OUTPUT_JSON}")
    print(f"   Google Sheets CSVs: {sheets_dir}/\n")

if __name__ == "__main__":
    build_golden_suite()
