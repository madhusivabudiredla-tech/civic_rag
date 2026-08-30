import re
import sys
from pathlib import Path
from typing import Tuple, Dict, Any

# Ensure project root is in sys.path
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import SUPPORTED_LANGUAGES

# Unicode block ranges for major Indian scripts
SCRIPT_PATTERNS = {
    "hi": re.compile(r'[\u0900-\u097F]'),  # Devanagari (Hindi, Marathi, Nepali)
    "mr": re.compile(r'[\u0900-\u097F]'),  # Devanagari (Marathi)
    "te": re.compile(r'[\u0C00-\u0C7F]'),  # Telugu
    "ta": re.compile(r'[\u0B80-\u0BFF]'),  # Tamil
    "bn": re.compile(r'[\u0980-\u09FF]'),  # Bengali
    "gu": re.compile(r'[\u0A80-\u0AFF]'),  # Gujarati
    "kn": re.compile(r'[\u0C80-\u0CFF]'),  # Kannada
}

# Romanized keyword sets for transliterated queries
ROMANIZED_LANG_KEYWORDS = {
    "te": [
        "telugu", "cheppu", "cheppandi", "gurinchi", "dabbu", "dabbulu", "raithu", "rythu", "raithula",
        "pathakam", "pathakalu", "arhatalu", "arhata", "darakhasthu", "dharakhasthu", "pettukovali",
        "entha", "ela", "eppudu", "vasthundi", "vasthundhi", "ivvandi", "aduguthunna", "aduguthunte",
        "chesukovali", "kaavali", "kavali", "sahayam", "sahayamu", "runam", "pension", "card", "yojana"
    ],
    "hi": [
        "hindi", "batao", "bataiye", "kisan", "yojana", "kitna", "kitni", "paisa", "paise", "milega",
        "milegi", "kaise", "kare", "karen", "aavedan", "patrata", "patra", "labh", "jankari", "chahiye"
    ],
    "ta": [
        "tamil", "solunga", "solleengo", "eppadi", "thittam", "vivasaayi", "panam", "kidaikkum",
        "thuguthi", "vinnappam", "vinnappikka", "kadan"
    ],
    "kn": [
        "kannada", "heli", "helri", "yojana", "raitha", "hana", "hege", "arhate", "arharu"
    ]
}

# Domain keyword translations for cross-lingual query mapping
CROSS_LINGUAL_TERMS = {
    # Hindi
    "पीएम किसान": "PM Kisan farmer annual benefit 6000",
    "किसान": "farmer PM Kisan agriculture",
    "राशि": "amount financial benefit installment",
    "किस्त": "installment 2000 rupees",
    "पात्रता": "eligibility criteria requirements",
    "आयुष्मान": "Ayushman Bharat PMJAY 5 lakh health insurance",
    "अस्पताल": "hospital cashless cover 500000",
    "योजना": "scheme government initiative",
    "आवेदन": "apply registration process official portal",
    "दस्तावेज़": "documents required aadhaar bank account",
    "मुद्रा": "Mudra loan Shishu Kishore Tarun",
    "पेंशन": "pension Atal Pension Yojana APY 1000 5000",
    "उज्ज्वला": "Ujjwala LPG subsidy free gas connection",
    "छात्रवृत्ति": "scholarship post matric pre matric NSP",
    "आवास": "PM Awas Yojana housing PMAY subsidy",
    "सुकन्या": "Sukanya Samriddhi SSY girl child interest",
    "ब्याज": "interest rate subsidy",
    "हेल्पलाइन": "helpline toll free complaint customer care",

    # Telugu
    "రైతు": "farmer PM Kisan 6000 annual installment",
    "పథకం": "scheme public welfare initiative",
    "డబ్బులు": "amount financial benefit installment",
    "అర్హత": "eligibility criteria conditions",
    "దరఖాస్తు": "apply application registration steps portal",
    "ఆయుష్మాన్": "Ayushman Bharat PMJAY 5 lakh health insurance",
    "రుణం": "loan Mudra Shishu Kishore Tarun",
    "పెన్షన్": "pension Atal Pension Yojana APY",
    "ఆవాస్": "PM Awas housing scheme subsidy",
    "ఉజ్వల": "PM Ujjwala LPG subsidy",
    "సుకన్య": "Sukanya Samriddhi girl child",

    # Romanized Telugu / Hindi terms
    "pm kisan": "PM Kisan 6000 rupees 3 installments farmer landholding eKYC",
    "ayushman": "Ayushman Bharat 5 lakh hospital cashless family health",
    "mudra": "Mudra loan Shishu 50k Kishore 5L Tarun 10L",
    "awas": "PM Awas housing scheme 1.2 lakh subsidy",
    "ujjwala": "PM Ujjwala LPG gas connection subsidy",
    "sukanya": "Sukanya Samriddhi girl child deposit interest",
    "apy": "Atal Pension Yojana 1000 to 5000 monthly pension"
}

class MultilingualProcessor:
    """
    Multilingual processor supporting automatic language detection,
    cross-lingual query optimization, and localized system instructions.
    """
    def __init__(self):
        self.languages = SUPPORTED_LANGUAGES

    def detect_language(self, text: str) -> str:
        """
        Detects language of input text based on script analysis and Romanized cues.
        Returns ISO code ('en', 'hi', 'te', 'ta', 'bn', 'mr', 'gu', 'kn').
        """
        if not text or not text.strip():
            return "en"

        text_lower = text.lower()

        # 1. Check native Indian scripts first (highest confidence)
        for lang_code, pattern in SCRIPT_PATTERNS.items():
            if pattern.search(text):
                return lang_code

        # 2. Check Romanized keywords (e.g. "telugu lo cheppu", "kisan yojana kitna paisa")
        words = set(re.findall(r'[a-z]+', text_lower))
        for lang_code, kw_list in ROMANIZED_LANG_KEYWORDS.items():
            matched = sum(1 for kw in kw_list if kw in words)
            if matched >= 1:
                return lang_code

        return "en"

    def prepare_multilingual_search_query(self, query: str, detected_lang: str) -> str:
        """
        Enriches non-English queries with canonical English domain keywords
        to maximize vector retrieval recall on the knowledge base.
        """
        enriched_query = query
        query_lower = query.lower()

        for regional_term, english_equiv in CROSS_LINGUAL_TERMS.items():
            if regional_term.lower() in query_lower:
                enriched_query += f" {english_equiv}"

        return enriched_query

    def get_language_system_prompt(self, target_lang_code: str) -> str:
        """
        Returns targeted prompt directive instructing LLM to respond in the target language.
        """
        lang_info = self.languages.get(target_lang_code, self.languages["en"])
        lang_name = lang_info["name"]
        native_name = lang_info["native"]

        if target_lang_code == "en":
            return "Respond clearly, professionally, and concisely in English with structured bullet points."

        if target_lang_code == "te":
            return (
                "🚨 MANDATORY LANGUAGE INSTRUCTION: TELUGU (తెలుగు) 🚨\n"
                "The user asked in Telugu. You MUST write your ENTIRE final response strictly in "
                "NATURAL TELUGU (తెలుగు లిపి).\n"
                "- Translate all explanations, eligibility conditions, financial amounts, and application steps into Telugu.\n"
                "- Use clear headings in Telugu (e.g., **పథకం వివరాలు / ప్రయోజనం**, **అర్హత నిబంధనలు**, **దరఖాస్తు విధానం**, **హెల్ప్‌లైన్ నంబర్**).\n"
                "- Official scheme names (e.g. PM-KISAN, Ayushman Bharat) can remain in English/Telugu, but ALL sentences and explanations MUST be in Telugu.\n"
                "- Do NOT answer in English."
            )

        if target_lang_code == "hi":
            return (
                "🚨 MANDATORY LANGUAGE INSTRUCTION: HINDI (हिन्दी) 🚨\n"
                "The user asked in Hindi. You MUST write your ENTIRE final response strictly in "
                "NATURAL HINDI (देवनागरी लिपि).\n"
                "- Translate all explanations, eligibility conditions, financial amounts, and application steps into Hindi.\n"
                "- Use clear headings in Hindi (e.g., **योजना का संक्षिप्त विवरण**, **पात्रता एवं शर्तें**, **आवेदन प्रक्रिया**, **हेल्पलाइन नंबर**).\n"
                "- Do NOT answer in English."
            )

        return (
            f"🚨 MANDATORY LANGUAGE INSTRUCTION: {lang_name.upper()} ({native_name}) 🚨\n"
            f"You MUST write your ENTIRE final response in {lang_name} ({native_name} script).\n"
            f"- Translate all explanations, eligibility criteria, benefits, and steps naturally into {lang_name}.\n"
            f"- Keep official scheme names recognizable.\n"
            f"- Do NOT output your main explanations in English."
        )


# Singleton helper
_global_processor = None

def get_multilingual_processor() -> MultilingualProcessor:
    global _global_processor
    if _global_processor is None:
        _global_processor = MultilingualProcessor()
    return _global_processor

if __name__ == "__main__":
    mp = get_multilingual_processor()
    samples = [
        "What is the eligibility for PM-Kisan?",
        "पीएम किसान योजना के तहत कितनी राशि मिलती है?",
        "రైతులకు పిఎం కిసాన్ ద్వారా ఎంత డబ్బు వస్తుంది?",
        "ஆயுஷ்மான் பாரத் திட்டத்தின் தகுதி என்ன?"
    ]
    for s in samples:
        lang = mp.detect_language(s)
        enriched = mp.prepare_multilingual_search_query(s, lang)
        print(f"Sample: '{s}' -> Lang: {lang} | Enriched: '{enriched}'")
