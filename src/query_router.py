import os
import re
from typing import Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

INTENT_POLICY_QUERY = "POLICY_QUERY"
INTENT_ELIGIBILITY_CHECK = "ELIGIBILITY_CHECK"
INTENT_APPLICATION_PROCESS = "APPLICATION_PROCESS"
INTENT_GRIEVANCE_REDRESSAL = "GRIEVANCE_REDRESSAL"
INTENT_OUT_OF_SCOPE = "OUT_OF_SCOPE"

# Training dataset for ML intent classification
TRAINING_DATA = [
    # Policy Query
    ("what is the financial benefit of pm kisan", INTENT_POLICY_QUERY),
    ("how much money is given under ayushman bharat", INTENT_POLICY_QUERY),
    ("tell me about sukanya samriddhi yojana interest rate", INTENT_POLICY_QUERY),
    ("what are the tiers of mudra loans", INTENT_POLICY_QUERY),
    ("explain atal pension yojana monthly pension", INTENT_POLICY_QUERY),
    ("what is the subsidy provided in pm ujjwala yojana", INTENT_POLICY_QUERY),
    ("how much scholarship is given under post matric scheme", INTENT_POLICY_QUERY),
    ("what is the maximum loan under mudra tarun plus", INTENT_POLICY_QUERY),
    ("details of pm awas yojana gramin assistance", INTENT_POLICY_QUERY),
    ("what is the carpet area under pmay-g", INTENT_POLICY_QUERY),
    ("what is the coverage limit of ayushman bharat per family", INTENT_POLICY_QUERY),
    ("what is the age of maturity for ssy account", INTENT_POLICY_QUERY),
    ("which ministry runs pm kisan scheme", INTENT_POLICY_QUERY),
    ("what is shishu kishore and tarun loan", INTENT_POLICY_QUERY),
    ("tell me the details of ayushman vay vandana card", INTENT_POLICY_QUERY),

    # Eligibility Check
    ("am i eligible for pm kisan if i pay income tax", INTENT_ELIGIBILITY_CHECK),
    ("can a government employee apply for pm awas yojana", INTENT_ELIGIBILITY_CHECK),
    ("who is eligible for ayushman bharat golden card", INTENT_ELIGIBILITY_CHECK),
    ("can i open sukanya samriddhi account for my 12 year old daughter", INTENT_ELIGIBILITY_CHECK),
    ("what is the age limit to join atal pension yojana", INTENT_ELIGIBILITY_CHECK),
    ("can a doctor or lawyer get pm kisan benefit", INTENT_ELIGIBILITY_CHECK),
    ("is there any income limit for post matric scholarship", INTENT_ELIGIBILITY_CHECK),
    ("can migrant workers apply for ujjwala 2.0 connection", INTENT_ELIGIBILITY_CHECK),
    ("are senior citizens above 70 eligible for ayushman bharat", INTENT_ELIGIBILITY_CHECK),
    ("eligibility criteria for mudra business loan without collateral", INTENT_ELIGIBILITY_CHECK),
    ("can men apply for pm ujjwala yojana gas connection", INTENT_ELIGIBILITY_CHECK),
    ("who is excluded from pm kisan samvida", INTENT_ELIGIBILITY_CHECK),
    ("am i eligible if my annual income is 2 lakh rupees", INTENT_ELIGIBILITY_CHECK),
    ("is land ownership mandatory for pm kisan", INTENT_ELIGIBILITY_CHECK),

    # Application Process
    ("how to apply for pm kisan online registration", INTENT_APPLICATION_PROCESS),
    ("what documents are required for mudra loan application", INTENT_APPLICATION_PROCESS),
    ("steps to download ayushman card from beneficiary portal", INTENT_APPLICATION_PROCESS),
    ("where to open sukanya samriddhi account post office or bank", INTENT_APPLICATION_PROCESS),
    ("how to register on national scholarship portal nsp", INTENT_APPLICATION_PROCESS),
    ("what is the official website to apply for ujjwala yojana", INTENT_APPLICATION_PROCESS),
    ("how to do ekyc for pm kisan using mobile app", INTENT_APPLICATION_PROCESS),
    ("documents needed for pm awas yojana gramin selection", INTENT_APPLICATION_PROCESS),
    ("how to enroll for atal pension auto debit in sbi bank", INTENT_APPLICATION_PROCESS),
    ("what is otr id in scholarships portal", INTENT_APPLICATION_PROCESS),
    ("where to submit application for ujjwala gas stove", INTENT_APPLICATION_PROCESS),
    ("process to apply for kishore loan at bank branch", INTENT_APPLICATION_PROCESS),

    # Grievance Redressal
    ("my pm kisan installment is not credited whom to call", INTENT_GRIEVANCE_REDRESSAL),
    ("what is the toll free helpline number for ayushman bharat", INTENT_GRIEVANCE_REDRESSAL),
    ("hospital refusing ayushman card where to complain", INTENT_GRIEVANCE_REDRESSAL),
    ("customer care number for pfrda atal pension yojana", INTENT_GRIEVANCE_REDRESSAL),
    ("emergency helpline number for lpg cylinder leakage", INTENT_GRIEVANCE_REDRESSAL),
    ("pm kisan helpdesk email address for rejected applications", INTENT_GRIEVANCE_REDRESSAL),
    ("how to lodge a complaint about scholarship delay", INTENT_GRIEVANCE_REDRESSAL),
    ("nsp scholarship grievance portal contact number", INTENT_GRIEVANCE_REDRESSAL),
    ("pmay-g toll free contact number for pending payment", INTENT_GRIEVANCE_REDRESSAL),

    # Out of Scope / Chitchat
    ("what is the capital of australia", INTENT_OUT_OF_SCOPE),
    ("write a python code to reverse a binary tree", INTENT_OUT_OF_SCOPE),
    ("who won the cricket world cup in 2011", INTENT_OUT_OF_SCOPE),
    ("tell me a funny joke about programmers", INTENT_OUT_OF_SCOPE),
    ("how to bake chocolate chip cookies at home", INTENT_OUT_OF_SCOPE),
    ("what is the distance from earth to moon in miles", INTENT_OUT_OF_SCOPE),
    ("recommend some good action movies on netflix", INTENT_OUT_OF_SCOPE),
    ("write an essay on artificial intelligence and quantum computing", INTENT_OUT_OF_SCOPE),
    ("who is the president of the united states", INTENT_OUT_OF_SCOPE),
    ("what is 25 multiplied by 40", INTENT_OUT_OF_SCOPE),
    ("how to lose weight in 10 days", INTENT_OUT_OF_SCOPE),
    ("hi hello how are you doing", INTENT_OUT_OF_SCOPE),
]

class QueryIntentRouter:
    """
    Lightweight ML Intent Classifier powered by Scikit-Learn TF-IDF + Logistic Regression.
    Categorizes incoming queries before invoking RAG LLM to prevent wasteful API consumption.
    """
    def __init__(self):
        self.model = None
        self._train_classifier()

    def _train_classifier(self):
        texts, labels = zip(*TRAINING_DATA)
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ('clf', LogisticRegression(C=5.0, max_iter=200, random_state=42))
        ])
        self.pipeline.fit(texts, labels)

    def classify_query(self, query: str) -> Dict[str, Any]:
        """
        Classifies a user query into civic intents or out-of-scope.
        Returns intent label, confidence score, and routing guidance.
        """
        query_clean = query.strip().lower()
        if not query_clean:
            return {
                "intent": INTENT_OUT_OF_SCOPE,
                "confidence": 1.0,
                "is_civic_related": False,
                "reason": "Empty query"
            }

        # Fast Keyword Heuristics for scheme names & welfare keywords across Indian languages
        civic_keywords = [
            # English / Romanized
            "kisan", "pm-kisan", "pmkisan", "ayushman", "pmjay", "pm-jay", "awas", "pmay", "pmay-g",
            "sukanya", "ssy", "mudra", "pmmy", "atal", "apy", "pension",
            "ujjwala", "pmuy", "scholarship", "post-matric", "welfare", "scheme",
            "yojana", "subsidy", "ekyc", "aadhaar", "ration card", "secc", "gramin",
            "raithu", "rythu", "pathakam", "pathakalu", "dabbu", "dabbulu", "arhatalu", "arhata",
            "darakhasthu", "dharakhasthu", "sahayam", "runam", "cheppu", "gurinchi",
            "batao", "paisa", "paise", "milega", "patrata", "aavedan",

            # Telugu Script
            "కిసాన్", "పిఎం కిసాన్", "రైతు", "రైతులు", "పథకం", "పథకాలు", "ఆయుష్మాన్", "ఆయుష్మాన్ భారత్",
            "ముద్రా", "ముద్ర", "పెన్షన్", "ఆవాస్", "ఉజ్వల", "ఉజ్జ్వల", "సుకన్య", "సుకన్య సమృద్ధి",
            "స్కాలర్‌షిప్", "దరఖాస్తు", "అర్హత", "అర్హతలు", "డబ్బులు", "సహాయం", "రుణం", "కార్డు",

            # Hindi Script
            "किसान", "पीएम किसान", "योजना", "आयुष्मान", "आयुष्मान भारत", "मुद्रा", "पेंशन", "अटल पेंशन",
            "आवास", "उज्ज्वला", "सुकन्या", "छात्रवृत्ति", "पात्रता", "आवेदन", "सब्सिडी", "हेल्पलाइन",

            # Tamil & Kannada Script
            "கிசான்", "விவசாயி", "திட்டம்", "ஆயுஷ்மான்", "முத்ரா", "கடன்",
            "ಕಿಸಾನ್", "ರೈತ", "ಯೋಜನೆ", "ಆಯುಷ್ಮಾನ್", "ಮುದ್ರಾ", "ಪಿಂಚಣಿ"
        ]
        has_civic_keyword = any(kw in query_clean for kw in civic_keywords)

        # Check for Indian scripts in general
        has_indian_script = bool(re.search(r'[\u0900-\u0D7F]', query))

        # ML Prediction
        try:
            probabilities = self.pipeline.predict_proba([query_clean])[0]
            classes = self.pipeline.classes_
            max_idx = probabilities.argmax()
            predicted_intent = classes[max_idx]
            confidence = float(probabilities[max_idx])
        except Exception:
            predicted_intent = INTENT_POLICY_QUERY if (has_civic_keyword or has_indian_script) else INTENT_OUT_OF_SCOPE
            confidence = 0.85

        # Heuristic calibration: If user mentions a scheme keyword or writes in regional script
        if (has_civic_keyword or has_indian_script) and predicted_intent == INTENT_OUT_OF_SCOPE:
            if any(w in query_clean for w in ["eligible", "apply", "qualify", "age", "income", "అర్హత", "पात्रता"]):
                predicted_intent = INTENT_ELIGIBILITY_CHECK
            elif any(w in query_clean for w in ["how to", "process", "portal", "website", "document", "form", "దరఖాస్తు", "आवेदन"]):
                predicted_intent = INTENT_APPLICATION_PROCESS
            elif any(w in query_clean for w in ["complaint", "helpline", "toll free", "number", "హెల్ప్‌లైన్", "हेल्पलाइन"]):
                predicted_intent = INTENT_GRIEVANCE_REDRESSAL
            else:
                predicted_intent = INTENT_POLICY_QUERY
            confidence = 0.92


        is_civic = predicted_intent != INTENT_OUT_OF_SCOPE

        return {
            "intent": predicted_intent,
            "confidence": round(confidence, 3),
            "is_civic_related": is_civic,
            "has_scheme_keywords": has_civic_keyword,
            "suggested_action": "RAG_RETRIEVE" if is_civic else "FAST_OUT_OF_SCOPE_RESPONSE"
        }

# Singleton instance
_global_router = None

def get_query_router() -> QueryIntentRouter:
    global _global_router
    if _global_router is None:
        _global_router = QueryIntentRouter()
    return _global_router

if __name__ == "__main__":
    router = get_query_router()
    test_queries = [
        "How much money do farmers get in PM-Kisan?",
        "Am I eligible for Ayushman Bharat if my salary is 30,000 per month?",
        "What is the capital of Japan?",
        "Helpline number for Ujjwala gas cylinder complaint",
        "How to apply for Sukanya Samriddhi account?"
    ]
    for q in test_queries:
        res = router.classify_query(q)
        print(f"Query: '{q}' -> Intent: {res['intent']} (Conf: {res['confidence']}) Civic: {res['is_civic_related']}")
