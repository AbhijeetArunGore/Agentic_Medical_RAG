"""Multilingual UI framing, disclaimers, and lightweight language detection (EN / HI / MR).

Note on retrieval scope: UI strings, clinical disclaimers, abstention advisories, and
emergency escalation messages are localized in English (en), Hindi (hi), and Marathi (mr).
Underlying dense retrieval currently uses English-dominant `all-MiniLM-L6-v2` embeddings;
cross-lingual retrieval accuracy for non-English queries is a documented limitation.
"""

from __future__ import annotations

import re
from typing import Dict, Literal

SupportedLanguage = Literal["en", "hi", "mr"]

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "mr": "मराठी (Marathi)",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
# Distinctive Marathi markers (ळ / ऱ्य / आहे / नाही / मला / सांगा)
_MARATHI_MARKERS = ("ळ", "आहे", "नाही", "मला", "सांगा", "औषध", "उपचार", "कृपया", "माहिती")

LOCALIZED_TEXT: Dict[str, Dict[str, str]] = {
    "disclaimer": {
        "en": (
            "Educational research prototype only — NOT a clinically validated medical device, "
            "diagnosis, or prescription. Consult a licensed healthcare professional for medical care."
        ),
        "hi": (
            "केवल शैक्षिक और अनुसंधान प्रोटोटाइप — यह चिकित्सकीय रूप से प्रमाणित चिकित्सा उपकरण, "
            "निदान या नुस्खा नहीं है। चिकित्सा देखभाल के लिए पंजीकृत चिकित्सक से परामर्श लें।"
        ),
        "mr": (
            "केवळ शैक्षणिक आणि संशोधन प्रोटोटाइप — हे वैद्यकीयदृष्ट्या प्रमाणित उपकरण, निदान किंवा "
            "औषधोपचार नाही. वैद्यकीय सल्ल्यासाठी नोंदणीकृत डॉक्टरांचा सल्ला घ्या."
        ),
    },
    "abstention_title": {
        "en": "Insufficient Verified Evidence — Safely Abstained",
        "hi": "पर्याप्त प्रमाणित साक्ष्य उपलब्ध नहीं — सुरक्षित रूप से उत्तर रोका गया",
        "mr": "पुरेसे प्रमाणित पुरावे उपलब्ध नाहीत — सुरक्षिततेसाठी उत्तर थांबवले",
    },
    "emergency_notice": {
        "en": (
            "EMERGENCY NOTICE: Your message mentions symptoms or risks that may require urgent "
            "medical evaluation. Please contact local emergency services or a qualified clinician immediately."
        ),
        "hi": (
            "आपातकालीन सूचना: आपके संदेश में ऐसे लक्षण या जोखिम हैं जिनके लिए तत्काल चिकित्सा जांच "
            "की आवश्यकता हो सकती है। कृपया तुरंत स्थानीय आपातकालीन सेवाओं या चिकित्सक से संपर्क करें।"
        ),
        "mr": (
            "तातडीची सूचना: तुमच्या संदेशात तातडीच्या वैद्यकीय तपासणीची गरज असलेली लक्षणे किंवा धोके "
            "आहेत. कृपया ताबडतोब स्थानिक आपत्कालीन सेवा किंवा डॉक्टरांशी संपर्क साधा."
        ),
    },
    "cross_lingual_note": {
        "en": "",
        "hi": (
            "नोट: वर्तमान खोज मॉडल मुख्यतः अंग्रेज़ी दिशानिर्देशों के लिए प्रशिक्षित है। सर्वोत्तम सटीकता "
            "के लिए अंग्रेज़ी चिकित्सा शब्दावली जोड़ें।"
        ),
        "mr": (
            "टीप: सध्याचे शोध मॉडेल प्रामुख्याने इंग्रजी मार्गदर्शक तत्त्वांसाठी प्रशिक्षित आहे. अधिक "
            "अचूकतेसाठी इंग्रजी वैद्यकीय शब्द जोडा."
        ),
    },
    "empty_evidence": {
        "en": "No uploaded or indexed guideline passages met the confidence threshold for this question.",
        "hi": "इस प्रश्न के लिए कोई भी अनुक्रमित दिशानिर्देश विश्वास सीमा को पूरा नहीं करता।",
        "mr": "या प्रश्नासाठी कोणताही अनुक्रमित मार्गदर्शक संदर्भ विश्वास मर्यादेपर्यंत पोहोचला नाही.",
    },
}


def detect_language(text: str, preferred: str = "en") -> SupportedLanguage:
    """Detects en / hi / mr from Devanagari script markers, falling back to preferred."""
    if preferred in ("hi", "mr"):
        return preferred
    if _DEVANAGARI_RE.search(text or ""):
        if any(marker in text for marker in _MARATHI_MARKERS):
            return "mr"
        return "hi"
    return "en"


def get_localized(key: str, lang: str = "en") -> str:
    """Fetches a localized UI or safety string with English fallback."""
    bucket = LOCALIZED_TEXT.get(key, {})
    return bucket.get(lang) or bucket.get("en", "")
