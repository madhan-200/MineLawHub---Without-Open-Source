"""Source-bound research cards and translated summaries. No free generation."""

from .library import DATA, LAWS

LANGS = ("en", "ta", "hi", "ta-Latn")
GUIDES, NOTES = {}, {}
for line in (DATA / "guides.txt").read_text(encoding="utf-8").splitlines():
    if not line or line.startswith("#"):
        continue
    key, *values = line.split("|")
    if key != "+":
        keys = key.lstrip("+").split()
    for k in keys:
        (NOTES if key.startswith("+") else GUIDES)[k] = dict(
            zip(LANGS, values, strict=True)
        )

MESSAGES = {
    "current_law": (
        "I can’t verify the latest law or circular from this collection. Check the official register and Gazette.",
        "சமீபத்திய சட்டம் அல்லது சுற்றறிக்கையை இங்கே உறுதிப்படுத்த முடியாது. அதிகாரப்பூர்வ தளங்களைப் பார்க்கவும்.",
        "नवीनतम कानून या परिपत्र की पुष्टि यहाँ नहीं हो सकती। आधिकारिक स्रोत देखें।",
        "Latest law alladhu circular-ai inga verify panna mudiyala. Official sources paarunga.",
    ),
    "clarify": (
        "Which document do you mean? Choose one to see the text.",
        "எந்த ஆவணம்? ஒன்றைத் தேர்ந்தெடுக்கவும்.",
        "किस दस्तावेज़ का संदर्भ है? एक चुनें।",
        "Endha document? Ondrai select pannunga.",
    ),
    "missing": (
        "I couldn’t find a reliable match. Try the document name and provision number or change the filter.",
        "சரியான பிரிவு கிடைக்கவில்லை. ஆவணத்தின் பெயர் மற்றும் பிரிவு எண்ணைக் குறிப்பிடவும்.",
        "सही मिलान नहीं मिला। दस्तावेज़ का नाम और धारा या नियम संख्या दें।",
        "Sariyaana match kidaikkala. Document name, section number kudunga.",
    ),
    "excerpt": (
        "Relevant extract. Open the provision for all conditions.",
        "தொடர்புடைய ஆங்கில மூல உரை. அனைத்து நிபந்தனைகளுக்கும் முழுப் பிரிவைப் பார்க்கவும்.",
        "संबंधित मूल अंग्रेज़ी अंश। सभी शर्तों के लिए पूरा प्रावधान खोलें।",
        "Original English extract keezhe. Ella conditions-kum full provision-ai paarunga.",
    ),
    "stale": (
        "Historical edition only. Do not use it to determine present obligations.",
        "இது பழைய பதிப்பு. இன்றைய கடமைகளை முடிவு செய்ய இதைப் பயன்படுத்த வேண்டாம்.",
        "यह पुराना संस्करण है। इससे मौजूदा दायित्व तय न करें।",
        "Idhu pazhaiya edition. Ippodhaiya requirements-ku use panna vendaam.",
    ),
    "dated": (
        "Research snapshot. Verify applicability and later notifications before relying on it.",
        "ஆய்வுக்கான பதிப்பு. பொருந்தும் விதிகள் மற்றும் புதிய அறிவிப்புகளைச் சரிபார்க்கவும்.",
        "अध्ययन के लिए। लागू प्रावधान और बाद की अधिसूचनाएँ जाँचें।",
        "Research edition. Applicable rules-um recent notifications-um check pannunga.",
    ),
}


def speak(key, lang):
    return MESSAGES[key][LANGS.index(lang)]


def empty(intent, lang, message=None, choices=None):
    return {
        "answer": message or speak(intent if intent in MESSAGES else "missing", lang),
        "language": lang,
        "intent": intent,
        "choices": choices or [],
        "citations": [],
        "used_chunks": [],
        "cards": [],
    }


def compose(matches, lang, comparison=False, dated=False):
    cards, citations, lines = [], [], []
    for i, m in enumerate(matches):
        meta = m["metadata"]
        law = LAWS[meta["law_id"]]
        citations.append(dict(type="document", source=law["file"], **meta))
        if i and not comparison:
            continue
        k = meta["law_id"] + ":" + meta["number"]
        info = GUIDES.get(k, {}).get(lang, "")
        note = NOTES.get(k, {}).get(lang, "")
        title = law["short"] + " · " + meta["section"]
        warning = speak(
            "stale" if law["status"] in ("Repealed", "Superseded") else "dated", lang
        )
        card = {
            "title": title,
            "summary": info,
            "qualification": note,
            "warning": warning,
            "quote": m["text"],
            "citation": i,
            "lead": speak("excerpt", lang),
            "dated": dated,
        }
        cards.append(card)
        lines.extend(
            [
                title,
                law["status"] + " · " + warning,
                info,
                note,
                m["text"],
                f"{law['name']} · {meta['section']} · PDF p. {meta['page']}",
                law["source"]
                + (
                    f"#page={meta['page']}"
                    if law["source_kind"] == "Official PDF"
                    else ""
                ),
            ]
        )
    return {
        "answer": "\n\n".join(filter(None, lines)),
        "language": lang,
        "intent": "static_law",
        "cards": cards,
        "citations": citations,
        "used_chunks": matches,
        "choices": [],
    }
