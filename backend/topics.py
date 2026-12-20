"""Multilingual mining vocabulary. Routes select source passages, never generate law."""

import re
import unicodedata

# A topic can have several complementary sources. The first matching edition is
# primary. Only an explicit document selection may use a repealed edition.
TOPICS = [
    (r"dead rent", "mmdr:9A"),
    (
        r"(?:lease|leases).*(?:validity|period|duration|renew)|how long.*lease",
        "mmdr:8 mmdr:8A",
    ),
    (r"(?:women|woman|female worker|பெண்க|பெண்|महिला)", "osh:43 central:83 mines-act:46"),
    (r"safety committee", "osh:22 central:16"),
    (r"\bmine safety\b(?!\s+officer)|general safety|workplace safety", "osh:6 osh:18"),
    (
        r"overtime|over time|extra hours|extra (?:work|hours|wages|pay)|ot pay|kooduthal neram|கூடுதல் நேர|மிகை நேர|ஓவர்டைம்|ओवरटाइम|अतिरिक्त (?:समय|घंट|काम)",
        "osh:27 central:69 mines-act:33",
    ),
    (
        r"minimum age|age (?:enna|ena|evlo|evvalo)|age restriction|age requirement|minimum working age|age criteria|बच्चे|how old|age limit|age to|underage|teenager|minor child|apprentice|child(?:ren)? (?:labou?r|work)|who can work|(?:1[0-9]) ?(?:year|yr|yo)|vayas|vayath|vayad|வயது|வயதில்|வயச|பயிற்சியாளர்|उम्र|आयु|प्रशिक्षु|नाबालिग",
        "osh:70 mines-act:40",
    ),
    (r"compensatory|comp off|ஈடு விடுப்பு|प्रतिपूरक", "osh:26 central:68 mines-act:29"),
    (
        r"night shift|midnight|night duty|nadu raathiri|iravu (?:shift|pani)|நள்ளிர|இரவுப் பணி|रात की पाली|आधी रात|मध्यरात्रि",
        "osh:28 mines-act:32",
    ),
    (
        r"weekly (?:day|off|rest|holida|break|leave)|days? off|day of rest|rest day|off day|rest every|how many days.*week|vara vidumurai|vaaram.*(?:leave|off|rest)|வார.*(?:விடு|ஓய்வு)|साप्ताहिक|हफ्ते में.*छुट्टी",
        "osh:26 central:67 mines-act:28",
    ),
    (
        r"annual leave|leave (?:with|days)|paid leave|earned leave|yearly leave|leave entitlement|varusha leave|ஆண்டு விடுப்பு|வருடாந்திர|वार्षिक (?:अवकाश|छुट्टी)|अर्जित अवकाश",
        "osh:32 mines-act:52",
    ),
    (
        r"(?:working|work|daily|weekly|shift|duty|maximum|max) hours?|hours (?:of work|can|per|a day|daily|a week)|how long can.*(?:work|shift)|shift (?:length|duration|timing)|hours? (?:underground|below ground|a day|a week)|how many hours|வேலை நேர|வேலைநேர|பணி நேர|எத்தனை மணி|(?:evlo|evvalo|ethana|evvalavu) (?:neram|mani|hours?)|velai neram|work timing|कितने घंटे|काम के घंटे|कार्य समय|काम का समय",
        "osh:25 central:64 mines-act:31 mines-act:30",
    ),
    (
        r"drinking water|potable water|water.*drink|clean water|water supply|kudineer|thanni|குடிநீ|குடி நீ|தண்ணீர்|पेयजल|पीने (?:के|का|की).*पानी",
        "central:44 osh:23 mines-act:19 mines-rules:30",
    ),
    (
        r"first aid|firstaid|mudhal udhavi|முதலுதவி|प्राथमिक (?:चिकित्सा|उपचार)",
        "central:54 osh:24 mines-act:21 mines-rules:44",
    ),
    (
        r"medical (?:exam|check|test)|health (?:exam|check)|maruthuva|மருத்துவ.*பரிசோத|चिकित्सा (?:जांच|परीक्ष)|स्वास्थ्य जाँच",
        "central:109 mines-rules:29B",
    ),
    (r"ventilation officer", "coal:46 metalliferous:145"),
    (
        r"ventilation|air flow|airflow|kaatrot|காற்றோட்ட|वेंटिलेशन|वायु संचार|हवादार",
        "central:27 coal:153 metalliferous:131",
    ),
    (
        r"safety (?:officer|officers).*(?:appoint|qualif)|(?:appoint|qualif).*safety officer",
        "central:20 coal:29",
    ),
    (
        r"safety officer|paathukappu athigari|பாதுகாப்பு அதிகாரி|सुरक्षा अधिकारी",
        "central:21 coal:44",
    ),
    (
        r"accident|fatalit|injury report|notice of death|vibath|விபத்த|दुर्घटना|हादसा",
        "central:7 osh:10 mines-act:23",
    ),
    (
        r"training scheme|vocational training|தொழிற்பயிற்சி|व्यावसायिक प्रशिक्षण",
        "central:157",
    ),
    (r"rescue team|rescue training|மீட்புக் குழு|बचाव दल", "central:152 osh:72"),
    (r"royalt|ராயல்டி|கனிம உரிமைத்தொகை|रॉयल्टी", "mmdr:9"),
    (r"district mineral foundation|\bdmf\b|जिला खनिज|மாவட்ட கனிம", "mmdr:9B"),
    (r"final (?:mine )?closure", "mcdr:24"),
    (r"progressive (?:mine )?closure", "mcdr:23"),
    (
        r"mine closure|closure plan|close a mine|சுரங்க மூட|சுரங்கத்தை மூட|खदान बंद|खान बंद",
        "mcdr:22",
    ),
    (
        r"monthly (?:and annual )?return|annual return|வருடாந்திர அறிக்கை|वार्षिक विवरणी",
        "mcdr:45 coal:4 metalliferous:5 central:74",
    ),
    (r"repeal|supersed|ரத்து|निरसन", "osh:143"),
]
TOPICS = [
    (re.compile(r"(?:^|(?<![a-z]))(?:" + pattern + ")"), refs.split())
    for pattern, refs in TOPICS
]
TIME = re.compile(
    r"\b(?:current(?:ly)?|today|now|in effect|in force|latest|recent|still valid|updated|as of|new law|amendments?|20(?:2[1-9]|3\d)|ippo|ippothu|indru|latest)\b|இன்று|தற்போ|இப்போ|சமீப|नवीनतम|वर्तमान|आज|अभी"
)
NEWS = re.compile(r"\bcirculars?\b|சுற்றறிக்கை|परिपत्र")
OFF_TOPIC = re.compile(
    r"\b(?:school|college|football|hospital admission|driving licen[cs]e|retirement|retire|bitcoin|crypto(?:currency)?|ethereum|gpu|data mining|minecraft|asteroid|canada|australia|usa|south africa|pakistan|nepal|gold price|weather|stock price|cricket)\b"
)
LANG = {
    "ta": r"[\u0b80-\u0bff]",
    "hi": r"[\u0900-\u097f]",
    "ta-Latn": r"\b(?:enna|ena|epdi|eppadi|evlo|evvalavu|evvalo|ethana|ethanai|vayas\w*|suranga\w*|vela[i]?|panna\w*|kudineer|vibath\w*|kedaikum|sollu|solu|sollunga|irukka|sambalam|kidaikkum|theriyuma|venum|adhula|athula|idhula|ithula|adhu|idhu|intha|indha|pati|patti|patri|pattri|solluthu|solludhu|artham|edhuku|ethuku|sollungalen|sollava|solli|solunga|iruku|irukku|ippo|edhu|yaaru|yaar|ennaanu|enanu|na|eppo|vaaram|neram|evolo|ku|la|pathi)\b",
}
ALIASES = {
    "சுரங்கச் சட்டத்தை": "mines act",
    "சுரங்க சட்டத்தை": "mines act",
    "சுரங்கச் சட்டத்தின்": "mines act",
    "சுரங்கச் சட்டத்தில்": "mines act",
    "சுரங்க விதிகள்": "mines rules",
    "சுரங்கச் சட்டம்": "mines act",
    "சுரங்கச்சட்டம்": "mines act",
    "மைன்ஸ் ஆக்ட்": "mines act",
    "மைனிங் ஆக்ட்": "mines act",
    "माइंस एक्ट": "mines act",
    "माइनिंग एक्ट": "mines act",
    "खान कानून": "mines act",
    "खान नियम": "mines rules",
    "சுரங்க சட்டம்": "mines act",
    "खान अधिनियम": "mines act",
    "खदान अधिनियम": "mines act",
    "நிலக்கரி": "coal",
    "कोयला": "coal",
    "कोयले": "coal",
    "एसओएच": "osh",
    "ओएसएच": "osh",
    "பிரிவு": "section ",
    "விதி": "rule ",
    "धारा": "section ",
    "नियम": "rule ",
    "विनियम": "regulation ",
    "भूमिगत": "underground",
    "नियमावली": "rules",
    "நிலத்தடி": "underground",
    "பூமிக்கு அடியில்": "underground",
    "சுரங்கம்": "mine",
    "மத்திய விதிகள்": "central rules",
    "केंद्रीय नियम": "central rules",
    "எம்எம்டிஆர்": "mmdr",
    "एमएमडीआर": "mmdr",
}


def normalize(text):
    q = unicodedata.normalize("NFKC", text).lower().replace("&", " and ")
    # Split compact edition names and common romanised Tamil suffixes without
    # splitting identifiers such as MMDR 8A or the section suffix in 29B.
    q = re.sub(r"\b(mines?|min{1,2}ing)(?=act\b|act\d)", r"\1 ", q)
    q = re.sub(r"\b(act|code|rules|mmr|cmr|mmdr|mcdr|oshwc|osh)(?=\d)", r"\1 ", q)
    q = re.sub(r"(\d)(?=na\b|la\b|ku\b|enna\b|ena\b|section\b)", r"\1 ", q)
    q = re.sub(
        r"\bmin{1,2}ing\s+(?:actt?|atc)\b|\bmines?\s+(?:actt|atc)\b|\bsuranga sattam\b",
        "mines act",
        q,
    )
    q = re.sub(
        r"\b(?:tanglish|tamil|hindi|english)(la)\b", lambda m: m[0][:-2] + " la", q
    )
    lang = next((k for k, v in LANG.items() if re.search(v, q)), "en")
    q = re.sub(
        "|".join(map(re.escape, sorted(ALIASES, key=len, reverse=True))),
        lambda m: " " + ALIASES[m[0]] + " ",
        q,
    )
    q = re.sub(r"\b(?:mines?|mining) (?:sattam|a[cg]tu)\b", "mines act", q)
    q = re.sub(r"\b(?:mines?|mining) law (?=1952\b)", "mines act ", q)
    q = re.sub(r"\b(?:19|20)[0-9]{2}\s*(?:ல|ல்|இல்|ஆம்|ம்)\s", lambda m: m[0][:4] + " ", q)
    q = re.sub(r"\b(?:non[- ]coal)\b", "noncoal", q)
    q = re.sub(r"\b(section|regulation|rule|sec|reg)\s+(?:no\.?|number)\s*", r"\1 ", q)
    q = re.sub(r"[–—,()/\-]+", " ", q)
    q = re.sub(r"\b(?:os[hH] and wc|oshwc|osh wc)\b", "osh", q)
    q = re.sub(r"\b(?:secs?|sections?)\b\.?", "section", q)
    q = re.sub(r"\b(?:regs?|regulations?)\b(?=\s*\d{1,3}\b)", "regulation", q)
    q = re.sub(r"\brules\b(?=\s*\d{1,3}\b)", "rule", q)
    q = re.sub(
        r"\b(\d{1,3})\s+([a-z])\b(?!\s+(?:day|week|month|year))",
        lambda m: m[1] + m[2],
        q,
    )
    q = re.sub(r"\s+", " ", q).strip()
    return q, lang


def topic_ids(q, source):
    if re.search(
        r"\b(?:penalty|fine|penalties|punishment|punishable|compensation|liable|compensate)\b",
        q,
    ):
        return []
    # Asking about working conditions in coal mines is different from citing CMR.
    for pattern, refs in TOPICS:
        if not pattern.search(q):
            continue
        if "osh:25" in refs:
            above = re.search(r"above ground|surface|opencast|open cast", q)
            below = re.search(r"below ground|underground|belowground", q)
            if above and not below:
                refs = [i for i in refs if i != "mines-act:31"]
            elif below and not above:
                refs = [i for i in refs if i != "mines-act:30"]
        if source:
            return [i for i in refs if i.split(":")[0] == source]
        if re.search(r"\bcoal\b", q) and any(i.startswith("coal:") for i in refs):
            if re.search(r"\b(?:metal|metalliferous|noncoal|mmr)\b", q):
                return [i for i in refs if i.startswith(("coal:", "metalliferous:"))]
            refs = sorted(
                (i for i in refs if not i.startswith("metalliferous:")),
                key=lambda i: not i.startswith("coal:"),
            )
        elif re.search(r"metal(?:liferous)? mine|noncoal", q) and any(
            i.startswith("metalliferous:") for i in refs
        ):
            refs = sorted(
                (i for i in refs if not i.startswith("coal:")),
                key=lambda i: not i.startswith("metalliferous:"),
            )
        else:
            refs = [i for i in refs if not i.startswith(("coal:", "metalliferous:"))]
        return [i for i in refs if not i.startswith(("mines-act:", "mines-rules:"))][:2]
    return []
