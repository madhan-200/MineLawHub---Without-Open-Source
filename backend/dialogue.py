"""Resolve whole-document requests and bounded follow-ups before passage ranking."""

import re

from .answers import LANGS, compose, empty, speak
from .library import DATA, LAWS
from .topics import NEWS, OFF_TOPIC, TIME, normalize, topic_ids

OVERVIEWS = {}
for row in (DATA / "overviews.txt").read_text(encoding="utf-8").splitlines():
    if not row or row.startswith("#"):
        continue
    key, numbers, *summaries = row.split("|")
    OVERVIEWS[key] = (numbers.split(), dict(zip(LANGS, summaries, strict=True)))

# Match longer titles first so that e.g. OSH Central Rules remains a single edition.
# Descriptions of workplaces ("coal mines") alone do not select a regulation.
TITLES = {}
for key, law in LAWS.items():
    for alias in (law["name"], law["short"], *law["aliases"]):
        if alias == "mine regulations 1961":
            continue
        name = (
            normalize(alias)[0]
            .removeprefix("the ")
            .removesuffix(" " + str(law["year"]))
        )
        if name not in {
            "coal mine",
            "coal mines",
            "metal mines",
            "metalliferous",
            "2026 rules",
        }:
            TITLES[name] = key
TITLES.update(
    {
        "mining rules": "mines-rules",
        "mines and minerals act": "mmdr",
        "mmdr act": "mmdr",
        "mcdr rules": "mcdr",
        "cmr regulations": "coal",
        "mmr regulations": "metalliferous",
        "coal mines regulation": "coal",
        "metalliferous mines regulation": "metalliferous",
        "mine regulations 1961": "metalliferous",
    }
)
TITLE = re.compile(
    r"\b(?:" + "|".join(map(re.escape, sorted(TITLES, key=len, reverse=True))) + r")\b"
)
LANGUAGE = {
    "tanglish": "ta-Latn",
    "english": "en",
    "tamil": "ta",
    "தமிழில்": "ta",
    "hindi": "hi",
    "हिंदी": "hi",
    "हिन्दी": "hi",
}
# Restrict whole-law answers to general requests. Any remaining subject, reference
# or number goes to the passage resolver, never to a default overview.
GENERAL = (
    frozenset(
        """
what whats s is was are were do does did can could would will u you your please pls plz kindly share
explain explaining describe define tell teach give show provide help me about know understand want to
i need some more information info details detailed detail overview summary summarize summarise briefly brief
introduction introduce intro basics basic simple simply simpler plain easy words language in for
beginners beginner short notes note on of an a the that this it its and by under from india indian
act law code rules regulations purpose scope why objective objectives aim aims made passed introduced
enacted meaning mean means important key major main features points highlights provisions salient
sections cover covers full form functions essentials everything all exactly actually little bit general again repeat translate translated
hi hello hey bro sir thanks thank how works work
something anything importance significance reason terms introduction nutshell background context official name let know me also indian our related regarding overview outline basics point salient points useful understand little quick easy easily understandable
na naa nu enna ena enanu ennaanu ennanu edhu idhu ithu adhu athu indha intha idha itha idhula ithula
adhula athula patri pathi paththi pattri pati sollu solu sollunga solunga sollungalen solli kudunga
konjam koncham puriyura mathiri la le ku oda ah aa simplea pannunga pannu panunga panra theriyuma
iruku irukku irukka irukkaa irukuthu irukkum irukum solluthu solludhu soluthu soludhu solrathu solra sollunga peru peyar artham arthama patti paththi vilakkam solli kudunga details detaila theliva sollu venum therinjukanum enakku enaku yen ethuku edhuku ethukku potrukaanga
என்ன என்றால் என்பது பற்றி கூறுங்கள் சொல்லுங்கள் விளக்கவும் விளக்கம் சுருக்கமாக எளிமையாக நோக்கம்
இது அந்த இந்த எது எதற்கு ஏன் கூறு சொல்லு விவரங்கள் முக்கிய அம்சங்கள்
क्या है हैं के का बारे में मुझे बताओ बताएं बताइए बताइये समझाइए समझाओ सरल भाषा उद्देश्य मुख्य विशेषताएं
kya hai ke bare baare mein batao bataiye samjhao
""".split()  # noqa: SIM905
    )
    | LANGUAGE.keys()
)
COMPARE = {
    "compare",
    "vs",
    "versus",
    "difference",
    "differences",
    "between",
    "with",
    "different",
    "rendukum",
    "vithiyasam",
}
STATUS = re.compile(
    r"\b(?:valid|validity|in force|in effect|active|still applicable|still applies|repeal\w*|replac\w*|status|supersed\w*|abolished|ippo (?:entha|endha|enna|ena) (?:act|law)|ippo (?:irukka|iruka))\b|ரத்து|அமலில்|लागू|निरस्त"
)
FOLLOW = re.compile(
    r"^(?:and|also|then|how about|what about|what else|under this|under it|in this|in that|adhula|athula|idhula|ithula|adhu|idhu)\b|"
    r"\b(?:it|its|that act|this (?:act|law|code|document))\b|அதில்|இதில்|इसमें|उसमें"
)
REPEAL = (
    "The OSH Code, 2020 repealed the Mines Act, 1952 on 21 November 2025. Section 143 explains what earlier provisions may continue.",
    "2025 நவம்பர் 21 முதல் 1952 சுரங்கச் சட்டம் ரத்து செய்யப்பட்டது. பழைய விதிகள் எந்த நிபந்தனைகளில் தொடரலாம் என்பதை 2020 OSH சட்டத் தொகுப்பின் பிரிவு 143 விளக்குகிறது.",
    "21 नवंबर 2025 से ओएसएच संहिता, 2020 ने खान अधिनियम, 1952 को निरस्त कर दिया। पुरानी व्यवस्थाएँ किन शर्तों पर जारी रह सकती हैं, इसके लिए धारा 143 देखें।",
    "21 November 2025-la OSH Code, 2020 indha Mines Act, 1952-ai repeal panniduchu. Endha pazhaiya vidhigal thodaralaam-nu Section 143-la paarunga.",
)
WRONG_YEAR = (
    "The year doesn’t match the library edition. Did you mean",
    "ஆண்டு பொருந்தவில்லை. நீங்கள் குறிப்பிடுவது இந்தப் பதிப்பா",
    "वर्ष मेल नहीं खाता। क्या आपका मतलब इस संस्करण से है",
    "Neenga sonna year match aagala. Indha edition-a kekkureengala",
)


BROAD = re.compile(
    r"\b(?:mining (?:laws?|legislation|acts)|mine laws?|acts? for mine workers|laws? for min(?:es|ers|ing))\b"
)
CHOOSE = (
    "Which part of Indian mining law do you mean? Choose a document to see a short explanation.",
    "சுரங்கச் சட்டத்தில் எதைப் பற்றி அறிய விரும்புகிறீர்கள்? சுருக்கம் படிக்க ஓர் ஆவணத்தைத் தேர்வு செய்யவும்.",
    "आप खनन कानून का कौन सा विषय समझना चाहते हैं? सारांश के लिए एक दस्तावेज़ चुनें।",
    "Mining law-la endha topic pathi therinjukanum? Oru document select panna adhai surukkama explain panren.",
)
UNMATCHED = (
    "I found the document, but couldn’t verify that detail. Ask about a different topic or try a short overview.",
    "ஆவணம் கிடைத்தது. இந்த விவரத்தை உறுதி செய்ய முடியவில்லை. வேறு தலைப்பைக் கேட்கலாம் அல்லது சுருக்கத்தைப் பார்க்கலாம்.",
    "दस्तावेज़ मिला, पर इस जानकारी की पुष्टि नहीं हो सकी। कोई और विषय पूछें या सारांश देखें।",
    "Document kidaichudhu. Andha detail-ai verify panna mudiyala. Vera topic kelunga illa summary paarunga.",
)


def suggest(keys, lang, text):
    result = empty("clarify", lang, text)
    result["suggestions"] = list(keys)
    return result


def overview(engine, keys, lang):
    rows, cards, lines = [], [], []
    for key in keys:
        law = LAWS[key]
        numbers, translations = OVERVIEWS[key]
        start = len(rows)
        for number in ["1", *numbers]:
            rows.append(engine.match(engine.lookup[f"{key}:{number}"], law["short"]))
        card = compose([rows[start]], lang)["cards"][0]
        card.update(
            title=law["name"],
            summary=translations[lang],
            qualification="",
            overview=True,
            citation=start,
            points=list(range(start + 1, len(rows))),
        )
        if key == "mines-act":
            card["warning"] = REPEAL[LANGS.index(lang)] + " " + speak("stale", lang)
        cards.append(card)
        lines.extend(
            [card["title"], card["summary"], law["status"] + " · " + card["warning"]]
        )
        for match in rows[start + 1 :]:
            meta = match["metadata"]
            lines.append(
                f"• {meta['section']} · {meta['title']} (PDF p. {meta['page']})"
            )
        lines.extend(dict.fromkeys([law["source"], law["evidence"]]))
    answer = compose(rows, lang)
    answer.update(intent="overview", cards=cards, answer="\n\n".join(lines))
    return answer


def remember(result):
    """One trusted reference only. No transcript, user identifier or quoted text."""
    sources = [result["citations"][c["citation"]] for c in result["cards"]]
    if len({s["law_id"] for s in sources}) == 1:
        overview_mode = result["intent"] == "overview"
        result["context"] = {
            "law_id": sources[0]["law_id"],
            "language": result["language"],
            "number": sources[0]["number"]
            if not overview_mode and len(sources) == 1
            else None,
            "overview": overview_mode,
        }
    return result


def words(q):
    return re.sub(r"[^\w\u0900-\u097f\u0b80-\u0bff]+", " ", q.replace("।", " ")).split()


def respond(engine, query, scope, language, context, reference):
    q, detected = normalize(query)
    tokens = words(q)
    requested = next(
        (
            LANGUAGE[w]
            for w in tokens
            if w in LANGUAGE and not (w == "tamil" and "nadu" in tokens)
        ),
        None,
    )
    lang = language or requested or detected
    named = list(dict.fromkeys(TITLES[m[0]] for m in TITLE.finditer(q)))
    subject = TITLE.sub(" ", q)
    # A year identifying the document isn't a request for the latest amendments.
    for key in named or ([scope] if scope else []):
        subject = re.sub(r"\b" + str(LAWS[key]["year"]) + r"\b", " ", subject)
    remaining = set(words(subject))
    current = TIME.search(subject) or NEWS.search(q)
    if OFF_TOPIC.search(q) or (scope and any(key != scope for key in named)):
        return empty("general_query", lang)
    if (
        not named
        and not scope
        and not current
        and BROAD.search(q)
        and set(words(BROAD.sub(" ", q))) <= GENERAL
    ):
        return suggest(
            ["osh", "mmdr", "coal", "mines-act"], lang, CHOOSE[LANGS.index(lang)]
        )
    if len(named) == 1 and not current and re.search(r"\b(?:18|19|20)\d\d\b", subject):
        return suggest(
            named,
            lang,
            WRONG_YEAR[LANGS.index(lang)] + " — " + LAWS[named[0]]["name"] + "?",
        )
    if re.fullmatch(r"(?:thank you|thanks|hi|hey|hello|help)[?!. ]*", q):
        return engine._retrieve(q, scope, lang)
    ref = reference.search(q)
    status = STATUS.search(subject) and not ref and not NEWS.search(q)
    if (
        context
        and not named
        and not scope
        and not re.search(r"\b(?:coal|metal|metalliferous|noncoal)\b", q)
    ):
        prior = context["law_id"]
        short_topic = (
            len(tokens) <= 5
            and topic_ids(q, prior)
            and not re.match(r"^(how|who|which|can|what (?!about))\b", q)
        )
        if (
            ref
            or q.rstrip("?").isdigit()
            or (status and (FOLLOW.search(q) or len(tokens) <= 4))
            or FOLLOW.search(q)
            or short_topic
            or (
                remaining <= GENERAL
                and (
                    remaining
                    & {
                        "explain",
                        "overview",
                        "summary",
                        "describe",
                        "translate",
                        "again",
                        "repeat",
                        "meaning",
                        "sollu",
                        "solu",
                        "simpler",
                        "purpose",
                        "details",
                        "more",
                        "points",
                    }
                    or requested
                )
            )
        ):
            scope = prior
            if (
                not language
                and not requested
                and detected == "en"
                and (ref or len(tokens) <= 2)
            ):
                lang = context["language"]
    source = named[0] if len(named) == 1 else scope
    if (
        status
        and source == "mines-act"
        and not topic_ids(q.replace("repeal", ""), source)
    ):
        if (
            named
            and re.search(r"\b(?:what (?:is|was)|tell|overview|explain|enna|ena)\b", q)
            and not re.search(r"\b(?:latest|amendment|status|validity)\b", q)
        ):
            return overview(engine, [source], lang)
        result = empty(
            "current_law", lang, REPEAL[LANGS.index(lang)] + " " + speak("stale", lang)
        )
        result["status_law_id"] = source
        result["context"] = {
            "law_id": source,
            "language": lang,
            "number": None,
            "overview": True,
        }
        return result
    if current:
        return empty("current_law", lang)
    if not ref and not re.search(r"\b(?:section|regulation|rule)\s*\d", q):
        if len(named) == 2 and remaining <= GENERAL | COMPARE:
            return overview(engine, named, lang)
        if (
            source
            and remaining <= GENERAL
            and (
                named or remaining - {"hi", "hey", "hello", "thanks", "please", "help"}
            )
        ):
            if (
                context
                and not named
                and context["law_id"] == source
                and context.get("number")
                and (
                    requested
                    or remaining & {"it", "that", "idha", "adhu", "simpler", "again"}
                )
                and not remaining & {"act", "law", "overview", "code", "rules"}
            ):
                entry = engine.lookup.get(source + ":" + context["number"])
                if entry:
                    return compose([engine.match(entry, q)], lang)
            return overview(engine, [source], lang)
    if source == "mines-act" and not ref:
        if re.search(
            r"\b(?:who|whom|where|which mines).*(?:apply|applied|cover)|\b(?:applicability|exemptions?)\b",
            q,
        ):
            return compose(
                [
                    engine.match(engine.lookup[k], q)
                    for k in ("mines-act:1", "mines-act:3")
                ],
                lang,
                True,
            )
        if re.search(r"\b(?:owner|agent|manager)s?\b", q) and re.search(
            r"dut(?:ies|y)|responsib|kadamai", q
        ):
            return compose([engine.match(engine.lookup["mines-act:18"], q)], lang)
    result = engine._retrieve(q, source, lang)
    if (
        source
        and not result["cards"]
        and not result["choices"]
        and not ref
        and not re.search(r"\d{1,3}\b", subject)
    ):
        return suggest(
            [source], lang, LAWS[source]["name"] + " — " + UNMATCHED[LANGS.index(lang)]
        )
    return result
