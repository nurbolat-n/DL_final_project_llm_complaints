"""Cleans KazSAnDRA candidates with the same rules as the labelled set (docs/LABELING.md):
drops meaningless or very short texts, texts about places and institutions, phone lines,
staff and language policy, profanity, mostly positive reviews, duplicates of already labelled
rows, and redacts names and phone-like numbers. Writes kept rows and a removal log.

usage: python scripts/clean_kz_candidates.py IN.csv OUT_KEPT.csv OUT_REMOVED.csv [--exclude ref.csv ...]
"""
import argparse
import csv
import re
from collections import Counter

KZ_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
RU_STOP = {"что", "это", "очень", "как", "так", "было", "все", "уже", "мне", "если", "потому",
           "только", "просто", "даже", "вообще", "который", "когда", "тоже", "меня", "мой", "нет"}

# (reason, regex) pairs, matched case-insensitively against the text
PLACE_INST = re.compile(
    r"вокзал|автовокзал|базар|паркинг|парковк|автотұрақ|автотурақ|кафе|асхана|ресторан|мейрамхана|"
    r"мешіт|мечет|намаз|дәрет|даретхан|туалет|аурухан|клиник|емхана|дәрігер|врач|медсест|мейірбике|"
    r"мейрбике|стомат|тіс|рентген|узист|университ|колледж|институт|кітапхан|музей|мұражай|арена|"
    r"аэропорт|әуежай|кәуап|машина қо|қоятын жер|жер реттел|вай-фай|wifi|заведени|базилик|жануарлар|зоопарк|ұйықтайтын жер|алтел|билайн|кселл|tele2|теле2|қазақтелеком|beeline|байланыс|медик|даяр|пойыз|поезд|автобус|аялдама|цон|банк|мектеп|балабақша|сауда орталығы|"
    r"орталық|супермаркет|марвин|бассейн|океанариум|театр|кино|парк|шымкент|астана|атырау|алматы|"
    r"көше|қала\b|администрац|әкімдік|полиция|сот|мемлекеттік|санэпид|санитар|жатақхана|универ|"
    r"ұлттық|адрес|қоғам|әуе|жол\b|отель|пәтер|квартира|жатақ|базар|мұғалім|"
    r"оқыту|оқу орны|бала бақша|анықтама|сүт кухн|мешіт|жаяу|ақшаны төлеу|ипотек|пенсия|әкім",
    re.I)
PHONE_LINE = re.compile(
    r"телефон\w*\s*(көтер|алмай|жауап|алмайд|алмай)|звон|қоңырау|занят|гудок|хабарлас|звандаймыз|"
    r"тел\s*көтер|көтермей|көтермейсіз|көтермейд|көтермиді|жауап бермей|нөмір|номер|call|колл|дозвон|"
    r"звондас|звонак|звонит", re.I)
STAFF = re.compile(
    r"қызметкер|персонал|кассир|касса|даяшы|раннер|администратор|админ\b|ресепш|менеджер|консультант|"
    r"сотрудник|охран|оператор|обслуживан|қызмет көрсет|дөрекі|тәрбие|сыпайы|менсін|тәртіп|"
    r"қазақша|қазақ тілін|орысша сөйле|мемлекеттік тіл|тілде|ұят|кез келген жұмыс|жұмысшы|жауапсыз|"
    r"немқұрайлы|мейрбик|дәрігерлер|қыздар|қыздар|ұрысқақ|шыбын|ағылшын тілін",
    re.I)
PROFANITY = re.compile(r"сдох|боқ|қарғ|айуан|ақымақ|тупой|тупойлар|бишара|масқара|ұятсыз|қырыл|қырылып|өлсін|ауыз сөз|балағат", re.I)
POS = re.compile(r"керемет|рахмет|тамаша|ұнады|ұнаған|сүйкім|ыңғайлы|жақсы|әдемі|өте жақсы|рақмет|жарайды", re.I)
NEG = re.compile(
    r"нашар|ұнамад|ұнамай|ұнаған жоқ|көңілімнен шықпа|өкін|бекер|алмаңыз|алмаймын|кеңес бермей|"
    r"сапасы төмен|сапасыз|жаман|сынып|сын\w*|бұзыл|істемей|тартпай|әлсіз|қымбат|брак|ағып|ағады|"
    r"шулы|дыбыс|дрылдап|жыртыл|қызып|жоқ|шамасы жоқ|аллерг|жабыспай|дұрыс емес|өтірік|айырмашылық|"
    r"тез отыр|отырып қал|жанып|тоңып|қатып|қатты|жұқа|ұзақ|кеш|бұрыс|жеткізу|жеткізді|жетпе|салмақ|"
    r"көрсетпейді|өлшемей|дұрыс көрсет|өлшемейді|ұнамады|кішкентай|үлкен|тар\b|қысып|жүрмей|қиын|"
    r"қиындық|қате|шыпалақ|қатты|баяу|ұрып|сынайын|сор\w*|сықыр|қаңыл|бос|әлсіз",
    re.I)
PERSONAL = [
    (re.compile(r"Сулеева\s*Ғ\.?\s*Д\.?|Сулеева|Санжан\s*Бактыбайкызы|Санжан|Кабулов\s*Мирас|Кабулов|Мирас|Антон|"
                r"Талғат|Жанар\s*Шаншаровна|Жанар|Айгерім\s*Жандарбековна|Айгерім|Наурызова\s*Ж\.?\s*Т\.?|Наурызова|"
                r"Айнұр|Мадина|Ержігіт|Абылайхан|Бекжан|Сәуле\s*Қуанышқалиқызы|Қуанышқалиқызы|Ж\.Әжіғұлов|Әжіғұлов|"
                r"Елшібек\s*батыр\s*\d+(/\d+)?|Елшібек батыр|Тауке хана\s*\d+|Мизам|Айгерім"), "[ИМЯ]"),
    (re.compile(r"\+?\d[\d\s()\-]{8,}\d"), "[ТЕЛЕФОН]"),
    (re.compile(r"\b\d{2}\.\d{2}\.\d{2,4}\b"), "[ДАТА]"),
]
MIN_WORDS = 5


def redact(text):
    for pat, rep in PERSONAL:
        text = pat.sub(rep, text)
    return text


def norm(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def classify(text):
    """Return None to keep, or the removal reason."""
    if len(text.split()) < MIN_WORDS:
        return "too short or meaningless"
    if PLACE_INST.search(text):
        return "about a place or institution"
    if PHONE_LINE.search(text):
        return "about a phone line or calls"
    if STAFF.search(text):
        return "about staff, service or language policy, not goods or an order"
    if PROFANITY.search(text):
        return "contains profanity or insult"
    if POS.search(text) and not NEG.search(text):
        return "mostly positive review, no complaint"
    return None


def guess_language(text):
    if any(ch in KZ_LETTERS for ch in text):
        ru_words = sum(1 for w in re.findall(r"[а-яё]+", text.lower()) if w in RU_STOP)
        latin = len(re.findall(r"[a-z]{3,}", text.lower()))
        return "mixed" if (ru_words >= 1 or latin >= 1) else "kk"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("kept")
    ap.add_argument("removed")
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()

    seen = set()
    for path in args.exclude:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen.add(norm(r["text"]))

    rows = list(csv.DictReader(open(args.inp, encoding="utf-8")))
    kept, removed = [], []
    reasons = Counter()
    for r in rows:
        text = " ".join(r["text"].replace("\\n", " ").split())
        key = norm(text)
        reason = None
        if r.get("domain") == "mapping":
            reason = "about a place (mapping domain)"
        elif guess_language(text) == "other":
            reason = "no Kazakh letters (Russian-only text)"
        elif key in seen:
            reason = "duplicate of a row already in the labelled set"
        else:
            reason = classify(text)
        if reason:
            removed.append({"id": r["id"], "text": text, "reason": reason})
            reasons[reason] += 1
            continue
        seen.add(key)
        r["text"] = redact(text)
        r["language"] = ""
        r["lang_guess"] = guess_language(text)
        kept.append(r)

    fields = ["id", "text", "source", "domain", "label", "lang_guess", "language", "product",
              "problem_type", "customer_request", "annotator", "notes"]
    with open(args.kept, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    with open(args.removed, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "reason"])
        w.writeheader()
        w.writerows(removed)

    print(f"input {len(rows)}, kept {len(kept)}, removed {len(removed)}")
    for k, v in reasons.most_common():
        print(f"  {v:4d}  {k}")
    print("kept lang_guess:", dict(Counter(r["lang_guess"] for r in kept)))
    print("kept domains:", dict(Counter(r["domain"] for r in kept)))


if __name__ == "__main__":
    main()
