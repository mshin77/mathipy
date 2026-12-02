import re
import unicodedata

_digit_zeros = [0x0660, 0x06F0, 0x0966, 0x09E6]
_local_digits = str.maketrans({chr(zero + k): str(k) for zero in _digit_zeros for k in range(10)})
_zh_digits = "零一二三四五六七八九"
_zh_places = {"十": 10, "百": 100}

_counts = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_parts = {"half": 2, "halves": 2, "third": 3, "fourth": 4, "quarter": 4, "fifth": 5, "sixth": 6, "seventh": 7,
          "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12}
_count_word = r"([0-9]+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_part_word = (r"(halves|half|thirds?|fourths?|quarters?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?|"
              r"elevenths?|twelfths?)")
_spoken_fraction = re.compile(r"\b" + _count_word + r"[\s-]+" + _part_word + r"\b", re.IGNORECASE)
_over = re.compile(r"(?<![0-9/.])\b" + _count_word + r"\s+over\s+" + _count_word + r"\b(?![/.][0-9])", re.IGNORECASE)
_long_counts = "|".join(word for word in _counts if len(word) > 2)
_and_fraction = re.compile(r"(?<![0-9/])\b([0-9]+|" + _long_counts + r")\s+and\s+([0-9]+\s*/\s*[0-9]+)", re.IGNORECASE)
_cjk_fraction = re.compile(r"([零一二两三四五六七八九十百0-9]+)\s*(?:分之|分の)\s*([零一二两三四五六七八九十百0-9]+)")
_ko_fraction = re.compile(r"([0-9]+)\s*분의\s*([0-9]+)")
_unit_power = re.compile(r"\b(cm|mm|km|in|ft|yd|mi|units?|sq)([23])\b")
_metre_power = re.compile(r"([0-9] ?m)([23])\b")
_math_letters = re.compile("[\U0001D400-\U0001D7FF]")
_superscripts = {"2": "²", "3": "³"}


def _count_value(word):
    return int(word) if word.isdigit() else _counts.get(word.lower())


def _zh_value(word):
    if word.isdigit():
        return word
    if not re.fullmatch(r"[零一二两三四五六七八九十百]+", word):
        return None
    total = 0
    unit = 0
    for character in word:
        total = total + (unit or 1) * _zh_places[character] if character in _zh_places else total
        unit = 0 if character in _zh_places else 2 if character == "两" else _zh_digits.find(character)
    return str(total + unit)


def written_math(text):
    out = _math_letters.sub(lambda m: unicodedata.normalize("NFKC", m.group()), str(text or ""))
    out = _spoken_fraction.sub(
        lambda m: (f"{_count_value(m.group(1))}/{_parts[re.sub('s$', '', m.group(2).lower()).replace('halve', 'half')]}"
                   if _count_value(m.group(1)) else m.group()), out)
    out = _over.sub(
        lambda m: (f"{_count_value(m.group(1))}/{_count_value(m.group(2))}"
                   if _count_value(m.group(1)) is not None and _count_value(m.group(2)) else m.group()), out)
    out = _and_fraction.sub(lambda m: f"{_count_value(m.group(1))} {m.group(2)}", out)
    out = _cjk_fraction.sub(
        lambda m: (f"{_zh_value(m.group(2))}/{_zh_value(m.group(1))}"
                   if _zh_value(m.group(1)) and _zh_value(m.group(2)) else m.group()), out)
    out = _ko_fraction.sub(r"\2/\1", out)
    out = _unit_power.sub(lambda m: m.group(1) + _superscripts[m.group(2)], out)
    return _metre_power.sub(lambda m: m.group(1) + _superscripts[m.group(2)], out)


def _ordinal_table(rows):
    return {row[0]: row[1:] for row in rows}


_western = {
    "es": {"one": "un", "and": "y", "over": "{n} sobre {d}", "den": _ordinal_table([
        (2, "medio", "medios"), (3, "tercio", "tercios"), (4, "cuarto", "cuartos"), (5, "quinto", "quintos"),
        (6, "sexto", "sextos"), (7, "séptimo", "séptimos"), (8, "octavo", "octavos"), (9, "noveno", "novenos"),
        (10, "décimo", "décimos"), (100, "centésimo", "centésimos")])},
    "pt": {"one": "um", "and": ("inteiro e", "inteiros e"), "over": "{n} {d} avos", "den": _ordinal_table([
        (2, "meio", "meios"), (3, "terço", "terços"), (4, "quarto", "quartos"), (5, "quinto", "quintos"),
        (6, "sexto", "sextos"), (7, "sétimo", "sétimos"), (8, "oitavo", "oitavos"), (9, "nono", "nonos"),
        (10, "décimo", "décimos"), (100, "centésimo", "centésimos"), (1000, "milésimo", "milésimos")])},
    "fr": {"one": "un", "and": "et", "over": "{n} sur {d}", "half": "{whole} et demi", "den": _ordinal_table([
        (2, "demi", "demis"), (3, "tiers", "tiers"), (4, "quart", "quarts"), (5, "cinquième", "cinquièmes"),
        (6, "sixième", "sixièmes"), (7, "septième", "septièmes"), (8, "huitième", "huitièmes"),
        (9, "neuvième", "neuvièmes"), (10, "dixième", "dixièmes"), (11, "onzième", "onzièmes"),
        (12, "douzième", "douzièmes"), (100, "centième", "centièmes")])},
    "it": {"one": "un", "and": "e", "over": "{n} fratto {d}", "half": "{whole} e mezzo", "den": _ordinal_table([
        (2, "mezzo", "mezzi"), (3, "terzo", "terzi"), (4, "quarto", "quarti"), (5, "quinto", "quinti"),
        (6, "sesto", "sesti"), (7, "settimo", "settimi"), (8, "ottavo", "ottavi"), (9, "nono", "noni"),
        (10, "decimo", "decimi"), (11, "undicesimo", "undicesimi"), (12, "dodicesimo", "dodicesimi"),
        (100, "centesimo", "centesimi")])},
    "de": {"one": "ein", "and": "und", "over": "{n} durch {d}", "den": _ordinal_table([
        (2, "halb", "Halbe"), (3, "Drittel", "Drittel"), (4, "Viertel", "Viertel"), (5, "Fünftel", "Fünftel"),
        (6, "Sechstel", "Sechstel"), (7, "Siebtel", "Siebtel"), (8, "Achtel", "Achtel"), (9, "Neuntel", "Neuntel"),
        (10, "Zehntel", "Zehntel"), (11, "Elftel", "Elftel"), (12, "Zwölftel", "Zwölftel"),
        (100, "Hundertstel", "Hundertstel")])},
    "nl": {"one": "een", "and": "en", "over": "{n} gedeeld door {d}", "den": _ordinal_table([
        (2, "half", "halven"), (3, "derde", "derde"), (4, "vierde", "vierde"), (5, "vijfde", "vijfde"),
        (6, "zesde", "zesde"), (7, "zevende", "zevende"), (8, "achtste", "achtste"), (9, "negende", "negende"),
        (10, "tiende", "tiende"), (11, "elfde", "elfde"), (12, "twaalfde", "twaalfde"),
        (100, "honderdste", "honderdste")])},
}

_regular_ordinals = {
    "de": {"units": ["", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"],
           "teens": ["dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"],
           "tens": ["zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"],
           "thousand": "tausendstel", "teen_end": "tel", "ten_end": "stel"},
    "nl": {"units": ["", "een", "twee", "drie", "vier", "vijf", "zes", "zeven", "acht", "negen"],
           "teens": ["dertien", "veertien", "vijftien", "zestien", "zeventien", "achttien", "negentien"],
           "tens": ["twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig"],
           "thousand": "duizendste", "teen_end": "de", "ten_end": "ste"},
}

_pl = _ordinal_table([
    (2, "druga", "drugie", "drugich"), (3, "trzecia", "trzecie", "trzecich"), (4, "czwarta", "czwarte", "czwartych"),
    (5, "piąta", "piąte", "piątych"), (6, "szósta", "szóste", "szóstych"), (7, "siódma", "siódme", "siódmych"),
    (8, "ósma", "ósme", "ósmych"), (9, "dziewiąta", "dziewiąte", "dziewiątych"),
    (10, "dziesiąta", "dziesiąte", "dziesiątych"), (11, "jedenasta", "jedenaste", "jedenastych"),
    (12, "dwunasta", "dwunaste", "dwunastych"), (20, "dwudziesta", "dwudzieste", "dwudziestych"),
    (50, "pięćdziesiąta", "pięćdziesiąte", "pięćdziesiątych"), (100, "setna", "setne", "setnych"),
    (1000, "tysięczna", "tysięczne", "tysięcznych")])
_ru = _ordinal_table([
    (2, "вторая", "вторых"), (3, "третья", "третьих"), (4, "четвёртая", "четвёртых"), (5, "пятая", "пятых"),
    (6, "шестая", "шестых"), (7, "седьмая", "седьмых"), (8, "восьмая", "восьмых"), (9, "девятая", "девятых"),
    (10, "десятая", "десятых"), (11, "одиннадцатая", "одиннадцатых"), (12, "двенадцатая", "двенадцатых"),
    (100, "сотая", "сотых")])
_fa = {2: "دوم", 3: "سوم", 4: "چهارم", 5: "پنجم", 6: "ششم", 7: "هفتم", 8: "هشتم", 9: "نهم", 10: "دهم", 12: "دوازدهم",
       100: "صدم"}

_simple = {
    "hi": ("पूर्णांक", "{n} बटा {d}"), "id": ("dan", "{n} per {d}"), "vi": ("và", "{n} phần {d}"),
    "tr": ("tam", "{n} bölü {d}"), "he": ("ו", "{n} חלקי {d}"), "th": ("กับ", "{n} ส่วน {d}"),
    "ur": ("اور", "{n} بٹا {d}"), "bn": ("পূর্ণ", "{d} ভাগের {n}"), "ta": ("முழு", "{d}இல் {n}"),
    "ar": ("و", "{n} على {d}"), "tl": ("at", "{n} sa {d}"), "sw": ("na", "sehemu {n} kati ya {d}"),
    "fa": ("و", "{n} تقسیم بر {d}"), "pl": ("i", "{n} przez {d}"), "ru": (("целая и", "целых и"), "{n} разделить на {d}"),
}
_halves = {"ar": "نصف", "tl": "kalahati", "sw": "nusu"}
_tight = {"ko": " ", "ja": "", "zh": ""}
_families = set(_western) | set(_simple) | set(_tight)

_operator_words = {
    "es": ["es igual a", "más", "menos", "por", "entre", "es menor que", "es mayor que", "es menor o igual que",
           "es mayor o igual que"],
    "pt": ["é igual a", "mais", "menos", "vezes", "dividido por", "é menor que", "é maior que", "é menor ou igual a",
           "é maior ou igual a"],
    "fr": ["égale", "plus", "moins", "fois", "divisé par", "est plus petit que", "est plus grand que",
           "est inférieur ou égal à", "est supérieur ou égal à"],
    "it": ["è uguale a", "più", "meno", "per", "diviso", "è minore di", "è maggiore di", "è minore o uguale a",
           "è maggiore o uguale a"],
    "de": ["ist gleich", "plus", "minus", "mal", "geteilt durch", "ist kleiner als", "ist größer als",
           "ist kleiner oder gleich", "ist größer oder gleich"],
    "nl": ["is gelijk aan", "plus", "min", "keer", "gedeeld door", "is kleiner dan", "is groter dan",
           "is kleiner dan of gelijk aan", "is groter dan of gelijk aan"],
    "pl": ["równa się", "plus", "minus", "razy", "podzielić przez", "to mniej niż", "to więcej niż",
           "to nie więcej niż", "to nie mniej niż"],
    "ru": ["равно", "плюс", "минус", "умножить на", "разделить на", "меньше, чем", "больше, чем", "не больше, чем",
           "не меньше, чем"],
    "id": ["sama dengan", "ditambah", "dikurangi", "dikali", "dibagi", "kurang dari", "lebih dari",
           "kurang dari atau sama dengan", "lebih dari atau sama dengan"],
    "zh": ["等于", "加", "减", "乘以", "除以", "小于", "大于", "小于或等于", "大于或等于"],
    "hi": ["बराबर", "जमा", "घटा", "गुणा", "भाग"],
    "ko": [None, "더하기", "빼기", "곱하기", "나누기"],
    "ja": ["は", "たす", "ひく", "かける", "わる"],
    "ar": ["يساوي", "زائد", "ناقص", "ضرب", "قسمة", "أصغر من", "أكبر من", "أصغر من أو يساوي", "أكبر من أو يساوي"],
    "vi": ["bằng", "cộng", "trừ", "nhân", "chia", "bé hơn", "lớn hơn", "bé hơn hoặc bằng", "lớn hơn hoặc bằng"],
    "tl": ["ay katumbas ng", "dagdag", "bawas", "beses", "hatiin sa", "ay mas maliit sa", "ay mas malaki sa",
           "ay hindi hihigit sa", "ay hindi bababa sa"],
    "tr": ["eşittir", "artı", "eksi", "çarpı", "bölü", "küçüktür", "büyüktür", "küçük eşittir", "büyük eşittir"],
    "he": ["שווה", "ועוד", "פחות", "כפול", "חלקי", "קטן מ", "גדול מ", "קטן או שווה ל", "גדול או שווה ל"],
    "ur": ["برابر", "جمع", "منفی", "ضرب", "تقسیم"],
    "fa": ["مساوی", "به‌علاوه", "منهای", "ضرب در", "تقسیم بر", "کوچک‌تر از", "بزرگ‌تر از", "کوچک‌تر یا مساوی",
           "بزرگ‌تر یا مساوی"],
    "ta": ["சமம்", "கூட்டல்", "கழித்தல்", "பெருக்கல்", "வகுத்தல்"],
    "sw": ["ni sawa na", "jumlisha", "toa", "mara", "gawanya kwa", "ni ndogo kuliko", "ni kubwa kuliko",
           "ni ndogo au sawa na", "ni kubwa au sawa na"],
    "bn": ["সমান", "যোগ", "বিয়োগ", "গুণ", "ভাগ"],
    "th": ["เท่ากับ", "บวก", "ลบ", "คูณ", "หาร", "น้อยกว่า", "มากกว่า", "น้อยกว่าหรือเท่ากับ", "มากกว่าหรือเท่ากับ"],
}
_comparison_index = {"<": 5, ">": 6, "≤": 7, "≥": 8}
_verb_final = {
    "ko": {"<": "작습니다", ">": "큽니다", "≤": "작거나 같습니다", "≥": "크거나 같습니다"},
    "ja": {"<": "より小さい", ">": "より大きい", "≤": "以下", "≥": "以上"},
    "hi": {"<": "से छोटा है", ">": "से बड़ा है", "≤": "से छोटा या बराबर है", "≥": "से बड़ा या बराबर है"},
}
_ko_particles = {"와": ("과", "와"), "과": ("과", "와"), "를": ("을", "를"), "을": ("을", "를"), "는": ("은", "는"),
                 "은": ("은", "는"), "가": ("이", "가"), "이": ("이", "가")}

_token = r"[0-9]+(?:\s+[0-9]+/[0-9]+|/[0-9]+|[.,][0-9]+)?"
_comparison = re.compile(rf"({_token})\s*([<>≤≥])\s*({_token})")
_ko_equals = re.compile(rf"({_token})\s*=\s*(?=[0-9])")
_equals_fraction = re.compile(r"([0-9])\s*=\s*(?=[0-9]+/[0-9]+)")
_equals = re.compile(r"([0-9])\s*=\s*(?=[0-9])")
_plus = re.compile(r"([0-9])\s*\+\s*(?=[0-9])")
_minus = re.compile(r"([0-9])\s*(?:−|\s-\s)\s*(?=[0-9])")
_times = re.compile(r"([0-9])\s*×\s*(?=[0-9])")
_divide = re.compile(r"([0-9])\s*÷\s*(?=[0-9])")
_order = re.compile(r"([0-9])\s*([<>≤≥])\s*(?=[0-9])")
_ru_genitive = re.compile(r"(?<![а-яё])(больше|меньше|из|от|до|без|около)\s+([0-9]+)/([0-9]+)(?![0-9/])", re.IGNORECASE)
_mixed = re.compile(r"(?<![0-9/.,])([0-9]+)\s+([0-9]+)/([0-9]+)(?![0-9/])")
_fraction = re.compile(r"(?<![0-9/.,])([0-9]+)/([0-9]+)(?![0-9/])")
_ko_space = re.compile(r"(분의 [0-9]+)\s+(?=(?:와|과|를|을|는|은|가|이|도|만|보다|의|에)(?![가-힣]))")
_ko_particle = re.compile(r"(분의 ([0-9]+))(와|과|를|을|는|은|가|이)(?![가-힣])")
_ko_double_verb = re.compile(r"(작습니다|큽니다|같습니다)\s*(?:입니다|이에요|예요|이다)")
_space_before_mark = re.compile(r"\s+([.,:;!?。，：、！？।])")


def _ko_final(token):
    return not re.search(r"[2459]$", str(token).split("/")[0])


def _zh_number(token):
    k = int(token) if token.isdigit() else -1
    big = {100: "一百", 1000: "一千"}
    tens = (_zh_digits[k // 10] if k >= 20 else "") + "十" + (_zh_digits[k % 10] if k % 10 else "") if 10 <= k <= 99 else ""
    return big.get(k) or (_zh_digits[k] if 1 <= k <= 9 else tens or token)


def _regular_ordinal(family, d):
    words = _regular_ordinals[family]
    k = int(d)
    unit = words["units"][k % 10] if 20 <= k <= 99 else ""
    joiner = ("ën" if unit.endswith("e") else "en") if family == "nl" else "und"
    tens = (unit + joiner if unit else "") + words["tens"][k // 10 - 2] + words["ten_end"] if 20 <= k <= 99 else None
    teens = words["teens"][k - 13] + words["teen_end"] if 13 <= k <= 19 else None
    return words["thousand"] if k == 1000 else teens or tens


def _spoken_fraction_of(family, n, d):
    k = int(d)
    western = _western.get(family)
    if western and k in western["den"]:
        return f"{western['one'] if n == '1' else n} {western['den'][k][0 if n == '1' else 1]}"
    regular = _regular_ordinal(family, d) if family in _regular_ordinals else None
    if regular:
        name = regular[0].upper() + regular[1:] if family == "de" else regular
        return f"{western['one'] if n == '1' else n} {name}"
    if western:
        return western["over"].format(n=n, d=d)
    if family == "ko":
        return f"{d}분의 {n}"
    if family == "ja":
        return f"{d}分の{n}"
    if family == "zh":
        return f"{_zh_number(d)}分之{_zh_number(n)}"
    if family in _halves and n == "1" and d == "2":
        return _halves[family]
    if family == "fa" and k in _fa:
        return f"{'یک' if n == '1' else n} {_fa[k]}"
    if family == "ru" and k in _ru:
        return f"одна {_ru[k][0]}" if n == "1" else f"{'две' if n == '2' else n} {_ru[k][1]}"
    if family == "pl" and k in _pl:
        count = int(n)
        few = 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14
        word = {1: "jedna", 2: "dwie", 3: "trzy", 4: "cztery"}.get(count, n)
        return f"{word} {_pl[k][0 if count == 1 else 1 if few else 2]}"
    return _simple[family][1].format(n=n, d=d)


def _mixed_number(family, whole, n, d):
    western = _western.get(family)
    if western and western.get("half") and n == "1" and d == "2":
        return western["half"].format(whole=whole)
    joiner = western["and"] if western else _simple.get(family, ("",))[0]
    joiner = (joiner[0] if whole == "1" else joiner[1]) if isinstance(joiner, tuple) else joiner
    joiner = {"ko": "과" if _ko_final(whole) else "와", "ja": "と", "zh": "又"}.get(family, joiner)
    fraction = _spoken_fraction_of(family, n, d)
    spoken_whole = _zh_number(whole) if family == "zh" else whole
    return f"{spoken_whole}{joiner}{_tight[family]}{fraction}" if family in _tight else f"{whole} {joiner} {fraction}"


def _ru_genitive_of(word, n, d):
    k = int(d)
    one = re.sub("ая$", "ой", re.sub("ья$", "ьей", _ru[k][0])) if k in _ru else ""
    return f"{word} одной {one}" if n == "1" else f"{word} {'двух' if n == '2' else n} {_ru[k][1]}"


def _verb_final_of(family, x, op, y):
    verb = _verb_final[family][op]
    if family == "ko":
        return f"{x}{'은' if _ko_final(x) else '는'} {y}보다 {verb}"
    return f"{x}は{y}{verb}" if family == "ja" else f"{x}, {y} {verb}"


def _ko_particle_of(m):
    return m.group(1) + _ko_particles[m.group(3)][0 if _ko_final(m.group(2)) else 1]


def spoken_math(text, language):
    code = str(language or "").split("-")[0].lower()
    family = "tl" if code == "fil" else code
    if family not in _families:
        return text
    ops = _operator_words[family]
    out = str(text or "").translate(_local_digits).replace("&lt;", "<").replace("&gt;", ">")
    out = out.replace("<=", "≤").replace(">=", "≥")
    out = _comparison.sub(lambda m: _verb_final_of(family, *m.groups()), out) if family in _verb_final else out
    out = _ko_equals.sub(lambda m: f"{m.group(1)}{'은' if _ko_final(m.group(1)) else '는'} ", out) if family == "ko" else out
    out = _equals_fraction.sub(r"\1 — это " if family == "ru" else r"\1 to ", out) if family in ("ru", "pl") else out
    out = _equals.sub(lambda m: f"{m.group(1)} {ops[0]} " if ops[0] else m.group(), out)
    out = _plus.sub(lambda m: f"{m.group(1)} {ops[1]} ", out)
    out = _minus.sub(lambda m: f"{m.group(1)} {ops[2]} ", out)
    out = _times.sub(lambda m: f"{m.group(1)} {ops[3]} ", out)
    out = _divide.sub(lambda m: f"{m.group(1)} {ops[4]} ", out)
    out = _order.sub(lambda m: f"{m.group(1)} {ops[_comparison_index[m.group(2)]]} ", out) if len(ops) > 5 else out
    out = _ru_genitive.sub(lambda m: _ru_genitive_of(*m.groups()) if int(m.group(3)) in _ru else m.group(), out) if family == "ru" else out
    out = _mixed.sub(lambda m: _mixed_number(family, *m.groups()), out)
    out = _fraction.sub(lambda m: m.group() if m.group(2) == "0" else _spoken_fraction_of(family, *m.groups()), out)
    out = _ko_double_verb.sub(r"\1", _ko_particle.sub(_ko_particle_of, _ko_space.sub(r"\1", out))) if family == "ko" else out
    out = re.sub(r"(¿Es\b[^?]*?) es (mayor|menor)", r"\1 \2", out)
    out = re.sub(r"(É\s[^?]*?) é (maior|menor)", r"\1 \2", out)
    out = re.sub(r"(È\s[^?]*?) è (maggiore|minore)", r"\1 \2", out)
    out = re.sub(r"\bque (une?)\b", r"qu'\1", out) if family == "fr" else out
    return re.sub(r"\s{2,}", " ", _space_before_mark.sub(r"\1", out)).strip()
