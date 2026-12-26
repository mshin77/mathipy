"""Relations the wording of an item encodes."""

import re
from collections import Counter

from mathipy.cohesion import split_sentences
from mathipy.utils import consume_phrases

relational_terms: dict[str, list[str]] = {

    "rate": ["per", "for every", "for each", "apiece"],

}

number_words = ["zero", "one", "two", "three", "four", "five", "six", "seven",
                "eight", "nine", "ten", "eleven", "twelve", "twenty", "thirty",
                "forty", "fifty", "hundred", "thousand"]

ordinal_words = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh",
                 "eighth", "ninth", "tenth", "eleventh", "twelfth", "twentieth",
                 "last", "next"]

fraction_words = ["half", "halves", "third", "fourth", "quarter", "fifth",
                  "sixth", "seventh", "eighth", "ninth", "tenth", "twelfth", "hundredth"]

polysemous_words = ["mean", "product", "power", "base", "root", "plane", "right",
            "odd", "even", "volume", "face", "degree", "times", "difference",
            "expression", "operation", "rational", "irrational", "natural", "real",
            "positive", "negative", "order", "range", "mode", "factor", "term",
            "prime", "point", "line", "set", "value", "solution"]

_comparatives = ["less", "fewer", "more", "greater", "smaller", "larger",
                 "shorter", "longer", "taller", "heavier", "lighter",
                 "faster", "slower", "older", "younger"]

_comparison = re.compile(
    r"\b(?:" + "|".join(_comparatives) + r")\b(?:\s+\w+){0,3}?\s+than\b", re.I)

_comparison_question = re.compile(
    r"\bhow\s+(?:many|much)\s+(?:" + "|".join(_comparatives) + r")\b", re.I)

_comparison_both = re.compile(
    r"\bhow\s+(?:many|much)\s+(?:" + "|".join(_comparatives) + r")\b(?:\s+\w+){0,3}?\s+than\b", re.I)

_multiplicative = re.compile(
    r"\b(?:\d+(?:\.\d+)?|" + "|".join(number_words) + r"|several|many)\s+times\s+(?=(?:as|the|an?|that|what|larger|greater|smaller|longer"
    r"|shorter|more|less|heavier|taller|faster|older|\d+(?:\.\d+)?|[b-z])\b)"
    r"|\btimes\s+as\s+\w+\b"
    r"|\btimes\s+(?:larger|greater|smaller|longer|shorter|more|less)\b"
    r"|\b(?:twice|double|triple|quadruple|half)\s+(?:as|the|that)\b", re.I)

_division = re.compile(
    r"\bdivid(?:e|es|ed|ing|ing)\b|\bdivision\b|\bquotient\b"
    r"|\b(?:shared?|split|distribute[ds]?)\b(?:\s+\w+){0,4}?\s+"
    r"(?:equally|evenly|among|between|into)\b"
    r"|\bhow many (?:groups|sets|bags|boxes|piles)\b"
    r"|\beach\s+\w+\s+(?:gets|receives|has)\b", re.I)

_quantity_before = re.compile(
    r"\b(?:\d+(?:\.\d+)?|" + "|".join(number_words) + r")\b"
    r"(?:\s+\w+){0,2}?\s+"
    r"(?:" + "|".join(_comparatives) + r")\b(?:\s+\w+){0,3}?\s+than\b", re.I)
_than_phrase = re.compile(r"\bthan\b((?:\s+(?!(?:and|or|but)\b)[\w'$,.-]*\w){0,4})", re.I)
_question_word = (r"(?:how|what|which|who|find|determine|show|explain|write|tell|estimate"
                  r"|calculate|compute|identify)")
_question_start = re.compile(r"^" + _question_word + r"\b", re.I)
_question_parts = re.compile(r"^(.*?)\b" + _question_word + r"\b(.*)$", re.I | re.S)
_given_lead = re.compile(r"^\s*(?:if|when|given|suppose|since|assume|using)\b", re.I)
_last_word = re.compile(r"\w+\W*$")
_compared_noun = re.compile(r"\b(?:" + "|".join(_comparatives) + r")\b([^.,;:?!]*?)\bthan\b", re.I)
_function_words = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is", "are",
                   "was", "were", "be", "has", "have", "had", "does", "do", "did", "each", "every",
                   "his", "her", "their", "its", "this", "that", "these", "those", "there", "it",
                   "after", "before", "than"}
_part_words = ["fraction", "percent", "percentage", "part", "portion"] + fraction_words
_part_whole = re.compile(
    r"\b(?:" + "|".join(_part_words) + r")s?\s+of\b"
    r"|(?:%|\b\d+/\d+)\s+of\b"
    r"|\bout\s+of\b"
    r"|\b(?:\d+|" + "|".join(number_words) + r")\s+of\s+(?:the|these|those)\b(?!\s+following)",
    re.I)
_distribution = re.compile(
    r"(?<!\bfor )\b(?:each|every)\s+(?:\w+\s+){0,4}?"
    r"(?:has|have|gets|costs?|holds?|contains?|weighs?|receives?|is|are)\b"
    r"|\bin\s+(?:each|every)\b", re.I)
_instruction_each = re.compile(
    r"\bfor each (?=(?:statement|expression|question|part|answer|reason|sentence|equation|item|problem)\b)", re.I)
_time_second = re.compile(
    r"\b(?:\d+(?:\.\d+)?|per|" + "|".join(number_words) + r")\s+second\b|\bsecond\s+per\b")
_ordinal_suffix = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.I)
_slash_fraction = re.compile(r"\b\d+\s*/\s*\d+\b")
_slash_date = re.compile(r"\b(?:on|until|through|since|dated?)\s+((?:1[0-2]|0?[1-9])\s*/\s*(?:3[01]|[12]\d|0?[1-9]))\b(?!\s+of\b)", re.I)
_nominal = re.compile(r"\b(?:number|room|page|problem|item|question|bus|route|"
                      r"channel|line)\s+\d+\b", re.I)
_integer = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+(?:\.\d+)?\b")
_fraction_word_set = "|".join(sorted(fraction_words, key=len, reverse=True))
_word_fraction = re.compile(
    r"\b(?:" + "|".join(number_words) + r")[\s-]+(?:" + _fraction_word_set + r")s?\b"
    r"|\ba\s+(?:" + _fraction_word_set + r")\s+of\b")
_bare_half = re.compile(r"\bhalf\b(?!\s+past\b)")
_months = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_year = re.compile(
    r"\b(?:in|years?|since|during|until|through|from|between|" + _months + r"(?:\s+\d{1,2},)?)"
    r"\s+(?:19|20)\d{2}\b(?!\s+(?:[a-z]+s|people|feet|children|men|women)\b)"
    r"(?:\s*(?:to|and|through|-|–)\s*(?:19|20)\d{2}\b)?", re.I)


def _count(text: str, phrases: list[str]) -> int:
    lowered = text.lower()
    return sum(len(re.findall(r"\b" + re.escape(p) + r"\b", lowered)) for p in phrases)


def _content_words(text: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", text.lower())) - _function_words - set(_comparatives) - set(number_words)
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words}


def relational_features(text: str) -> dict[str, int]:
    """Counts of the relations the wording encodes, and of inconsistent comparisons.

    ``rel_order_reversed`` counts comparison statements ("Ann has 5 more than Ben")
    whose referent, the quantity after "than", is what the question asks for while
    the subject is not, so the relational term points the opposite way from the
    operation needed (inconsistent language; Lewis & Mayer, 1987). A question is the
    part of a sentence from its question word (how, what, which, who, find, show,
    explain, ...) on; a clause before it that opens with "if", "when" or "given" is
    read as a statement, so "If Ann has 5 more than Ben, how many does Ben have?"
    counts, and "If L is the length, what is the width?" asks for the width. The
    subject is the words before the quantity without the verb next to it ("Jo read
    5 more books" gives Jo); when nothing else precedes the quantity ("There is one
    more riser than tread"), the noun after the comparative is the subject. A
    comparison with no question in the text, or whose subject is asked for too, is
    not counted."""
    text = text or ""
    hits = consume_phrases(_instruction_each.sub(" ", text), [t for terms in relational_terms.values() for t in terms])
    counts = {f"rel_{name}": sum(hits.get(t, 0) for t in terms)
              for name, terms in relational_terms.items()}
    counts["rel_part_whole"] = len(_part_whole.findall(text))
    counts["rel_distribution"] = len(_distribution.findall(text))
    counts["rel_comparison"] = (len(_comparison.findall(text))
                                + len(_comparison_question.findall(text))
                                - len(_comparison_both.findall(text)))
    counts["rel_multiplicative"] = len(_multiplicative.findall(text))
    counts["rel_division"] = len(_division.findall(text))
    sentences = [s for line in text.splitlines() for s in split_sentences(line)]
    questions = [s for s in sentences if s.rstrip().endswith("?") or _question_start.match(s)]
    parts = [_question_parts.match(q) for q in questions]
    leads = [m.group(1) if m else "" for m in parts]
    asked = [m.group(2) if m else q for m, q in zip(parts, questions)]
    question_words = _content_words(" ".join(asked + [lead for lead in leads if not _given_lead.match(lead)]))
    statements = [s for s in sentences if s not in questions] + leads
    comparisons = [(_content_words(_last_word.sub("", s[:m.start()]))
                    or _content_words(_compared_noun.search(s, m.start()).group(1)),
                    _content_words(_than_phrase.search(s, m.start()).group(1)))
                   for s in statements for m in _quantity_before.finditer(s)]
    counts["rel_order_reversed"] = sum(
        bool((referent - subject) & question_words) and not (subject - referent) & question_words
        for subject, referent in comparisons)
    counts["rel_total"] = sum(v for k, v in counts.items() if k != "rel_order_reversed")
    return counts


def number_features(text: str) -> dict[str, int]:
    """Numbers split by what they do: count, index, name a part, or identify (Woodin & Winter, 2024)."""
    text = text or ""
    lowered = text.lower()

    dates = len(_slash_date.findall(text))
    undated = _slash_date.sub(" ", text)
    labeled = len(_nominal.findall(undated))
    nominal = labeled + dates
    ordinal = (len(_ordinal_suffix.findall(text))
               + _count(_time_second.sub(" | ", _word_fraction.sub(" | ", lowered)), ordinal_words))
    fraction = (len(_slash_fraction.findall(undated)) + len(_word_fraction.findall(lowered))
                + len(_bare_half.findall(_word_fraction.sub(" ", lowered))))

    digits = [m.group(0) for m in _integer.finditer(undated)]
    consumed = labeled + len(_slash_fraction.findall(undated)) * 2
    cardinal = max(0, len(digits) - consumed)

    counted_text = _year.sub(" ", _nominal.sub(" ", _slash_fraction.sub(" ", undated)))
    counted = [m.group(0) for m in _integer.finditer(counted_text)]
    values = [float(d.replace(",", "")) for d in counted if "." not in d and ":" not in d]
    return {"num_cardinal": cardinal,
            "num_ordinal": ordinal,
            "num_fraction": fraction,
            "num_nominal": nominal,
            "num_round": sum(1 for v in values if v and (v % 10 == 0 or v % 25 == 0)),
            "num_total": cardinal + ordinal + fraction + nominal}


def polysemy_features(text: str) -> dict[str, int]:
    """Everyday words carrying a distinct mathematical sense."""
    lowered = (text or "").lower()
    found = Counter()
    for word in polysemous_words:
        hits = len(re.findall(r"\b" + word + r"s?\b", lowered))
        if hits:
            found[word] = hits
    return {"polysemy_count": sum(found.values()), "polysemy_unique": len(found)}


def register_features(text: str) -> dict[str, int]:
    """Every register measure for one item."""
    return {**relational_features(text), **number_features(text),
            **polysemy_features(text)}
