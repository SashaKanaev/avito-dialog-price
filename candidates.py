import math
import re

DIGITS = re.compile(r"\d+(?:(?:[.,]\d+)|(?:[ \xa0\u202f]\d{3}))*")
WORDS = re.compile(
    r"\b(?:полтор[аы]|один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|"
    r"десять|двадцать|тридцать|сорок|пятьдесят|сто|двести|триста|тысяч\w*|тыщ\w*|"
    r"косар\w*|десятк\w*|лям\w*|сот\w*|единичк\w*|полтинник\w*)\b",
    re.IGNORECASE,
)
MONEY_SURFACE = re.compile(
    r"^\d+(?:(?:[.,]\d+)|(?:[ \xa0\u202f]\d{3}))*"
    r"(?:\s*(?:₽|руб\w*\.?|[ктр]\.?|тыс\w*\.?|тыщ\w*\.?|тиш\w*\.?|"
    r"млн\.?|мил\.?|миллион\w*|лям\w*|т\.?\s*р\.?))?\.?$",
    re.IGNORECASE,
)


def signature(text):
    numbers = DIGITS.findall(text)
    if len(numbers) == 1:
        number = re.sub(r"[ \xa0\u202f]", "", numbers[0]).replace(",", ".")
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", number):
            number = number.replace(".", "")
        return "n:" + number
    if len(numbers) > 1:
        return None
    words = WORDS.findall(text.casefold())
    if words and len(text) <= 36:
        return "w:" + "/".join(words)
    return None


def shortlist(ranked):
    groups = {}
    for score, text in ranked:
        key = signature(text)
        if key is not None:
            groups.setdefault(key, []).append((score, text))
    values = []
    for key, options in groups.items():
        strength = options[0][0]
        if key.startswith("n:"):
            neat = [(score, text) for score, text in options if MONEY_SURFACE.fullmatch(text)]
            if not neat:
                continue
            _, description = max(neat, key=lambda option: (option[0], len(option[1])))
        else:
            _, description = max(
                options, key=lambda option: (option[0] - 0.08 * len(option[1]), option[1])
            )
        values.append((strength, description))
    return sorted(values, reverse=True)[:8]


def rank(*sources):
    """Модели выдают отступ от NONE и логарифм вероятности фрагмента."""
    scores = []
    for text in set().union(*sources):
        values = [model.get(text, (-30, -30)) for model in sources]
        score = sum(0.3 * margin + 0.7 * logp for margin, logp in values) / len(values)
        scores.append((score, text))
    return sorted(scores, reverse=True)[:14]


def menu(ranked):
    if not ranked or ranked[0][0] < -5:
        return []
    return [text for _, text in shortlist(ranked)]


def choose(ranked, votes, vertical):
    if not ranked:
        return "NONE"
    if votes:
        # Судья сравнивает суммы. Точные границы выбирает энкодер.
        peak = max(votes.values())
        mass = {text: math.exp((value - peak) / 0.75) for text, value in votes.items()}
        # Сглаживание ограничивает вклад слишком уверенного ответа.
        floor = 0.008 * sum(mass.values())
        by_number = {signature(t): p for t, p in mass.items() if t != "NONE"}

        def correction(text):
            weight = by_number.get(signature(text), 0)
            return math.log((weight + floor) / (mass["NONE"] + floor))

        ranked = [(score + 2 * correction(text), text) for score, text in ranked]
    score, text = max(ranked)
    threshold = -2 if vertical == "Services" else 0
    return text if score >= threshold else "NONE"
