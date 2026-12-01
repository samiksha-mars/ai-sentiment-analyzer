"""Rule-based sentiment analyzer with negation and intensifier handling."""

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_LEXICON = Path(__file__).with_name("lexicon.json")

NEGATIONS = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
             "cannot", "cant", "dont", "doesnt", "didnt", "isnt", "wasnt", "arent",
             "wont", "wouldnt", "shouldnt", "couldnt", "aint", "hardly"}
MODIFIERS = {"very": 1.5, "really": 1.4, "extremely": 1.8, "so": 1.3, "super": 1.5,
             "incredibly": 1.8, "absolutely": 1.6, "totally": 1.4, "quite": 1.2,
             "slightly": 0.5, "somewhat": 0.7, "barely": 0.4, "kinda": 0.7}
NEGATION_WINDOW = 3
NEGATION_FACTOR = -0.75
EXCLAMATION_BOOST = 0.3
MAX_EXCLAMATIONS = 3
THRESHOLD = 0.5

TOKEN_RE = re.compile(r"[a-z'’]+")
SENTENCE_END_RE = re.compile(r"[.!?]+(?=\s|$)")


def tokenize(text):
    """Lowercase words with apostrophes removed ("don't" -> "dont")."""
    return [re.sub("['’]", "", t) for t in TOKEN_RE.findall(text.lower())]


def load_lexicon(path=DEFAULT_LEXICON):
    """Load a JSON object mapping words to numeric scores."""
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: invalid JSON ({e})") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: lexicon must be a JSON object mapping words to scores")
    try:
        return {word.lower(): float(score) for word, score in data.items()}
    except (TypeError, ValueError):
        raise ValueError(f"{path}: every lexicon score must be a number") from None


class SentimentAnalyzer:

    def __init__(self, lexicon=None):
        self.lexicon = lexicon if lexicon is not None else load_lexicon()

    def score(self, text):
        """Return the raw sentiment score of the text (positive > 0 > negative)."""
        total = 0.0
        # Negations and modifiers only reach words in their own sentence.
        for sentence in SENTENCE_END_RE.split(text):
            tokens = tokenize(sentence)
            for i, token in enumerate(tokens):
                value = self.lexicon.get(token)
                if value is None:
                    continue
                if i > 0 and tokens[i - 1] in MODIFIERS:
                    value *= MODIFIERS[tokens[i - 1]]
                window = tokens[max(0, i - NEGATION_WINDOW):i]
                if any(word in NEGATIONS for word in window):
                    value *= NEGATION_FACTOR
                total += value

        exclamations = min(text.count("!"), MAX_EXCLAMATIONS)
        if total > 0:
            total += exclamations * EXCLAMATION_BOOST
        elif total < 0:
            total -= exclamations * EXCLAMATION_BOOST
        return round(total, 3)

    def label(self, text):
        """Return 'positive', 'negative' or 'neutral'."""
        return label_for(self.score(text))

    def analyze(self, text):
        value = self.score(text)
        return {"text": text, "score": value, "label": label_for(value)}


def label_for(value):
    if value >= THRESHOLD:
        return "positive"
    if value <= -THRESHOLD:
        return "negative"
    return "neutral"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score the sentiment of text.")
    parser.add_argument("text", nargs="?", help="text to analyze")
    parser.add_argument("-f", "--file", help="analyze each line of a file")
    parser.add_argument("--lexicon", default=DEFAULT_LEXICON, help="path to a JSON lexicon")
    args = parser.parse_args(argv)

    try:
        analyzer = SentimentAnalyzer(load_lexicon(args.lexicon))
        if args.text is not None:
            lines = [args.text]
        elif args.file:
            with open(args.file, encoding="utf-8") as f:
                lines = f.read().splitlines()
        else:
            lines = sys.stdin.read().splitlines()
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    for line in filter(str.strip, lines):
        result = analyzer.analyze(line)
        print(f"{result['label']:<8} {result['score']:+6.2f}  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
