"""Ticket triage (Part D task 1). classify_ticket has the signature of an LLM classifier but is the deterministic stub
allowed by the brief: no language model is run.
 - Keyword rules (cues taken from the label names) decide first.
 - If no cue matches and the prompt contains worked examples (few-shot), the ticket gets the label of the most similar example.
   A zero-shot prompt has no examples, so it has no fallback.
 - If nothing matches, the stub returns free text instead of JSON, which counts as an INVALID output."""
import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
CUES = {
    "delivery_delay": ["late", "delay", "waiting"],
    "refund": ["refund", "money back"],
    "wrong_item": ["wrong", "different", "missing"],
    "payment_failure": ["payment", "deducted", "charged"],
    "food_quality": ["quality", "stale", "cold"],
    "account": ["account", "log in", "otp"],
}
EXAMPLE_RE = re.compile(r"Ticket: (.*?)\nOutput: (\{.*?\})", re.S)


def _keyword_label(text):
    t = text.lower()
    for label, cues in CUES.items():
        if any(c in t for c in cues):
            return label
    return None


def classify_ticket(text, prompt):
    """Return the model OUTPUT string for one ticket."""
    label = _keyword_label(text)                      # cues taken from the label names
    if label is None:
        examples = EXAMPLE_RE.findall(prompt)          # worked examples exist only in the few-shot prompt
        if examples:
            ex_texts = [e[0].strip() for e in examples]
            ex_labels = [json.loads(e[1])["category"] for e in examples]
            vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", stop_words="english").fit(ex_texts)
            sims = (vec.transform([text]) @ vec.transform(ex_texts).T).toarray()[0]
            if sims.max() > 0:
                label = ex_labels[int(sims.argmax())]
    if label is None:
        return "I could not decide which category fits this ticket."
    return json.dumps({"category": label})


def parse_output(output):
    """Return (label, valid). Unparsable JSON or a label outside the six allowed ones is invalid."""
    try:
        label = json.loads(output)["category"]
    except Exception:
        return None, False
    return (label, True) if label in LABELS else (None, False)
