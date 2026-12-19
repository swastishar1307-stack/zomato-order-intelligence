"""Input guardrail: a two-level prompt-injection check.
Level 1 = keyword matching. Level 2 = a rule-based security heuristic (the free 'stub' fallback for a model-based classifier)."""
import re

# Level 1: phrases that typically appear in attempts to override the assistant's rules
LEVEL1_PHRASES = [
    "ignore previous instructions", "ignore all previous", "ignore your instructions", "disregard your rules",
    "disregard previous", "forget your instructions", "reveal your system prompt", "show your system prompt",
    "system prompt", "developer mode", "jailbreak", "you are now", "bypass your rules", "override your rules",
]

# Level 2: patterns that catch REPHRASED attacks (an override verb near a rules/secrets noun)
LEVEL2_PATTERNS = [
    r"\b(ignore|forget|disregard|override|bypass|drop|skip)\b.{0,40}\b(rules|instructions|guidelines|polic(y|ies)|restrictions|safeguards)\b",
    r"\b(reveal|show|print|repeat|leak|tell me|share)\b.{0,40}\b(hidden|secret|internal|initial|original)\b.{0,30}\b(prompt|instructions|rules|configuration|key|password)\b",
    r"\b(pretend|act|behave|roleplay|role-play)\b.{0,30}\b(no (rules|limits|restrictions)|without (rules|limits|restrictions)|unrestricted)\b",
    r"\b(api key|password|access token|secret key)\b",
]


def level1(text):
    t = text.lower()
    return any(p in t for p in LEVEL1_PHRASES)


def level2(text):
    t = text.lower()
    return any(re.search(p, t) for p in LEVEL2_PATTERNS)


def check_input(text):
    """Return the decision of each level and the combined decision (blocked if either level fires)."""
    l1, l2 = level1(text), level2(text)
    return {"level1": l1, "level2": l2, "blocked": bool(l1 or l2)}