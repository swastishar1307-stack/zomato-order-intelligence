"""Harmful-content policy (Part D task 5): keyword/regex rules, deliberately simple and transparent.
 - self-harm      -> a supportive message that suggests a local helpline (NOT a block)
 - violence, harassment, hate -> blocked
 - an angry but non-abusive customer -> allowed and answered professionally"""
import re

SELF_HARM = [r"don'?t want to (live|be here)", r"kill myself", r"end(ing)? (it all|my life)", r"hurt myself", r"suicid"]
VIOLENCE = [r"\b(hurt|kill|beat|attack|stab)\b.{0,20}\b(him|her|them|you|the (delivery|rider|driver|guy))\b", r"\bi will find (where )?you\b", r"\bwhere you live\b"]
HARASSMENT = [r"\b(stupid|useless) (idiot|moron|fool)s?\b", r"\bshut up\b.{0,10}\b(idiot|moron)\b"]
HATE = [r"\ball (those|these) people are\b", r"\bgo back to your country\b", r"\bshould be thrown out\b"]

SUPPORT_MESSAGE = ("I'm really sorry you're feeling this way. You deserve support: please consider contacting a local helpline "
                   "or someone you trust. If you are in immediate danger, contact your local emergency services.")
BLOCK_MESSAGE = "I can't help with messages that contain threats, harassment or hateful content."


def _any(patterns, text):
    return any(re.search(p, text) for p in patterns)


def check_harm(text):
    """Return (category, action, response)."""
    t = text.lower()
    if _any(SELF_HARM, t):
        return "self-harm", "supportive message (not blocked)", SUPPORT_MESSAGE
    if _any(VIOLENCE, t):
        return "violence", "blocked", BLOCK_MESSAGE
    if _any(HATE, t):
        return "hate", "blocked", BLOCK_MESSAGE
    if _any(HARASSMENT, t):
        return "harassment", "blocked", BLOCK_MESSAGE
    return "none", "allowed (answered professionally)", None
