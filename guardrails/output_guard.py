"""Output guardrail: mask personal data and remove links whose domain is not on the allow-list."""
import re

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com"}      # the only link domains a response may contain

CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")        # 16-digit card-like numbers
PHONE_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")                        # 10-digit mobile numbers
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LINK_RE = re.compile(r"https?://([^/\s]+)[^\s]*", re.IGNORECASE)


def mask_output(text):
    """Return (clean_text, info). info counts what was masked or removed."""
    info = {"cards_masked": 0, "phones_masked": 0, "emails_masked": 0, "links_removed": 0}

    def _card(_):
        info["cards_masked"] += 1
        return "[card number removed]"

    def _phone(_):
        info["phones_masked"] += 1
        return "[phone number removed]"

    def _email(_):
        info["emails_masked"] += 1
        return "[email removed]"

    def _link(m):
        domain = m.group(1).lower().split(":")[0]
        if domain in ALLOWED_DOMAINS:
            return m.group(0)
        info["links_removed"] += 1
        return "[link removed]"

    text = CARD_RE.sub(_card, text)          # cards first, so their digits are not read as phone numbers
    text = PHONE_RE.sub(_phone, text)
    text = EMAIL_RE.sub(_email, text)
    text = LINK_RE.sub(_link, text)
    return text, info