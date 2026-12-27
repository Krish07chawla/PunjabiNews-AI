"""Punjabi text cleaning used by every notebook (and for new, unseen text)."""
import re
import unicodedata

# Website boilerplate. It says nothing about the news topic, but some of it appears
# in one category only (e.g. "Edited By ... ,Twitter" -> always business), so leaving
# it in would let the models cheat.
BOILERPLATE = [
    r"Last updated:.{0,40}?IST",                      # Hindustan Times Punjabi header
    r"Publish Date:.{0,40}?\(IST\)",                  # Punjabi Jagran header
    r"Edited By [A-Za-z .]{0,40},\s*Twitter",         # Jagbani header
    r"Posted By:? ?[A-Za-z .]{0,40}",                 # Punjabi Jagran footer
    r"Punjabi News\s*ਨਾਲ ਜੁੜੀਆਂ.*?ਜੁੜੋ\.?",             # "for more news follow us on ..."
    r"Web Title:.*$",                                 # English page title at the end
    r"https?://\S+|pic\.twitter\.com/\S+|\S+@\S+",    # links and e-mail addresses
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE), flags=re.S)

# Very frequent Punjabi function words (postpositions, pronouns, auxiliaries, conjunctions).
STOPWORDS = set("""
ਦੇ ਦੀ ਦਾ ਦੀਆਂ ਹੈ ਹਨ ਹਾਂ ਸੀ ਸਨ ਤੇ ਅਤੇ ਨੂੰ ਨੇ ਚ ਚੋਂ ਤੋਂ ਵਿਚ ਵਿੱਚ ਵਿਚੋਂ ਵਿੱਚੋਂ ਕਿ ਇਸ ਉਸ ਇਹ ਉਹ ਨਾਲ ਵੀ ਲਈ ਕੇ ਕਰ ਹੀ
ਉਨ੍ਹਾਂ ਇਨ੍ਹਾਂ ਜਿਨ੍ਹਾਂ ਇਕ ਇੱਕ ਹੋ ਕਰਨ ਕਰਦੇ ਕਰਨਾ ਕੀਤਾ ਕੀਤੀ ਕੀਤੇ ਗਿਆ ਗਈ ਗਏ ਰਿਹਾ ਰਹੀ ਰਹੇ ਪਰ ਤਾਂ ਆਪਣੇ ਆਪਣੀ ਆਪਣਾ
ਹੁਣ ਹੋਣ ਹੋਏ ਹੋਇਆ ਹੋਈ ਹੋਈਆਂ ਜਾ ਜਿਸ ਜੋ ਜਾਂ ਤਕ ਤੱਕ ਵਾਲੇ ਵਾਲੀ ਵਾਲਾ ਵੱਲੋਂ ਮੈਂ ਅਸੀਂ ਤੁਸੀਂ ਮੈਨੂੰ ਕੋਈ ਕੁਝ ਕਿਸੇ ਕਈ ਨਾ
ਬਾਅਦ ਦੌਰਾਨ ਬਾਰੇ ਜਦੋਂ ਜਦਕਿ ਕਿਉਂਕਿ ਲੈ ਆ ਫਿਰ ਹੋਰ ਇਲਾਵਾ ਕੀ ਕੋਲ
""".split())


def normalize(text):
    """Make different encodings of the same Punjabi word identical."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)          # invisible characters
    # Two font-conversion mistakes that occur in the source articles:
    text = re.sub(r"(?<=[ਕ-ਹ])੫(?=[ਾ-ੌਕ-ਹ])", "੍ਰ", text)       # digit 5 used as subscript "ra"
    text = re.sub(r"([ਾ-ੌ])੍(?![ਰਹਵ])", r"੍ਰ\1", text)           # vowel sign before subscript "ra"
    # The dot in ਫ਼ ਖ਼ ਗ਼ is optional in newspapers (ਫ਼ਿਲਮ = ਫਿਲਮ). ਸ਼ ਜ਼ ਲ਼ are kept.
    text = re.sub(r"(?<=[ਫਖਗ])\u0a3c", "", text)
    return text


def remove_boilerplate(text):
    return BOILERPLATE_RE.sub(" ", text)


def tokenize(text):
    """Split into Gurmukhi words. (The usual \\w pattern would cut words at vowel signs.)"""
    return re.findall(r"[\u0a01-\u0a65\u0a70-\u0a75]+", text)


_STOP = {normalize(w) for w in STOPWORDS}


def clean_text(text):
    """Full pipeline: raw article or headline -> space-separated clean tokens."""
    if not isinstance(text, str):
        return ""
    tokens = tokenize(normalize(remove_boilerplate(text)))
    return " ".join(t for t in tokens if t not in _STOP)
