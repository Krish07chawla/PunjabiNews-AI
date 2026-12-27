"""Punjabi text cleaning, used by every notebook, the training scripts and the website."""
import re
import unicodedata

# Website boilerplate. It says nothing about the topic, but some of it appears in one
# category or one newspaper only, so leaving it in would let the models cheat.
BOILERPLATE = [
    # AI4Bharat sources (Hindustan Times Punjabi, Punjabi Jagran, Jagbani)
    r"Last updated:.{0,40}?IST",
    r"Publish Date:.{0,40}?\(IST\)",
    r"Edited By [A-Za-z .]{0,40},\s*Twitter",
    r"Posted By:? ?[A-Za-z .]{0,40}",
    r"Punjabi News\s*ਨਾਲ ਜੁੜੀਆਂ.*?ਜੁੜੋ\.?",
    r"Web Title:.*$",
    # Varta sources
    r"Education Loan Information:.*$",                          # ABP: education pages only
    r"ਪੰਜਾਬੀ '?ਚ ਤਾਜ਼ਾ ਖ਼?ਬਰਾਂ ਪੜ੍ਹਨ ਲਈ.{0,40}?ਡਾਊਨਲੋਡ(?: ਕਰੋ)?\s*:?",
    r"(?:Android|Iphone|iOS) ਫੋਨ ਲਈ ਕਲਿਕ ਕਰੋ|Iphone ਲਈ ਕਲਿਕ ਕਰੋ",
    r"Main Menu For Advertisement.*$|ਸਾਨੂੰ ਦੁੱਖ ਹੈ ਕਿ ਤੁਸੀਂ opt-out.*$|Subscribe Now!.*$",
    r"ਨੋਟ\s*[-:].{0,120}$|ਇਸ ਖ਼?ਬਰ (?:ਬਾਰੇ|ਸਬੰਧੀ|'ਤੇ).{0,90}$",       # Jagbani: "leave a comment"
    r"View this post on Instagram|A post shared by.{0,80}?(?:\(@[^)]*\)|$)",
    r"(?:Get the latest updates here|Click here to get the latest updates).{0,80}",
    r"Summary in English:.*$|\[caption[^\]]*\]|\[/caption\]|-\s*PTC News|ਹਿੰਦੁਸਥਾਨ ਸਮਾਚਾਰ/\S+",
    r"\S+ (?:ਡੈਸਕ|ਬਿਊਰੋ)\b",                                     # "Business Desk", "Sports Bureau" bylines
    r"<[^>]{1,300}>|\b(?:class|style|align|width|id|data-[a-z]+)=\"[^\"]*\"?",   # left-over HTML
    r"https?://\S+|pic\.twitter\.com/\S+|\S+@\S+|www\.\S+",      # links and e-mail addresses
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE), flags=re.S | re.I)

# Very frequent Punjabi function words
STOPWORDS = set("""
ਦੇ ਦੀ ਦਾ ਦੀਆਂ ਹੈ ਹਨ ਹਾਂ ਸੀ ਸਨ ਤੇ ਅਤੇ ਨੂੰ ਨੇ ਚ ਚੋਂ ਤੋਂ ਵਿਚ ਵਿੱਚ ਵਿਚੋਂ ਵਿੱਚੋਂ ਕਿ ਇਸ ਉਸ ਇਹ ਉਹ ਨਾਲ ਵੀ ਲਈ ਕੇ ਕਰ ਹੀ
ਉਨ੍ਹਾਂ ਇਨ੍ਹਾਂ ਜਿਨ੍ਹਾਂ ਇਕ ਇੱਕ ਹੋ ਕਰਨ ਕਰਦੇ ਕਰਨਾ ਕੀਤਾ ਕੀਤੀ ਕੀਤੇ ਗਿਆ ਗਈ ਗਏ ਰਿਹਾ ਰਹੀ ਰਹੇ ਪਰ ਤਾਂ ਆਪਣੇ ਆਪਣੀ ਆਪਣਾ
ਹੁਣ ਹੋਣ ਹੋਏ ਹੋਇਆ ਹੋਈ ਹੋਈਆਂ ਜਾ ਜਿਸ ਜੋ ਜਾਂ ਤਕ ਤੱਕ ਵਾਲੇ ਵਾਲੀ ਵਾਲਾ ਵੱਲੋਂ ਮੈਂ ਅਸੀਂ ਤੁਸੀਂ ਮੈਨੂੰ ਕੋਈ ਕੁਝ ਕਿਸੇ ਕਈ ਨਾ
ਬਾਅਦ ਦੌਰਾਨ ਬਾਰੇ ਜਦੋਂ ਜਦਕਿ ਕਿਉਂਕਿ ਲੈ ਆ ਫਿਰ ਹੋਰ ਇਲਾਵਾ ਕੀ ਕੋਲ
""".split())

# Words that identify the newspaper, news agency or web page instead of the topic
SOURCE_WORDS = set("""
ਏਬੀਪੀ ਸਾਂਝਾ ਜੇਐੱਨਐੱਨ ਜੇਐਨਐਨ ਪੀਟੀਆਈ ਏਐਨਆਈ ਬਿਊਰੋ ਡੈਸਕ ਏਜੰਸੀ ਆਈਏਐਨਐਸ ਸਪੋਕਸਮੈਨ ਰੋਜ਼ਾਨਾ ਜਗਬਾਣੀ ਜਾਗਰਣ ਪੜ੍ਹੋ ਦੇਖੋ ਵੀਡੀਓ ਕਲਿੱਕ ਕਲਿਕ
ਫੋਟੋ ਕ੍ਰੈਡਿਟ
abp sanjha news live jnn pti ani ians ptc etv news18 jagran jagbani spokesman dailypost post video videos photo photos
com www http https in pic twitter instagram facebook youtube tweet shared view click here read more also get latest update updates
app apps play google store apple android iphone download caption attachment align aligncenter width div span br nbsp class text
twittersection norightclick data top the and of to for is on with at by this that from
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
    return BOILERPLATE_RE.sub(" ", unicodedata.normalize("NFC", text))


def tokenize(text):
    """Whole Gurmukhi words, plus English words such as CBSE or IPL (lower-cased).

    The usual \\w pattern would cut Punjabi words at vowel signs.
    """
    return re.findall(r"[\u0a01-\u0a65\u0a70-\u0a75]+|[a-z]{2,}", text.lower())


_STOP = {normalize(w) for w in STOPWORDS | SOURCE_WORDS}
BOILERPLATE_RE = re.compile("|".join(unicodedata.normalize("NFC", p) for p in BOILERPLATE), flags=re.S | re.I)


def clean_text(text):
    """Full pipeline: raw article or headline -> space-separated clean tokens."""
    if not isinstance(text, str):
        return ""
    tokens = tokenize(normalize(remove_boilerplate(text)))
    return " ".join(t for t in tokens if t not in _STOP)
