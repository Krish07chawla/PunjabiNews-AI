"""Collect the raw dataset: real Punjabi news articles in six categories.

Sources
  1. AI4Bharat IndicNLP news classification, Punjabi (via a Hugging Face mirror)
  2. Varta (rahular/varta), a corpus of DailyHunt news articles; Punjabi part, about 3.8 GB

How articles are labelled: we use the SECTION that the newspaper itself put the article in,
read from the article URL (for example .../agriculture/...). Two extra sources use the tag
given by the publisher. AI4Bharat used the same URL method. Nothing is generated or translated.

Run:  python scripts/collect_data.py            (streams Varta; needs about 5-30 minutes)
      python scripts/collect_data.py --varta-dir DIR   (use already downloaded Varta files)
"""
import argparse, io, json, os, re, time, unicodedata, urllib.request
from urllib.parse import urlparse
import pandas as pd

HF = "https://huggingface.co/datasets/"
AI4B = HF + "Sakshamrzt/IndicNLP-Multilingual/resolve/main/punjabi-{}.jsonl"
VARTA = HF + "rahular/varta/resolve/main/{0}/{0}_pa_shard_01.json"
CLASSES = ["Business", "Entertainment", "Sports", "Politics", "Agriculture", "Education"]

# URL sections that define each label, for the publishers used in training
SECTIONS = {
    "Business": ["business", "business-news"],
    "Entertainment": ["entertainment", "bollywood", "pollywood", "cinema"],
    "Sports": ["sports", "cricket", "other-sports"],
    "Politics": ["politics", "elections"],
    "Agriculture": ["agriculture", "farming", "progressive-farming"],
    "Education": ["education", "career"]}
SECTION_LABEL = {s: c for c, sections in SECTIONS.items() for s in sections}
TRAIN_PUBLISHERS = {"punjabijagran.com", "punjabi.jagran.com", "punjabi.abplive.com", "dailypost.in",
                    "jagbani.punjabkesari.in", "punjab.news18.com", "rozanaspokesman.in"}
# Tag based labels (only where the URL has no section)
TAG_LABEL = {("dailypost.in", "bjp"): "Politics"}
# Publishers kept completely out of training: a test of generalisation to unseen newspapers
UNSEEN = {("etvbharat.com", "business"): "Business", ("etvbharat.com", "entertainment"): "Entertainment",
          ("etvbharat.com", "sports"): "Sports", ("ptcnews.tv", "tag:politics"): "Politics",
          ("punjabi.krishijagran.com", "kheti-badi"): "Agriculture",
          ("punjabi.krishijagran.com", "farm-machinery"): "Agriculture",
          ("punjabi.truescoopnews.com", "tag:education"): "Education",
          ("5dariyanews.com", "tag:educationnew"): "Education"}
# How many Varta articles to keep per class before cleaning (four classes also get AI4Bharat articles)
QUOTA = {"Business": 900, "Entertainment": 900, "Sports": 900, "Politics": 1000, "Agriculture": 1700, "Education": 1700}
WEATHER = re.compile(r"eather|ਮੌਸਮ|ਮੀਂਹ|ਬਾਰਿਸ਼|ਬਾਰਸ਼|ਮਾਨਸੂਨ|onsoon|ਠੰਡ|ਧੁੰਦ|ਗਰਮੀ")
FARM = re.compile(r"ਕਿਸਾਨ|ਫ਼?ਸਲ|ਖੇਤ(?!ਰ)|ਝੋਨ|ਕਣਕ|ਬੀਜ|ਮੰਡੀ|ਪਰਾਲੀ|ਦੁੱਧ|Farm|Crop", re.I)


def open_url(url, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=120)
        except Exception as e:
            print("  retrying", url.split("/")[-1], e); time.sleep(10 * (i + 1))
    raise RuntimeError("Could not download " + url)


def ai4bharat():
    rows = []
    for split in ["train", "test"]:
        for line in open_url(AI4B.format(split)).read().decode("utf-8").splitlines():
            d = json.loads(line)
            rows.append(dict(source="AI4Bharat", publisher="AI4Bharat (not recorded)", url="", date="2018-2019",
                             headline=d["headline"], text=d["news"], category=CLASSES[int(d["class"])],
                             label_evidence="AI4Bharat label (URL section)", role="main"))
    return rows


def label_varta(d):
    """Return (category, evidence, role, publisher) or None."""
    url = urlparse(d.get("source_url") or "")
    pub = re.sub(r"^www\.", "", url.netloc)
    sections = [p for p in url.path.split("/") if p][:-1]
    tags = d.get("tags") or ""
    tags = re.findall(r"'([^']+)'", tags) if isinstance(tags, str) else tags
    for key in sections + ["tag:" + t for t in tags]:
        if (pub, key) in UNSEEN:
            return UNSEEN[(pub, key)], key, "unseen_publisher", pub
    if pub in TRAIN_PUBLISHERS:
        found = {SECTION_LABEL[s]: s for s in sections if s in SECTION_LABEL}
        if len(found) == 1:                              # exactly one of our six sections
            (cat, s), = found.items()
            return cat, "URL section /" + s + "/", "main", pub
        if not found:
            for t in tags:
                if (pub, t) in TAG_LABEL:
                    return TAG_LABEL[(pub, t)], "publisher tag '" + t + "'", "main", pub
    return None


def usable(d, category):
    """Drop pages that are not news stories about the section's topic."""
    h, t = d.get("headline") or "", d.get("text") or ""
    gur = len(re.findall("[\u0a00-\u0a7f]", t))
    if len(h) < 15 or gur < 250 or gur < 0.6 * len(re.sub(r"\s", "", t)):
        return False                                     # too short or mostly not Punjabi
    if category == "Politics" and re.search(r"Results? LIVE", h):
        return False                                     # auto-generated election result pages
    if category == "Agriculture" and WEATHER.search(h) and not FARM.search(h):
        return False                                     # plain weather bulletins filed under agriculture
    if category == "Education" and re.search(r"Bus\w+ Idea|ਕਾਰੋਬਾਰ|ਬਿਜ਼ਨਸ", h, re.I):
        return False                                     # small-business tips filed under careers
    return True


def varta(folder=None):
    rows, seen, counts = [], set(), {"read": 0, "labelled": 0, "unusable": 0, "repeated headline": 0}
    for split in ["val", "test", "train"]:
        path = VARTA.format(split)
        stream = open(os.path.join(folder, path.split("/")[-1]), "rb") if folder else open_url(path)
        for line in io.BufferedReader(stream, 1 << 20):
            d = json.loads(line); counts["read"] += 1
            lab = label_varta(d)
            if lab is None: continue
            counts["labelled"] += 1
            if not usable(d, lab[0]): counts["unusable"] += 1; continue
            key = re.sub(r"\W+", "", unicodedata.normalize("NFC", d["headline"]))
            if key in seen: counts["repeated headline"] += 1; continue
            seen.add(key)
            rows.append(dict(source="Varta", publisher=lab[3], url=d["source_url"].split("?")[0],
                             date=str(pd.to_datetime(int(d["publication_date"]), unit="ms").date()),
                             headline=d["headline"], text=d["text"], category=lab[0], label_evidence=lab[1], role=lab[2]))
    print(counts)
    return rows, counts


def pick_evenly(df, n, seed=42):
    """Take n rows, spread as evenly as possible over publishers (avoids one dominating paper)."""
    df = df.sample(frac=1, random_state=seed)
    order = df.groupby("publisher").cumcount()
    return df.assign(o=order).sort_values("o", kind="stable").head(n).drop(columns="o")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--varta-dir"); ap.add_argument("--out", default="dataset/raw.csv")
    a = ap.parse_args()
    v, counts = varta(a.varta_dir); v = pd.DataFrame(v)
    main_v = v[v["role"] == "main"]
    v["family"] = v["publisher"]
    parts = [pd.DataFrame(ai4bharat())]
    parts += [pick_evenly(main_v[main_v["category"] == c], QUOTA[c]) for c in CLASSES]
    un = v[v["role"] == "unseen_publisher"].drop(columns="family")
    parts += [pick_evenly(un[un["category"] == c], 90) for c in CLASSES]
    raw = pd.concat(parts, ignore_index=True)
    raw.insert(0, "sample_id", [f"PN{i:05d}" for i in range(len(raw))])
    raw.to_csv(a.out, index=False)
    json.dump({**counts, "candidates_per_class": main_v["category"].value_counts().to_dict(),
               "raw_rows": len(raw)}, open(os.path.join(os.path.dirname(a.out), "collection_log.json"), "w"), indent=2)
    print(raw.groupby(["role", "source", "category"]).size().unstack(fill_value=0))
    print(raw[raw["source"] == "Varta"].groupby(["publisher", "category"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
