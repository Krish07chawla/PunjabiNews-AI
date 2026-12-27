"""Small out-of-time test: current headlines from the public RSS feeds of ABP Sanjha.

Only the headline, link, date and section are stored (no article text). The feeds are published
for syndication and the site's robots.txt allows them. Training data ends in 2022, so this
measures how well the models cope with news that is several years newer.
"""
import sys, time, urllib.request
import xml.etree.ElementTree as ET
from datetime import date
import pandas as pd
FEEDS = {"Business": ["business"], "Entertainment": ["entertainment"], "Sports": ["sports"],
         "Politics": ["elections", "politics"], "Agriculture": ["agriculture"], "Education": ["education"]}
rows = []
for cat, sections in FEEDS.items():
    for s in sections:
        try:
            req = urllib.request.Request(f"https://punjabi.abplive.com/{s}/feed", headers={"User-Agent": "Mozilla/5.0 (student research)"})
            root = ET.fromstring(urllib.request.urlopen(req, timeout=60).read())
            for it in root.iter("item"):
                link = it.findtext("link") or ""
                if f"/{s}/" in link:
                    rows.append(dict(category=cat, headline=(it.findtext("title") or "").strip(), url=link.strip(), published=it.findtext("pubDate"), collected=str(date.today())))
        except Exception as e:
            print(s, "failed:", e)
        time.sleep(3)
d = pd.DataFrame(rows).drop_duplicates("headline")
d.to_csv("dataset/live_test.csv", index=False)
print(d["category"].value_counts().to_dict())
