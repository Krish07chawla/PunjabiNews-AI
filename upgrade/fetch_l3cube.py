"""Retrieve the research corpus from pinned L3Cube GitHub revision.
Run from a network with access to raw.githubusercontent.com.
This is deliberately separate from training, which works offline.
"""
import csv,io,json,re,unicodedata,urllib.request,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
COMMIT='0c6014be94385b357e31ce6250da7094e8a7c0fb'
BASE=f'https://raw.githubusercontent.com/l3cube-pune/indic-nlp/{COMMIT}/L3Cube-IndicNews/Punjabi'
BLOBS={'SHC/Train':'2fd91090e33e2b74c8031723729cf9bad554ab32','SHC/Valid':'6cd204a08be69cdc17009a8bebf4223b52960b08','SHC/Test':'2bb38f4b39d26330608bb8c29d6e07ca136e6724','LDC/Valid':'3a53ce5c5a855773d5b9107eec7cccebf5350b67','LDC/Test':'4125afb646ce2b58cbec4ab6138be07c4f298131'}
def read(kind,split):
    url=f'{BASE}/{kind}/Punjabi_{kind}_{split}.csv'
    data=urllib.request.urlopen(url,timeout=120).read()
    sha=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    if sha!=BLOBS[f'{kind}/{split}']:raise RuntimeError(f'Unexpected blob checksum for {url}: {sha}')
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
def key(text):
    t=unicodedata.normalize('NFC',re.sub(r'\bPrint\b',' ',text))
    return ' '.join(re.findall(r'[\u0a01-\u0a65\u0a70-\u0a75]+',re.sub(r'[\u200b-\u200f\ufeff]','',t)))
def main():
    heads={s:read('SHC',s) for s in ['Train','Valid','Test']}
    used={}
    for split,rows in heads.items():
        for i,r in enumerate(rows,1):
            k=key(r['text']);label=r['labels']
            if len(k.split())<4 or not label:continue
            if k not in used:used[k]={'headline':r['text'],'label':label,'source_split':split,'k':k,'labels':set()}
            used[k]['labels'].add(label)
    pairs={}
    for split in ['Test','Valid']:
        docs=read('LDC',split)
        assert len(docs)==len(heads[split]),'Record count mismatch'
        for i,(h,d) in enumerate(zip(heads[split],docs),1):
            assert h['labels']==d['labels'],'Source label sequence mismatch'
            if len(d['text'])<100:continue
            k=key(h['text'])
            if k not in pairs or len(d['text'])>len(pairs[k]['doc']):
                pairs[k]={'doc':d['text'],'label':d['labels'],'doc_split':split,'doc_index':i}
    p=ROOT/'dataset/external/l3cube_candidates.jsonl'
    with p.open('w',encoding='utf-8') as f:
        for k,r in used.items():
            if len(r['labels'])!=1 or r['label'] not in ['Education','Sports','Health']:continue
            r.pop('labels');d=pairs.get(k)
            r.update(doc=d['doc'] if d and d['label']==r['label'] else '',doc_split=d['doc_split'] if d and d['label']==r['label'] else '',doc_index=d['doc_index'] if d and d['label']==r['label'] else None)
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print('Saved candidate file',p)
if __name__=='__main__':main()
