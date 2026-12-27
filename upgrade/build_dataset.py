"""Build an auditable six-class corpus. Original splits remain frozen."""
import sys, re, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from preprocessing import clean_text,normalize as pun_normalize
OUT=ROOT/'results/upgraded'; OUT.mkdir(exist_ok=True,parents=True)
CLASSES=['Business','Entertainment','Sports','Politics','Education','Health']
def scrubbing(t):
    if not isinstance(t,str): return ''
    t=re.sub(r'\bPrint\b',' ',t)
    t=re.sub(r'\(\s*ਖ਼?ਬਰ ਵਾਲੇ ਬਿਊਰੋ\s*\)',' ',t)
    t=re.sub(r'\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}',' ',t)
    return t.strip()
def hashid(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def valid_head(s):return len(clean_text(s).split())>=4
def near_duplicate_filter(rows, field, threshold=.92):
    # Keep original records first (test before validation before train), never move them.
    active=[i for i,r in enumerate(rows) if r[field] and len(r[field].split())>=4]
    texts=[rows[i][field] for i in active]
    if not texts:return set()
    # Sparse word/character features identify near-identical stories without all-pairs dense memory.
    X=TfidfVectorizer(analyzer='char',ngram_range=(3,4),min_df=2,max_features=90000,dtype=np.float32).fit_transform(texts)
    removed=set()
    for start in range(0,len(active),192):
        sim=(X[start:start+192]@X.T).tocoo()
        for a,b,v in zip(sim.row,sim.col,sim.data):
            i=start+a;j=b
            if j>=i or v<threshold:continue
            ri,rj=active[i],active[j]
            if rj in removed:continue
            if rows[ri]['source']!='AI4Bharat':
                removed.add(ri)
    return removed
def main():
    original=pd.read_csv(ROOT/'dataset/processed.csv').fillna('')
    rows=[]
    for x in original.to_dict('records'):
        h=scrubbing(x['headline']); a=scrubbing(x['news'])
        rows.append(dict(id='ai4-'+hashid(x['clean_text']),headline=h if valid_head(h) else '',article=a,
             head_clean=clean_text(h) if valid_head(h) else '',article_clean=x['clean_text'],
             category=x['category'],label=int(x['label']),split=x['split'],source='AI4Bharat',
             source_split=x['split'],original_source='https://github.com/ai4bharat/indicnlp_corpus'))
    rows.sort(key=lambda r: {'test':0,'val':1,'train':2}[r['split']])
    base=len(rows)
    for x in pd.read_json(ROOT/'dataset/external/l3cube_candidates.jsonl',lines=True).fillna('').to_dict('records'):
        h=scrubbing(x['headline']); a=scrubbing(x['doc']);ch=clean_text(h);ca=clean_text(a)
        if len(ch.split())<4:continue
        if len(ca.split())<25: a=ca=''
        cat=x['label']
        rows.append(dict(id='l3-'+hashid(ch),headline=h,article=a,head_clean=ch,article_clean=ca,
          category=cat,label=CLASSES.index(cat),split='',source='L3Cube',
          source_split=str(x['source_split']),original_source='https://github.com/l3cube-pune/indic-nlp/tree/main/L3Cube-IndicNews/Punjabi',
          document_source_split=str(x['doc_split']),document_source_row=str(x['doc_index'])))
    # Avoid accidental exact copies across sources, document variants and conflicting labels.
    head_seen=set(r['head_clean'] for r in rows[:base] if r['head_clean'])
    doc_seen=set(r['article_clean'] for r in rows[:base] if r['article_clean'])
    exact=[]; out=rows[:base]
    for r in rows[base:]:
        if r['head_clean'] in head_seen or (r['article_clean'] and r['article_clean'] in doc_seen):
            exact.append(r['id']);continue
        head_seen.add(r['head_clean'])
        if r['article_clean']:doc_seen.add(r['article_clean'])
        out.append(r)
    rows=out
    drop=near_duplicate_filter(rows,'head_clean',.92)|near_duplicate_filter(rows,'article_clean',.92)
    df=pd.DataFrame([r for i,r in enumerate(rows) if i not in drop])
    new=df[df.source=='L3Cube'].copy()
    train,rest=train_test_split(new,test_size=.30,stratify=new.label,random_state=42)
    val,test=train_test_split(rest,test_size=.5,stratify=rest.label,random_state=42)
    for part,name in [(train,'train'),(val,'val'),(test,'test')]:df.loc[part.index,'split']=name
    df=df.sort_values(['source','split','id']).reset_index(drop=True)
    df.to_csv(ROOT/'dataset/expanded.csv',index=False)
    df[['id','category','source','source_split','split','original_source','document_source_split','document_source_row']].to_csv(ROOT/'dataset/provenance.csv',index=False)
    counts=df.groupby(['category','source','split']).size().reset_index(name='count')
    counts.to_csv(OUT/'dataset_counts.csv',index=False)
    audit=dict(original_records=base,external_candidates=len(out)-base+len(exact),exact_external_removed=len(exact),
      near_external_removed=len(drop),external_retained=int((df.source=='L3Cube').sum()),unique_records=len(df),
      full_articles=int(df.article_clean.ne('').sum()),headlines=int(df.head_clean.ne('').sum()),
      source_counts=df.source.value_counts().to_dict(),category_counts=df.category.value_counts().to_dict(),
      split_counts=df.split.value_counts().to_dict(),external_documents=int(((df.source=='L3Cube')&df.article_clean.ne('')).sum()),
      note='One record per source story/headline, not one per training variant. Original test is unchanged. Near-duplicate checks are heuristic, not proof of zero semantic overlap.')
    (OUT/'dataset_audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)
    assert len(df.id)==df.id.nunique() and not df[df.source=='AI4Bharat'].split.eq('').any()
    assert (df[df.source=='AI4Bharat'].split.value_counts()==original.split.value_counts()).all()
if __name__=='__main__':main()
