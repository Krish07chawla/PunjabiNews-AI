"""Experimental independent sigmoid tagger. Keep original dataset split and single-label models untouched."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
from pathlib import Path
import sys, json, itertools
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss, accuracy_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from optimizers import Adam
from preprocessing import clean_text
C=['Business','Entertainment','Sports','Politics','Education','Health']
OUT=ROOT/'results/multilabel'; OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(2026)
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))
def y(labels):return [int(c in labels) for c in C]
df=pd.read_csv(ROOT/'dataset/expanded.csv').fillna('')
review=pd.read_csv(ROOT/'dataset/multilabel_review.csv').merge(df,on='id',validate='one_to_one')
assert len(review)==len(pd.read_csv(ROOT/'dataset/multilabel_review.csv'))
assert review.head_clean.ne('').all()
reviews={s:review[review.split==s].copy() for s in ('train','val','test')}
review.to_csv(OUT/'review_metadata.csv',columns=['id','split','source','category','labels'],index=False)
vec,sel=joblib.load(ROOT/'models/features.joblib')
def X(text):return sel.transform(vec.transform(text)).astype(np.float32).tocsr()
def review_rows(split):
 r=reviews[split]
 return r.head_clean.tolist(),np.array([y(v.split('|')) for v in r.labels],dtype=np.float32)
def weak_rows():
 texts=[]; labs=[]; overrides=set(reviews['train'].id)
 for r in df[df.split=='train'].itertuples():
  # Retain the original source label for article/excerpt views, not for reviewed headlines.
  for t in dict.fromkeys([r.article_clean, r.head_clean, ' '.join(r.article_clean.split()[:35]) if len(r.article_clean.split())>65 else '']):
   if t and not (r.id in overrides and t==r.head_clean):
    texts.append(t);labs.append(y([r.category]))
 return texts,np.array(labs,dtype=np.float32)
def mixed(split,n,seed):
 # Complementary labels on concatenated SAME-partition headlines. Not natural multi-topic articles.
 gen=np.random.default_rng(seed); a=df[(df.split==split)&df.head_clean.ne('')&~df.id.isin(review.id)]
 groups={c:a[a.category==c].head_clean.tolist() for c in C}
 pairs=list(itertools.combinations(C,2)); texts=[]; labels=[]
 for k in range(n):
  cats=list(pairs[k%len(pairs)])
  if k%10==0:cats.append(str(gen.choice([c for c in C if c not in cats])))
  gen.shuffle(cats)
  texts.append(' '.join(str(gen.choice(groups[c])) for c in cats));labels.append(y(cats))
 return texts,np.asarray(labels,dtype=np.float32)
base,by=weak_rows(); mix,my=mixed('train',6000,11); rt,ry=review_rows('train')
train=X(base+mix+rt*16); target=np.concatenate([by,my,np.tile(ry,(16,1))])
vt,vy=review_rows('val'); vm,vmy=mixed('val',300,12); V=X(vt); VM=X(vm)
print('Training:',len(base),'weak single-label views;',len(mix),'synthetic multi-label views;',len(rt),'reviewed unique headlines (16x weight)',flush=True)
def forward(a,params):
 w,b,u,c=params; h=np.maximum(a@w+b,0); return h,expit(h@u+c)
def bce(p,t):return -float(np.mean(t*np.log(np.clip(p,1e-7,1))+(1-t)*np.log(np.clip(1-p,1e-7,1))))
def tune(p,mp):
 # A coarse fixed threshold grid, jointly scored on natural validation and constructed diagnostics.
 choices=[]
 for i in range(6):
  best=max((.8*f1_score(vy[:,i],p[:,i]>=t,zero_division=0)+.2*f1_score(vmy[:,i],mp[:,i]>=t,zero_division=0)-.005*abs(t-.5),-abs(t-.5),t) for t in (.2,.3,.4,.5,.6,.7,.8))
  choices.append(best[2])
 return np.array(choices)
def evaluate(p,labels,threshold):
 pred=(p>=threshold).astype(int)
 return dict(n=len(labels),micro_f1=float(f1_score(labels,pred,average='micro',zero_division=0)),macro_f1=float(f1_score(labels,pred,average='macro',zero_division=0)),exact_match=float(accuracy_score(labels,pred)),hamming_loss=float(hamming_loss(labels,pred)),precision=float(precision_score(labels,pred,average='micro',zero_division=0)),recall=float(recall_score(labels,pred,average='micro',zero_division=0)),per_class={c:dict(f1=float(f1_score(labels[:,i],pred[:,i],zero_division=0)),support=int(labels[:,i].sum())) for i,c in enumerate(C)})
D=train.shape[1];H=48
params=[(rng.standard_normal((D,H))*np.sqrt(2/D)).astype('float32'),np.zeros((1,H),'float32'),(rng.standard_normal((H,6))*np.sqrt(2/H)).astype('float32'),np.zeros((1,6),'float32')]
optim=Adam(lr=.003);best=None; history=[]
for epoch in range(26):
 order=rng.permutation(len(target))
 for idx in np.array_split(order,int(np.ceil(len(order)/128))):
  a=train[idx]; t=target[idx]; h,p=forward(a,params)
  delta=(p-t)/(len(t)*len(C)); hw=(delta@params[2].T)*(h>0)
  gradients=[a.T@hw+1e-5*params[0],hw.sum(axis=0,keepdims=True),h.T@delta+1e-5*params[2],delta.sum(axis=0,keepdims=True)]
  optim.update(params,gradients)
 vp=forward(V,params)[1];mvp=forward(VM,params)[1]
 threshold=tune(vp,mvp); rv=evaluate(vp,vy,threshold); mv=evaluate(mvp,vmy,threshold)
 objective=.8*rv['macro_f1']+.2*mv['macro_f1']
 history.append(dict(epoch=epoch+1,real_validation_bce=bce(vp,vy),real_validation_macro_f1=rv['macro_f1'],constructed_validation_macro_f1=mv['macro_f1'],thresholds=threshold.tolist(),objective=objective))
 print(epoch+1,round(objective,4),round(rv['macro_f1'],4),round(mv['macro_f1'],4),threshold,flush=True)
 if best is None or objective>best[0]:best=(objective,epoch+1,[v.copy() for v in params],threshold.copy(),rv,mv)
_,epoch,params,threshold,rv,mv=best
# Held-out test only after model selection.
tt,ty=review_rows('test'); tm,tmy=mixed('test',300,13);tp=forward(X(tt),params)[1];tmp=forward(X(tm),params)[1]
realtest=evaluate(tp,ty,threshold); mixtest=evaluate(tmp,tmy,threshold)
meta=dict(model='Experimental Multi-label Scratch DNN',architecture=[D,H,6],activation='relu',output='sigmoid',loss='binary cross-entropy',selected_epoch=epoch,thresholds=dict(zip(C,threshold.tolist())),review_counts={s:len(r) for s,r in reviews.items()},weak_training_views=len(base),constructed_training_views=len(mix),reviewed_training_repeats=16,real_validation=rv,constructed_validation=mv,real_test=realtest,constructed_test=mixtest,notes=['Existing source labels are incomplete weak labels, not verified negatives.','Reviewed headlines carry AI-assisted multi-topic annotations, not independent human consensus.','Real headline test is small and selected for likely overlap, not population-representative.','Constructed examples concatenate independently sourced headlines; their metrics are diagnostic only.','Thresholds and epoch chosen on validation only. Sigmoid scores are uncalibrated.'])
dump(OUT/'metrics.json',meta);dump(OUT/'history.json',history)
dump(ROOT/'website/multilabel-research.json',meta)
dump(ROOT/'website/models/multi-label-dnn.json',dict(type='multilabel_dnn',name=meta['model'],activation='relu',thresholds=threshold.tolist(),params=[np.round(p.astype(float),7).tolist() for p in params]))
np.savez_compressed(ROOT/'models/multi-label-dnn.npz',**{f'p{i}':p for i,p in enumerate(params)},thresholds=threshold)
def names(p):return '|'.join(c for c,k in zip(C,p) if k)
pred=(tp>=threshold).astype(int)
pd.DataFrame({'id':reviews['test'].id,'labels':[names(v) for v in ty],'predicted':[names(v) for v in pred],**{c:tp[:,i] for i,c in enumerate(C)}}).to_csv(OUT/'reviewed_test_predictions.csv',index=False)
# Regression examples invented independently of the training data, including user's screenshot, never used for threshold selection.
samples=['ਪੰਜਾਬੀ ਅਦਾਕਾਰ ਨੇ ਸਿਆਸੀ ਪਾਰਟੀ ਵਿੱਚ ਸ਼ਾਮਲ ਹੋਣ ਤੋਂ ਬਾਅਦ ਵਿਧਾਨ ਸਭਾ ਚੋਣਾਂ ਲੜਨ ਦਾ ਐਲਾਨ ਕੀਤਾ।','ਕ੍ਰਿਕਟ ਖਿਡਾਰੀ ਦੇ ਮੈਚ ਦੌਰਾਨ ਸੱਟ ਲੱਗੀ ਅਤੇ ਡਾਕਟਰਾਂ ਨੇ ਹਸਪਤਾਲ ਵਿੱਚ ਇਲਾਜ ਸ਼ੁਰੂ ਕੀਤਾ।','ਸਕੂਲ ਦੇ ਵਿਦਿਆਰਥੀਆਂ ਨੇ ਕਬੱਡੀ ਮੁਕਾਬਲੇ ਵਿੱਚ ਸੋਨ ਤਗਮਾ ਜਿੱਤਿਆ।','ਸ਼ੇਅਰ ਬਾਜ਼ਾਰ ਵਿੱਚ ਅੱਜ ਤੇਜ਼ੀ ਰਹੀ ਅਤੇ ਕਈ ਕੰਪਨੀਆਂ ਦੇ ਸ਼ੇਅਰਾਂ ਦੀਆਂ ਕੀਮਤਾਂ ਵਧ ਗਈਆਂ।','ਭਾਰਤੀ ਕ੍ਰਿਕਟ ਟੀਮ ਨੇ ਮੈਚ ਜਿੱਤਿਆ। ਬੱਲੇਬਾਜ਼ ਨੇ ਸੈਂਕੜਾ ਲਗਾਇਆ ਅਤੇ ਗੇਂਦਬਾਜ਼ਾਂ ਨੇ ਸ਼ਾਨਦਾਰ ਪ੍ਰਦਰਸ਼ਨ ਕੀਤਾ।']
sp=forward(X([clean_text(t) for t in samples]),params)[1]
dump(OUT/'browser_fixtures.json',dict(texts=reviews['test'].headline.tolist()+samples,scores=np.concatenate([tp,sp]).astype(float).tolist(),thresholds=threshold.tolist()))
print(json.dumps(meta,ensure_ascii=False,indent=2))
for t,p in zip(samples,sp):print(t,names(p>=threshold),p)
