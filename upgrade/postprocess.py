"""Evaluate same original headline subset; make comparative reports and error analyses."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.metrics import accuracy_score,f1_score
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from preprocessing import clean_text
from neural_network import NeuralNetwork
OUT=ROOT/'results/upgraded';CLASSES=['Business','Entertainment','Sports','Politics','Education','Health']
def main():
 df=pd.read_csv(ROOT/'dataset/expanded.csv').fillna('')
 original=pd.read_csv(ROOT/'dataset/processed.csv').fillna('')
 origtest=original[original.split=='test'].copy();head=origtest[~origtest.headline.str.strip().str.startswith('⁄')].copy()
 head['clean']=head.headline.map(clean_text);head=head[head.clean.str.split().str.len()>=3]
 vec,sel=joblib.load(ROOT/'models/features.joblib')
 x=sel.transform(vec.transform(head.clean));y=head.label.to_numpy()
 rows=[]
 for name in ['KNN','Decision Tree','Random Forest','Naive Bayes','Logistic Regression','Linear SVM','Scratch DNN']:
  if name=='Scratch DNN':
   c=json.loads((ROOT/'models/scratch-dnn-config.json').read_text());m=NeuralNetwork(c['layer_sizes'],activation=c['activation'])
   p=np.load(ROOT/'models/scratch-dnn.npz');m.params=[p[f'p{i}'] for i in range(len(p.files))];pred=m.predict(x.toarray())
  else:m=joblib.load(ROOT/'models'/(name.lower().replace(' ','-')+'.joblib'));pred=m.predict(x)
  rows.append(dict(model=name,n=len(head),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=range(4),average='macro',zero_division=0)))
 pd.DataFrame(rows).to_csv(OUT/'original_headline_comparison.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False))
 # Representative error rows include IDs only; the actual article text remains in expanded.csv.
 predictions=pd.read_csv(OUT/'predictions.csv');p=predictions[(predictions.model=='Scratch DNN')&(predictions.actual!=predictions.predicted)].copy()
 p['actual_name']=p.actual.map(dict(enumerate(CLASSES)));p['predicted_name']=p.predicted.map(dict(enumerate(CLASSES)))
 p['likely_reason']='Requires review; possible overlap of topics, label noise or unfamiliar vocabulary.'
 notes_path=ROOT/'upgrade/error_review_notes.csv'
 if notes_path.exists():
  reviewed=pd.read_csv(notes_path).set_index('id').likely_reason.to_dict()
  p['likely_reason']=p.apply(lambda r:reviewed.get(r.id,r.likely_reason),axis=1)
 p.to_csv(OUT/'error_analysis.csv',index=False)
 # AI-assisted label audit; sampled uniformly by class, not used to change test labels.
 notes={
 'l3-7a2cc67c23ddfdfbf6e7':('questionable','Headline describes bottle color rather than medicine or health.'),
 'l3-3c1e436b136523a040cb':('ambiguous','School principals and public policy; Education plausible, also Politics.'),
 'ai4-44d12abd666593ad0344':('ambiguous','Film actor joining a political party; Politics plausible, also Entertainment.'),
 'ai4-a3f3de2ebbf2dfccf725':('ambiguous','Travel fare and discounts; Business plausible, also Lifestyle.')}
 a=[]
 for cat,g in df.groupby('category'):
  for r in g.sample(6,random_state=123).itertuples():
   status,note=notes.get(r.id,('plausible','Headline or article opening is consistent with the inherited topic.'))
   a.append(dict(id=r.id,category=cat,source=r.source,review=status,reason=note))
 pd.DataFrame(a).to_csv(OUT/'annotation_audit.csv',index=False)
 print('Audit:',pd.DataFrame(a).review.value_counts().to_dict(), 'errors:',len(p))
 # Actual-run figures.
 m=pd.read_csv(OUT/'metrics.csv')
 fig,ax=plt.subplots(figsize=(8,4));sizes=df.groupby('category').size().reindex(CLASSES);ax.bar(sizes.index,sizes.values,color='#187c67');ax.set(title='Expanded dataset distribution',ylabel='Unique source records');ax.tick_params(axis='x',rotation=20);fig.tight_layout();fig.savefig(OUT/'class_distribution.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4));ax.bar(m.model,m.fit_seconds,color='#187c67');ax.set(title='Model fit time (excludes tuning and feature fitting)',ylabel='Seconds');ax.tick_params(axis='x',rotation=32);fig.tight_layout();fig.savefig(OUT/'training_time.png',dpi=160);plt.close(fig)
 cms=json.loads((OUT/'confusions.json').read_text())
 fig,axs=plt.subplots(2,4,figsize=(13,7))
 for ax,(name,cm) in zip(axs.flat,cms.items()):
  cm=np.array(cm);ax.imshow(cm,cmap='Greens');ax.set_title(name,fontsize=9);ax.set_xticks(range(6),[x[:3] for x in CLASSES],fontsize=7);ax.set_yticks(range(6),[x[:3] for x in CLASSES],fontsize=7)
  for i in range(6):
   for j in range(6):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>cm.max()*.6 else 'black')
 axs.flat[-1].axis('off');fig.tight_layout();fig.savefig(OUT/'confusion_matrices.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
