"""Supplementary controlled sweeps on expanded training/validation data."""
import sys,time,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.metrics import f1_score,accuracy_score
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'upgrade'))
from train import variants
from neural_network import NeuralNetwork
from optimizers import OPTIMIZERS
OUT=ROOT/'results/upgraded'
def main():
 df=pd.read_csv(ROOT/'dataset/expanded.csv').fillna('')
 tr=variants(df[df.split=='train'],True);va=variants(df[df.split=='val'])
 vec,sel=joblib.load(ROOT/'models/features.joblib')
 x=sel.transform(vec.transform(tr.text)).toarray();v=sel.transform(vec.transform(va.text)).toarray()
 y=tr.label.to_numpy();yv=va.label.to_numpy()
 base=dict(activation='relu',init='he',lr=.001,batch_size=64,depth=1,neurons=32,epochs=12,optimizer='Adam',beta=.9,l1=0.,l2=0.,dropout=0.,patience=None)
 def run(**changes):
  c={**base,**changes};net=NeuralNetwork([x.shape[1]]+[c['neurons']]*c['depth']+[6],activation=c['activation'],init=c['init'],l1=c['l1'],l2=c['l2'],dropout=c['dropout'],seed=42)
  opt=OPTIMIZERS[c['optimizer']](lr=c['lr'],**({'beta':c['beta']} if c['optimizer']=='Momentum' else {}))
  start=time.perf_counter();net.fit(x,y,v,yv,opt,epochs=c['epochs'],batch_size=c['batch_size'],patience=c['patience'])
  p=net.predict_proba(v);val_loss=net.data_loss(p,net._targets(yv));train_loss=net.data_loss(net.predict_proba(x),net._targets(y))
  return dict(**c,train_loss=train_loss,val_loss=val_loss,val_macro_f1=f1_score(yv,net.predict(v),average='macro'),epochs_run=len(net.history['val_loss']),seconds=time.perf_counter()-start),net.history
 sweeps={
 'activation':['sigmoid','tanh','relu','leaky_relu'],
 'init':['random','xavier','he'],
 'lr':[.1,.01,.001,.0001],
 'batch_size':[16,32,64,128],
 'depth':[1,2,3,4],
 'neurons':[16,32,64,128],
 'epochs':[10,20,30],
 'beta':[.8,.9,.99]}
 rows=[];cache={}
 for param,values in sweeps.items():
  for value in values:
   extra={param:value}
   if param=='beta':extra.update(optimizer='Momentum',lr=.1)
   k=json.dumps({**base,**extra},sort_keys=True)
   if k not in cache:cache[k]=run(**extra)
   r,h=cache[k];rows.append(dict(sweep=param,value=value,**r));print('Sweep',param,value,round(r['val_macro_f1'],4),flush=True)
   pd.DataFrame(rows).to_csv(OUT/'hyperparameter_sweeps.csv',index=False)
  a=pd.DataFrame([r for r in rows if r['sweep']==param]);fig,ax=plt.subplots(figsize=(7,3.5));ax.bar(a.value.astype(str),a.val_macro_f1,color='#187c67');ax.set(ylim=(0,1),ylabel='Validation macro F1',title='Sensitivity: '+param);fig.tight_layout();fig.savefig(OUT/f'sweep_{param}.png',dpi=150);plt.close(fig)
 regularizers={'None':{},'L1':{'l1':1e-5},'L2':{'l2':.0001},'Dropout':{'dropout':.4},'Early stopping':{'patience':4},'Combined':{'l2':.0001,'dropout':.3,'patience':4}}
 rows=[];hist={}
 for name,p in regularizers.items():
  r,h=run(neurons=64,depth=2,epochs=20,**p);rows.append(dict(technique=name,**r));hist[name]=h
  pd.DataFrame(rows).to_csv(OUT/'regularization.csv',index=False);print('Regularization',name,r['val_loss'],flush=True)
 (OUT/'regularization_history.json').write_text(json.dumps(hist))
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 axs[0].plot(hist['None']['train_loss'],label='Train');axs[0].plot(hist['None']['val_loss'],label='Validation');axs[0].set(title='Unregularized learning curves',xlabel='Epoch',ylabel='Loss');axs[0].legend()
 for n,h in hist.items():axs[1].plot(h['val_loss'],label=n)
 axs[1].set(title='Regularization comparison',xlabel='Epoch',ylabel='Validation loss');axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'regularization_curves.png',dpi=160);plt.close(fig)
 print('DONE',flush=True)
if __name__=='__main__':main()
