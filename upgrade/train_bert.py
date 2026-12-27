"""OPTIONAL GPU experiment: fine-tune L3Cube Punjabi-BERT separately.
Not part of the NumPy scratch implementation; not run in the CPU delivery environment.
Run in Colab GPU after installing requirements-bert.txt.
"""
import sys,json,time,os
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix,roc_auc_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'upgrade'))
from train import CLASSES
from preprocessing import normalize, remove_boilerplate
def main():
 import torch
 from torch.utils.data import Dataset,DataLoader
 from transformers import AutoTokenizer,AutoModelForSequenceClassification
 model_id='l3cube-pune/punjabi-bert'
 if not torch.cuda.is_available():raise RuntimeError('GPU recommended; choose GPU runtime in Colab.')
 torch.manual_seed(42);device='cuda'
 df=pd.read_csv(ROOT/'dataset/expanded.csv').fillna('')
 def primary(rows):
  rows=rows.copy();rows['text']=[normalize(remove_boilerplate(a or h)) for a,h in zip(rows.article,rows.headline)]
  return rows
 tr=primary(df[df.split=='train']);va=primary(df[df.split=='val']);te=primary(df[df.split=='test'])
 tokenizer=AutoTokenizer.from_pretrained(model_id)
 model=AutoModelForSequenceClassification.from_pretrained(model_id,num_labels=len(CLASSES),
    id2label=dict(enumerate(CLASSES)),label2id={a:i for i,a in enumerate(CLASSES)}).to(device)
 class News(Dataset):
  def __init__(self,d):self.d=d.reset_index(drop=True)
  def __len__(self):return len(self.d)
  def __getitem__(self,i):
   r=self.d.iloc[i];return r.text,int(r.label)
 def collate(items):
  texts,y=zip(*items);enc=tokenizer(list(texts),padding=True,truncation=True,max_length=256,return_tensors='pt')
  return {k:v.to(device) for k,v in enc.items()},torch.tensor(y,device=device)
 def loader(d,shuffle=False):return DataLoader(News(d),batch_size=8,shuffle=shuffle,collate_fn=collate)
 def evaluate(d):
  model.eval();ys=[];probs=[]
  with torch.no_grad():
   for x,y in loader(d):
    probs.extend(model(**x).logits.softmax(dim=-1).cpu().numpy());ys.extend(y.cpu().numpy())
  return np.asarray(ys),np.asarray(probs)
 optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5);best=-1
 out=ROOT/'models/punjabi-bert';out.mkdir(parents=True,exist_ok=True);logs=[]
 t=time.perf_counter()
 for epoch in range(3):
  model.train();losses=[]
  for x,y in loader(tr,True):
   optimizer.zero_grad();loss=model(**x,labels=y).loss;loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();losses.append(float(loss.detach()))
  vy,vp=evaluate(va);v=f1_score(vy,vp.argmax(1),average='macro')
  logs.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),validation_macro_f1=float(v)))
  if v>best:best=v;model.save_pretrained(out);tokenizer.save_pretrained(out)
  print(logs[-1])
 duration=time.perf_counter()-t
 model=AutoModelForSequenceClassification.from_pretrained(out).to(device)
 start=time.perf_counter();y,p=evaluate(te);pred=p.argmax(1)
 result=dict(model=model_id,train_seconds=duration,inference_seconds=time.perf_counter()-start,accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),weighted_f1=f1_score(y,pred,average='weighted'),roc_auc=roc_auc_score(np.eye(len(CLASSES))[y],p,average='macro'),confusion=confusion_matrix(y,pred).tolist(),history=logs,report=classification_report(y,pred,target_names=CLASSES,output_dict=True))
 (ROOT/'results/upgraded/bert_results.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
