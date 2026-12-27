// Inference from exported sklearn / NumPy weights. No external APIs.
export function cleanText(input,features){
  let t=String(input??'').replace(/Last updated:[\s\S]{0,40}?IST|Publish Date:[\s\S]{0,40}?\(IST\)|Edited By [A-Za-z .]{0,40},\s*Twitter|Posted By:? ?[A-Za-z .]{0,40}|Punjabi News\s*ਨਾਲ ਜੁੜੀਆਂ[\s\S]*?ਜੁੜੋ\.?|Web Title:[\s\S]*$|https?:\/\/\S+|pic\.twitter\.com\/\S+|\S+@\S+/g,' ')
    .replace(/\bPrint\b/g,' ').replace(/\(\s*ਖ਼?ਬਰ ਵਾਲੇ ਬਿਊਰੋ\s*\)/g,' ')
    .normalize('NFC').replace(/[\u200b-\u200f\ufeff]/g,'')
    .replace(/(?<=[ਕ-ਹ])੫(?=[ਾ-ੌਕ-ਹ])/g,'੍ਰ')
    .replace(/([ਾ-ੌ])੍(?![ਰਹਵ])/g,'੍ਰ$1')
    .replace(/(?<=[ਫਖਗ])\u0a3c/g,'');
  const stop=new Set(features.stopwords);
  return (t.match(/[\u0a01-\u0a65\u0a70-\u0a75]+/g)||[]).filter(w=>!stop.has(w)).join(' ');
}
export function vectorize(clean,feat){
 const counts=new Map();const words=clean.split(' ').filter(Boolean);
 for(const w of words){if(Object.hasOwn(feat.vocab,w)){let [i,idf]=feat.vocab[w];counts.set(i,[(counts.get(i)?.[0]||0)+1,idf]);}}
 let norm=0;const values=new Map();
 for(const [i,[count,idf]] of counts){let v=(1+Math.log(count))*idf;values.set(i,v);norm+=v*v}
 norm=Math.sqrt(norm)||1;
 const x=Float64Array.from(feat.selected,i=>(values.get(i)||0)/norm);
 return {x,known:counts.size,words:words.length,selected:x.reduce((a,v)=>a+(v!==0),0)};
}
const sum=a=>a.reduce((s,v)=>s+v,0);
const normal=a=>{let s=sum(a)||1;return Array.from(a,v=>v/s)};
export const softmax=a=>{const m=Math.max(...a);return normal(a.map(v=>Math.exp(v-m)))};
const argmax=a=>a.reduce((best,v,i)=>v>a[best]?i:best,0);
function tree(tree,x){
 let i=0;
 while(tree.left[i]!==-1){i=x[tree.feature[i]]<=tree.threshold[i]?tree.left[i]:tree.right[i]}
 return normal(tree.values[i]);
}
function knn(model,x,N){
 let xn=Math.sqrt(x.reduce((s,v)=>s+v*v,0)),nn=[];
 for(let i=0;i<model.labels.length;i++){
  let d=0,n=0;
  for(let j=model.indptr[i];j<model.indptr[i+1];j++){const v=model.values[j];d+=v*x[model.indices[j]];n+=v*v;}
  const dist=xn&&n?Math.max(0,1-d/(xn*Math.sqrt(n))):1;nn.push([dist,model.labels[i],i]);
 }
 nn.sort((a,b)=>a[0]-b[0]||a[2]-b[2]);nn=nn.slice(0,model.k);const zero=nn.some(a=>a[0]<1e-12);
 let p=Array(N).fill(0);for(let [d,y] of nn){if(zero){if(d<1e-12)p[y]++}else p[y]+=model.weights==='distance'?1/Math.max(d,1e-12):1}
 return normal(p);
}
export function scores(model,x,N){
 if(model.type==='linear'){
  const v=model.coef.map((row,i)=>row.reduce((s,w,j)=>s+w*x[j],model.intercept[i]));
  return model.probability?softmax(v):v;
 }
 if(model.type==='tree')return tree(model.tree,x);
 if(model.type==='forest'){
  let p=Array(N).fill(0);for(let t of model.trees){let z=tree(t,x);z.forEach((v,i)=>p[i]+=v/model.trees.length)}return p;
 }
 if(model.type==='knn')return knn(model,x,N);
 if(model.type==='dnn'||model.type==='multilabel_dnn'){
  let a=x;
  for(let k=0;k<model.params.length;k+=2){
   let W=model.params[k],b=model.params[k+1][0],z=Array.from(b);
   for(let i=0;i<a.length;i++){if(a[i]===0)continue;for(let j=0;j<z.length;j++)z[j]+=a[i]*W[i][j]}
   if(k===model.params.length-2)return model.type==='multilabel_dnn'?z.map(v=>1/(1+Math.exp(-Math.max(-60,Math.min(60,v))))):softmax(z);
   a=z.map(v=>model.activation==='tanh'?Math.tanh(v):model.activation==='sigmoid'?1/(1+Math.exp(-Math.max(-60,Math.min(60,v)))):model.activation==='leaky_relu'?Math.max(.01*v,v):Math.max(0,v));
  }
 }
 throw Error('Unsupported model');
}
export function predict(input,features,model){
 let clean=cleanText(input,features),v=vectorize(clean,features);
 if(!v.selected)throw Error('No recognised Punjabi terms in the model vocabulary. Try a longer Gurmukhi article.');
 let s=scores(model,v.x,features.classes.length),index=argmax(s);
 return {index,label:features.classes[index],scores:s,confidence:model.probability===false?null:s[index],scoreType:model.probability===false?'margin':'probability',known:v.known,words:v.words,selected:v.selected};
}

export function predictMulti(input,features,model){
 if(model.type!=='multilabel_dnn')throw Error('A multi-label model is required.');
 const v=vectorize(cleanText(input,features),features);
 if(!v.selected)throw Error('No recognised Punjabi terms in the model vocabulary. Try a longer Gurmukhi article.');
 const s=scores(model,v.x,features.classes.length);
 const topics=s.map((score,index)=>({score,index,label:features.classes[index],threshold:model.thresholds[index],accepted:score>=model.thresholds[index]})).sort((a,b)=>b.score-a.score);
 return {topics,accepted:topics.filter(t=>t.accepted),scores:s,words:v.words,selected:v.selected};
}
