import fs from 'node:fs';
import assert from 'node:assert/strict';
import {cleanText,vectorize,scores,predict} from '../website/inference.mjs';
const read=p=>JSON.parse(fs.readFileSync(new URL(p,import.meta.url),'utf8'));
const feature=read('../website/models/features.json'),fixture=read('../results/upgraded/browser_fixtures.json');
let count=0;
for(const t of fixture.tests){
 const model=read('../website/models/'+t.model.toLowerCase().replaceAll(' ','-')+'.json');
 let maxErr=0;
 for(let i=0;i<fixture.texts.length;i++){
  const {x}=vectorize(fixture.texts[i],feature);
  const p=scores(model,x,6),pred=p.indexOf(Math.max(...p));
  assert.equal(pred,t.predictions[i],t.model+' prediction '+i);
  const err=Math.max(...p.map((v,j)=>Math.abs(v-t.scores[i][j])));maxErr=Math.max(err,maxErr);
  assert.ok(err<.002,t.model+' score mismatch: '+err); count++;
 }
 console.log(t.model+': '+fixture.texts.length+' Python/JS matches, max score error '+maxErr.toExponential(2));
}
const defaultModel=read('../website/models/logistic-regression.json');
assert.throws(()=>predict('Hello world',feature,defaultModel),/recognised Punjabi/);
assert.equal(cleanText('ਇਹ ਹੈ https://example.com ਕ੍ਰਿਕਟ',feature),'ਕ੍ਰਿਕਟ');
const sample='ਭਾਰਤੀ ਕ੍ਰਿਕਟ ਟੀਮ ਨੇ ਮੈਚ ਜਿੱਤਿਆ। ਬੱਲੇਬਾਜ਼ ਨੇ ਸੈਂਕੜਾ ਲਗਾਇਆ ਅਤੇ ਗੇਂਦਬਾਜ਼ਾਂ ਨੇ ਸ਼ਾਨਦਾਰ ਪ੍ਰਦਰਸ਼ਨ ਕੀਤਾ।';
console.log('Unseen sample prediction:',predict(sample,feature,defaultModel).label);
assert.equal(predict(sample,feature,defaultModel).label,'Sports');
console.log('PASS:',count,'prediction/score parity cases; input validation and unseen sample');
