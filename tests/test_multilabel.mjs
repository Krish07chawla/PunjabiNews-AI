import fs from 'node:fs';
import assert from 'node:assert/strict';
import {predictMulti,predict,scores} from '../website/inference.mjs';
const read=p=>JSON.parse(fs.readFileSync(new URL(p,import.meta.url),'utf8'));
const f=read('../website/models/features.json'),m=read('../website/models/multi-label-dnn.json'),q=read('../results/multilabel/browser_fixtures.json');
let maxError=0;
for(let i=0;i<q.texts.length;i++){
 const got=predictMulti(q.texts[i],f,m);
 const err=Math.max(...got.scores.map((v,j)=>Math.abs(v-q.scores[i][j])));
 maxError=Math.max(maxError,err);assert.ok(err<.002,'parity '+i+': '+err);
 assert.deepEqual(got.accepted.map(t=>t.index).sort(),q.scores[i].map((p,j)=>p>=q.thresholds[j]?j:-1).filter(j=>j>=0));
}
const screenshot=q.texts.at(-5),got=predictMulti(screenshot,f,m);
assert.deepEqual(got.accepted.map(t=>t.label),['Politics','Entertainment']);
const school=predictMulti(q.texts.at(-3),f,m);assert.deepEqual(new Set(school.accepted.map(t=>t.label)),new Set(['Sports','Education']));
assert.deepEqual(predictMulti(q.texts.at(-2),f,m).accepted.map(t=>t.label),['Business']);
assert.deepEqual(predictMulti(q.texts.at(-1),f,m).accepted.map(t=>t.label),['Sports']);
assert.equal(predictMulti(screenshot,f,{...m,thresholds:Array(6).fill(1)}).accepted.length,0);
assert.equal(predictMulti(screenshot,f,{...m,thresholds:Array(6).fill(0)}).accepted.length,6);
assert.throws(()=>predictMulti('Hello world',f,m),/recognised Punjabi/);
assert.equal(predict(screenshot,f,read('../website/models/logistic-regression.json')).label,'Politics');
console.log('PASS:',q.texts.length,'Python/JS parity cases; max error',maxError,'; actual mixed and single-topic examples, 0 and 6 threshold cases, invalid input, existing single-label regression.');
console.log('Screenshot:',got.accepted.map(t=>t.label+' '+(100*t.score).toFixed(1)+'%').join(', '));
