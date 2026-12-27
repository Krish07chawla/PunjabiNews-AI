import {predict,predictMulti} from './inference.mjs';
const $=id=>document.getElementById(id);
const names=['Business','Entertainment','Sports','Politics','Education','Health'];
const pa=['ਕਾਰੋਬਾਰ','ਮਨੋਰੰਜਨ','ਖੇਡਾਂ','ਰਾਜਨੀਤੀ','ਸਿੱਖਿਆ','ਸਿਹਤ'];
const colors=['#3d806a','#986b46','#3d779e','#816b99','#b28b3b','#b45d5d'];
const models=['Logistic Regression','Scratch DNN','Linear SVM','Naive Bayes','KNN','Decision Tree','Random Forest'];
const examples=[
 'ਸ਼ੇਅਰ ਬਾਜ਼ਾਰ ਵਿੱਚ ਅੱਜ ਤੇਜ਼ੀ ਰਹੀ ਅਤੇ ਕਈ ਕੰਪਨੀਆਂ ਦੇ ਸ਼ੇਅਰਾਂ ਦੀਆਂ ਕੀਮਤਾਂ ਵਧ ਗਈਆਂ।',
 'ਪੰਜਾਬੀ ਗਾਇਕ ਦੀ ਨਵੀਂ ਫਿਲਮ ਸਿਨੇਮਾ ਘਰਾਂ ਵਿੱਚ ਰਿਲੀਜ਼ ਹੋਈ ਅਤੇ ਦਰਸ਼ਕਾਂ ਨੇ ਕਲਾਕਾਰਾਂ ਦੇ ਪ੍ਰਦਰਸ਼ਨ ਦੀ ਸ਼ਲਾਘਾ ਕੀਤੀ।',
 'ਭਾਰਤੀ ਕ੍ਰਿਕਟ ਟੀਮ ਨੇ ਮੈਚ ਜਿੱਤਿਆ। ਬੱਲੇਬਾਜ਼ ਨੇ ਸੈਂਕੜਾ ਲਗਾਇਆ ਅਤੇ ਗੇਂਦਬਾਜ਼ਾਂ ਨੇ ਸ਼ਾਨਦਾਰ ਪ੍ਰਦਰਸ਼ਨ ਕੀਤਾ।',
 'ਚੋਣਾਂ ਦੇ ਮੱਦੇਨਜ਼ਰ ਸਿਆਸੀ ਪਾਰਟੀਆਂ ਨੇ ਉਮੀਦਵਾਰਾਂ ਦਾ ਐਲਾਨ ਕੀਤਾ ਅਤੇ ਵਿਧਾਨ ਸਭਾ ਲਈ ਚੋਣ ਪ੍ਰਚਾਰ ਸ਼ੁਰੂ ਹੋਇਆ।',
 'ਸਰਕਾਰੀ ਸਕੂਲ ਵਿੱਚ ਵਿਦਿਆਰਥੀਆਂ ਲਈ ਨਵੀਂ ਲਾਇਬ੍ਰੇਰੀ ਖੋਲੀ ਗਈ। ਅਧਿਆਪਕਾਂ ਨੇ ਪ੍ਰੀਖਿਆ ਦੀ ਤਿਆਰੀ ਬਾਰੇ ਜਾਣਕਾਰੀ ਦਿੱਤੀ।',
 'ਡਾਕਟਰਾਂ ਨੇ ਬੁਖਾਰ ਅਤੇ ਖੰਘ ਦੇ ਲੱਛਣਾਂ ਵਾਲੇ ਮਰੀਜ਼ਾਂ ਨੂੰ ਸਿਹਤ ਜਾਂਚ ਕਰਵਾਉਣ ਅਤੇ ਇਲਾਜ ਲਈ ਹਸਪਤਾਲ ਜਾਣ ਦੀ ਸਲਾਹ ਦਿੱਤੀ।'];
const fmt=x=>Number(x).toFixed(1);
const pct=x=>fmt(x*100)+'%';
const json=async path=>{const r=await fetch(path);if(!r.ok)throw Error('Could not load '+path);return r.json()};
const cache={};
let features, research;
function cached(name){return cache[name]??(cache[name]=json('models/'+name.toLowerCase().replaceAll(' ','-')+'.json').catch(e=>{delete cache[name];throw e}))}
function wordCount(){const v=$('article').value.trim();$('words').textContent=(v?v.split(/\s+/).length:0)+' words'}
$('article').addEventListener('input',wordCount);$('clear').onclick=()=>{$('article').value='';wordCount();$('article').focus()};
names.forEach((name,i)=>{let b=document.createElement('button');b.type='button';b.className='example';b.textContent=name;b.onclick=()=>{$('article').value=examples[i];wordCount()};$('example-buttons').append(b);
 let c=document.createElement('div');c.className='category';c.style.setProperty('--cat',colors[i]);c.innerHTML='<div class="pa" lang="pa">'+pa[i]+'</div><b>'+name+'</b>'; $('categories').append(c)});
const multiExample='ਪੰਜਾਬੀ ਅਦਾਕਾਰ ਨੇ ਸਿਆਸੀ ਪਾਰਟੀ ਵਿੱਚ ਸ਼ਾਮਲ ਹੋਣ ਤੋਂ ਬਾਅਦ ਵਿਧਾਨ ਸਭਾ ਚੋਣਾਂ ਲੜਨ ਦਾ ਐਲਾਨ ਕੀਤਾ।';
let mixedButton=document.createElement('button');mixedButton.type='button';mixedButton.className='example mixed-example';mixedButton.textContent='Mixed topics';mixedButton.onclick=()=>{$('article').value=multiExample;wordCount();document.querySelector('[name="mode"][value="multi"]').checked=true;updateMode()};$('example-buttons').append(mixedButton);
const mode=()=>document.querySelector('[name="mode"]:checked').value;
function updateMode(){
 const multi=mode()==='multi';$('model-wrapper').hidden=multi;$('model').disabled=multi;
 $('mode-note').textContent=multi?'Experimental scratch DNN · independent topic scores, with validation-selected thresholds.':'Select a single-label model or compare all seven.';
 $('analyse').textContent=multi?'Detect topics':'Classify text';
 $('analyse').parentElement.classList.toggle('multi-controls',multi);
 $('result').innerHTML='<div class="empty"><span class="empty-icon">ਪ</span><h3>Ready when you are</h3><p>Enter Punjabi news and '+(multi?'detect topics.':'classify the text.')+'</p></div>';
}
document.querySelectorAll('[name="mode"]').forEach(r=>r.addEventListener('change',updateMode));
updateMode();
function showMulti(r){
 const accepted=r.accepted;
 let cards=accepted.length?'<div class="topic-pills">'+accepted.map((t,i)=>'<div class="topic-pill"><span><small>'+(i===0?'Highest score':'Additional topic')+'</small><strong>'+t.label+'</strong><span lang="pa">'+pa[t.index]+'</span></span><b>'+pct(t.score)+'</b></div>').join('')+'</div>':'<p class="no-topic">No category reached its decision threshold. Add context or use single-label mode.</p>';
 $('result').innerHTML='<div class="prediction multi-prediction"><small>Detected topics · '+accepted.length+'</small>'+cards+'<p>Independent scores from the multi-label DNN; not calibrated probabilities.</p></div><div class="score-header"><b>All topic scores</b><span>Score / threshold</span></div><div class="scores">'+r.topics.map(t=>'<div class="multi-score"><span>'+t.label+' '+(t.accepted?'<span class="accepted">✓</span>':'')+'</span><div class="track topic-track"><div class="fill" style="width:'+100*t.score+'%;background:'+colors[t.index]+'"></div><span class="threshold-line" style="left:'+100*t.threshold+'%"></span></div><span class="value">'+pct(t.score)+' <small>/ '+pct(t.threshold)+'</small></span></div>').join('')+'</div><p class="researchnote">A category is included only when its own score meets its threshold. Scores can sum to more than 100%; the number of topics is not forced.</p>'+((r.words<5||r.selected<4)?'<div class="warning">Short or unfamiliar text: add more context for a more reliable prediction.</div>':'');
}
function showTab(id){document.querySelectorAll('.tab').forEach(t=>t.hidden=t.id!==id);document.querySelectorAll('[data-tab]').forEach(b=>{b.classList.toggle('active',b.dataset.tab===id);b.setAttribute('aria-selected',String(b.dataset.tab===id))});if(id==='research')loadResearch()}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>showTab(b.dataset.tab));
function warning(result){return result.words<5||result.selected<4?'<div class="warning">Short or unfamiliar text: add more context for a more reliable prediction.</div>':result.confidence!==null&&result.confidence<.50?'<div class="warning">The model is uncertain. This article may cover multiple topics.</div>':''}
function bars(result){return result.scores.map((v,i)=>({v,i})).sort((a,b)=>b.v-a.v).map(({v,i})=>'<div class="scoreline"><span>'+names[i]+'</span><div class="track"><div class="fill" style="width:'+(result.scoreType==='probability'?Math.max(0,v)*100:Math.max(0,Math.min(100,50+v*20)))+'%;background:'+colors[i]+'"></div></div><span class="value">'+(result.scoreType==='probability'?pct(v):v.toFixed(2))+'</span></div>').join('')}
function display(r,name){$('result').innerHTML='<div class="prediction"><small>Predicted category</small><h3>'+r.label+' <span lang="pa" style="font-size:21px">'+pa[r.index]+'</span></h3><p>'+name+' · '+(r.confidence===null?'Decision margin '+r.scores[r.index].toFixed(2):pct(r.confidence)+' model probability')+'</p><p>'+r.selected+' recognised selected features</p></div><div class="scores">'+bars(r)+'</div><p class="researchnote">'+(r.confidence===null?'SVM decision margins are not probabilities.':'Model probabilities are uncalibrated and do not measure factual reliability.')+'</p>'+warning(r)}
async function analyse(){
 const t=$('article').value.trim(),name=$('model').value,selectedMode=mode(); if(!t){$('result').innerHTML='<div class="error">Please enter a Punjabi article or headline.</div>';return}
 if(t.length>25000){$('result').innerHTML='<div class="error">Please use at most 25,000 characters.</div>';return}
 $('analyse').disabled=true;document.querySelectorAll('[name="mode"]').forEach(r=>r.disabled=true);mixedButton.disabled=true;$('analyse').textContent='Analysing…';$('result').innerHTML='<div class="loading">Loading trained model and classifying text…</div>';
 try{features??=await json('models/features.json');if(selectedMode==='multi'){showMulti(predictMulti(t,features,await cached('Multi Label DNN')))}else if(name==='all'){
  const result=[];for(const n of models){let m=await cached(n);result.push({name:n,r:predict(t,features,m)})}
  let votes={};result.forEach(x=>votes[x.r.label]=(votes[x.r.label]||0)+1);let top=Object.entries(votes).sort((a,b)=>b[1]-a[1])[0];
  $('result').innerHTML='<div class="prediction"><small>Model agreement</small><h3>'+top[0]+'</h3><p>'+top[1]+' of '+models.length+' models agree. This is a vote, not a calibrated confidence score.</p></div><div class="comparison"><table><thead><tr><th>Model</th><th>Category</th><th>Score</th></tr></thead><tbody>'+result.map(x=>'<tr><td>'+x.name+'</td><td><b>'+x.r.label+'</b></td><td>'+(x.r.confidence===null?x.r.scores[x.r.index].toFixed(2)+' margin':pct(x.r.confidence))+'</td></tr>').join('')+'</tbody></table></div>'+warning(result[0].r);
 }else display(predict(t,features,await cached(name)),name);
 }catch(e){$('result').innerHTML='<div class="error"></div>';$('result').firstChild.textContent=e.message; }finally{$('analyse').disabled=false;document.querySelectorAll('[name="mode"]').forEach(r=>r.disabled=false);mixedButton.disabled=false;$('analyse').textContent=mode()==='multi'?'Detect topics':'Classify text'}
}
$('analyse').onclick=analyse;
function metricbar(label,v,max=1){return '<div class="metric-row"><span>'+label+'</span><div class="track"><div class="fill" style="width:'+Math.min(100,v/max*100)+'%"></div></div><b class="value">'+pct(v)+'</b></div>'}
async function loadResearch(){loadMultiResearch();if(research)return;try{research=await json('research.json');const d=research.dataset,ms=research.metrics,sorted=[...ms].sort((a,b)=>b.accuracy-a.accuracy);
 const cm=research.confusions[sorted[0].model];const max=Math.max(...cm.flat());let grid='<div></div>'+names.map(x=>'<div title="'+x+'">'+x.slice(0,3)+'</div>').join('');
 cm.forEach((r,i)=>{grid+='<div>'+names[i].slice(0,3)+'</div>'+r.map(v=>'<div style="background:rgba(19,115,96,'+(v/max*.88+.06)+');color:'+(v/max>.6?'white':'#142d2a')+'">'+v+'</div>').join('')});
 $('research-load').className='';$('research-load').innerHTML='<div class="kpis"><div class="kpi"><b>'+d.unique_records.toLocaleString()+'</b><span>Unique mixed-format records</span></div><div class="kpi"><b>'+d.full_articles.toLocaleString()+'</b><span>Full articles</span></div><div class="kpi"><b>'+research.test_size+'</b><span>Held-out test records</span></div><div class="kpi"><b>'+pct(sorted[0].accuracy)+'</b><span>Highest observed test accuracy</span></div></div>'+
 '<div class="researchgrid"><div class="panel"><h3>Test accuracy</h3>'+sorted.map(m=>metricbar(m.model,m.accuracy)).join('')+'<p class="researchnote">Same held-out mixed-format test set for all seven models.</p></div><div class="panel"><h3>Dataset class distribution</h3>'+names.map(n=>'<div class="metric-row"><span>'+n+'</span><div class="track"><div class="fill" style="width:'+(100*d.category_counts[n]/Math.max(...Object.values(d.category_counts)))+'%;background:'+colors[names.indexOf(n)]+'"></div></div><b class="value">'+d.category_counts[n]+'</b></div>').join('')+'<p class="researchnote">AI4Bharat: '+d.source_counts.AI4Bharat+' · L3Cube: '+d.source_counts.L3Cube+'.</p></div></div>'+
 '<div class="panel metrics"><h3>Model comparison</h3><table><thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Headlines</th><th>Articles</th><th>Fit (s)</th></tr></thead><tbody>'+ms.map(m=>'<tr><td>'+m.model+'</td><td>'+pct(m.accuracy)+'</td><td>'+pct(m.macro_f1)+'</td><td>'+pct(m.headline_accuracy)+'</td><td>'+pct(m.article_accuracy)+'</td><td>'+fmt(m.fit_seconds)+'</td></tr>').join('')+'</tbody></table><p class="researchnote">Headline and article subsets are different; compare within each column rather than between formats.</p></div>'+
 '<div class="researchgrid"><div class="panel"><h3>Optimizer validation loss</h3><img class="chartimg" src="graphs/optimizer_loss.png" alt="Validation loss curves for six scratch optimizers"><p class="researchnote">Same architecture and initial seed; 20 epochs. Batch rules differ by optimizer.</p></div><div class="panel"><h3>Confusion matrix · '+sorted[0].model+'</h3><p class="researchnote">Rows = actual · columns = predicted</p><div class="confusion">'+grid+'</div></div></div><div class="panel"><h3>Interpretation and limitations</h3><p class="researchnote">'+research.notes.join(' ')+'</p></div>';
 }catch(e){$('research-load').textContent='Research results could not be loaded. Reload to retry.'}}

async function loadMultiResearch(){
 if($('multi-research').dataset.loaded)return;
 try{const m=await json('multilabel-research.json'),t=m.real_test;
 $('multi-research').innerHTML='<h3>Multi-label evaluation · experimental</h3><p class="researchnote">Separate sigmoid DNN, binary cross-entropy and per-topic thresholds. These results are not directly comparable with single-label accuracy.</p><div class="kpis"><div class="kpi"><b>'+t.n+'</b><span>Reviewed test headlines</span></div><div class="kpi"><b>'+pct(t.micro_f1)+'</b><span>Micro F1</span></div><div class="kpi"><b>'+pct(t.macro_f1)+'</b><span>Macro F1</span></div><div class="kpi"><b>'+pct(t.exact_match)+'</b><span>Exact label-set match</span></div></div><div class="comparison"><table><thead><tr><th>Topic</th><th>Threshold</th><th>Test F1</th><th>Support</th></tr></thead><tbody>'+names.map(n=>'<tr><td>'+n+'</td><td>'+pct(m.thresholds[n])+'</td><td>'+pct(t.per_class[n].f1)+'</td><td>'+t.per_class[n].support+'</td></tr>').join('')+'</tbody></table></div><p class="researchnote">Training included '+m.review_counts.train+' AI-reviewed headlines, '+m.weak_training_views.toLocaleString()+' weakly labeled views and '+m.constructed_training_views.toLocaleString()+' constructed multi-topic views. '+m.notes.join(' ')+'</p>';
 $('multi-research').dataset.loaded='1';
 }catch(e){$('multi-research').textContent='Multi-label evaluation could not be loaded.'}
}
