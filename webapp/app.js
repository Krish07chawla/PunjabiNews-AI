{
const $ = id => document.getElementById(id), el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x !== undefined) e.textContent = x; return e; };
const PA = { Business: 'ਵਪਾਰ', Entertainment: 'ਮਨੋਰੰਜਨ', Sports: 'ਖੇਡਾਂ', Politics: 'ਰਾਜਨੀਤੀ', Agriculture: 'ਖੇਤੀਬਾੜੀ', Education: 'ਸਿੱਖਿਆ' };
const SMALL = ['dnn_best', 'svm', 'logreg', 'nb', 'dnn_adam', 'tree', 'knn'], pct = x => (x * 100).toFixed(1) + '%', short = n => n.replace('DNN - Best configuration', 'Neural network (best)').replace('DNN - ', 'Neural network, ');
const ARTICLE = 'ਪੰਜਾਬ ਖੇਤੀਬਾੜੀ ਯੂਨੀਵਰਸਿਟੀ ਦੇ ਮਾਹਿਰਾਂ ਨੇ ਕਿਸਾਨਾਂ ਨੂੰ ਕਣਕ ਦੀ ਬਿਜਾਈ ਸਮੇਂ ਸਿਰ ਕਰਨ ਦੀ ਸਲਾਹ ਦਿੱਤੀ ਹੈ। ਮਾਹਿਰਾਂ ਨੇ ਦੱਸਿਆ ਕਿ ਖੇਤ ਵਿਚ ਪਰਾਲੀ ਨੂੰ ਅੱਗ ਲਾਉਣ ਦੀ ਥਾਂ ਮਿੱਟੀ ਵਿਚ ਮਿਲਾਉਣ ਨਾਲ ਜ਼ਮੀਨ ਦੀ ਉਪਜਾਊ ਸ਼ਕਤੀ ਵਧਦੀ ਹੈ। ਉਨ੍ਹਾਂ ਕਿਹਾ ਕਿ ਕਿਸਾਨ ਬੀਜ ਅਤੇ ਖਾਦ ਦੀ ਵਰਤੋਂ ਸਿਫ਼ਾਰਸ਼ ਅਨੁਸਾਰ ਹੀ ਕਰਨ।';
let engine, site, loaded = new Set(), timer, waiting = false, cmpView = 'answers', mode = 'one';

/* ---------- loading ---------- */
const get = async (f, kind) => { const r = await fetch('data/' + f); if (!r.ok) throw new Error(f); return r[kind](); };
async function need(key) { if (!loaded.has(key)) { engine.addModel(key, await get(engine.models[key].file, 'json')); loaded.add(key); } }

/* ---------- the answer ---------- */
const bar = (share, mark) => { const d = el('span', 'bar'), i = el('i'); i.style.width = pct(share); d.append(i); if (mark) { const u = el('u'); u.style.left = pct(mark); d.append(u); } return d; };
function message(t) { $('verdict').replaceChildren(el('p', 'empty', t)); $('weave').replaceChildren(); $('why').replaceChildren(); $('said').textContent = t; }
async function answer() {
  $('count').textContent = (n => n + (n === 1 ? ' word' : ' words'))($('text').value.split(/\s+/).filter(Boolean).length);
  const text = $('text').value.trim(), key = mode === 'many' ? 'dnn_multilabel' : $('model').value;
  if (!text) { message('Paste a headline or article, or pick an example. The section appears here as you type.'); $('agree').replaceChildren(); return; }
  try { await need(key); } catch { message('This model could not be downloaded. Check your connection, then choose the model again.'); return; }
  if (text !== $('text').value.trim() || key !== (mode === 'many' ? 'dnn_multilabel' : $('model').value)) return;
  const r = mode === 'many' ? engine.detect(key, text) : engine.predict(key, text);
  if (!r.scores) { message(/[\u0a00-\u0a7f]/.test(text) ? 'None of these words are in the model\u2019s vocabulary. Add a few more words.' : 'This text has no Gurmukhi words that the model knows. Paste Punjabi news in Gurmukhi script.'); $('agree').replaceChildren(); return; }
  const topics = r.topics || [r.top], names = topics.map(i => engine.classes[i]), v = el('div', 'verdict' + (topics.length > 1 ? ' many' : '')); v.lang = 'pa'; v.append(...names.map(n => el('span', '', PA[n])));
  const line = mode === 'many' ? (r.sure ? names.map((n, k) => `${n} ${pct(r.scores[topics[k]])}`).join(' and ') : `${names[0]} is the closest topic, but none is clear`) : `${names[0]}, ${pct(r.scores[r.top])} ${key === 'svm' ? 'score share' : 'confidence'}`;
  $('verdict').replaceChildren(v, el('p', '', line)); $('said').textContent = line;
  $('weave').replaceChildren(...engine.classes.map((c, i) => { const d = el('div', 'thread' + (topics.includes(i) ? ' on' : '')); d.append(el('span', '', c), bar(r.scores[i], r.thresholds?.[i]), el('b', '', pct(r.scores[i]))); return d; }));
  const w = $('why'); w.replaceChildren();
  if (['tree', 'forest', 'knn'].includes(key)) w.append(el('p', '', 'Choose a neural network or linear model to see which words decided the answer.'));
  else topics.forEach(i => { const words = engine.explain(key, r.tokens, i, mode === 'many' ? 4 : 6); if (!words.length) return;
    w.append(el('p', '', mode === 'many' ? `Words that pointed to ${engine.classes[i]}` : 'Words that pointed to this section most')); const t = el('div', 'tags'); words.forEach(o => { const s = el('span', '', o.word); s.lang = 'pa'; t.append(s); }); w.append(t); });
  if (mode === 'many') w.append(el('p', '', 'The thin mark on each bar is the threshold. Every topic above its mark counts, and the scores do not add up to 100%.'));
  if (r.known < 4) w.append(el('p', '', `The model knows only ${r.known} of these words, so treat the answer as a guess.`));
  compare(text);
}
async function compare(text) {
  if (!text) return;
  const keys = [...SMALL.slice(0, 1), 'dnn_adam', 'svm', 'logreg', 'nb', 'knn', ...(loaded.has('forest') ? ['forest'] : []), 'tree'];
  await Promise.all(keys.filter(k => k !== 'knn').map(k => need(k).catch(() => {}))); if (text !== $('text').value.trim()) return;
  if (!loaded.has('knn') && !waiting) { waiting = true; need('knn').catch(() => {}).then(() => { waiting = false; if (loaded.has('knn')) compare($('text').value.trim()); }); }   // KNN keeps all training texts (10 MB), so it joins later
  const rows = keys.filter(k => loaded.has(k)).map(k => [k, engine.predict(k, text)]), votes = {}; rows.forEach(([, r]) => votes[r.top] = (votes[r.top] || 0) + 1);
  const [win, n] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0], box = $('agree');
  box.replaceChildren(el('h3', '', n === rows.length ? `All ${n} models say ${engine.classes[win]}.` : 'The models disagree: ' + Object.entries(votes).sort((a, b) => b[1] - a[1]).map(([c, v]) => `${v} say ${engine.classes[c]}`).join(', ') + '.'));
  if (cmpView === 'scores') {                                        // every model against every section
    const wrapper = el('div', 'scroll scores'); table(wrapper, ['Model', 'Answer', ...engine.classes], rows.map(([k, r]) => [short(engine.models[k].name), engine.classes[r.top], ...r.scores.map(pct)]));
    [...wrapper.querySelectorAll('tr')].slice(1).forEach((tr, a) => { const r = rows[a][1]; tr.cells[1].className = 'name';
      r.scores.forEach((s, b) => { const c = tr.cells[b + 2]; c.style.background = `color-mix(in srgb, var(--mid) ${Math.round(s * 85)}%, #fff)`; if (b === r.top) c.className = 'win'; }); });
    box.append(wrapper, el('p', 'note', 'Each row adds up to 100%. A stronger colour means a higher score.'));
  } else rows.forEach(([k, r]) => { const d = el('div', 'line by'); d.append(el('span', '', `${short(engine.models[k].name)}: ${engine.classes[r.top]}`)); const t = el('div', 'track'), i = el('i'); i.style.width = pct(r.scores[r.top]); t.append(i); d.append(t, el('b', '', pct(r.scores[r.top]))); box.append(d); });
  box.append(el('p', 'note', 'The SVM gives margins, not probabilities. Its score shows its share of all scores and is not comparable as a confidence.'));
}

/* ---------- accuracy and speed of every model, sortable ---------- */
let sortBy = 1;
const ms = x => x < 1 ? x.toFixed(2) + ' ms' : x.toFixed(0) + ' ms', secs = x => x < 60 ? x.toFixed(1) + ' s' : (x / 60).toFixed(x < 600 ? 1 : 0) + ' min';
const FACTS = [['Model'], ['Accuracy, articles', (a, h) => a.Accuracy, pct, 1], ['Accuracy, headlines', (a, h) => h.Accuracy, pct, 1], ['Macro F1, articles', (a, h) => a['Macro F1'], x => x.toFixed(3), 1], ['Macro F1, headlines', (a, h) => h['Macro F1'], x => x.toFixed(3), 1], ['Training time', (a, h) => a['Training time (s)'], secs, -1], ['Time per text', (a, h) => a['Inference time (ms per text)'], ms, -1]];
function facts() {
  const A = site.results.filter(r => r.Input === 'article'), H = Object.fromEntries(site.results.filter(r => r.Input === 'headline').map(r => [r.Model, r])), get = (r, c) => FACTS[c][1](r, H[r.Model]);
  A.sort((x, y) => (get(y, sortBy) - get(x, sortBy)) * FACTS[sortBy][3]);
  const best = FACTS.map((f, c) => c ? (f[3] > 0 ? Math.max : Math.min)(...A.map(r => get(r, c))) : 0), box = $('facts'), w = el('div', 'scroll');
  table(w, FACTS.map(f => f[0]), A.map(r => [short(r.Model), ...FACTS.slice(1).map((f, c) => f[2](get(r, c + 1)))]));
  [...w.querySelectorAll('th')].forEach((th, c) => { if (!c) return; const b = el('button', '', FACTS[c][0]); b.type = 'button'; b.onclick = () => { sortBy = c; facts(); $('facts').querySelectorAll('th button')[c - 1].focus(); }; th.replaceChildren(b); th.setAttribute('aria-sort', c === sortBy ? (FACTS[c][3] > 0 ? 'descending' : 'ascending') : 'none'); });
  [...w.querySelectorAll('tr')].slice(1).forEach((tr, i) => FACTS.forEach((f, c) => { if (c && get(A[i], c) === best[c]) tr.cells[c].className = 'win'; }));
  const n = A[0], hn = H[n.Model]; box.replaceChildren(el('h3', '', `All ${A.length} models on the same test texts`), w, el('p', 'note', `Measured on ${n.Texts.toLocaleString('en')} articles and ${hn.Texts.toLocaleString('en')} headlines, on a computer with two CPU cores. Choose a column title to sort. The best value in each column is marked. Batch GD had only 20 updates. Its fast training is therefore no advantage.`));
}

/* ---------- results ---------- */
const family = n => n.startsWith('DNN') ? 'dnn' : n.includes('BERT') ? 'bert' : '';
function bars(box, rows, max = 1) { box.replaceChildren(...rows.map(([n, v, c, label]) => { const d = el('div', 'line ' + (c || '')); d.append(el('span', '', n)); const t = el('div', 'track'), i = el('i'); i.style.width = Math.max(0, v / max * 100) + '%'; t.append(i); d.append(t, el('b', '', label ?? pct(v))); return d; })); }
function seg(id, options, cb) { const b = $(id); options.forEach(([v, t], i) => { const x = el('button', '', t); x.type = 'button'; x.setAttribute('aria-pressed', i === 0); x.onclick = () => { [...b.children].forEach(y => y.setAttribute('aria-pressed', y === x)); cb(v); }; b.append(x); }); cb(options[0][0]); }
const TESTS = [['Test articles', 'Test articles'], ['Unseen-publisher articles', 'Articles from new publishers'], ['Test headlines', 'Test headlines'], ['Unseen-publisher headlines', 'Headlines from new publishers']];
function results() {
  const R = site.results, best = v => R.filter(r => r.Input === v).sort((a, b) => b.Accuracy - a.Accuracy)[0], find = (m, v) => R.find(r => r.Model === m && r.Input === v), a = best('article'), h = best('headline'), D = 'DNN - Best configuration';
  $('resultsTitle').textContent = `The NumPy network gets ${pct(find(D, 'article').Accuracy)} of articles and ${pct(find(D, 'headline').Accuracy)} of headlines right`;
  $('resultsText').textContent = `Measured on ${a.Texts.toLocaleString('en')} articles and ${h.Texts.toLocaleString('en')} headlines that were kept out of training. The best result, ${pct(a.Accuracy)} and ${pct(h.Accuracy)}, comes from ${short(a.Model)}, a language model that was pretrained on Punjabi and then fine-tuned on the same data.`;
  seg('viewSeg', [['article', 'Articles'], ['headline', 'Headlines']], v => {
    const rows = R.filter(r => r.Input === v).sort((x, y) => y.Accuracy - x.Accuracy);
    const key = el('div', 'key'); [['var(--grey)', 'Traditional model'], ['var(--green)', 'NumPy neural network'], ['var(--ink)', 'Pretrained transformer']].forEach(([c, t]) => { const s = el('span', '', t); s.style.setProperty('--c', c); key.append(s); });
    bars($('perf'), rows.map(r => [short(r.Model), r.Accuracy, family(r.Model)])); $('perf').prepend(key);
    const n = rows[0].Texts, m = 1.96 * Math.sqrt(rows[0].Accuracy * (1 - rows[0].Accuracy) / n);
    $('perfNote').textContent = `Accuracy on ${n.toLocaleString('en')} texts. The margin of error is about ±${(m * 100).toFixed(1)} points, so small differences are not meaningful. Batch GD is low because it makes only 20 updates in this experiment.`;
  });
  const models = Object.keys(site.confusion), s = $('cmModel'); models.forEach(m => { const o = el('option', '', short(m)); o.value = m; s.append(o); }); s.value = D; s.onchange = confusion; confusion();
  const g = m => site.generalisation.find(r => r.Model === m), G = g(D); $('genText').textContent = 'Macro F1 of the best NumPy network. The new publishers were never part of the training data.';
  bars($('gen'), TESTS.map(([k, t]) => [t, G[k], 'dnn', G[k].toFixed(3)]));
  $('gen').append(el('p', 'note', `On a small set of 50 headlines from ${'2026'}, more than four years after the training data, it gets ${pct(G['2026 headlines (accuracy)'])} right.`));
  $('verText').textContent = 'Average accuracy of the seven models that exist in both versions, on the four sections they share. Headlines improved clearly, because this version also trains on them. Articles did not always improve: this version has to choose between six sections, the original only between four.';
  $('versions').replaceChildren(...site.versions.map(r => { const d = el('div', 'ver'), l = el('span', '', `${r.Benchmark}, ${r.Input}s`); l.append(el('small', '', `${r.Texts} texts`)); const p = el('div', 'pair'); [['Version 1', 'old'], ['Version 2', 'new']].forEach(([k, c]) => { const t = el('div', 'track ' + c), i = el('i'); i.style.width = pct(r[k]); t.append(i); t.title = k; p.append(t, el('b', '', pct(r[k]))); }); d.append(l, p); return d; }));
  const k = el('div', 'key'); [['var(--grey)', 'Original project'], ['var(--green)', 'This version']].forEach(([c, t]) => { const x = el('span', '', t); x.style.setProperty('--c', c); k.append(x); }); $('versions').prepend(k);
}
function confusion() {
  const M = site.confusion[$('cmModel').value].article, C = engine.classes, b = $('cm'), g = el('div', 'cm'); g.append(el('div', 'r', ''));
  C.forEach(c => g.append(el('div', 'c', c)));
  M.forEach((row, i) => { const sum = row.reduce((x, y) => x + y, 0); g.append(el('div', 'r', C[i])); row.forEach((n, j) => { const c = el('div', '', n || '·'), p = n / sum; c.title = `${n} ${C[i]} articles were classified as ${C[j]}`; if (n) { c.style.background = i === j ? 'var(--green)' : `color-mix(in srgb, var(--mid) ${Math.min(80, 14 + p * 900)}%, #fff)`; if (i === j) c.style.color = '#fff'; } else c.style.color = 'var(--soft)'; g.append(c); }); });
  const wrong = M.flatMap((r, i) => r.map((n, j) => i === j ? null : [n, C[i], C[j]])).filter(Boolean).sort((x, y) => y[0] - x[0])[0];
  b.replaceChildren(g, el('p', 'note', `Rows are the true section, columns the answer. The most common mistake is ${wrong[1]} taken for ${wrong[2]} (${wrong[0]} articles).`));
}

/* ---------- training ---------- */
let measure = 'val_loss';
const pal = ['#aab8b3', '#7d8f89', '#6fb3a0', '#2b8f76', '#10201b', '#0b5d4a'], DASH = ['', '7 4', '2 4', '10 3 2 3', '14 4', ''];
function curves() {
  const box = $('curves'), w = box.clientWidth, H = 340, names = [...new Set(site.curves.map(c => c.Optimizer))], data = names.map(n => site.curves.filter(c => c.Optimizer === n && c.Measure === measure).map(c => c.Value)); if (!w) return;
  const log = measure !== 'val_acc', all = data.flat(), lo = Math.min(...all), hi = Math.max(...all), f = log ? Math.log10 : x => x, side = w > 640 ? 150 : 12, L = 52, N = data[0].length, X = i => L + i / (N - 1) * (w - L - side), Y = v => 14 + (f(hi) - f(v)) / (f(hi) - f(lo)) * (H - 54);
  const ticks = log ? [2, 1, .5, .2, .1, .05, .02, .01, .005, .002, .001].filter(t => t <= hi && t >= lo) : [0, .2, .4, .6, .8, 1].filter(t => t >= lo && t <= hi);
  let s = ticks.map(t => `<line x1="${L}" x2="${w - side}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--line)"/><text x="${L - 8}" y="${Y(t) + 5}" text-anchor="end">${t}</text>`).join('') + [1, 5, 10, 15, 20].map(e => `<text x="${X(e - 1)}" y="${H - 18}" text-anchor="middle">${e}</text>`).join('') + `<text x="${(L + w - side) / 2}" y="${H - 1}" text-anchor="middle">Epoch</text>`;
  const ends = data.map((d, i) => [Y(d[N - 1]) + 5, i]).sort((a, b) => a[0] - b[0]); for (let k = 1; k < ends.length; k++) ends[k][0] = Math.max(ends[k][0], ends[k - 1][0] + 18); const over = ends[5][0] - (H - 34); if (over > 0) { ends[5][0] -= over; for (let k = 4; k >= 0; k--) ends[k][0] = Math.min(ends[k][0], ends[k + 1][0] - 18); }
  data.forEach((d, i) => s += `<polyline fill="none" stroke="${pal[i]}" stroke-width="2.5" stroke-dasharray="${DASH[i]}" points="${d.map((v, j) => X(j) + ',' + Y(v)).join(' ')}"/>`);
  if (side > 100) ends.forEach(([y, i]) => s += `<line x1="${w - side + 8}" x2="${w - side + 26}" y1="${y - 5}" y2="${y - 5}" stroke="${pal[i]}" stroke-width="3"/><text x="${w - side + 32}" y="${y}" style="fill:var(--ink)">${names[i]}</text>`);
  box.innerHTML = `<svg role="img" aria-label="Line chart of the six optimizers over 20 epochs. The table below has the values.">${s}<line id="cross" y1="14" y2="${H - 40}" stroke="var(--ink)" visibility="hidden"/></svg>` + (side > 100 ? '' : `<div class="key">${names.map((n, i) => `<span style="--c:${pal[i]}">${n}</span>`).join('')}</div>`);
  const tip = el('div', 'tip'); tip.hidden = true; box.append(tip); const svg = box.firstChild;
  svg.onpointermove = e => { const x = e.clientX - svg.getBoundingClientRect().left, j = Math.max(0, Math.min(N - 1, Math.round((x - L) / (w - L - side) * (N - 1)))), c = $('cross'); c.setAttribute('x1', X(j)); c.setAttribute('x2', X(j)); c.setAttribute('visibility', 'visible'); tip.hidden = false; tip.replaceChildren(el('b', '', 'Epoch ' + (j + 1)), ...names.map((n, i) => [n, data[i][j]]).sort((a, b) => a[1] - b[1]).map(([n, v]) => el('div', '', `${n}: ${v.toFixed(3)}`))); tip.style.left = (X(j) > w / 2 ? X(j) - tip.offsetWidth - 12 : X(j) + 12) + 'px'; };
  svg.onpointerleave = () => { tip.hidden = true; $('cross').setAttribute('visibility', 'hidden'); };
}
function table(box, head, rows) { const t = el('table'), h = el('tr'); head.forEach((x, i) => h.append(el('th', i ? '' : 'name', x))); t.append(h); rows.forEach(r => { const tr = el('tr'); r.forEach((x, i) => tr.append(el('td', i ? '' : 'name', x))); t.append(tr); }); box.replaceChildren(t); }
function training() {
  seg('curveSeg', [['val_loss', 'Validation loss'], ['train_loss', 'Training loss'], ['val_acc', 'Validation accuracy']], v => { measure = v; curves(); });
  table($('optTable'), ['Optimizer', 'Learning rate', 'Batch size', 'Updates', 'Training time', 'Epochs to 90%', 'Final validation loss', 'Macro F1'], site.optimizers.map(o => [o.Optimizer, o['Learning rate'], o['Batch size'].toLocaleString('en'), o.Updates.toLocaleString('en'), o['Train time (s)'].toFixed(1) + ' s', o['Epochs to 90% val acc'], o['Final val loss'].toFixed(3), o['Val macro F1'].toFixed(3)]));
  const g = site.regularization, best = [...g].sort((a, b) => a['Val loss'] - b['Val loss'])[0], none = g[0]; $('regText').textContent = `Validation loss of a large network, lower is better. ${best.Technique} works best (${best['Val loss'].toFixed(2)} against ${none['Val loss'].toFixed(2)} without regularization).`;
  bars($('reg'), g.map(r => [r.Technique, r['Val loss'], 'dnn', r['Val loss'].toFixed(3)]), Math.max(...g.map(r => r['Val loss'])));
  const names = [...new Set(site.sweeps.map(s => s.Hyperparameter))], s = $('sweep'); names.forEach(n => s.append(el('option', '', n)));
  const draw = () => { const r = site.sweeps.filter(x => x.Hyperparameter === s.value); bars($('sweepBars'), r.map(x => [x.Value, x['Val macro F1'], 'dnn', x['Val macro F1'].toFixed(3)])); $('sweepBars').append(el('p', 'note', 'Validation macro F1, mean of three runs. Everything else stays fixed.')); }; s.onchange = draw; draw();
}

/* ---------- dataset ---------- */
function dataset() {
  const c = site.cleaning, max = c[0].Articles; bars($('steps'), c.map(r => [r.Step, r.Articles, '', r.Articles.toLocaleString('en')]), max);
  const sp = site.splits, n = k => sp.find(r => r.split === k).All.toLocaleString('en'); $('steps').append(el('p', 'note', `The balanced set is split into ${n('train')} training, ${n('val')} validation and ${n('test')} test articles. Similar stories always stay in the same part. Another ${n('unseen')} articles come from publishers kept out of training.`));
  $('words').replaceChildren(...engine.classes.map(k => { const d = el('div', 'wordrow'); const w = el('span', '', site.topWords.slice(0, 7).map(r => r[k]).join(', ')); w.lang = 'pa'; d.append(el('b', '', k), w); return d; }));
  table($('pubs'), ['Publisher', ...engine.classes], site.publishers.map(r => [r.publisher, ...engine.classes.map(k => r[k])]));
}

/* ---------- start ---------- */
async function start() {
  message('Loading the trained models\u2026');
  try { const [m, s] = await Promise.all([get('models.json', 'json'), get('site.json', 'json')]); engine = new Engine(m); site = s; }
  catch (e) { message('The models could not be loaded. Reload the page. If you opened the file directly from your disk, start a local server instead (see the README).'); return; }
  const sel = $('model'); SMALL.forEach(k => { const o = el('option', '', short(engine.models[k].name)); o.value = k; sel.append(o); });
  const put = t => { $('text').value = t; answer(); }; site.examples.forEach(x => { const b = el('button', '', x.category); b.type = 'button'; b.title = x.headline; b.onclick = () => put(x.headline); $('examples').append(b); });
  const long = el('button', '', 'A longer text (written for this page)'); long.type = 'button'; long.onclick = () => put(ARTICLE); $('examples').append(long);
  $('text').oninput = () => { clearTimeout(timer); timer = setTimeout(answer, 180); }; sel.onchange = answer; $('clear').onclick = () => { $('text').value = ''; answer(); $('text').focus(); };
  const addForest = async () => { const b = $('rf'); if (!b || b.disabled) return; b.disabled = true; b.textContent = 'Downloading Random Forest\u2026'; try { await need('forest'); const o = el('option', '', 'Random Forest'); o.value = 'forest'; sel.append(o); b.remove(); answer(); } catch { b.disabled = false; b.textContent = 'Download failed. Try again'; } };
  $('rf').onclick = addForest; $('all').onclick = () => { $('compare').scrollIntoView(); addForest(); };
  seg('cmpSeg', [['answers', 'Answers'], ['scores', 'Scores for every section'], ['facts', 'Accuracy and speed']], v => { cmpView = v; $('live').hidden = v === 'facts'; $('facts').hidden = v !== 'facts'; if (v !== 'facts') compare($('text').value.trim()); }); facts();
  $('cats').replaceChildren(...engine.classes.map((c, i) => { const row = site.confusion['DNN - Best configuration'].article[i], b = el('button'), pa = el('b', '', PA[c]); b.type = 'button'; pa.lang = 'pa';
    b.append(pa, el('strong', '', c), el('small', '', `${Math.round(row[i] / row.reduce((x, y) => x + y) * 100)}% recognised`)); b.onclick = () => { put(site.examples.find(x => x.category === c).headline); $('top').scrollIntoView(); }; return b; }));
  results(); training(); dataset(); const ro = new ResizeObserver(curves); ro.observe($('curves'));
  seg('modeSeg', [['one', 'One section'], ['many', 'Several topics']], v => { mode = v; $('modelRow').hidden = v === 'many'; $('multiNote').hidden = v !== 'many'; if ($('text').value.trim()) answer(); });
  seg('multiSeg', [['article', 'Articles'], ['headline', 'Headlines']], v => { const kinds = [[`Two ${v}s, two topics`, 'Two topics'], [`One ${v}`, 'One topic']], short = { 'Scratch network, multi-label': 'NumPy network for several topics', 'Six Logistic Regressions': 'Six Logistic Regressions', 'Single-label network with cut-off': 'NumPy network for one section' };
    $('multiBars').replaceChildren(...kinds.flatMap(([test, title]) => { const box = el('div'), rows = site.multilabel.filter(r => r.Test === test); bars(box, rows.map(r => [short[r.Method], r['Exact match'], r.Method.startsWith('Scratch') ? 'dnn' : ''])); return [el('h3', '', `${title} (${rows[0].Texts.toLocaleString('en')} texts)`), box]; })); });
  $('text').value ||= site.examples.find(x => x.category === 'Sports').headline; answer();
}
start();
}
