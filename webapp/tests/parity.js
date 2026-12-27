// Does the browser engine give the same answers as the Python models?  Run: node webapp/tests/parity.js
const fs = require('fs'), path = require('path'), Engine = require('../engine.js'), D = path.join(__dirname, '../data/');
const e = new Engine(JSON.parse(fs.readFileSync(D + 'models.json'))), ref = JSON.parse(fs.readFileSync(path.join(__dirname, 'reference.json')));
const same = ref.texts.filter((t, i) => e.clean(t).join(' ') === ref.clean[i]).length; let ok = same === ref.texts.length;
console.log(`cleaning: ${same}/${ref.texts.length} texts identical`);
if (!ok) ref.texts.forEach((t, i) => { const a = e.clean(t), b = ref.clean[i].split(' '); if (a.join(' ') !== b.join(' ')) { const k = a.findIndex((w, j) => w !== b[j]); console.log(i, a.length, b.length, k, a.slice(k - 2, k + 4), b.slice(k - 2, k + 4)); } });
for (const [key, m] of Object.entries(e.models)) {
  e.addModel(key, JSON.parse(fs.readFileSync(D + m.file))); let diff = 0, agree = 0; const t = performance.now();
  ref.texts.forEach((x, i) => { const s = e.raw(key, e.vector(e.clean(x))), r = ref.scores[key][i], am = v => v.indexOf(Math.max(...v)); s.forEach((v, c) => diff = Math.max(diff, Math.abs(v - r[c]))); agree += am(s) === am(r); });
  console.log(`${m.name}: same class ${agree}/${ref.texts.length}, largest score difference ${diff.toExponential(1)}, ${((performance.now() - t) / ref.texts.length).toFixed(1)} ms per text`); ok = ok && agree === ref.texts.length;
}
process.exit(ok ? 0 : 1);
