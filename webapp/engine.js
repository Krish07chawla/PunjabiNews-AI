/* PunjabiNews AI inference engine: the Python pipeline, re-implemented in plain JavaScript.
   text -> cleaning -> TF-IDF -> trained model -> six scores. Works in browsers and in Node (tests). */
(function (root) {
  'use strict';
  const W = '\\p{L}\\p{N}_';                                    // what Python's re module calls \w
  const TYPES = { float32: Float32Array, uint16: Uint16Array, uint32: Uint32Array, uint8: Uint8Array };

  /* Python and JavaScript treat \b differently for Punjabi letters, so it is written out. */
  function port(p) {
    return p.normalize('NFC')
      .replace('\\S+ (?:ਡੈਸਕ|ਬਿਊਰੋ)\\b', `\\S+ (?:ਡੈਸਕ(?![${W}])|ਬਿਊਰੋ(?=[${W}]))`)
      .replace('\\b(?:class', `(?<![${W}])(?:class`)
      .replace(/\\"/g, '"').replace(/\\-/g, '-');
  }

  class Engine {
    constructor(manifest) {
      Object.assign(this, manifest);
      this.boiler = new RegExp(manifest.boilerplate.map(port).join('|'), 'gisu');
      this.stopSet = new Set(manifest.stop);
      this.index = new Map(manifest.vocabulary.map((w, i) => [w, i]));
      this.weights = {};
    }

    /* ---------- text cleaning (same steps as src/preprocessing.py) ---------- */
    clean(text) {
      let t = text.normalize('NFC').replace(this.boiler, ' ').normalize('NFC');
      t = t.replace(/[\u200b-\u200f\ufeff]/g, '')
        .replace(/(?<=[ਕ-ਹ])੫(?=[ਾ-ੌਕ-ਹ])/g, '੍ਰ')
        .replace(/([ਾ-ੌ])੍(?![ਰਹਵ])/g, '੍ਰ$1')
        .replace(/(?<=[ਫਖਗ])\u0a3c/g, '');
      return (t.toLowerCase().match(/[\u0a01-\u0a65\u0a70-\u0a75]+|[a-z]{2,}/g) || []).filter(w => !this.stopSet.has(w));
    }

    /* ---------- TF-IDF: (1 + log count) x idf, scaled to length 1 ---------- */
    vector(tokens) {
      const count = new Map();
      for (const w of tokens) { const i = this.index.get(w); if (i !== undefined) count.set(i, (count.get(i) || 0) + 1); }
      const v = new Map(); let sum = 0;
      for (const [i, n] of count) { const x = (1 + Math.log(n)) * this.idf[i]; v.set(i, x); sum += x * x; }
      const len = Math.sqrt(sum) || 1;
      for (const [i, x] of v) v.set(i, x / len);
      return v;
    }

    addModel(key, data) {
      const m = {};
      for (const [k, a] of Object.entries(this.models[key].arrays)) m[k] = TYPES[a].from(data[k]);
      if (m.selected) { m.position = new Map(); m.selected.forEach((c, i) => m.position.set(c, i)); }
      this.weights[key] = m;
    }

    softmax(z) { const top = Math.max(...z), e = z.map(x => Math.exp(x - top)), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); }

    /* ---------- the models ---------- */
    raw(key, v) {
      const info = this.models[key], m = this.weights[key], n = this.vocabulary.length;
      if (info.kind === 'linear' || info.kind === 'svm') {
        const z = [...m.b];
        for (const [i, x] of v) for (let c = 0; c < 6; c++) z[c] += m.W[c * n + i] * x;
        return info.kind === 'svm' ? z : this.softmax(z);
      }
      if (info.kind === 'dnn') {                                    // forward pass of the scratch network
        let a = null; const L = info.layers;
        for (let l = 0; l + 1 < L.length; l++) {
          const w = m['p' + 2 * l], b = m['p' + (2 * l + 1)], q = L[l + 1], z = [...b];
          if (l === 0) { for (const [i, x] of v) { const r = m.position.get(i); if (r !== undefined) for (let j = 0; j < q; j++) z[j] += x * w[r * q + j]; } }
          else for (let i = 0; i < a.length; i++) if (a[i] !== 0) for (let j = 0; j < q; j++) z[j] += a[i] * w[i * q + j];
          if (l === L.length - 2) return info.output === 'sigmoid' ? z.map(x => 1 / (1 + Math.exp(-x))) : this.softmax(z);
          const f = { relu: x => Math.max(0, x), leaky_relu: x => x > 0 ? x : 0.01 * x, tanh: Math.tanh, sigmoid: x => 1 / (1 + Math.exp(-x)) }[info.activation];
          a = z.map(f);
        }
      }
      if (info.kind === 'forest') {                                 // walk every tree from its root to a leaf
        const p = [0, 0, 0, 0, 0, 0];
        for (const r of m.roots) {
          let i = r;
          while (m.feature[i] !== 65535) i += Math.fround(v.get(m.feature[i]) || 0) <= m.threshold[i] ? 1 : m.right[i];
          for (let c = 0; c < 6; c++) p[c] += m.leaf[m.threshold[i] * 6 + c];         // a leaf stores the row of its class shares
        }
        const s = p.reduce((a, b) => a + b, 0); return p.map(x => x / s);
      }
      if (info.kind === 'knn') {                                    // vote of the most similar training texts
        const x = new Float32Array(n); let norm = 0; for (const [i, y] of v) { x[i] = y; norm += y * y; } norm = Math.sqrt(norm) || 1;
        const rows = m.labels.length, d = new Float64Array(rows);
        for (let r = 0; r < rows; r++) { let s = 0; for (let j = m.indptr[r]; j < m.indptr[r + 1]; j++) s += m.values[j] * x[m.indices[j]]; d[r] = Math.max(0, 1 - (m.norms[r] ? s / m.norms[r] / norm : 0)); }
        const near = [...d.keys()].sort((a, b) => d[a] - d[b]).slice(0, info.k), p = [0, 0, 0, 0, 0, 0], exact = near.some(r => d[r] < 1e-9);
        for (const r of near) p[m.labels[r]] += info.weights === 'uniform' ? 1 : exact ? (d[r] < 1e-9 ? 1 : 0) : 1 / d[r];
        const s = p.reduce((a, b) => a + b, 0); return p.map(q => q / s);
      }
    }

    /* Scores as shares of 1. The SVM gives margins, not probabilities; softmax only makes them comparable. */
    predict(key, text) {
      const tokens = this.clean(text), v = this.vector(tokens);
      if (!v.size) return { tokens, known: 0, scores: null };
      let s = this.raw(key, v); if (this.models[key].kind === 'svm') s = this.softmax(s);
      return { tokens, known: v.size, scores: s, top: s.indexOf(Math.max(...s)) };
    }

    /* Multi-label: every topic above its own threshold. If there is none, the strongest topic. */
    detect(key, text) {
      const r = this.predict(key, text); if (!r.scores) return r;
      const t = this.models[key].thresholds, order = r.scores.map((s, i) => i).sort((a, b) => r.scores[b] - r.scores[a]);
      const topics = order.filter(i => r.scores[i] >= t[i]);
      return { ...r, thresholds: t, topics: topics.length ? topics : [r.top], sure: topics.length > 0 };
    }

    /* Which words supported the answer? Remove each word and measure how much the winning score drops. */
    explain(key, tokens, top, limit = 6) {
      const score = t => { let s = this.raw(key, this.vector(t)); return (this.models[key].kind === 'svm' ? this.softmax(s) : s)[top]; };
      const base = score(tokens), words = [...new Set(tokens)].filter(w => this.index.has(w)).slice(0, 150);
      if (words.length < 2) return words.map(w => ({ word: w, drop: base }));
      return words.map(w => ({ word: w, drop: base - score(tokens.filter(x => x !== w)) })).sort((a, b) => b.drop - a.drop).filter(o => o.drop > 0.0005).slice(0, limit);
    }
  }
  root.Engine = Engine; if (typeof module !== 'undefined') module.exports = Engine;
})(typeof window === 'undefined' ? globalThis : window);
