/* TinyGPT forward pass, ported line-for-line from our C code (proj/src/*.c)
   so the slides can run the same model with the same trained weights.
   The graded demo is still the C program. */
(function (root) {
  const VOCAB = ["<unk>", "<bos>", "<eos>", ".", "the", "dragon", "robot", "cat",
    "went", "to", "cave", "lab", "garden", "found", "a", "key", "bolt", "fish"];
  const CONTEXT = 8, D = 8, DFF = 16;

  function wordId(w) { const i = VOCAB.indexOf(w); return i < 0 ? 0 : i; }

  /* tokenize(): <bos> first, words = [A-Za-z0-9_]+, lowercase, '.' is a token */
  function tokenize(text) {
    const ids = [1];
    const re = /[A-Za-z0-9_]+|\./g;
    let m;
    while ((m = re.exec(text)) !== null) {
      ids.push(m[0] === "." ? 3 : wordId(m[0].toLowerCase()));
    }
    return ids.length > CONTEXT ? null : ids;
  }

  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  function softmax(s) {
    const mx = Math.max(...s);
    const e = s.map(v => Math.exp(v - mx));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / sum);
  }
  /* out[j] += in[i] * W[i][j]  (no transpose) */
  function rowTimes(v, W) {
    const out = new Array(W[0].length).fill(0);
    for (let i = 0; i < v.length; i++)
      for (let j = 0; j < out.length; j++) out[j] += v[i] * W[i][j];
    return out;
  }

  function forward(ids, W) {
    const L = ids.length;
    /* M2: embeddings */
    const x = ids.map((id, t) => W.token_embeddings[id].map((v, d) => v + W.position_embeddings[t][d]));
    /* M3: causal self-attention */
    const q = x.map(r => rowTimes(r, W.wq));
    const k = x.map(r => rowTimes(r, W.wk));
    const v = x.map(r => rowTimes(r, W.wv));
    const scale = 1 / Math.sqrt(D);
    const att = [], h = [];
    for (let t = 0; t < L; t++) {
      const scores = [];
      for (let j = 0; j <= t; j++) scores.push(dot(q[t], k[j]) * scale);
      const w = softmax(scores);
      const ctx = new Array(D).fill(0);
      for (let j = 0; j <= t; j++) for (let d = 0; d < D; d++) ctx[d] += w[j] * v[j][d];
      const proj = rowTimes(ctx, W.wo);
      h.push(x[t].map((val, d) => val + proj[d]));
      att.push(w.concat(new Array(L - t - 1).fill(0)));
    }
    /* M4: feed-forward with ReLU + residual */
    const z = h.map(r => {
      const hid = rowTimes(r, W.w1).map((s, u) => Math.max(0, s + W.b1[u]));
      const o = rowTimes(hid, W.w2);
      return r.map((val, d) => val + o[d] + W.b2[d]);
    });
    /* M4: last position -> 18 logits -> softmax */
    const logits = rowTimes(z[L - 1], W.wout).map((s, c) => s + W.bout[c]);
    return { x, att, probs: softmax(logits), logits };
  }

  root.TinyGPT = { VOCAB, CONTEXT, tokenize, forward, wordId };
  if (typeof module !== "undefined") module.exports = root.TinyGPT;
})(typeof window !== "undefined" ? window : globalThis);

/* TinyGPT+ spelling correction, ported from proj/bonus/bonus.c */
(function (root) {
  const T = root.TinyGPT, V = T.VOCAB;
  function editDistance(a, b) {
    const n = a.length, m = b.length;
    const d = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: m + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
    for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1] && d[i - 2][j - 2] + 1 < d[i][j])
        d[i][j] = d[i - 2][j - 2] + 1;
    }
    return d[n][m];
  }
  function correctWord(w) {
    const id = T.wordId(w);
    if (id !== 0) return { id, dist: 0 };
    let best = 0, bestDist = 99, ties = 0;
    for (let v = 4; v < V.length; v++) {
      const dist = editDistance(w, V[v]);
      if (dist < bestDist) { bestDist = dist; best = v; ties = 0; }
      else if (dist === bestDist) ties++;
    }
    return (bestDist <= (w.length <= 3 ? 1 : 2) && ties === 0) ? { id: best, dist: bestDist } : { id: 0, dist: bestDist };
  }
  /* returns the corrected text and the list of changes */
  function correctPrompt(text) {
    const fixes = [];
    const out = text.replace(/[A-Za-z0-9_]+/g, raw => {
      const w = raw.toLowerCase(), r = correctWord(w);
      if (r.id !== 0 && T.wordId(w) === 0) { fixes.push({ from: w, to: V[r.id], dist: r.dist }); return V[r.id]; }
      return w;
    });
    return { text: out, fixes };
  }
  T.editDistance = editDistance; T.correctPrompt = correctPrompt;
})(typeof window !== "undefined" ? window : globalThis);
