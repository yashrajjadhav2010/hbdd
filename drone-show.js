/* Drone show portrait: everything is drawn on one canvas, runs locally, no libraries. */
(function () {
'use strict';
const cv = document.getElementById('c'), ctx = cv.getContext('2d');
const TAU = Math.PI * 2, LOOP = 27;
const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
const sm = x => { x = clamp(x, 0, 1); return x * x * x * (x * (6 * x - 15) + 10); };   // smootherstep
const sst = x => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };                  // smoothstep
const rnd = Math.random;
const qs = new URLSearchParams(location.search);
const store = { get: k => { try { return localStorage.getItem(k); } catch (e) { return null; } },
                set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} } };

let W, H, dpr, horizon, skyline, A = null, D = [], L = {}, fx, start = performance.now(), dotR = 2, box = null;
let name = (qs.get('name') ?? (store.get('ds_name') !== null ? store.get('ds_name') : (window.SHOW_NAME || ''))).toUpperCase().slice(0, 24).trim();

/* ---------- small image helpers ---------- */
// integral image (running sums) so any box average is instant
function integ(a, w, h) {
  const I = new Float64Array((w + 1) * (h + 1));
  for (let y = 0; y < h; y++) { let s = 0; for (let x = 0; x < w; x++) { s += a[y * w + x]; I[(y + 1) * (w + 1) + x + 1] = I[y * (w + 1) + x + 1] + s; } }
  return I;
}
function bm(I, w, h, x, y, r) {
  x = Math.round(x); y = Math.round(y);
  const x0 = Math.max(0, x - r), y0 = Math.max(0, y - r), x1 = Math.min(w, x + r + 1), y1 = Math.min(h, y + r + 1);
  if (x1 <= x0 || y1 <= y0) return 0;
  const W1 = w + 1;
  return (I[y1 * W1 + x1] - I[y0 * W1 + x1] - I[y1 * W1 + x0] + I[y0 * W1 + x0]) / ((x1 - x0) * (y1 - y0));
}
const pct = (arr, p) => { if (!arr.length) return 0; const s = Float32Array.from(arr).sort(); return s[Math.min(s.length - 1, (s.length * p) | 0)]; };

// connected pieces of a mask (4-neighbour)
function comps(m, w, h) {
  const lab = new Int32Array(w * h).fill(-1), cs = [], q = new Int32Array(w * h);
  for (let s = 0; s < w * h; s++) {
    if (!m[s] || lab[s] >= 0) continue;
    const id = cs.length, c = { id, n: 0, x0: w, y0: h, x1: 0, y1: 0, sx: 0, sy: 0 };
    let qh = 0, qt = 0; q[qt++] = s; lab[s] = id;
    while (qh < qt) {
      const i = q[qh++], x = i % w, y = (i / w) | 0;
      c.n++; c.sx += x; c.sy += y;
      if (x < c.x0) c.x0 = x; if (x > c.x1) c.x1 = x; if (y < c.y0) c.y0 = y; if (y > c.y1) c.y1 = y;
      for (let k = 0; k < 4; k++) {
        const nx = x + (k == 0 ? -1 : k == 1 ? 1 : 0), ny = y + (k == 2 ? -1 : k == 3 ? 1 : 0);
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const j = ny * w + nx; if (m[j] && lab[j] < 0) { lab[j] = id; q[qt++] = j; }
      }
    }
    cs.push(c);
  }
  return { lab, cs };
}

/* ---------- 2. READING THE PHOTO ---------- */
function process(img, sx, sy, sw, sh) {
  const w = 480, h = Math.max(16, Math.round(sh * w / sw)), n = w * h;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(img, sx, sy, sw, sh, 0, 0, w, h);
  const d = g.getImageData(0, 0, w, h).data;
  const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n), Al = new Uint8Array(n);
  for (let i = 0; i < n; i++) { R[i] = d[i * 4]; G[i] = d[i * 4 + 1]; B[i] = d[i * 4 + 2]; Al[i] = d[i * 4 + 3]; }

  // a) learn the background colours from the top rows and outer columns (k-means, k=4)
  const S = [];
  for (let x = 0; x < w; x++) for (let y = 0; y < 3; y++) S.push(y * w + x);
  for (let y = 3; y < h * 0.62; y++) for (let x = 0; x < 3; x++) { S.push(y * w + x); S.push(y * w + w - 1 - x); }
  let ce = [0, 1, 2, 3].map(k => { const i = S[(k * (S.length - 1) / 3) | 0]; return [R[i], G[i], B[i]]; });
  const as = new Int32Array(S.length);
  for (let it = 0; it < 10; it++) {
    const sum = ce.map(() => [0, 0, 0, 0]);
    S.forEach((p, j) => {
      let b = 0, bd = 1e12;
      ce.forEach((q, k) => { const dd = (R[p] - q[0]) ** 2 + (G[p] - q[1]) ** 2 + (B[p] - q[2]) ** 2; if (dd < bd) { bd = dd; b = k; } });
      as[j] = b; const s = sum[b]; s[0] += R[p]; s[1] += G[p]; s[2] += B[p]; s[3]++;
    });
    ce = ce.map((q, k) => sum[k][3] ? [sum[k][0] / sum[k][3], sum[k][1] / sum[k][3], sum[k][2] / sum[k][3]] : q);
  }
  const cnt = [0, 0, 0, 0]; as.forEach(a => cnt[a]++);
  let keep = ce.filter((q, k) => cnt[k] >= S.length * 0.1);
  if (!keep.length) keep = [ce[cnt.indexOf(Math.max(...cnt))]];
  const bgD = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (Al[i] < 128) { bgD[i] = 0; continue; }
    let m = 1e9; for (const q of keep) { const dd = Math.hypot(R[i] - q[0], G[i] - q[1], B[i] - q[2]); if (dd < m) m = dd; }
    bgD[i] = m;
  }
  const sd = S.map(p => bgD[p]);
  const tol = clamp(pct(sd, 0.85) * 1.6 + 16, 24, 72);

  // flood-fill the background from the borders, never entering the protected oval; keep the largest piece
  function separate(po) {
    const bg = new Uint8Array(n), q = new Int32Array(n); let qh = 0, qt = 0;
    const inP = (x, y) => ((x - po.cx) / po.rx) ** 2 + ((y - po.cy) / po.ry) ** 2 < 1;
    const push = (x, y) => { const i = y * w + x; if (bg[i] || bgD[i] >= tol || inP(x, y)) return; bg[i] = 1; q[qt++] = i; };
    for (let x = 0; x < w; x++) { push(x, 0); push(x, h - 1); }
    for (let y = 0; y < h; y++) { push(0, y); push(w - 1, y); }
    while (qh < qt) { const i = q[qh++], x = i % w, y = (i / w) | 0; if (x > 0) push(x - 1, y); if (x < w - 1) push(x + 1, y); if (y > 0) push(x, y - 1); if (y < h - 1) push(x, y + 1); }
    const s = new Uint8Array(n); for (let i = 0; i < n; i++) s[i] = bg[i] ? 0 : 1;
    const { lab, cs } = comps(s, w, h);
    if (!cs.length) return null;
    const big = cs.reduce((a, b) => b.n > a.n ? b : a);
    if (big.n < n * 0.05 || big.n > n * 0.92) return null;
    const out = new Uint8Array(n); for (let i = 0; i < n; i++) out[i] = lab[i] === big.id ? 1 : 0;
    return out;
  }

  // b) find the face with a skin-colour test that works for light and dark skin
  const Yf = i => 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];
  function findFace(subj) {
    let sy0 = h, sy1 = 0, cs = 0, mc = 0;
    for (let i = 0; i < n; i++) if (subj[i]) { cs++; const y = (i / w) | 0; if (y < sy0) sy0 = y; if (y > sy1) sy1 = y; mc += Math.max(R[i], G[i], B[i]) - Math.min(R[i], G[i], B[i]); }
    const m = new Uint8Array(n), isSkin = i => { const r = R[i], g = G[i], b = B[i], Y = Yf(i), Cb = 128 - .1687 * r - .3313 * g + .5 * b, Cr = 128 + .5 * r - .4187 * g - .0813 * b; return Y > 30 && Cr > 136 && Cr < 178 && Cb > 80 && Cb < 132 && r > b; };
    if (mc / Math.max(1, cs) >= 16) {
      const ys = []; for (let i = 0; i < n; i++) if (subj[i] && isSkin(i)) ys.push(Yf(i));
      const th = 0.55 * pct(ys, 0.9);
      for (let i = 0; i < n; i++) m[i] = subj[i] && isSkin(i) && Yf(i) > th ? 1 : 0;
    } else {   // black-and-white photo: use the bright pixels of the upper part
      const lim = sy0 + 0.7 * (sy1 - sy0), ys = [];
      for (let i = 0; i < n; i++) if (subj[i] && ((i / w) | 0) < lim) ys.push(Yf(i));
      const th = pct(ys, 0.62);
      for (let i = 0; i < n; i++) m[i] = subj[i] && ((i / w) | 0) < lim && Yf(i) > th ? 1 : 0;
    }
    const { lab, cs: bl } = comps(m, w, h);
    let best = null, bs = -1;
    for (const b of bl) {
      if (b.n < Math.max(30, 0.0004 * n)) continue;
      const bw = b.x1 - b.x0 + 1, bh = b.y1 - b.y0 + 1, asp = bh / bw, fill = b.n / (bw * bh);
      let s = Math.sqrt(b.n) * (asp >= 0.7 && asp <= 3 ? 1 : 0.35) * (fill > 0.4 ? 1 : fill > 0.25 ? 0.6 : 0.3);
      if (b.x0 == 0 || b.y0 == 0 || b.x1 == w - 1 || b.y1 == h - 1) s *= 0.12;
      if (b.n > 0.25 * n) s *= 0.1;
      s *= 1 - 0.6 * Math.abs(b.sx / b.n - w / 2) / (w / 2);
      s *= 1 - 0.5 * clamp((b.sy / b.n - sy0) / (sy1 - sy0 + 1), 0, 1);
      if (s > bs) { bs = s; best = b; }
    }
    let fw, cx, top;
    if (!best) { fw = 0.3 * w; cx = w / 2; top = h * 0.2; }
    else {
      // size the face from the top 45% of the blob's rows (before neck and shoulders)
      const rows = Math.max(3, Math.round((best.y1 - best.y0 + 1) * 0.45)), ws = [], cxs = [];
      for (let y = best.y0; y < best.y0 + rows && y < h; y++) {
        let a = w, b = -1; for (let x = best.x0; x <= best.x1; x++) if (lab[y * w + x] === best.id) { if (x < a) a = x; b = x; }
        if (b >= 0) { ws.push(b - a + 1); cxs.push((a + b) / 2); }
      }
      fw = pct(ws, 0.7); cx = cxs.reduce((p, q) => p + q, 0) / cxs.length; top = best.y0 - 0.08 * fw;
    }
    const fh = 1.32 * fw;
    return { cx, cy: top + fh / 2, rx: fw / 2 * 1.06, ry: fh / 2 * 1.06, top, fw, fh, found: !!best };
  }

  let s1 = separate({ cx: w * 0.5, cy: h * 0.42, rx: w * 0.13, ry: h * 0.18 }) || new Uint8Array(n).fill(1);
  const face = findFace(s1);
  const darkBg = keep.every(q => q[0] + q[1] + q[2] < 135);   // black backdrop: protect the hair area too
  let subj = separate(darkBg ? { cx: face.cx, cy: face.cy + face.ry * 0.1, rx: face.rx * 2.4, ry: face.ry * 1.75 } : { cx: face.cx, cy: face.cy, rx: face.rx * 1.2, ry: face.ry * 1.2 });
  if (!subj) {   // can't separate: soft head-and-shoulders oval around the face
    subj = new Uint8Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
      if (((x - face.cx) / (face.fw * 1.6)) ** 2 + ((y - face.cy - face.fh * 0.65) / (face.fh * 1.3)) ** 2 < 1) subj[y * w + x] = 1;
  }
  return { w, h, n, R, G, B, subj, face, small: face.fh / h < 0.24 && face.fw / w < 0.26, Yf };
}

// c-f) crop small people, fix exposure, build skin map and bust shape
function analyze(img) {
  const iw = img.naturalWidth || img.width, ih = img.naturalHeight || img.height;
  let r = process(img, 0, 0, iw, ih);
  if (r.small && r.face.found) {
    const k = iw / r.w, fw = r.face.fw * k, fh = r.face.fh * k, fcx = r.face.cx * k, ftop = r.face.top * k;
    let cw = Math.min(iw, 3.6 * fw), ch = Math.min(ih, 3.3 * fh);
    const cx0 = clamp(fcx - cw / 2, 0, iw - cw), cy0 = clamp(ftop - 0.75 * fh, 0, ih - ch);
    const r2 = process(img, cx0, cy0, cw, ch); if (r2.face.found) r = r2;
  }
  const { w, h, n, R, G, B, subj, face, Yf } = r;
  // d) exposure: stretch 2%..98.5%, then gamma so the face's 60th percentile sits at 0.66
  const ys = []; for (let i = 0; i < n; i++) if (subj[i]) ys.push(Yf(i) / 255);
  const lo = pct(ys, 0.02), hi = pct(ys, 0.985), st = y => clamp((y - lo) / (hi - lo + 1e-4), 0, 1);
  const inFace = (x, y, k) => ((x - face.cx) / (face.rx * (k || 1))) ** 2 + ((y - face.cy) / (face.ry * (k || 1))) ** 2 < 1;
  const fv = []; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (subj[y * w + x] && inFace(x, y)) fv.push(st(Yf(y * w + x) / 255));
  const f60 = clamp(pct(fv, 0.6), 0.03, 0.97), gam = clamp(Math.log(0.66) / Math.log(f60), 0.3, 3);
  const L = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const y0 = Yf(i) / 255;
    if (!subj[i]) { L[i] = y0; continue; }
    const nl = Math.pow(st(y0), gam), k = nl / Math.max(y0, 0.004);
    R[i] = Math.min(255, R[i] * k); G[i] = Math.min(255, G[i] * k); B[i] = Math.min(255, B[i] * k); L[i] = nl;
  }
  // e) skin map: close to the face's average colour and not much darker
  let sr = 0, sg = 0, sb = 0, sl = 0, sc = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (subj[i] && ((x - face.cx) / (face.rx / 2)) ** 2 + ((y - face.cy) / (face.ry / 2)) ** 2 < 1) { sr += R[i]; sg += G[i]; sb += B[i]; sl += L[i]; sc++; }
  }
  sc = Math.max(1, sc); sr /= sc; sg /= sc; sb /= sc; sl /= sc;
  const FL = Math.max(0.3, sl), skin = new Uint8Array(n);
  for (let i = 0; i < n; i++) skin[i] = subj[i] && Math.hypot(R[i] - sr, G[i] - sg, B[i] - sb) < 62 && L[i] > 0.6 * sl ? 1 : 0;
  // f) bust shape: the straight bottom becomes a gentle curve with rounded shoulders
  let bx0 = w, bx1 = 0, by0 = h, by1 = 0;
  for (let i = 0; i < n; i++) if (subj[i]) { const x = i % w, y = (i / w) | 0; if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
  const AW = bx1 - bx0 + 1, AH = by1 - by0 + 1, bust = new Uint8Array(n);
  let skinArea = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (!subj[i]) continue;
    const dx = (x - face.cx) / (AW / 2);
    if (y - by0 < AH * 0.985 - AH * 0.06 * dx * dx) { bust[i] = 1; if (skin[i] || inFace(x, y)) skinArea++; }
  }
  const dark = new Float32Array(n), white = new Float32Array(n), sk = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const mx = Math.max(R[i], G[i], B[i]), mn = Math.min(R[i], G[i], B[i]);
    dark[i] = subj[i] && L[i] < FL * 0.38 ? 1 : 0; white[i] = subj[i] && (mx - mn) / (mx + 1) < 0.2 && L[i] > 0.55 ? 1 : 0; sk[i] = skin[i];
  }
  return { w, h, L, R, G, B, subj, skin, bust, face, FL, avg: [sr, sg, sb], AW, AH, ox: bx0, oy: by0, skinArea, inFace,
    I: { L: integ(L, w, h), R: integ(R, w, h), G: integ(G, w, h), B: integ(B, w, h), D: integ(dark, w, h), S: integ(sk, w, h), W: integ(white, w, h) } };
}

/* ---------- 4. PLACING THE DRONES ---------- */
// rich, bright "ASCII-art" colour from the patch's average photo colour
function tint(c, line, Lc) {
  let r = c[0] * 1.35 + 30, g = c[1] * 1.35 + 20, b = c[2] * 1.35 + 25;
  const m = (r + g + b) / 3;
  r = Math.max(0, m + (r - m) * 2.1); g = Math.max(0, m + (g - m) * 2.1); b = Math.max(0, m + (b - m) * 2.1);
  const k = 255 / Math.max(r, g, b, 1); r *= k; g *= k; b *= k;
  if (line) { r = r * 0.62 + 76.5; g = g * 0.62 + 76.5; b = b * 0.62 + 76.5; }
  else { const v = Math.min(1, 0.5 + 0.7 * Math.pow(Lc, 0.9)); r *= v; g *= v; b *= v; }
  return [r | 0, g | 0, b | 0];
}
function hsl2rgb(h, s, l) { h = ((h % 360) + 360) % 360 / 360; const f = n => { const k = (n + h * 12) % 12, a = s * Math.min(l, 1 - l); return Math.round(255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))); }; return [f(0), f(8), f(4)]; }
function mkHash(cs, w, h) {
  const gw = Math.ceil(w / cs) + 3, g = new Array(gw * (Math.ceil(h / cs) + 3));
  return {
    near(x, y, d) {
      const cx = (x / cs | 0) + 1, cy = (y / cs | 0) + 1, d2 = d * d;
      for (let j = cy - 1; j <= cy + 1; j++) for (let i = cx - 1; i <= cx + 1; i++) {
        const a = g[j * gw + i]; if (a) for (let k = 0; k < a.length; k += 2) { const dx = a[k] - x, dy = a[k + 1] - y; if (dx * dx + dy * dy < d2) return true; }
      } return false;
    },
    add(x, y) { const k = ((y / cs | 0) + 1) * gw + (x / cs | 0) + 1; (g[k] || (g[k] = [])).push(x, y); }
  };
}

function place(a, sp, sc) {
  const { w, h, L, bust, subj, skin, face, FL, I, inFace } = a, spp = sp / sc, rad = Math.max(1, Math.round(spp * 0.4));
  const H_ = mkHash(spp, w, h), out = [];
  const avg = (x, y, r) => [bm(I.R, w, h, x, y, r), bm(I.G, w, h, x, y, r), bm(I.B, w, h, x, y, r)];
  const add = (x, y, k, c, hair) => { H_.add(x, y); out.push({ x, y, k, c, hair: !!hair }); };
  const skinC = tint(a.avg, false, FL);
  // 1) silhouette along the REAL edge against the background (not the bottom curve)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (!bust[i]) continue;
    const e = (x > 0 && !subj[i - 1]) || (x < w - 1 && !subj[i + 1]) || (y > 0 && !subj[i - w]) || (y < h - 1 && !subj[i + w]);
    if (!e || H_.near(x, y, 0.92 * spp)) continue;
    const dd = Math.hypot(face.cx - x, face.cy - y) || 1, ix = x + (face.cx - x) / dd * 2.2 * rad, iy = y + (face.cy - y) / dd * 2.2 * rad;
    const isk = skin[(clamp(Math.round(iy), 0, h - 1)) * w + clamp(Math.round(ix), 0, w - 1)], Lc = bm(I.L, w, h, ix, iy, rad);
    if (Lc < 0.06) continue;   // skip the empty dark edge of the protected hair oval
    if (!isk && Lc < 0.5) add(x, y, 0, hsl2rgb(215 + 110 * y / h + 30 * x / w, 0.9, 0.62), true); else add(x, y, 0, tint(avg(ix, iy, rad), !isk, Lc), false);
  }
  // 2) skin FILL on a clean hex grid, with gaps for eyes, brows, nostrils and smile
  const top = face.top, fh = face.fh;
  for (let j = 0, y = 0; y < h; j++, y = j * spp * 0.866) {
    for (let x = (j & 1) * spp / 2; x < w; x += spp) {
      const xi = Math.round(x), yi = Math.round(y); if (xi >= w || yi >= h) continue;
      const i = yi * w + xi; if (!bust[i]) continue;
      const onFace = inFace(x, y);
      if (!(onFace || bm(I.S, w, h, x, y, rad) > 0.5)) continue;
      if (H_.near(x, y, 0.62 * spp)) continue;
      const Lc = bm(I.L, w, h, x, y, rad), c = avg(x, y, rad);
      if (onFace) {
        const dk = bm(I.D, w, h, x, y, rad), la = bm(I.L, w, h, x, y, 8);
        const mx = Math.max(...c), mn = Math.min(...c), sat = mx ? (mx - mn) / mx : 0;
        let hue = 0; if (mx > mn) { const d = mx - mn; hue = mx == c[0] ? ((c[1] - c[2]) / d + 6) % 6 : mx == c[1] ? (c[2] - c[0]) / d + 2 : (c[0] - c[1]) / d + 4; hue *= 60; }
        const lips = (hue < 15 || hue > 335) && sat > 0.3;
        const yf = (y - top) / fh, eyeBand = yf > 0.12 && yf < 0.5, zone = yf > 0.25 && Math.abs(x - face.cx) < face.rx * 0.8;   // zone = eyes, nose, mouth
        if (!zone && (dk > 0.15 || Lc < FL * 0.55)) { add(x, y, 0, skinC, false); continue; }   // hair over forehead or cheeks: fill with smooth skin
        const gap = zone && (((dk > 0.3 || (yf > 0.55 && Lc < 0.75 * la)) && !lips) || Lc < FL * 0.5);
        if (gap) { if (eyeBand && dk > 0.3) add(x, y, 2, skinC, false); continue; }   // hidden eyelid drone
        if (eyeBand && dk > 0.08 && bm(I.W, w, h, x, y, rad) > 0.08) { add(x, y, 1, tint(c, false, Lc), false); continue; }
        add(x, y, 0, tint(c, false, Lc), false);
      } else add(x, y, 0, tint(c, false, Lc), false);
    }
  }
  // 3) hair and clothes as LINES: strongest brightness gradients, never filled
  const Lb = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { let s = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += L[(y + dy) * w + x + dx]; Lb[y * w + x] = s / 9; }
  const cand = [], mags = [];
  for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
    const i = y * w + x; if (!bust[i] || skin[i] || inFace(x, y)) continue;
    const m = Math.abs(Lb[i + 1] - Lb[i - 1]) + Math.abs(Lb[i + w] - Lb[i - w]); cand.push(i); mags.push(m);
  }
  const th = pct(mags, 0.5), ord = cand.map((i, k) => [i, mags[k]]).filter(p => p[1] >= th).sort((p, q) => q[1] - p[1]);
  for (const [i] of ord) {
    const x = i % w, y = (i / w) | 0; if (H_.near(x, y, 0.9 * spp)) continue;
    const Lc = bm(I.L, w, h, x, y, rad); if (Lc < 0.5) add(x, y, 0, hsl2rgb(215 + 110 * y / h + 30 * x / w, 0.9, 0.62), true); else add(x, y, 0, tint(avg(x, y, rad), true, Lc), false);
  }
  return { list: out, spp, rad, skinC };
}

// DENSE photo mode: thousands of tiny drones on a hex grid with the photo's own colours and brightness
function placeDense(a, N, sc) {
  const { w, h, L, bust, skin, I, inFace } = a; let B = 0; for (let i = 0; i < w * h; i++) if (bust[i]) B++;
  const spp = Math.sqrt(B / (0.866 * N)), rad = Math.max(1, Math.round(spp * 0.5)), out = [];
  for (let j = 0, y = 0; y < h; j++, y = j * spp * 0.866) for (let x = (j & 1) * spp / 2; x < w; x += spp) {
    const xi = Math.round(x), yi = Math.round(y); if (xi >= w || yi >= h) continue;
    const i = yi * w + xi; if (!bust[i]) continue;
    const Lc = bm(I.L, w, h, x, y, rad); if (Lc < 0.02) continue;      // pure black = no drone
    let c = [bm(I.R, w, h, x, y, rad), bm(I.G, w, h, x, y, rad), bm(I.B, w, h, x, y, rad)];
    const m = (c[0] + c[1] + c[2]) / 3; c = c.map(v => clamp((m + (v - m) * 1.35) * 1.02 + 4, 0, 255));
    const hair = !skin[i] && !inFace(x, y, 1.15) && Lc < 0.5 && c[0] < c[2] * 1.25;   // warm shadows (neck, chin) are skin, not hair
    if (hair) c = c.map((v, k) => Math.max(v + ([110, 130, 255][k] - v) * 0.5, [50, 65, 150][k]));   // hair glows soft blue
    out.push({ x, y, k: 0, c, hair, al: hair ? clamp(0.12 + Lc * 3.2, 0, 1) : clamp(0.25 + Math.pow(Lc, 0.75), 0, 1) });
  }
  return { list: out, spp, skinC: tint(a.avg, false, a.FL) };
}
/* ---------- name font: single-stroke polylines in a 4x6 box ---------- */
const O_ = [1,0,3,0,4,1,4,5,3,6,1,6,0,5,0,1,1,0], P_ = [0,6,0,0,3,0,4,1,4,2,3,3,0,3];
const GL = {
A:[[0,6,2,0,4,6],[.7,4,3.3,4]], B:[[0,6,0,0,3,0,4,1,4,2,3,3,0,3],[3,3,4,4,4,5,3,6,0,6]], C:[[4,1,3,0,1,0,0,1,0,5,1,6,3,6,4,5]],
D:[[0,0,0,6,2.5,6,4,4.5,4,1.5,2.5,0,0,0]], E:[[4,0,0,0,0,6,4,6],[0,3,3,3]], F:[[4,0,0,0,0,6],[0,3,3,3]],
G:[[4,1,3,0,1,0,0,1,0,5,1,6,3,6,4,5,4,3.5,2.5,3.5]], H:[[0,0,0,6],[4,0,4,6],[0,3,4,3]], I:[[1,0,3,0],[2,0,2,6],[1,6,3,6]],
J:[[4,0,4,5,3,6,1,6,0,5]], K:[[0,0,0,6],[4,0,0,3.5],[1.3,2.6,4,6]], L:[[0,0,0,6,4,6]], M:[[0,6,0,0,2,3,4,0,4,6]], N:[[0,6,0,0,4,6,4,0]],
O:[O_], P:[P_], Q:[O_,[2.5,4.5,4,6]], R:[P_,[2,3,4,6]], S:[[4,1,3,0,1,0,0,1,0,2,1,3,3,3,4,4,4,5,3,6,1,6,0,5]],
T:[[0,0,4,0],[2,0,2,6]], U:[[0,0,0,5,1,6,3,6,4,5,4,0]], V:[[0,0,2,6,4,0]], W:[[0,0,1,6,2,3,3,6,4,0]], X:[[0,0,4,6],[4,0,0,6]],
Y:[[0,0,2,3,4,0],[2,3,2,6]], Z:[[0,0,4,0,0,6,4,6]], '0':[O_], '1':[[1,1,2,0,2,6],[1,6,3,6]], '2':[[0,1,1,0,3,0,4,1,4,2,0,6,4,6]],
'3':[[0,1,1,0,3,0,4,1,4,2,3,3,1.5,3],[3,3,4,4,4,5,3,6,1,6,0,5]], '4':[[3,6,3,0,0,4,4,4]], '5':[[4,0,0,0,0,3,3,3,4,4,4,5,3,6,0,6]],
'6':[[4,.5,3,0,1,0,0,1,0,5,1,6,3,6,4,5,4,4,3,3,0,3]], '7':[[0,0,4,0,1.5,6]],
'8':[[1,3,0,2,0,1,1,0,3,0,4,1,4,2,3,3,1,3,0,4,0,5,1,6,3,6,4,5,4,4,3,3]], '9':[[4,3,1,3,0,2,0,1,1,0,3,0,4,1,4,5,3,6,1,6]],
'-':[[1,3,3,3]], '!':[[2,0,2,4.2],[2,6,2,6]], '.':[[2,6,2,6]], '♥':[[2,6,0,3,0,1,1,0,2,1,3,0,4,1,4,3,2,6]] };

function nameDrones(txt, cxs, y0, textH) {
  if (!txt) return [];
  const n = txt.length, total = n * 4 + (n - 1) * 1.6, unit = Math.min(textH / 6, W * 0.82 / total), step = 0.78 * unit;
  const x0 = cxs - total * unit / 2, yy = y0 + (textH - 6 * unit) / 2, pts = [];
  for (let ci = 0; ci < n; ci++) {
    const strokes = GL[txt[ci]]; if (!strokes) continue;
    const ox = x0 + ci * 5.6 * unit;
    for (const s of strokes) {
      const P = []; for (let k = 0; k < s.length; k += 2) P.push([ox + s[k] * unit, yy + s[k + 1] * unit]);
      let len = 0; for (let k = 1; k < P.length; k++) len += Math.hypot(P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1]);
      const at = d => { let acc = 0; for (let k = 1; k < P.length; k++) { const sl = Math.hypot(P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1]); if (d <= acc + sl || k == P.length - 1) { const u = sl ? clamp((d - acc) / sl, 0, 1) : 0; return [P[k - 1][0] + (P[k][0] - P[k - 1][0]) * u, P[k - 1][1] + (P[k][1] - P[k - 1][1]) * u]; } acc += sl; } return P[0]; };
      for (let d = 0; d <= len + 1e-6; d += step) pts.push(at(d));
      if (len % step > 0.3 * step) pts.push(at(len));
    }
  }
  const res = [];
  for (const p of pts) if (!res.some(q => Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.7 * step)) res.push(p);
  return res;
}

/* ---------- scene pieces ---------- */
function makeSkyline() {
  skyline = document.createElement('canvas'); skyline.width = Math.round(W * dpr); skyline.height = Math.round(H * dpr);
  const g = skyline.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const base = horizon, gl = g.createLinearGradient(0, H * 0.8, 0, base);   // faint city glow
  gl.addColorStop(0, 'rgba(70,35,90,0)'); gl.addColorStop(1, 'rgba(90,45,80,0.45)');
  g.fillStyle = gl; g.fillRect(0, H * 0.8, W, base - H * 0.8);
  const k = clamp(W / 1100, 0.45, 1); let x = 0;
  while (x < W) {
    const bw = (18 + rnd() * 55) * k, bh = H * (0.03 + rnd() * rnd() * (W > H ? 0.10 : 0.07));
    g.fillStyle = '#030306'; g.fillRect(x, base - bh, bw + 1, bh);
    if (rnd() < 0.12) g.fillRect(x + bw / 2 - 1, base - bh - H * 0.025, 2, H * 0.025);
    for (let wy = base - bh + 4; wy < base - 4; wy += 7) for (let wx = x + 3; wx < x + bw - 4; wx += 6)
      if (rnd() < 0.06) { g.fillStyle = `rgba(255,${190 + rnd() * 50 | 0},120,${0.25 + rnd() * 0.35})`; g.fillRect(wx, wy, 2, 2); }
    x += bw;
  }
  g.fillStyle = '#000'; g.fillRect(0, base, W, H - base);
}

/* ---------- build everything for the current size ---------- */
function build() {
  D = []; box = null;
  if (!A) return;
  const tH = name ? Math.min(H * 0.06, W * 0.1) : 0, gap = name ? H * 0.02 : 0, room = horizon - H * (W > H ? 0.14 : 0.11);
  const sc = Math.min(W * 0.9 / A.AW, (room - tH - gap) / A.AH), pw = A.AW * sc, ph = A.AH * sc, spare = room - ph - gap - tH;
  let top = W > H ? spare - H * 0.04 : spare * 0.45; top = Math.max(top, H * 0.025);
  const left = (W - pw) / 2, blockH = ph + gap + tH;
  const sp = Math.max(5, Math.sqrt(A.skinArea * sc * sc / (3600 * 0.62 * clamp(pw / 900, 0.6, 1))));
  const pl = placeDense(A, W * H > 700000 ? 15000 : 10000, sc); dotR = Math.max(1.1, pl.spp * sc * 0.5);
  const f = Math.min(W, H) * 0.1; box = { x0: left - f, x1: left + pw + f, y0: top - f, y1: top + blockH + f };
  L = { pw, ph, top, left, blockH };
  const fcx = left + (A.face.cx - A.ox) * sc, fby = top + (A.face.top + A.face.fh - A.oy) * sc;
  L.pvx = fcx; L.pvy = fby;
  const mk = (x, y, k, c, extra) => {
    const cc = c.map(Math.round), mix = cc.map(v => Math.round(v + (255 - v) * 0.7));
    return Object.assign({ x, y, k, c: cc, cr: `rgb(${cc})`, ci: `rgb(${mix})`, fade: 1, hw: 0, side: 0, d: rnd() * 0.22 }, extra);
  };
  for (const p of pl.list) {
    const x = left + (p.x - A.ox + 0.5) * sc, y = top + (p.y - A.oy + 0.5) * sc, py = p.y - A.oy;
    const e = mk(x, y, p.k, p.c, { fade: (0.12 + 0.88 * sst((A.AH * 0.985 - py) / (A.AH * 0.2))) * (p.al || 1) });
    if (p.hair) {   // hair sways: more at the bottom and away from the face
      const dd = Math.sqrt(((p.x - A.face.cx) / A.face.rx) ** 2 + ((p.y - A.face.cy) / A.face.ry) ** 2);
      e.hw = clamp(py / A.AH, 0, 1) * sst((dd - 1) / 0.8); e.side = p.x > A.face.cx ? 1 : -1;
    }
    D.push(e);
  }
  L.skinC = pl.skinC;
  for (const p of nameDrones(name, W / 2, top + ph + gap, tH)) D.push(mk(p[0], p[1], 3, [255, 196, 140], { r: Math.max(1.5, dotR * 0.55) }));
  // launch spots behind the skyline, sorted left to right by target x
  const N = D.length, byX = D.slice().sort((a, b) => a.x - b.x), cols = Math.ceil(N / 10);
  byX.forEach((e, i) => { e.lx = W * 0.06 + (i / 10 | 0) / cols * W * 0.88; e.ly = H * 0.975 + (i % 10) * H * 0.0016; });
  // globe: Fibonacci sphere points paired by position (bands by y, then by x)
  const sph = []; for (let i = 0; i < N; i++) { const yy = 1 - 2 * (i + 0.5) / N, rr = Math.sqrt(1 - yy * yy), th = i * 2.399963; sph.push({ x: Math.cos(th) * rr, y: yy, z: Math.sin(th) * rr }); }
  const byY = D.slice().sort((a, b) => a.y - b.y), bands = Math.max(1, Math.round(Math.sqrt(N) / 1.4)), bs = Math.ceil(N / bands);
  for (let b = 0; b < N; b += bs) {
    const ds = byY.slice(b, b + bs).sort((p, q) => p.x - q.x), ss = sph.slice(b, b + bs).sort((p, q) => p.x - q.x);
    ds.forEach((e, i) => { e.g = ss[i]; });
  }
  L.gcx = W / 2; L.gcy = top + 0.47 * blockH; L.grad = 0.4 * Math.min(pw, blockH);
}

/* ---------- 6. FIREWORKS ---------- */
const PAL = [[0, 30], [45, 55], [120, 160], [190, 210], [280, 320], [330, 350]];
const newFx = () => ({ rk: [], sp: [], fl: [], next: 1.5 });
function launch(f, live) {
  let tx, ty;
  for (let k = 0; k < 30; k++) {
    tx = W * (0.04 + rnd() * 0.92); ty = horizon * (0.08 + rnd() * 0.72);
    if (!box || tx < box.x0 || tx > box.x1 || ty < box.y0 || ty > box.y1) break;
  }
  const dur = 0.9 + rnd() * 0.6;
  f.rk.push({ x0: tx + (rnd() - 0.5) * W * 0.05, y0: horizon, x: tx, y: ty, age: 0, dur });
  if (live) sndLaunch(tx, dur);
}
function burst(f, x, y, silent) {
  const n = 110 + (rnd() * 80 | 0), base = Math.min(W, H) * (0.2 + rnd() * 0.12), willow = rnd() < 0.18, ring = rnd() < 0.3;
  const pr = PAL[rnd() * PAL.length | 0], hue = pr[0] + rnd() * (pr[1] - pr[0]);
  for (let i = 0; i < n; i++) {
    const a = rnd() * TAU, v = ring ? base : base * (0.3 + 0.7 * rnd());
    f.sp.push({ x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v, age: 0, max: willow ? 2.6 + rnd() : 1.3 + rnd() * 0.9, drag: willow ? 1.6 : 1.1,
      col: willow ? 'rgb(255,200,120)' : `hsl(${hue},100%,64%)` });
  }
  f.fl.push({ x, y, age: 0, h: willow ? 40 : hue });
  if (!silent) sndBurst(x, y, willow);
}
function stepFx(f, dt, live, t) {
  if (live) {
    f.next -= dt;
    if (f.next <= 0) { const hot = (t >= 6 && t <= 30) || cake.done; launch(f, true); if (hot && rnd() < 0.3) launch(f, true); f.next = hot ? 0.3 + rnd() * 0.5 : 0.9 + rnd() * 1.3; }
  }
  for (let i = f.rk.length - 1; i >= 0; i--) { const r = f.rk[i]; r.age += dt; if (r.age >= r.dur) { burst(f, r.x, r.y, !live); f.rk.splice(i, 1); } }
  const g = H * 0.09;
  for (let i = f.sp.length - 1; i >= 0; i--) {
    const s = f.sp[i]; s.age += dt; if (s.age >= s.max) { f.sp.splice(i, 1); continue; }
    const k = Math.exp(-s.drag * dt); s.vx *= k; s.vy = s.vy * k + g * dt; s.x += s.vx * dt; s.y += s.vy * dt;
  }
  for (let i = f.fl.length - 1; i >= 0; i--) { f.fl[i].age += dt; if (f.fl[i].age > 0.6) f.fl.splice(i, 1); }
}
function drawFx(c, f) {
  c.save(); c.globalCompositeOperation = 'lighter'; c.lineCap = 'round'; c.lineWidth = 1.8;
  const rr = 0.32 * Math.min(W, H);
  for (const q of f.fl) {
    const al = 0.22 * (1 - q.age / 0.6), g = c.createRadialGradient(q.x, q.y, 0, q.x, q.y, rr);
    g.addColorStop(0, `hsla(${q.h},100%,64%,${al})`); g.addColorStop(1, `hsla(${q.h},100%,64%,0)`);
    c.fillStyle = g; c.fillRect(q.x - rr, q.y - rr, rr * 2, rr * 2);
  }
  c.strokeStyle = 'rgba(255,220,180,0.8)';
  for (const r of f.rk) {
    const e = u => 1 - (1 - clamp(u, 0, 1)) ** 2, a = r.age / r.dur, b = a - 0.08 / r.dur;
    c.beginPath(); c.moveTo(r.x0 + (r.x - r.x0) * e(b), r.y0 + (r.y - r.y0) * e(b)); c.lineTo(r.x0 + (r.x - r.x0) * e(a), r.y0 + (r.y - r.y0) * e(a)); c.stroke();
  }
  for (const s of f.sp) {
    const u = s.age / s.max; let al = (1 - u) ** 1.5; if (u > 0.6) al *= 0.6 + 0.4 * Math.sin(40 * s.age);
    c.globalAlpha = Math.max(0, al); c.strokeStyle = s.col; c.beginPath(); c.moveTo(s.x - s.vx * 0.07, s.y - s.vy * 0.07); c.lineTo(s.x, s.y); c.stroke();
  }
  c.restore();
}

/* ---------- 7. FIRECRACKER SOUND (synthesized live) ---------- */
let AC = null, master, nbuf, soundOn = true;   // sound (music + fireworks) is always ON when the page opens
function audioInit() {
  if (AC) return;
  try {
    AC = new (window.AudioContext || window.webkitAudioContext)();
    const comp = AC.createDynamicsCompressor(); comp.threshold.value = -16; comp.ratio.value = 6;
    master = AC.createGain(); master.gain.value = 0.7; master.connect(comp); comp.connect(AC.destination);
    nbuf = AC.createBuffer(1, AC.sampleRate * 2, AC.sampleRate); const d = nbuf.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = rnd() * 2 - 1;
  } catch (e) { AC = null; }
}
const snd = () => soundOn && AC && AC.state === 'running';
function pan(x) { if (!AC.createStereoPanner) return master; const p = AC.createStereoPanner(); p.pan.value = clamp(x / W * 2 - 1, -1, 1); p.connect(master); return p; }
function tone(f0, f1, dur, gain, at, x) {
  const o = AC.createOscillator(), g = AC.createGain();
  o.frequency.setValueAtTime(f0, at); o.frequency.exponentialRampToValueAtTime(f1, at + dur);
  g.gain.setValueAtTime(gain, at); g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
  o.connect(g); g.connect(pan(x)); o.start(at); o.stop(at + dur + 0.05);
}
function nz(type, f0, f1, dur, gain, at, x) {
  const s = AC.createBufferSource(), f = AC.createBiquadFilter(), g = AC.createGain();
  s.buffer = nbuf; s.loop = true; f.type = type; f.frequency.setValueAtTime(f0, at); f.frequency.exponentialRampToValueAtTime(f1, at + dur);
  g.gain.setValueAtTime(gain, at); g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
  s.connect(f); f.connect(g); g.connect(pan(x)); s.start(at, rnd()); s.stop(at + dur + 0.02);
}
function sndLaunch(x, dur) {
  if (!snd() || rnd() > 0.55) return;
  const at = AC.currentTime;
  tone(700 + rnd() * 300, 1800 + rnd() * 900, dur, 0.035, at, x); nz('bandpass', 2500, 5000, dur, 0.05, at, x);
}
function sndBurst(x, y, willow) {
  if (!snd()) return;
  const far = clamp(1 - y / horizon, 0, 1), at = AC.currentTime + 0.04 + 0.18 * far, gf = 1 - 0.5 * far;
  tone(95, 38, 0.45, 0.6 * gf, at, x); nz('lowpass', 1200, 160, 1.2 + rnd() * 0.8, 0.35 * gf, at, x); nz('highpass', 1500, 1500, 0.12, 0.3 * gf, at, x);
  if (willow || rnd() < 0.35) for (let k = 0, m = 26 + (rnd() * 30 | 0); k < m; k++)
    nz('highpass', 3000, 3000, 0.012 + rnd() * 0.02, 0.12 * gf, at + (willow ? 1.4 : 0.8) + rnd() * 1.1, x);
}

/* ---------- BIRTHDAY FINALE: music, cake, wishes, confetti ---------- */
const HOLD_END = 30.3;                         // seconds: portrait is held until here, then the cake appears
let started = false;
const cake = { cutAt: 0, done: false, conf: [], until: 0, balloons: [], hearts: [] };
const startOv = document.getElementById('startOv'), skipBtn = document.getElementById('skip');
skipBtn.addEventListener('click', e => { e.stopPropagation(); start = performance.now() - 29.7 * 1000; });   // jump to the cake
const WISHES = ['Happy Birthday, Divuu Don! 💛🎉', 'May this year shine as bright as you do ✨', 'Wishing you endless smiles, love and laughter 💖',
  'You make the world a more beautiful place 🌸', 'May every dream take flight, just like these drones 🚁', 'Cheers to you, today and always! 🥂'];
const CONF = ['#ff5c8a', '#ffd23f', '#3ddc97', '#4cc9f0', '#b388ff', '#ff9f1c'];
function resetCake() { cake.cutAt = 0; cake.done = false; cake.conf = []; cake.until = 0; cake.balloons = []; cake.hearts = []; }
function begin() { started = true; start = performance.now(); fx = newFx(); resetCake(); startOv.hidden = true; }
function gate() { if ((AC && AC.state === 'running') || !soundOn) begin(); else { startOv.hidden = false; } }
startOv.addEventListener('click', () => { audioInit(); if (AC) AC.resume().then(musicStart); begin(); });
const cakeGeom = () => ({ cw: Math.min(W * 0.56, H * 0.4), bx: W / 2, by: horizon - H * 0.15 });
function hitCake(x, y) { const g = cakeGeom(); return Math.abs(x - g.bx) < g.cw * 0.6 && y > g.by - g.cw * 0.95 && y < g.by + g.cw * 0.15; }
function spawnConf(n, fromCake) {
  const g = cakeGeom();
  for (let i = 0; i < n; i++) cake.conf.push(fromCake
    ? { x: g.bx + (rnd() - 0.5) * g.cw * 0.5, y: g.by - g.cw * 0.5, vx: (rnd() - 0.5) * W * 0.7, vy: -H * (0.5 + rnd() * 0.6), r: rnd() * 6, vr: (rnd() - 0.5) * 12, c: CONF[i % 6], w: 6 + rnd() * 6, h: 3 + rnd() * 4, a: 0 }
    : { x: rnd() * W, y: -10, vx: (rnd() - 0.5) * 40, vy: H * 0.1 * (0.5 + rnd()), r: rnd() * 6, vr: (rnd() - 0.5) * 10, c: CONF[i % 6], w: 6 + rnd() * 6, h: 3 + rnd() * 4, a: 0 });
}
function spawnHearts(x, y) { for (let i = 0; i < 14; i++) cake.hearts.push({ x, y, vx: (rnd() - 0.5) * 160, vy: -60 - rnd() * 140, a: 0, s: 16 + rnd() * 16 }); }
function stepCake(dt, now, t) {
  if (started && t >= HOLD_END - 0.5 && cake.balloons.length < 14 && rnd() < dt * 1.3)   // balloons float up through the finale
    cake.balloons.push({ x: rnd() < 0.5 ? rnd() * W * 0.22 : W * (0.78 + rnd() * 0.22), y: H + 60, vy: -H * (0.05 + rnd() * 0.07), ph: rnd() * 6, r: H * (0.035 + rnd() * 0.025), c: CONF[rnd() * 6 | 0] });
  for (let i = cake.balloons.length - 1; i >= 0; i--) { const b = cake.balloons[i]; b.y += b.vy * dt; b.ph += dt; if (b.y < -b.r * 4) cake.balloons.splice(i, 1); }
  for (let i = cake.hearts.length - 1; i >= 0; i--) { const q = cake.hearts[i]; q.a += dt; q.x += q.vx * dt; q.y += q.vy * dt; q.vy += 40 * dt; if (q.a > 1.8) cake.hearts.splice(i, 1); }
  if (started && t >= HOLD_END && cake.cutAt) {
    const ct = (now - cake.cutAt) / 1000;
    if (ct >= 2 && !cake.done) { cake.done = true; cake.until = ct + 12; spawnConf(170, true); for (let i = 0; i < 6; i++) burst(fx, W * (0.12 + 0.76 * i / 5), H * (0.15 + 0.25 * rnd()), false); }
    if (cake.done && ct < cake.until && rnd() < dt * 14) spawnConf(3, false);
  }
  for (let i = cake.conf.length - 1; i >= 0; i--) {
    const q = cake.conf[i]; q.a += dt; q.vy += H * 0.3 * dt; q.vx *= 1 - 0.9 * dt; q.vy *= 1 - 0.7 * dt;
    q.x += (q.vx + Math.sin(q.a * 4 + i) * 25) * dt; q.y += q.vy * dt; q.r += q.vr * dt;
    if (q.y > H + 20) cake.conf.splice(i, 1);
  }
}
function cakeBody(c, bx, by, cw, fl, tm) {
  const rr = (x, y, w, h, r, f) => { c.beginPath(); c.roundRect(x, y, w, h, r); c.fillStyle = f; c.fill(); };
  let g = c.createLinearGradient(0, by - 0.3 * cw, 0, by); g.addColorStop(0, '#ff9cc2'); g.addColorStop(1, '#e04a8f');
  rr(bx - cw / 2, by - 0.3 * cw, cw, 0.3 * cw, cw * 0.04, g);
  g = c.createLinearGradient(0, by - 0.54 * cw, 0, by - 0.3 * cw); g.addColorStop(0, '#fff0f6'); g.addColorStop(1, '#ffa6c9');
  rr(bx - 0.34 * cw, by - 0.54 * cw, 0.68 * cw, 0.24 * cw, cw * 0.04, g);
  c.fillStyle = '#fff';
  for (let i = 0; i < 10; i++) { c.beginPath(); c.arc(bx - cw / 2 + cw * (i + 0.5) / 10, by - 0.3 * cw, cw * 0.03, 0, TAU); c.fill(); }
  for (let i = 0; i < 7; i++) { c.beginPath(); c.arc(bx - 0.34 * cw + 0.68 * cw * (i + 0.5) / 7, by - 0.54 * cw, cw * 0.028, 0, TAU); c.fill(); }
  for (let i = 0; i < 24; i++) { c.fillStyle = CONF[i % 6]; c.fillRect(bx - cw * 0.47 + cw * 0.94 * ((i * 37) % 100) / 100, by - 0.25 * cw + 0.2 * cw * ((i * 13) % 7) / 7, cw * 0.025, cw * 0.01); }
  for (let i = 0; i < 5; i++) {
    const x = bx - 0.26 * cw + i * 0.13 * cw, y = by - 0.54 * cw - 0.13 * cw;
    c.fillStyle = i % 2 ? '#7ad7ff' : '#ffe27a'; c.fillRect(x - cw * 0.015, y, cw * 0.03, 0.13 * cw);
    if (fl > 0) {
      const fy = y - cw * 0.03, k = 1 + 0.15 * Math.sin(tm * 14 + i * 2);
      c.fillStyle = `rgba(255,200,80,${0.22 * fl})`; c.beginPath(); c.arc(x, fy, cw * 0.07, 0, TAU); c.fill();
      c.fillStyle = `rgba(255,170,40,${fl})`; c.beginPath(); c.ellipse(x, fy, cw * 0.02, cw * 0.035 * k, 0, 0, TAU); c.fill();
      c.fillStyle = `rgba(255,245,170,${fl})`; c.beginPath(); c.ellipse(x, fy + cw * 0.01, cw * 0.01, cw * 0.018 * k, 0, 0, TAU); c.fill();
    }
  }
}
function drawCake(c, t) {
  if (t < 29.6) return;
  const { cw, bx, by } = cakeGeom(), a = sm((t - 29.8) / 1.2), now = performance.now(), ct = cake.cutAt ? (now - cake.cutAt) / 1000 : -1, tm = now / 1000;
  c.save(); c.globalAlpha = a;
  c.fillStyle = '#e6e6f2'; c.beginPath(); c.ellipse(bx, by + 0.01 * cw, cw * 0.62, cw * 0.06, 0, 0, TAU); c.fill();
  const sl = { x: bx + 0.05 * cw, y: by - 0.62 * cw, w: 0.26 * cw, h: 0.62 * cw };
  if (ct < 1.2) cakeBody(c, bx, by, cw, ct < 0 ? 1 : Math.max(0, 1 - ct / 0.3), tm);
  else {
    const o = sm((ct - 1.2) / 0.8);
    c.fillStyle = '#f8dfae'; c.fillRect(sl.x, by - 0.54 * cw, sl.w, 0.54 * cw); c.fillStyle = '#d9437f'; c.fillRect(sl.x, by - 0.31 * cw, sl.w, 0.02 * cw);
    c.save(); c.beginPath(); c.rect(0, 0, W, H); c.rect(sl.x, sl.y, sl.w, sl.h); c.clip('evenodd'); cakeBody(c, bx, by, cw, 0, tm); c.restore();
    c.save(); c.translate(0.03 * cw * o, 0.12 * cw * o); c.beginPath(); c.rect(sl.x, sl.y, sl.w, sl.h); c.clip(); cakeBody(c, bx, by, cw, 0, tm); c.restore();
  }
  if (ct > 0.3 && ct < 1.6) {   // the knife slides down through the cake
    const u = sm((ct - 0.3) / 0.9), ky = by - 0.75 * cw + u * 0.65 * cw; c.globalAlpha = a * clamp((1.6 - ct) / 0.4, 0, 1);
    c.fillStyle = '#dfe3ee'; c.fillRect(sl.x - cw * 0.008, ky, cw * 0.016, cw * 0.32); c.fillStyle = '#6b3b2a'; c.fillRect(sl.x - cw * 0.02, ky - cw * 0.1, cw * 0.04, cw * 0.1);
  }
  c.restore();
}
function drawOverlay(c, t) {
  for (const q of cake.conf) { c.save(); c.translate(q.x, q.y); c.rotate(q.r); c.fillStyle = q.c; c.fillRect(-q.w / 2, -q.h / 2, q.w, q.h); c.restore(); }
  if (t < 29.8) return;
  const a = sm((t - 30) / 1.2), now = performance.now(), ct = cake.cutAt ? (now - cake.cutAt) / 1000 : -1;
  c.save(); c.globalAlpha = a;
  for (const b of cake.balloons) {   // balloons with strings
    const x = b.x + Math.sin(b.ph * 1.3) * 14;
    c.strokeStyle = 'rgba(255,255,255,0.35)'; c.lineWidth = 1; c.beginPath(); c.moveTo(x, b.y + b.r * 1.25); c.quadraticCurveTo(x + Math.sin(b.ph * 2) * 10, b.y + b.r * 2.4, x, b.y + b.r * 3.4); c.stroke();
    c.fillStyle = b.c; c.beginPath(); c.ellipse(x, b.y, b.r * 0.8, b.r, 0, 0, TAU); c.fill();
    c.beginPath(); c.moveTo(x, b.y + b.r); c.lineTo(x - b.r * 0.12, b.y + b.r * 1.25); c.lineTo(x + b.r * 0.12, b.y + b.r * 1.25); c.fill();
    c.fillStyle = 'rgba(255,255,255,0.4)'; c.beginPath(); c.ellipse(x - b.r * 0.3, b.y - b.r * 0.35, b.r * 0.14, b.r * 0.24, 0.5, 0, TAU); c.fill();
  }
  const nf = 16, fh = Math.min(W / nf * 0.9, H * 0.04);   // bunting flags along the top
  c.strokeStyle = 'rgba(255,255,255,0.5)'; c.beginPath(); for (let i = 0; i <= 40; i++) { const u = i / 40; c[i ? 'lineTo' : 'moveTo'](u * W, H * 0.01 + H * 0.015 * Math.sin(Math.PI * u)); } c.stroke();
  for (let i = 0; i < nf; i++) {
    const u = (i + 0.5) / nf, x = u * W, y = H * 0.01 + H * 0.015 * Math.sin(Math.PI * u), sw = Math.sin(now / 600 + i) * 3, fw = W / nf * 0.8;
    c.fillStyle = CONF[i % 6]; c.beginPath(); c.moveTo(x - fw / 2, y); c.lineTo(x + fw / 2, y); c.lineTo(x + sw, y + fh); c.fill();
  }
  c.font = '26px system-ui,sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle';
  for (const q of cake.hearts) { c.globalAlpha = a * Math.max(0, 1 - q.a / 1.8); c.font = q.s + 'px system-ui,sans-serif'; c.fillText('💖', q.x, q.y); }
  c.restore();
  const txt = name || 'HAPPY BIRTHDAY', fs = Math.min(H * 0.07, W * 0.9 / (Math.max(10, txt.length) * 0.64));
  c.save(); c.globalAlpha = a; c.textAlign = 'center'; c.textBaseline = 'middle';
  c.font = `700 ${fs}px system-ui,sans-serif`; const gr = c.createLinearGradient(W / 2 - W * 0.3, 0, W / 2 + W * 0.3, 0);
  gr.addColorStop(0, '#ffd27a'); gr.addColorStop(1, '#ff7ac8'); c.fillStyle = gr; c.shadowColor = '#ff9ad5'; c.shadowBlur = 22; c.fillText(txt, W / 2, H * 0.11); c.shadowBlur = 0;
  const f2 = clamp(Math.min(W * 0.04, H * 0.045), 15, 30); c.font = `500 ${f2}px system-ui,sans-serif`;
  if (ct < 0) { c.globalAlpha = a * (0.6 + 0.4 * Math.sin(now / 350)); c.fillStyle = '#fff'; c.fillText('Tap the cake to cut it 🎂', W / 2, H * 0.2); }
  else if (cake.done) {   // wishes fade in and out, one at a time
    const k = (ct - 2) / 4.6, i = Math.floor(k) % WISHES.length, u = k - Math.floor(k), al = Math.min(1, u * 6, (1 - u) * 6);
    const words = WISHES[i].split(' '), lines = []; let cur = '';
    for (const wd of words) { if (cur && c.measureText(cur + ' ' + wd).width > W * 0.8) { lines.push(cur); cur = wd; } else cur = cur ? cur + ' ' + wd : wd; } lines.push(cur);
    const lh = f2 * 1.4, bh = lines.length * lh + f2, bw = Math.min(W * 0.9, Math.max(...lines.map(l => c.measureText(l).width)) + f2 * 2), cy = H * 0.24;
    c.globalAlpha = a * al; c.fillStyle = 'rgba(10,10,18,0.5)'; c.strokeStyle = 'rgba(255,255,255,0.15)'; c.beginPath(); c.roundRect(W / 2 - bw / 2, cy - bh / 2, bw, bh, 18); c.fill(); c.stroke();
    c.fillStyle = '#fff'; lines.forEach((l, j) => c.fillText(l, W / 2, cy - bh / 2 + f2 / 2 + lh * (j + 0.5)));
  }
  c.restore();
}
// "Happy Birthday" tune, synthesized live (soft bell notes plus a gentle bass)
const TUNE = [[67,.75],[67,.25],[69,1],[67,1],[72,1],[71,2],[67,.75],[67,.25],[69,1],[67,1],[74,1],[72,2],[67,.75],[67,.25],[79,1],[76,1],[72,1],[71,1],[69,1],[77,.75],[77,.25],[76,1],[72,1],[74,1],[72,2]];
const ROOT = [48, 43, 48, 43, 48, 48, 41, 43], BEAT = 0.6;
let musicOn = false, mTimer = 0, mGain = null, mIdx = 0, mBeat = 0, mNext = 0;
function note(m, at, dur, gain, type) {
  const o = AC.createOscillator(), g = AC.createGain(); o.type = type; o.frequency.value = 440 * Math.pow(2, (m - 69) / 12);
  g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(gain, at + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
  o.connect(g); g.connect(mGain); o.start(at); o.stop(at + dur + 0.05);
}
function musicTick() {
  if (!mGain) return;
  while (mNext < AC.currentTime + 1) {
    const [m, b] = TUNE[mIdx], d = b * BEAT;
    note(m, mNext, d * 1.5 + 0.3, 0.5, 'triangle'); note(m + 12, mNext, d + 0.2, 0.12, 'sine');
    if (mBeat % 3 === 0) note(ROOT[(mBeat / 3) | 0] || 48, mNext, 1.7, 0.35, 'triangle');
    mBeat += b; mNext += d; mIdx++;
    if (mIdx >= TUNE.length) { mIdx = 0; mBeat = 0; mNext += 1.6; }
  }
}
function musicStart() {
  if (musicOn || !soundOn || !AC || AC.state !== 'running') return;
  musicOn = true; mGain = AC.createGain(); mGain.gain.value = 0.22; mGain.connect(master); mNext = AC.currentTime + 0.2; mIdx = 0; mBeat = 0; mTimer = setInterval(musicTick, 200);
}
function musicStop() { musicOn = false; clearInterval(mTimer); if (mGain && AC) { mGain.gain.setTargetAtTime(0, AC.currentTime, 0.1); } mGain = null; }

/* ---------- 5. THE SHOW ---------- */
const BLINKS = [1.2, 5.1, 5.45, 9.6, 13.4];
function blinkAmt(t) {
  if (t < 8.3 || t > 30) return 0;
  const T = t % 15.5;
  for (const s of BLINKS) { const u = (T - s) / 0.26; if (u > 0 && u < 1) return Math.pow(Math.sin(Math.PI * u), 0.7); }
  return 0;
}
function drawDrones(c, t, noBlink) {
  if (!D.length) return;
  let seg = 7, t0 = 0, t1 = 1;
  if (t < 1.2) seg = 0; else if (t < 4) { seg = 1; t0 = 1.2; t1 = 4; } else if (t < 4.8) seg = 2; else if (t < 8.3) { seg = 3; t0 = 4.8; t1 = 8.3; }
  else if (t < HOLD_END) seg = 4; else return;
  const rot = TAU * (sm((t - 1.5) / 6.5) + sm((t - 19.6) / 6.5)), co = Math.cos(rot), si = Math.sin(rot);
  const aw = sm((t - 8.3) / 1.5) * (1 - sm((t - 28.8) / 1.5));         // how "alive" the held portrait is
  const bsn = 0.007 * Math.sin(TAU * t / 4.8), lift = -0.003 * L.ph * (0.5 + 0.5 * Math.sin(TAU * t / 4.8));
  const out = 1 - sm((t - 29) / 1.3), bl = noBlink ? 0 : blinkAmt(t), R = dotR;
  const sk = L.skinC;
  for (let i = 0; i < D.length; i++) {
    const e = D[i]; let x, y, a, w = 0, gb = 1;
    if (seg == 0) { x = e.lx; y = e.ly; a = 0.5 * sm((t - e.d * 2.5) / 0.5); }
    else if (seg == 7) { x = e.lx; y = e.ly; a = 0.5; }
    else {
      const q = (seg == 4 || seg == 2) ? 0 : sm(((t - t0) / (t1 - t0) - e.d) / (1 - e.d));
      const gx = e.g.x * co + e.g.z * si, gz = -e.g.x * si + e.g.z * co, p = 1 / (1.6 - gz * 0.5);
      const GX = L.gcx + gx * L.grad * 1.25 * p, GY = L.gcy - e.g.y * L.grad * 1.25 * p; gb = 0.35 + 0.65 * (gz + 1) / 2;
      if (seg == 1) { x = e.lx + (GX - e.lx) * q; y = e.ly + (GY - e.ly) * q; a = 0.5 + 0.5 * q; w = q; }
      else if (seg == 2) { x = GX; y = GY; a = 1; w = 1; }
      else if (seg == 3) { x = GX + (e.x - GX) * q; y = GY + (e.y - GY) * q; a = 1; w = 1 - q; }
      else if (seg == 4) {
        x = e.x; y = e.y; a = 1;
        if (e.k != 3 && aw > 0) {
          x += aw * (e.x - L.pvx) * bsn; y += aw * ((e.y - L.pvy) * bsn + lift);
          if (e.hw) {
            const hw = e.hw * aw;
            x += hw * (3.4 * Math.sin(1.1 * t - e.y * 0.011) + Math.sin(2.3 * t + e.y * 0.03)) + hw * e.side * 1.1 * Math.sin(0.55 * t - e.y * 0.0055);
            y += hw * 0.6 * Math.sin(1.1 * t - e.y * 0.011 + 1.3);
          }
        }
      }
      else if (seg == 5) { x = e.x + (GX - e.x) * q; y = e.y + (GY - e.y) * q; a = 1; w = q; }
      else { x = GX + (e.lx - GX) * q; y = GY + (e.ly - GY) * q; a = 1 - 0.5 * q; w = 1 - q; }
    }
    a *= out * (1 - w * (1 - gb)) * (1 - (1 - e.fade) * (1 - w));
    let cr = e.cr, ci = e.ci;
    if (e.k == 2) { if (bl <= 0.01) continue; a *= bl; cr = `rgb(${sk})`; ci = `rgb(${sk.map(v => v + (255 - v) * 0.7 | 0)})`; }
    else if (e.k == 1 && bl > 0) {   // eyes fade to skin colour while blinking
      const m = e.c.map((v, j) => Math.round(v + (sk[j] - v) * bl));
      cr = `rgb(${m})`; ci = `rgb(${m.map(v => v + (255 - v) * 0.7 | 0)})`;
    }
    if (a < 0.01) continue;
    c.globalAlpha = a; c.fillStyle = cr; c.beginPath(); c.arc(x, y, e.r || R, 0, TAU); c.fill();
    if (e.k == 3) { c.fillStyle = ci; c.beginPath(); c.arc(x, y, (e.r || R) * 0.58, 0, TAU); c.fill(); }
  }
  c.globalAlpha = 1;
}
function frame(c, t, f, noBlink) {
  const g = c.createLinearGradient(0, 0, 0, horizon); g.addColorStop(0, '#010207'); g.addColorStop(1, '#0a0b1a');
  c.fillStyle = g; c.fillRect(0, 0, W, H);          // sky repainted every frame (no trails)
  drawFx(c, f);                                      // fireworks behind the drones
  drawDrones(c, t, noBlink);
  drawCake(c, t);
  c.drawImage(skyline, 0, 0, W, H);                  // skyline on top of everything
  drawOverlay(c, t);
}

/* ---------- loop, sizing, loading ---------- */
let last = performance.now();
function tick(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  const t = started ? (now - start) / 1000 : 0;
  skipBtn.hidden = !(started && t >= 8.3 && t < HOLD_END - 1);   // Skip shows once the portrait is formed, until the cake appears
  stepFx(fx, dt, true, t); stepCake(dt, now, t);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  frame(ctx, t, fx, false);
  requestAnimationFrame(tick);
}
function resize() {
  dpr = Math.min(window.devicePixelRatio || 1, 2); W = window.innerWidth; H = window.innerHeight;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); horizon = H * 0.965;
  makeSkyline(); build(); fx = newFx();
}
let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(resize, 120); });

const welcome = document.getElementById('welcome');
function loadPhoto(src) {
  const img = new Image();
  img.onload = () => {
    try { A = analyze(img); welcome.hidden = true; resize(); gate(); }
    catch (e) { console.error(e); A = null; welcome.hidden = false; resize(); }
  };
  img.onerror = () => { A = null; welcome.hidden = false; resize(); };
  img.src = src;
}
function readFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const fr = new FileReader(); fr.onload = () => loadPhoto(fr.result); fr.readAsDataURL(file);
}

/* ---------- 8. UI ---------- */
const ICONS = {
  photo: 'M21 19V5c0-1.1-.9-2-2-2H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2zM8.5 13.5l2.5 3.01L14.5 12l4.5 6H5l3.5-4.5z',
  name: 'M2.5 4v3h5v12h3V7h5V4h-13zm19 5h-9v3h3v7h3v-7h3V9z',
  replay: 'M12 5V1L7 6l5 5V7c3.31 0 6 2.69 6 6s-2.69 6-6 6-6-2.69-6-6H4c0 4.42 3.58 8 8 8s8-3.58 8-8-3.58-8-8-8z',
  save: 'M19 9h-4V3H9v6H5l7 7 7-7zM5 18v2h14v-2H5z',
  on: 'M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z',
  off: 'M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z'
};
const bar = document.getElementById('bar'), fileIn = document.getElementById('file');
const btns = {};
[['photo', 'Choose photo (U)'], ['name', 'Change name (N)'], ['replay', 'Replay (R)'], ['save', 'Save image (S)'], ['sound', 'Sound (M)']].forEach(([id, tip]) => {
  const b = document.createElement('button'); b.title = tip; b.setAttribute('aria-label', tip);
  b.innerHTML = `<svg viewBox="0 0 24 24"><path d="${id == 'sound' ? ICONS.off : ICONS[id]}"/></svg>`; bar.appendChild(b); btns[id] = b;
});
const setSoundIcon = () => btns.sound.querySelector('path').setAttribute('d', soundOn ? ICONS.on : ICONS.off);
setSoundIcon();
function doName() {
  const v = prompt('Name to write in drones (empty = none)', name);
  if (v !== null) { name = v.toUpperCase().slice(0, 24).trim(); store.set('ds_name', name); build(); }
}
function toggleSound() {
  soundOn = !soundOn; store.set('ds_sound', soundOn ? '1' : '0');
  if (soundOn) { audioInit(); if (AC) AC.resume().then(musicStart); } else musicStop();
  setSoundIcon();
}
function save() {
  // render the held portrait (t = 14 s, eyes open) with a ring of 6 silent, freshly opened bursts
  const sv = document.createElement('canvas'); sv.width = cv.width; sv.height = cv.height;
  const c = sv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0);
  const f = newFx(), cx = W / 2, cy = (L.top || H * 0.3) + (L.blockH || H * 0.4) / 2;
  const rx = (L.pw || W * 0.5) / 2 + Math.min(W, H) * 0.2, ry = (L.blockH || H * 0.4) / 2 + Math.min(W, H) * 0.12;
  for (let i = 0; i < 6; i++) { const a = i / 6 * TAU + 0.5; burst(f, clamp(cx + Math.cos(a) * rx, W * 0.06, W * 0.94), clamp(cy + Math.sin(a) * ry, horizon * 0.1, horizon * 0.8), true); }
  for (let k = 0; k < 11; k++) stepFx(f, 0.05, false, 14);
  frame(c, 14, f, true);
  sv.toBlob(b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = (name || 'portrait').toLowerCase().replace(/[^a-z0-9]+/g, '-') + '-drone-show.png'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); }, 'image/png');
}
const act = { photo: () => fileIn.click(), name: doName, replay: () => begin(), cake: () => { begin(); start = performance.now() - 29.7 * 1000; }, save, sound: toggleSound };
Object.keys(btns).forEach(k => btns[k].addEventListener('click', e => { e.stopPropagation(); act[k](); }));
fileIn.addEventListener('change', () => { readFile(fileIn.files[0]); fileIn.value = ''; });
document.getElementById('choose').addEventListener('click', () => { const v = document.getElementById('wname').value.trim(); if (v) { name = v.toUpperCase().slice(0, 24); store.set('ds_name', name); } fileIn.click(); });
window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('drop', e => { e.preventDefault(); readFile(e.dataTransfer.files[0]); });
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.ctrlKey || e.metaKey) return;
  const m = { k: 'cake', c: 'cake', u: 'photo', n: 'name', r: 'replay', s: 'save', m: 'sound' }[e.key.toLowerCase()]; if (m) act[m]();
});
// the bar hides 2.8 s after the last movement; sound resumes on the first click if it was on
let hideT; const showBar = () => { bar.classList.remove('hide'); clearTimeout(hideT); hideT = setTimeout(() => bar.classList.add('hide'), 2800); };
['mousemove', 'pointerdown', 'touchstart'].forEach(ev => window.addEventListener(ev, showBar, { passive: true }));
window.addEventListener('pointerdown', () => { if (soundOn && !AC) audioInit(); if (AC && AC.state === 'suspended') AC.resume().then(musicStart); else musicStart(); });
cv.addEventListener('click', e => {
  if (!started) return; const now = performance.now(), t = (now - start) / 1000;
  if (t >= HOLD_END) { if (!cake.cutAt && hitCake(e.clientX, e.clientY)) cake.cutAt = now; else spawnHearts(e.clientX, e.clientY); }   // tap the cake to cut it
  else if (A && t < 4.8) start = now - 4.8 * 1000;                                              // jump to the reveal
});
showBar();

/* ---------- go ---------- */
const src = qs.get('photo') || window.PHOTO_SRC;
resize();
if (src) loadPhoto(src); else welcome.hidden = false;
requestAnimationFrame(tick);
})();
