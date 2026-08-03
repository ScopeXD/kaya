/* =============================================================================
 * Posture Coach — One-Euro filtering
 * Adaptive low-pass filter: at low speed a low cutoff kills jitter; at high
 * speed the cutoff rises so tracking doesn't lag. Applied per keypoint, per
 * axis, as the last stage of the pipeline (the approach production pose
 * systems use, including MediaPipe's own).
 * ========================================================================== */
(function (global) {
  'use strict';

  function alpha(dt, cutoff) {
    const r = 2 * Math.PI * cutoff * dt;
    return r / (r + 1);
  }

  function OneEuro(minCutoff, beta, dCutoff) {
    this.minCutoff = minCutoff == null ? 1.2 : minCutoff;
    this.beta = beta == null ? 0.3 : beta;
    this.dCutoff = dCutoff == null ? 1.0 : dCutoff;
    this.x = null; this.dx = 0; this.t = null;
  }
  OneEuro.prototype.filter = function (x, t) {
    if (this.t == null) { this.t = t; this.x = x; return x; }
    const dt = Math.max((t - this.t) / 1000, 1e-3);
    this.t = t;
    const dxRaw = (x - this.x) / dt;
    const aD = alpha(dt, this.dCutoff);
    this.dx = aD * dxRaw + (1 - aD) * this.dx;
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    const a = alpha(dt, cutoff);
    this.x = a * x + (1 - a) * this.x;
    return this.x;
  };
  OneEuro.prototype.reset = function () { this.x = null; this.dx = 0; this.t = null; };

  /* Filters a whole skeleton: one OneEuro per landmark per axis (x, y, z). */
  function PoseFilter(opts) {
    opts = opts || {};
    this.minCutoff = opts.minCutoff; this.beta = opts.beta;
    this.f = {}; // name -> {x,y,z} filters
  }
  PoseFilter.prototype.apply = function (kps, t) {
    const out = [];
    for (const kp of kps) {
      if (!kp || !kp.name) { out.push(kp); continue; }
      let f = this.f[kp.name];
      if (!f) f = this.f[kp.name] = {
        x: new OneEuro(this.minCutoff, this.beta),
        y: new OneEuro(this.minCutoff, this.beta),
        z: new OneEuro(this.minCutoff, this.beta)
      };
      // if the landmark vanished (low visibility), reset so it re-locks cleanly
      if (kp.score != null && kp.score < 0.2) { f.x.reset(); f.y.reset(); f.z.reset(); out.push(kp); continue; }
      out.push({
        name: kp.name, score: kp.score,
        x: f.x.filter(kp.x, t),
        y: f.y.filter(kp.y, t),
        z: kp.z == null ? undefined : f.z.filter(kp.z, t)
      });
    }
    return out;
  };
  PoseFilter.prototype.reset = function () { this.f = {}; };

  const api = { OneEuro, PoseFilter };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else global.PoseFilters = api;
})(typeof window !== 'undefined' ? window : globalThis);
