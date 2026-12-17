"use strict";
const AtlasMath = (() => {
  function billed(p, uses) {
    if (!Number.isFinite(uses) || uses < 0) throw new Error("Invalid reuse setting");
    return p.worker + (uses > 0 ? p.setup / uses : 0);
  }
  function limits(a, b, uses) {
    const time = billed(a, uses), control = billed(b, uses);
    return {
      speed: a.speed >= b.speed,
      coverage: a.accepted >= b.accepted,
      workers: time * 2 <= control,
      tokens: a.tokens * 2 <= b.tokens,
    };
  }
  function dominates(a, b, uses) {
    const diff = [a.speed - b.speed, a.accepted - b.accepted, billed(b, uses) - billed(a, uses), b.tokens - a.tokens];
    return diff.every(d => d >= 0) && diff.some(d => d > 0);
  }
  function frontier(points, uses) {
    return new Set(points.filter(a => !points.some(b => dominates(b, a, uses))).map(d => d.id));
  }
  function breakEven(p, app, uses, fusion, price) {
    if (![price, fusion].every(Number.isFinite) || fusion < 0 || fusion > 1 || price < 0) throw new Error("Invalid price");
    const delta = app.before_us * (1 - fusion) - app.after_us;
    const upfront = billed(p, uses) + p.tokens / 1e6 * price;
    const count = delta > 0 ? Math.ceil(upfront * 1e6 / delta) : null;
    return { delta, upfront, count };
  }
  function totals(rows) {
    const accepted = rows.filter(r => r[2] !== "incumbent");
    if (rows.length !== 24 || new Set(rows.map(r => r[1])).size !== 24) throw new Error("Incomplete suite");
    if (rows.some(r => r[2] === "incumbent" ? r[3] !== 1 : !(r[3] > 0))) throw new Error("Invalid decision");
    const logSum = rows.reduce((sum, r) => sum + Math.log(r[3]), 0);
    return { accepted: accepted.length, speed: Math.exp(logSum / rows.length) };
  }
  return { billed, limits, dominates, frontier, breakEven, totals };
})();
if (typeof module !== "undefined") module.exports = AtlasMath;
