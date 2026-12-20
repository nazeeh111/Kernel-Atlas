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
  function fastestAt(points, cap, exclude) {
    const eligible = points.filter(p => p.cap === cap && p.id !== exclude &&
      ["minimal", "portfolio", "evolution", "oe_database"].includes(p.policy));
    if (!eligible.length || eligible.some(p=>!(p.tokens>0 && p.worker>0 && p.speed>0))) {
      throw new Error("Missing metered agent");
    }
    return eligible.sort((a,b)=>b.speed-a.speed || b.accepted-a.accepted || a.worker-b.worker)[0];
  }
  function workerUses(a,b) {
    if (b.setup !== 0 || a.setup < 0) throw new Error("Requires a reference with no archive fee");
    const gap=b.worker-2*a.worker, setup=2*a.setup;
    if (gap<0) return null;
    if (setup<=0) return 1;
    if (gap===0) return null;
    // A boundary can round up by one. Re-evaluate the integer and its neighbor.
    let k=Math.max(1,Math.ceil(setup/gap));
    if (!Number.isSafeInteger(k)) return null;
    if (k>1 && 2*billed(a,k-1)<=billed(b,k-1)) k--;
    if (2*billed(a,k)>billed(b,k)) k++;
    return k;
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
  return { billed, limits, dominates, frontier, breakEven, totals, fastestAt, workerUses };
})();
if (typeof module !== "undefined") module.exports = AtlasMath;
