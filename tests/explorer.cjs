// Run with node --test tests/explorer.cjs from the checkout root.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const math = require("../explorer/logic.js");
const project = path.join(__dirname, "..");
const scene = JSON.parse(fs.readFileSync(path.join(project,"results/test/scenario.json")));
function data(point) {
  return {id: point.policy+"-"+point.checkpoint, worker:point.gpu_seconds,setup:point.source_seconds,
    accepted:point.accepted, speed:point.speed,tokens:point.tokens};
}
const a=data(scene.primary),b=data(scene.reference);
const methods = scene.all_points.map(data);
test("a single reference governs all four outcomes",()=>{
  assert.deepEqual(math.limits(a,b,0),{speed:true,coverage:true,workers:true,tokens:true});
  assert.equal(math.limits(a,b,1).workers,false);
  assert.equal(math.limits(a,b,12).workers,false);
  assert.equal(math.limits(a,b,13).workers,true);
  assert.equal(math.limits(a,methods.find(p=>p.id==="minimal-16"),0).speed,false);
  assert.equal(math.limits(a,methods.find(p=>p.id==="fixed-8"),0).tokens,false);
});
test("full four-axis frontier agrees with raw results",()=>{
  assert.deepEqual(math.frontier(methods,0),new Set(scene.frontier.map(p=>data(p).id)));
  const values=scene.primary_rows.map(r=>[r.op,r.task,r.winner,r.speed]);
  assert.equal(math.totals(values).accepted,7);
  assert.ok(Math.abs(math.totals(values).speed-a.speed)<1e-12);
  assert.throws(()=>math.totals([...values.slice(1),values[1]]));
  values.find(x=>x[2]==="incumbent")[3]=1.5;
  assert.throws(()=>math.totals(values));
});
test("the graph reproduces both bills and rejects zero or negative recurring savings",()=>{
  const graph=scene.application;
  assert.equal(math.breakEven(a,graph,0,0,0).count,347142299);
  assert.equal(math.breakEven(a,graph,1,0,0).count,2774865786);
  assert.equal(math.breakEven(a,graph,0,0.028,0).count,null);
  assert.ok(math.breakEven(a,graph,0,0,3600).count>graph.target.calls);
  assert.equal(math.breakEven(a,{before_us:1,after_us:1},1,0,0).count,null);
  assert.throws(()=>math.breakEven(a,graph,0,-1,0));
});
test("the portable HTML contains every task and no external runtime dependency",()=>{
  const file = process.env.ATLAS_HTML || path.join(project,"docs/explorer.html");
  const page=fs.readFileSync(file,"utf8");
  const json=JSON.parse(page.match(/<script type="application\/json" id="record">(.+)<\/script>/)[1]);
  assert.doesNotMatch(page,/<(?:link|img|iframe|script|object)\b[^>]*(?:src|href|data)=/);
  assert.doesNotMatch(page,/<!--(?:DATA|ui\.css|logic\.js|screen\.js)-->/);
  assert.equal(json.studies[0].points.length,45);
  for(const study of json.studies){
    for(const p of study.points){
      const check=math.totals(p.rows);
      assert.equal(check.accepted,p.accepted);
      assert.ok(Math.abs(check.speed-p.speed)<1e-12);
    }
    const primary=study.points.find(p=>p.id===study.primary);
    assert.equal(math.breakEven(primary,study.app,0,0,0).count,study.app.target.calls);
    assert.equal(math.breakEven(primary,study.app,1,0,0).count,study.app.cold.calls);
  }
  assert.equal(json.evidence.replay.trials[4].i,51);
  assert.equal(json.evidence.replay.continuation.offered,51);
});
