// Exercise the generated report and its controls using the actual episode data.
const assert = require("node:assert/strict");
const test = require("node:test");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const domino = require(process.env.DOMINO_ROOT || "domino");
const preview = process.env.FIXED_TEST_SUBSET;
const root = path.resolve(__dirname,"..");
const html = fs.readFileSync(preview || path.join(root,"docs/fixed.html"),"utf8");

function mount() {
  const doc = domino.createDocument(html);
  const get = key => doc.getElementById(key);
  const data = JSON.parse(get("study").textContent);
  for (const select of Array.from(doc.querySelectorAll("select"))) {
    let choice;
    Object.defineProperty(select,"value",{
      get() {
        const ids=Array.from(select.querySelectorAll("option"), x=>x.getAttribute("value"));
        return ids.includes(choice) ? choice : ids[0] || "";
      },
      set(value) { choice=String(value); }
    });
  }
  assert.equal(doc.querySelectorAll("script[src],link[href],img[src],iframe").length,0);
  vm.runInNewContext(doc.querySelectorAll("script")[1].textContent,{document:doc},{timeout:30000});
  const change=(key,value)=>{ get(key).value=value; get(key).onchange(); };
  return {doc,get,change,data};
}

test("each selection, admission, and input geometry resolves to the issued source",()=>{
  const {doc,get,change,data}=mount();
  assert.equal(data.draws.length,preview?8:23);
  let count=0;
  const files = new Set();
  data.draws.forEach((r,i)=>{
    change("draw",i);
    assert.ok(get("selected").textContent.includes(String(r.seed)));
    assert.equal(get("task").querySelectorAll("option").length,24);
    const cells=doc.querySelectorAll("#matrix button");
    assert.equal(cells.length,data.draws.length);
    assert.equal(cells[i].getAttribute("aria-pressed"),"true");
    let admitted=0;
    r.tasks.forEach((t,j)=>{
      change("task",j);
      if (!t.source) {
        assert.equal(get("code").textContent,"");
        assert.equal(get("save").hasAttribute("href"),false);
        assert.equal(get("sourceBox").hidden,true);
        assert.match(get("decision").textContent,/Keep the existing kernel/);
        assert.equal(t.speed,1);
      } else {
        admitted++; count++; files.add(t.source);
        assert.equal(get("sourceBox").hidden,false);
        const code=get("code").textContent;
        assert.equal(crypto.createHash("sha256").update(code).digest("hex"),t.sha256);
        assert.equal(get("save").getAttribute("download"),t.source);
        assert.equal(decodeURIComponent(get("save").getAttribute("href").split(",")[1]),code);
        assert.ok(get("launch").textContent.includes(t.grid.toLocaleString("en-US")));
        assert.ok(get("launch").textContent.includes(String(t.block)+" threads"));
        if (!preview) {
          assert.equal(code,fs.readFileSync(path.join(root,"examples/crossed",t.source),"utf8"));
        }
      }
    });
    assert.equal(admitted,r.points.budgeted.admitted);
  });
  assert.ok(count>0);
  assert.equal(files.size,Object.keys(data.kernels).length);
});

test("one selected point controls all four checks at every archive price",()=>{
  const {doc,get,change,data}=mount();
  const summary=preview?null:JSON.parse(fs.readFileSync(path.join(root,"results/crossed/summary.json")));
  for (const horizon of ["available","1","10","100"]) {
    change("horizon",horizon);
    for(const agent of ["fixed","best",...data.agents]) {
      change("agent",agent);
      const cells=doc.querySelectorAll("#matrix button");
      let passes=0;
      data.draws.forEach((d,i)=>{
        const a=d.points.budgeted,ref=agent==="fixed"?data.champion:agent==="best"?d.fastest:agent;
        const b=d.points[ref], archive=horizon==="available"?0:data.archive/Number(horizon);
        const tests=[a.speed>=b.speed,a.admitted>=b.admitted,a.worker+archive<=b.worker/2,a.tokens<=b.tokens/2];
        tests.push(tests.every(Boolean));
        passes+=Number(tests[4]);
        const bits=Array.from(cells[i].querySelectorAll("span"),v=>v.textContent).slice(1);
        assert.deepEqual(bits,tests.map(x=>x?"✓":"×"));
      });
      assert.ok(get("headline").textContent.startsWith(passes+" of "+data.draws.length));
      if (summary) {
        const c=summary.goals[horizon];
        assert.equal(passes,agent==="best"?c.fastest.joint:c.by_agent[agent==="fixed"?data.champion:agent].joint);
      }
    }
  }
});

test("matrix navigation and reset retain a consistent agent, price and task",()=>{
  const {doc,get,change,data}=mount();
  change("agent","best"); change("horizon","1");
  const cols=doc.querySelectorAll("#matrix button");
  cols[cols.length-1].onclick();
  const last=data.draws.at(-1);
  assert.equal(get("draw").value,String(data.draws.length-1));
  assert.equal(get("agent").value,"best");
  assert.ok(get("selected").textContent.includes(String(last.seed)));
  assert.ok(get("charge").textContent.includes(data.archive.toFixed(2)));
  const n=last.payback["1"];
  assert.ok(get("application").textContent.includes(n===null?"does not recover":n.toLocaleString("en-US")));
  get("reset").onclick();
  assert.equal(get("horizon").value,"available");
  assert.equal(get("draw").value,"0");
  assert.equal(get("agent").value,"fixed");
  assert.equal(doc.querySelectorAll('#matrix [aria-pressed="true"]').length,1);
  assert.ok(get("charge").textContent.includes("0.00 s for the archive"));
});

test("efficient and affordable sets use all 51 same-draw points at each price",()=>{
  const {get,change,data}=mount();
  const entries=()=>Array.from(get("frontRows").querySelectorAll("tbody tr[data-policy]"));
  const key=row=>row.getAttribute("data-policy")+"/"+row.getAttribute("data-cap");
  const id=p=>p.policy+"/"+p.cap;
  const ids=list=>list.map(id).sort();
  const visible=()=>entries().map(key).sort();
  for (const [index,d] of data.draws.entries()) {
    change("draw",index);
    assert.equal(d.grid.length,51);
    assert.equal(new Set(ids(d.grid)).size,51);
    const ref=index%2 ? d.fastest : data.champion;
    change("agent",index%2 ? "best" : "fixed");
    const b=d.points[ref];
    for(const h of ["available","1","10","100"]) {
      change("horizon",h);
      const front=d.grid.filter(p=>!d.grid.some(x=>{
        const gain=[x.speed-p.speed,x.admitted-p.admitted,p.fees[h]-x.fees[h],p.tokens-x.tokens];
        return gain.every(k=>k>=0)&&gain.some(k=>k>0);
      }));
      change("filter","efficient");assert.deepEqual(visible(),ids(front));
      const cheap=d.grid.filter(p=>p.tokens<=b.tokens/2 && p.fees[h]<=b.worker/2);
      change("filter","within");assert.deepEqual(visible(),ids(cheap));
      const passed=cheap.filter(p=>p.speed>=b.speed && p.admitted>=b.admitted);
      change("filter","pass");assert.deepEqual(visible(),ids(passed));
      if(passed.length===0)assert.match(get("frontRows").textContent,/No checkpoint/);
      change("filter","all");assert.deepEqual(visible(),ids(d.grid));
      const all=new Map(d.grid.map(p=>[id(p),p]));
      for(const el of entries()) {
        const p=all.get(key(el)), cells=Array.from(el.children,x=>x.textContent);
        assert.ok(cells[0].trim() && cells[0]!=="undefined");
        assert.equal(cells[2],p.speed.toFixed(5)+"×");
        assert.equal(cells[4],p.fees[h].toFixed(2)+" s");
        assert.equal(cells[6],front.includes(p)?"Yes":"No");
        assert.equal(cells[7],cheap.includes(p)?"Yes":"No");
        assert.equal(cells[8],passed.includes(p)?"Met":"Missed");
      }
    }
  }
  get("reset").onclick();
  assert.equal(get("filter").value,"efficient");
});
