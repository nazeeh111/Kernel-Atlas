// Integration checks for the actual HTML before distribution. Uses an offline DOM
// parser. Synthetic client sizes exercise chart geometry, not browser layout.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const test = require("node:test");
const domino = require(process.env.DOMINO_ROOT || "domino");
const report = process.env.ATLAS_HTML || path.resolve(__dirname, "../docs/explorer.html");

function mount(width) {
  const html = fs.readFileSync(report, "utf8");
  const document = domino.createDocument(html);
  const element = document.defaultView?.Element || require(path.join(path.dirname(require.resolve(process.env.DOMINO_ROOT || "domino")), "Element"));
  const proto = element.prototype;
  if (!("dataset" in proto)) Object.defineProperty(proto, "dataset", {
    get() {
      return Object.fromEntries(Array.from(this.attributes)
        .filter(a => a.name.startsWith("data-")).map(a => [a.name.slice(5),a.value]));
    }
  });
  if (!proto.replaceChildren) proto.replaceChildren = function(){ this.innerHTML = ""; };
  const get = id => document.getElementById(id);
  for (const el of Array.from(document.querySelectorAll("select"))) {
    let selected;
    Object.defineProperty(el,"value",{
      get(){
        const values = Array.from(this.querySelectorAll("option"), x => x.getAttribute("value"));
        return values.includes(selected) ? selected : values[0];
      },
      set(v){ selected=String(v); }
    });
  }
  get("price").checkValidity = () => Number(get("price").value) >= 0 && Number(get("price").value)<=1e9;
  for (const plot of ["plot","curve","bars"]) {
    Object.defineProperties(get(plot),{clientWidth:{value:width},clientHeight:{value:316}});
  }
  const scripts = Array.from(document.querySelectorAll("script")).slice(1).map(s=>s.textContent);
  const context = { document, ResizeObserver: class {observe(){}}, console };
  vm.runInNewContext(scripts.join("\n"), context, {timeout:20000});
  const view = name => document.querySelector('button[data-view="'+name+'"]').onclick();
  const change = (id,v) => { const el=get(id); el.value=String(v); (el.onchange || el.oninput)(); };
  return {get,change,view,document};
}

for(const width of [280, 704]) {
  test("render and change the comparison at synthetic plot width "+width,()=>{
    const {get,change}=mount(width);
    assert.equal(get("outcome").textContent,"4 of 4 point targets met");
    assert.equal(get("matrix").querySelectorAll("button").length,24);
    assert.equal(get("plot").querySelectorAll("[data-point]").length,45);
    assert.equal(get("all-points").querySelectorAll("tr").length,45);
    assert.doesNotMatch(get("plot").innerHTML,/NaN|undefined|Infinity/);
    change("uses","1");
    assert.equal(get("outcome").textContent,"3 of 4 point targets met");
    change("uses","13");
    assert.equal(get("outcome").textContent,"4 of 4 point targets met");
    get("fastest").onclick();
    assert.equal(get("ref").value,"minimal-16");
    assert.equal(get("outcome").textContent,"3 of 4 point targets met");
    get("reset").onclick();
    assert.equal(get("uses").value,"0");
    change("axis","tokens");
    assert.match(get("plot").textContent,/Metered model tokens/);
    get("plot").querySelector('[data-point="gp-4"]').onclick();
    assert.equal(get("pick").value,"gp-4");
    get("matrix").querySelector('[data-row="7"]').onclick();
    assert.match(get("task-info").textContent,/distance-512x512x256-s1/);
    for (const el of Array.from(get("profile").querySelectorAll("option"))) {
      change("profile",el.getAttribute("value"));
      for (const pick of Array.from(get("pick").querySelectorAll("option"))) {
        change("pick",pick.getAttribute("value"));
        assert.doesNotMatch(get("plot").innerHTML,/NaN|undefined|Infinity/);
        assert.equal(get("matrix").querySelectorAll("button").length,24);
      }
    }
  });
}

test("serial graph, cold archive, loss of advantage and reset",()=>{
  const {get,change,view}=mount(624);
  view("payback");
  assert.equal(get("count").textContent,"347,142,299");
  change("pay-uses",1);
  assert.equal(get("count").textContent,"2,774,865,786");
  change("fusion","2.8");
  assert.equal(get("count").textContent,"No finite payback");
  get("price-reset").onclick();
  change("price","-1");
  assert.equal(get("count").textContent,"Enter a valid price");
  get("price-reset").onclick();
  assert.equal(get("count").textContent,"347,142,299");
  for (const el of Array.from(get("profile").querySelectorAll("option"))) {
    change("profile",el.getAttribute("value"));
    assert.equal(get("steps").querySelectorAll("tr").length,5);
    assert.doesNotMatch(get("curve").innerHTML,/NaN|undefined|Infinity/);
  }
});

test("no future observation in the truncated archive view",()=>{
  const {get,change,view}=mount(624);
  view("transfer");
  assert.equal(get("prediction").querySelectorAll("tr").length,4);
  assert.match(get("prediction").textContent,/2080 Ti · withheld/);
  get("stop").onclick();
  assert.match(get("found").textContent,/Discard/);
  assert.doesNotMatch(get("score-suffix").textContent,/1\.181/);
  change("look",10);
  assert.match(get("found").textContent,/0\.842/);
  change("look",11);
  assert.match(get("discovery").textContent,/Entry 51/);
  get("extend").onclick();
  assert.match(get("score-suffix").textContent,/1\.181/);
  assert.equal(get("bars").querySelectorAll("rect").length,10);
});
