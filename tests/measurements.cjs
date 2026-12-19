// Exercise the shipped offline document and its real paired data without a server.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const test = require("node:test");
const domino = require(process.env.DOMINO_ROOT || "domino");
const report = path.resolve(__dirname, "../docs/measurements.html");
const html = fs.readFileSync(report, "utf8");
function mount(width) {
  const doc = domino.createDocument(html);
  const get = key => doc.getElementById(key);
  Object.defineProperty(get("chart"), "clientWidth", {value:width});
  for(const select of Array.from(doc.querySelectorAll("select"))) {
    let choice;
    Object.defineProperty(select,"value",{
      get() {
        const values=Array.from(select.querySelectorAll("option"), op=>op.getAttribute("value"));
        return values.includes(choice) ? choice : values[0] || "";
      },
      set(value) {choice=String(value);}
    });
  }
  assert.equal(doc.querySelectorAll("script[src],link[href],img[src],iframe").length,0);
  const js=doc.querySelectorAll("script")[1].textContent;
  vm.runInNewContext(js,{document:doc},{timeout:60000});
  const change=(key,value)=>{get(key).value=value;get(key).onchange();};
  return {doc,get,change};
}

test("read off primary summaries and change regimes, hardware and budgets",()=>{
  const {get,change}=mount(722);
  const body=()=>get("aggregate").textContent;
  assert.equal(get("cap").value,"24");
  assert.match(body(),/0.39060.3321/);
  assert.match(body(),/1.288×1.256×/);
  assert.match(get("contrast").textContent,/42 of 57/);
  assert.match(get("priceSummary").textContent,/0.799×.*3 of 65 halved.*1 of 65 also/);
  get("priceCase").onclick();
  assert.equal(get("device").value,"63c0828a53ee");
  assert.match(get("profilePrice").textContent,/IvyBridge.*Meets all three/);
  change("overhead",100);
  assert.match(get("priceSummary").textContent,/0.912×.*0 of 65 halved/);
  assert.equal(get("priceCase").hidden,true);
  change("overhead",0);
  assert.equal(get("operator").querySelectorAll("tr").length,6);
  change("mode","withheld");
  assert.match(body(),/1.599×1.490×/);
  assert.match(get("contrast").textContent,/47 of 58/);
  get("priceCase").onclick();
  assert.equal(get("device").value,"f108d77c7073");
  assert.match(get("profilePrice").textContent,/Mali.*Meets all three/);
  change("cap","12");
  assert.match(get("contrast").textContent,/53 of 58/);
  change("group","Imagination Technologies");
  assert.equal(get("device").querySelectorAll("option").length,1);
  assert.equal(get("chart").querySelectorAll("[data-id]").length,1);
  change("mode","additional");
  assert.equal(get("cap").value,"16");
  assert.equal(get("cap").disabled,true);
  assert.equal(get("operator").querySelectorAll("tr").length,5);
  change("group","all");
  assert.match(body(),/1.389×1.175×/);
  assert.match(get("contrast").textContent,/46 of 46/);
  get("reset").onclick();
  assert.equal(get("mode").value,"familiar");
  assert.equal(get("cap").value,"24");
  assert.equal(get("group").value,"all");
  assert.equal(get("cap").disabled,false);
});

test("select points and hidden overlaps in all seven views with a narrow chart",()=>{
  const {get,change}=mount(255);
  const payload=JSON.parse(get("records").textContent);
  let n=0;
  for(const [mode,entry] of Object.entries(payload)){
    change("mode",mode);
    for(const [b,price] of entry.caps.entries()){
      change("cap",price);
      const q=get("chart").querySelectorAll("[data-id]");
      assert.equal(q.length,entry.devices.length);
      n+=q.length;
      for(const el of Array.from(q)){
        const xy=el.getAttribute("cx")!==null ? ["cx","cy"] : ["x","y"];
        const x=Number(el.getAttribute(xy[0])),y=Number(el.getAttribute(xy[1]));
        assert.ok(x>32&&x<249&&y>7&&y<273);
      }
      const marker=q[0];
      marker.onclick();
      assert.equal(get("device").value,marker.getAttribute("data-id"));
      assert.ok(get("selected").textContent.includes(get("device").value));
      const device=entry.devices[entry.devices.length-1];
      change("device",device.id);
      const rows=Array.from(get("operator").querySelectorAll("tr"));
      assert.equal(rows.length,entry.operators.length);
      for(const [i,r] of rows.entries()) {
        const pair=device.pairs[i];
        const text=Array.from(r.children,node=>node.textContent);
        assert.equal(text[0],entry.operators[i]);
        assert.equal(text[3],String(pair[0][2][b][1]));
        assert.equal(text[4],String(pair[1][2][b][1]));
        assert.equal(text[5],pair[0][2][b][0].toFixed(3)+"×");
        assert.equal(text[6],pair[1][2][b][0].toFixed(3)+"×");
      }
      change("task",entry.operators.length-1);
      const selected=device.pairs.at(-1);
      const history=Array.from(get("purchased").querySelectorAll("tr"));
      assert.equal(history.length,2+selected[0][2][b][1]+selected[1][2][b][1]);
      assert.equal(history.filter(r=>r.className.includes("chosen")).length,2);
      assert.equal(history[0].children[4].textContent.slice(0,6),"1.000×");
      assert.equal(history.at(-1).children[2].textContent,"#"+selected[1][3][selected[1][2][b][1]][0]);
      for(const id of ["chart","aggregate","operator","result","contrast","purchased","priceSummary","profilePrice"]) {
        assert.doesNotMatch(get(id).innerHTML,/NaN|undefined|Infinity/);
      }
    }
  }
  assert.equal(n,453);
});
