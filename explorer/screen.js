"use strict";
const record = JSON.parse(document.getElementById("record").textContent);
const { billed, limits, frontier, breakEven, totals, fastestAt, workerUses } = AtlasMath;
const get = id => document.getElementById(id);
const formats = new Map();
function fmt(v,digits=0){
  if(!formats.has(digits)) formats.set(digits,new Intl.NumberFormat("en-US", {
    maximumFractionDigits:digits, minimumFractionDigits:digits
  }));
  return formats.get(digits).format(Number(v));
}
const ratio = v => fmt(v, 5) + "×";
const nameOf = p => record.policies[p.policy] + " · " + p.cap;
const ink = "#142d3d", gray = "#586f7b", teal = "#006862", green = "#e2f2ef", rust = "#993d1d", grid = "#d5dfe2";
const tableRow = values => "<tr>" + values.map(v => "<td>" + v + "</td>").join("") + "</tr>";
const tag = (x, y, value, anchor = "start", cls = "") =>
  '<text class="' + cls + '" x="' + x + '" y="' + y + '" text-anchor="' + anchor + '">' + value + "</text>";
const line = (x1, y1, x2, y2, color = grid, dash = "", stroke = 1) =>
  '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" stroke="' + color +
  '" stroke-width="' + stroke + '" stroke-dasharray="' + dash + '"/>';
const rect = (x, y, w, h, color) =>
  '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" fill="' + color + '"/>';
let current = record.studies[0], visible = "frontier", selectedTask = 0;
let referenceMode="matched", previousTable, tableUses;
function point(id) { return current.points.find(p => p.id === id); }

function chart(id, bottom = 48) {
  const root = get(id), w = root.clientWidth, h = root.clientHeight;
  const left = w < 480 ? 54 : 64, right = w - 16, top = 20, base = h - bottom;
  const draw = text => {
    root.innerHTML = '<svg width="' + w + '" height="' + h + '" viewBox="0 0 ' + w + ' ' + h +
      '" xmlns="http://www.w3.org/2000/svg">' + text + "</svg>";
  };
  return { root, w, h, left, right, top, base, draw };
}
function renderFrontier() {
  const {root, w, h, left, right, top, base, draw} = chart("plot");
  if (w < 120) return;
  const a = point(get("pick").value), b = point(get("ref").value);
  const uses = Number(get("uses").value), money = get("axis").value === "worker";
  const value = p => money ? billed(p, uses) : p.tokens;
  const chosen = current.points, front = frontier(chosen, uses);
  const xticks = w < 460 ? 3 : 5;
  const step = Math.max(1, Math.ceil(Math.max(...chosen.map(value)) * 1.04 / (xticks * 50))) * 50;
  const maxX = xticks * step;
  const ceiling = Math.max(...chosen.map(p => p.speed));
  const floor = Math.min(1, ...chosen.map(p => p.speed));
  const yStep = Math.max(.01, Math.ceil((ceiling - floor) / .04) / 100);
  const minY = Math.floor(floor / .01 + 1e-8) * .01;
  const x = v => left + (right - left) * v / maxX;
  const y = v => base - (base - top) * ((v - minY) / yStep + .14) / 4.3;
  const gate = x(value(b) / 2), target = y(b.speed);
  let svg = rect(left, top, Math.max(0,gate-left), Math.max(0,target-top), green);
  for (let i=0; i<=xticks; ++i) {
    svg += line(x(i*step), top, x(i*step), base);
    svg += tag(x(i*step), base+20, fmt(i*step), i===xticks?"end":"middle");
  }
  for (let i=0; i<=4; ++i) {
    const val = minY + i*yStep;
    svg += line(left, y(val), right, y(val));
    svg += tag(left-8, y(val)+4, fmt(val,2)+"×", "end");
  }
  svg += line(gate, top, gate, base, gray, "5 4", 1.4);
  svg += line(left, target, right, target, rust, "3 5");
  svg += tag((left+right)/2, h-3, money ? "Modeled worker seconds" : "Metered model tokens", "middle", "title");
  const ordered = [...chosen].sort((p,q) => Number(front.has(p.id))-Number(front.has(q.id)));
  const dot = (p,r,fill,stroke,sw) =>
    '<circle class="mark" role="button" aria-label="' + nameOf(p) + ', ' + ratio(p.speed) +
    '" data-point="' + p.id + '" cx="' + x(value(p)) + '" cy="' + y(p.speed) +
    '" r="' + r + '" fill="' + fill + '" stroke="' + stroke + '" stroke-width="' + sw + '"/>';
  for (const p of ordered) {
    if (p !== a && p !== b) svg += dot(p,4.5,front.has(p.id)?gray:"#fff",gray,1.5);
  }
  if (a !== b) svg += '<rect transform="translate(' + x(value(b)) + " " + y(b.speed) +
    ') rotate(45)" x="-8" y="-8" width="16" height="16" stroke="' + rust +
    '" stroke-width="2.5" fill="white" class="mark" role="button" data-point="' + b.id +
    '" aria-label="' + nameOf(b) + '"/>';
  svg += dot(a,7,teal,"#fff",2);
  draw(svg);
  const tip=document.createElement("div");
  tip.className="hover-read";
  tip.hidden=true;
  root.appendChild(tip);
  Array.from(root.querySelectorAll("[data-point]")).forEach(el=>{
    const p = point(el.dataset.point);
    const show = () => {
      tip.textContent=nameOf(p)+" · "+ratio(p.speed)+" · "+p.accepted+"/24 · "+fmt(billed(p,uses),1)+" s · "+fmt(p.tokens)+" tokens";
      tip.hidden=false;
      tip.style.left = Math.max(0,Math.min(w-tip.offsetWidth,x(value(p))+12))+"px";
      tip.style.top = Math.max(0,Math.min(h-tip.offsetHeight,y(p.speed)-tip.offsetHeight-8))+"px";
    };
    el.onpointerenter=show;
    el.onpointerleave=()=>{tip.hidden=true};
    el.setAttribute("tabindex",p===a?"0":"-1");
    el.onfocus=show;
    el.onblur=()=>{tip.hidden=true};
    el.onkeydown=event=>{
      if(!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown","Enter"," "].includes(event.key)) return;
      event.preventDefault();
      const offset=({ArrowLeft:-1,ArrowRight:1,ArrowUp:-1,ArrowDown:1})[event.key]||0;
      const dest=ordered[(ordered.indexOf(p)+offset+ordered.length)%ordered.length];
      choose(dest.id);
      root.querySelector('[data-point="'+dest.id+'"]').focus();
    };
    el.onclick=()=>choose(p.id);
  });
  get("chart-info").textContent = front.size+" non-dominated points across speed, admissions and both costs. Shading marks the speed and "+(money?"time":"token")+" thresholds only. Select a point or use the policy menu.";
}
function verdict(id, ok, text) {
  const el=get(id);
  el.textContent=text;
  el.parentElement.classList.toggle("miss",!ok);
}
function comparison() {
  const a=point(get("pick").value), uses=Number(get("uses").value);
  if (referenceMode==="matched" || referenceMode==="fastest") {
    get("ref").value=fastestAt(current.points,referenceMode==="matched"?a.cap:16,a.id).id;
  } else if(referenceMode==="preset") {
    get("ref").value="evolution-16";
  }
  const b=point(get("ref").value);
  for (const id of ["matched","fastest","preset"]) get(id).setAttribute("aria-pressed",String(id===referenceMode));
  get("preset").hidden=current.primary!=="atlas-8";
  const selection=referenceMode==="manual"?"Manual comparison":referenceMode==="preset"?"Original study pair":
    "Fastest other metered agent at "+b.cap;
  get("comparison-basis").textContent=selection+" · "+(a.cap===b.cap?"Equal trial caps":"Unequal trial caps");
  get("matched").textContent="Same cap · "+a.cap;
  const state=limits(a,b,uses);
  const metric = (name,pass,u,v) => '<tr><td><span aria-label="' + (pass?"Met":"Missed") +
    '" class="'+(pass?"good":"bad")+'">'+(pass?"✓":"×")+"</span>"+name+"</td><td class='"+
    (pass?"good":"bad")+"'>"+u+"</td><td>"+v+"</td></tr>";
  get("kpis").innerHTML =
    metric("Speed",state.speed,ratio(a.speed),ratio(b.speed))+
    metric("Accepted",state.coverage,a.accepted+"/24",b.accepted+"/24")+
    metric("Worker s",state.workers,fmt(billed(a,uses),1),fmt(billed(b,uses),1))+
    metric("Tokens",state.tokens,fmt(a.tokens),fmt(b.tokens));
  const passes=Object.values(state).filter(Boolean).length;
  verdict("outcome",a!==b&&passes===4,a===b?"Choose two different points":passes+" of 4 point targets met");
  const detail=[];
  if (a===b) detail.push("The selection and reference are identical.");
  else {
    if(!state.speed) detail.push("Slower by "+fmt((1-a.speed/b.speed)*100,3)+"%.");
    if(!state.coverage) detail.push("Short by "+(b.accepted-a.accepted)+" accepted task"+(b.accepted-a.accepted===1?"":"s")+".");
    if(!state.workers) {
      const gap=billed(a,uses)-billed(b,uses)/2;
      detail.push("Worker bill exceeds half by "+(gap<.01?"less than 0.01":fmt(gap,2))+" s.");
    }
    if(!state.tokens) detail.push("Token bill exceeds half by "+fmt(a.tokens-b.tokens/2,1)+".");
    if(!b.tokens) detail.push("A zero-token reference has no percentage token saving.");
    if(a.setup>0 && b.setup===0) {
      const k=workerUses(a,b);
      if(k!==null) detail.push("Halving worker time including setup needs "+fmt(k)+" suite"+(k===1?"":"s")+".");
    }
    if(!detail.length) detail.push("One reference supplies all four thresholds.");
  }
  get("interpret").textContent=detail.join(" ");
  if(previousTable!==current||tableUses!==uses){
    const front=frontier(current.points,uses);
    const rows = [...current.points].sort((a,b)=> b.speed-a.speed || b.accepted-a.accepted || billed(a,uses)-billed(b,uses));
    get("table-label").textContent="All "+rows.length+" operating points · sorted by suite speed";
    get("all-points").innerHTML=rows.map(p=>'<tr><td><button data-id="'+p.id+'">'+record.policies[p.policy]+"</button></td><td>"+p.cap+
      "</td><td>"+ratio(p.speed)+"</td><td>"+p.accepted+"/24</td><td>"+fmt(billed(p,uses),2)+"</td><td>"+fmt(p.tokens)+
      "</td><td>"+(front.has(p.id)?"Yes":"—")+"</td></tr>").join("");
    Array.from(get("all-points").querySelectorAll("button")).forEach(el=>{el.onclick=()=>{choose(el.dataset.id);get("pick").focus()}});
    previousTable=current;
    tableUses=uses;
  }
  for(const el of Array.from(get("all-points").querySelectorAll("button"))){
    el.parentElement.parentElement.classList.toggle("choice",el.dataset.id===a.id);
  }
  const initial=a.ready+(uses?a.setup/uses:0);
  get("selected-detail").textContent = nameOf(a)+" · "+a.attempts+" trials including probes · "+a.failed+" failures · "+fmt(initial,2)+" modeled s to first result at this archive price. A dash keeps the incumbent at 1×.";
  const matched=record.studies.filter(s=>{
    const first=s.points.find(p=>p.id===s.primary);
    const control=fastestAt(s.points,first.cap);
    return Object.values(limits(first,control,uses)).every(Boolean);
  });
  get("cohort").textContent="Study selections at equal caps · "+matched.length+" of "+record.studies.length+
    " draws met all four targets at this archive price.";
  const ci=record.evidence.paired.speed_ci;
  get("inference").textContent = current===record.studies[0]
    ? "The locked comparison uses Kernel Atlas at eight attempts and evolution at sixteen. Their paired 95% speed-ratio interval is "+fmt(ci[0],4)+"–"+fmt(ci[1],4)+". The minimal-prompt agent at sixteen scored slightly higher. Six points come from two later strategy adapters. Other comparisons are exploratory."
    : current.primary === "atlas-8"
    ? "Fresh search on the H100 simulation with seed "+current.seed+". All original policies ran again. The primary result remains separate. Counts include logical calls. The billing ledger also records a reserve for interrupted work."
    : current.primary === "budgeted-16"
    ? "This final simulation uses a budgeted transfer policy with one local measurement per task before stopping. Compare against each agent at sixteen. Search costs exclude the separate W6600 study used to choose settings."
    : "The follow-up tests pooled search at eight against four agents at sixteen on each draw. This panel shows one comparison. Times cover target search and the selected archive share. The separate development study cost 5,836 modeled worker-seconds.";
  matrix();
  renderFrontier();
}
function matrix(){
  const p=point(get("pick").value), rows=p.rows;
  let html='<span></span>'+["Small","Regular","Strided","Large"].map(h=>'<span class="head">'+h+"</span>").join("");
  rows.forEach(([op,task,win,v],i)=>{
    if(!(i%4)) html+="<span>"+record.families[op]+"</span>";
    const keep=win==="incumbent";
    html+='<button data-row="'+i+'" aria-pressed="'+(i===selectedTask)+'" aria-label="'+task+
      (keep?" keep":", "+win+", "+ratio(v))+'" class="'+(keep?"":v>=1.10?"strong":"yes")+'">'+
      (keep?"—":fmt(v,3)+"×")+"</button>";
  });
  const target=get("matrix");
  target.innerHTML=html;
  Array.from(target.querySelectorAll("button")).forEach(button=>{
    button.onclick=()=>{
      selectedTask=Number(button.dataset.row);
      Array.from(target.querySelectorAll("button")).forEach(x=>x.setAttribute("aria-pressed",String(x===button)));
      cell(rows[selectedTask]);
    };
  });
  cell(rows[selectedTask]);
}
function cell([op,task,win,v,n,f,stop]){
  const text=stop?stop.replace(/^(discard|stop): /,""):"trial cap reached";
  const action=win==="incumbent"?"Existing implementation":win;
  get("task-info").innerHTML="<h3>"+record.families[op]+"</h3><p class='mono'>"+task+"</p>"+
    "<dl><dt>Schedule</dt><dd>"+action+"</dd><dt>Local trials</dt><dd>"+n+
    "</dd><dt>Failures</dt><dd>"+f+"</dd><dt>Score</dt><dd>"+ratio(v)+
    "</dd></dl><p>Search ended with "+text+".</p>";
}
function choose(id){
  if(referenceMode==="preset"&&id!==current.primary)referenceMode="manual";
  get("pick").value=id;
  const p=point(id);
  selectedTask=Math.max(0,p.rows.findIndex(r=>r[2]!=="incumbent"));
  comparison();
}
function profile() {
  current=record.studies[Number(get("profile").value)];
  const choices=Object.entries(record.policies).map(([name,label])=>{
    const inside=current.points.filter(p=>p.policy===name).map(p=>'<option value="'+p.id+'">'+label+" · "+p.cap+"</option>").join("");
    return inside?'<optgroup label="'+label+'">'+inside+"</optgroup>":"";
  }).join("");
  get("pick").innerHTML=get("ref").innerHTML=choices;
  referenceMode="matched";
  get("uses").value="0";
  choose(current.primary);
  if (visible==="payback") payment();
  if (visible==="repeat") rechecks();
}
function payment() {
  const a=point(current.primary),app=current.app;
  const price=get("price");
  if (!price.checkValidity() || price.value==="") {
    verdict("count",false,"Enter a valid price");
    get("curve").replaceChildren();
    get("delta").textContent="Enter a nonnegative worker-second equivalent.";
    return;
  }
  get("fusion-value").textContent=fmt(+get("fusion").value,1)+"%";
  const res=breakEven(a,app,+get("pay-uses").value,+get("fusion").value/100,+price.value);
  get("graph-label").textContent = nameOf(a)+" · 512 × 1024 inference block · Whole-suite search charged to this graph";
  verdict("count",!!res.count,res.count?fmt(res.count):"No finite payback");
  get("delta").textContent=fmt(res.upfront,2)+" s upfront · "+fmt(Math.abs(res.delta),4)+" µs "+(res.delta>0?"saved":"added")+" per call";
  get("steps").innerHTML=app.steps.map(e=>tableRow([record.families[e.task.split("-")[0]],
    e.selected==="incumbent"?"Existing implementation":e.selected,fmt(e.before_us,4),fmt(e.after_us,4)])).join("")+
    tableRow(["Total","",fmt(app.before_us,4),fmt(app.after_us,4)]);
  const cpu=record.evidence.host_series;
  get("host").textContent=fmt(cpu.passing_builds)+" of "+fmt(cpu.optimized_builds)+
    " builds cleared the speed threshold across three checkouts. The curve above uses simulated times only.";
  const reference={accelerate:"Accelerate",compiled:"Compiled",fused:"Fused"};
  get("host-runs").innerHTML=cpu.series.map(r=>tableRow([
    r.graph_revision.slice(0,7),reference[r.graph_reference],fmt(r.incumbent_us/1000,2),
    fmt(r.generated_us/1000,2),fmt(r.ratio,3)+"×",
    r.block5_interval.map(t=>fmt(t,3)).join(" – "),r.positive_paired_rounds+" / "+r.rounds
  ])).join("");
  const {w,h,left,right,base,top,draw}=chart("curve",52);
  if(w<120)return;
  const maxCalls=res.count?Math.ceil(Math.max(1,res.count/1e8*1.5))*1e8:1e9;
  const endValue=maxCalls*res.delta/1e6-res.upfront;
  const low=Math.min(-res.upfront,endValue),high=Math.max(0,endValue);
  const x=t=>left+t/maxCalls*(right-left);
  const y=s=>top+(base-top)*(high-s)/(high-low);
  const compact=n=>n.toLocaleString("en-US",{notation:"compact",maximumFractionDigits:1});
  let svg="";
  for(let i=0;i<=4;++i){
    const n=i*maxCalls/4,v=low+(high-low)*i/4;
    svg+=line(x(n),top,x(n),base)+line(left,y(v),right,y(v));
    svg+=tag(left-8,y(v)+4,compact(v),"end")+tag(x(n),base+20,compact(n),i===4?"end":"middle");
  }
  svg+=line(left,y(0),right,y(0),ink,"4 3")+tag((left+right)/2,h-4,"Graph invocations","middle","title");
  svg+=line(left,y(-res.upfront),right,y(endValue),res.delta>0?teal:rust,"",3);
  if(res.count)svg+='<circle cx="'+x(res.count)+'" cy="'+y(0)+'" r="6" fill="'+teal+'" stroke="white" stroke-width="2"/>';
  draw(svg);
}
function audit() {
  const data=record.evidence, replay=data.replay;
  const count=+get("look").value, n=count-6;
  get("look-value").textContent=count+" / 16";
  const shown=replay.trials.slice(0,n);
  const best=shown.length?shown.reduce((a,b)=>a.ratio>b.ratio?a:b):null;
  verdict("found",best&&best.ratio>=1.03,best?"Best observed "+fmt(best.ratio,3)+"×":"Discard before local trials");
  get("discovery").textContent=best?"Entry "+best.i+" after "+n+" local trial"+(n===1?"":"s")+". Discovery ratios use the first eight recorded timings.":"The six cross-operator probes led to immediate rejection. The incumbent stays active.";
  get("score-suffix").textContent=count===16?"At the registered 16-lookup gate, entry "+replay.continuation.offered+
    " cleared the lower bound and scored "+fmt(replay.continuation.speed,3)+"× on the final 12 observations.":
    "Only a registered checkpoint can confirm an entry. The slider reveals the discovery prefix.";
  const {w,h,left,right,top,base,draw}=chart("bars",52);
  if(w<120)return;
  const dx=(right-left)/10,y=v=>base-v/1.25*(base-top);
  let svg="";
  for(const v of [0,.25,.5,.75,1,1.25]){
    svg+=line(left,y(v),right,y(v),v===1?ink:grid)+tag(left-8,y(v)+4,fmt(v,2)+"×","end");
  }
  for(let i=0;i<10;++i){
    const pos=left+i*dx;
    const val=shown[i]?.ratio;
    if(val)svg+=rect(pos+.13*dx,y(val),.74*dx,base-y(val),val>=1.03?teal:"#91a7b1");
    else svg+=rect(pos+.13*dx,base-3,.74*dx,3,grid);
    svg+=tag(pos+dx/2,base+20,String(i+7),"middle");
  }
  svg+=tag((left+right)/2,h-4,"Charged lookup number","middle","title");
  draw(svg);
  get("prediction").innerHTML=Object.entries(data.forecast).map(([name,row])=>{
    const c=row.probes_minus_specs;
    return tableRow([name,fmt(row.source.mae,5),
      fmt(row.specs.mae,5),fmt(row.probes.mae,5),fmt(c.delta,6)+" ["+c.ci.map(x=>fmt(x,6)).join(", ")+"]"]);
  }).join("");
}
function show(view){
  visible=view;
  Array.from(document.querySelectorAll("main section")).forEach(el=>el.hidden=el.id!==view);
  Array.from(document.querySelectorAll("nav button")).forEach(el=>el.setAttribute("aria-pressed",String(el.dataset.view===view)));
  document.querySelector(".profile").hidden=view==="transfer";
  if(view==="frontier")comparison();else if(view==="payback")payment();else if(view==="repeat")rechecks();else audit();
}
record.studies.forEach(d=>d.points.forEach(p=>{
  const check=totals(p.rows);
  if (check.accepted!==p.accepted||Math.abs(check.speed-p.speed)>1e-10) throw new Error("Score mismatch");
}));
get("profile").innerHTML=record.studies.map((s,i)=>'<option value="'+i+'">'+s.label+"</option>").join("");
get("pay-uses").innerHTML=get("uses").innerHTML;
Array.from(document.querySelectorAll("nav button")).forEach(el=>el.onclick=()=>show(el.dataset.view));
get("pick").onchange=()=>{
  if(referenceMode==="preset") referenceMode="manual";
  choose(get("pick").value);
};
for(const name of ["matched","fastest","preset"]){
  get(name).onclick=()=>{
    referenceMode=name;
    if(name==="preset") choose(current.primary);
    else comparison();
  };
}
get("ref").onchange=()=>{referenceMode="manual";comparison()};
get("axis").onchange=get("uses").onchange=comparison;
get("reset").onclick=()=>{get("axis").value="worker";profile()};
get("profile").onchange=profile;
get("pay-uses").onchange=get("fusion").oninput=get("price").oninput=payment;
get("price-reset").onclick=()=>{get("price").value="0";get("fusion").value="0";get("pay-uses").value="0";payment()};
get("look").oninput=audit;
get("stop").onclick=()=>{get("look").value="6";audit()};
get("extend").onclick=()=>{get("look").value="16";audit()};
profile();
const observer=new ResizeObserver(()=>{if(visible==="frontier")renderFrontier();else if(visible==="payback")payment();else if(visible==="transfer")audit()});
["plot","curve","bars"].forEach(id=>observer.observe(get(id)));
