"use strict";
(() => {
  const el = id => document.getElementById(id);
  const data = JSON.parse(el("records").textContent);
  const groups = Array.from(new Set(data.familiar.devices.map(d => d.group))).sort();
  const total = a => a.reduce((s, x) => s + x, 0);
  const mean = a => total(a) / a.length;
  const prop = (rows, field) => rows.map(row => row[field]);
  const geometric = a => Math.exp(mean(a.map(Math.log)));
  const direction = x => Math.abs(x - 1) < 1e-12 ? "tie" : x > 1 ? "win" : "loss";
  const fmt = n => n.toFixed(4);
  const speed = n => n.toFixed(3) + "×";
  const shift = x => direction(x) === "tie" ? "unchanged" :
    Math.abs(100 * (x - 1)).toFixed(2) + "% " + (x > 1 ? "higher" : "lower");
  const empty = node => { while (node.firstChild) node.removeChild(node.firstChild); };
  const setText = (key, value) => { el(key).textContent = value; };
  const desc = {
    familiar: "Source timings cover all six tasks.",
    withheld: "Only copy and AXPY timings inform the source model.",
    additional: "Five new tables share 63 profiles from the earlier study."
  };
  let active, subset, budgetIndex, current, dots;
  function options(key, choices, target) {
    const select = el(key);
    empty(select);
    for (const [value, name] of choices) {
      const option = document.createElement("option");
      option.value = String(value);
      option.textContent = name;
      select.appendChild(option);
    }
    const values = choices.map(item => String(item[0]));
    select.value = values.includes(String(target)) ? String(target) : values[0];
  }

  function row(id, arr, compare=false) {
    const tr = document.createElement("tr");
    arr.forEach((v, n) => {
      const cell = document.createElement(n === 0 ? "th" : "td");
      if (n === 0) cell.setAttribute("scope", "row");
      if (compare && n===6) cell.className = compare;
      cell.textContent = String(v);
      tr.appendChild(cell);
    });
    el(id).appendChild(tr);
    return tr;
  }

  function statistics(devices, j) {
    const tasks = devices.flatMap(d => d.pairs.map(pair => pair[j]));
    const trials = tasks.map(t => t[2][budgetIndex]);
    return {
      mae: mean(tasks.map(t => t[0])),
      harmed: tasks.filter(t => t[1]).length,
      ratio: geometric(trials.map(t => t[0])),
      admissions: trials.filter(t => t[3]!==t[2]).length,
      local: total(trials.map(t => t[1]))/devices.length,
    };
  }

  function point(d) {
    const direct = statistics([d],0);
    const probe = statistics([d],1);
    const x = direct.mae-probe.mae, y = probe.ratio/direct.ratio;
    return {d, x, y, direct, probe, status: direction(y)};
  }

  function mode() {
    active = data[el("mode").value];
    options("task",active.operators.map((name,j)=>[j,name]),0);
    const price = Number(el("cap").value);
    options("cap", active.caps.map(v => [v,v+" lookups"]), active.caps.includes(price) ? price : 24);
    el("cap").disabled = active.caps.length === 1;
    filter();
  }

  function filter() {
    const group=el("group").value;
    subset=active.devices.filter(d => group==="all" || group===d.group);
    budgetIndex=active.caps.indexOf(Number(el("cap").value));
    dots=subset.map(point);
    const direct=statistics(subset,0), probe=statistics(subset,1);
    const n=subset.length, each=active.operators.length;
    setText("summary", n+" profile"+(n===1?"":"s")+" · "+(n*each)+" tasks");
    setText("status",desc[el("mode").value]);
    setText("explain","Right means lower error. Above zero means a faster suite.");
    empty(el("aggregate"));
    row("aggregate", ["Mean absolute error",fmt(direct.mae),fmt(probe.mae)]);
    row("aggregate", ["Suite speed",speed(direct.ratio),speed(probe.ratio)]);
    row("aggregate", ["Accepted settings",direct.admissions,probe.admissions]);
    row("aggregate", ["Harmful top choices",direct.harmed,probe.harmed]);
    row("aggregate", ["Incumbents per profile",each,each]);
    row("aggregate", ["Probes per profile",0,6]);
    row("aggregate", ["Trials per profile",direct.local,probe.local]);
    const improved=dots.filter(p=>p.x>0);
    const contrary=improved.filter(p=>p.status==="loss").length;
    const change=probe.ratio/direct.ratio;
    el("contrast").className="signal "+direction(change);
    const improvedText=improved.length ? contrary+" of "+improved.length+" profiles with lower error scored worse on speed." :
      "No profile in this group had a reduction in prediction error.";
    setText("contrast","Suite speed was "+shift(change)+" with probes. "+improvedText);
    const previous=el("device").value;
    const sorted=subset.slice().sort((a,b)=>a.model.localeCompare(b.model));
    options("device",sorted.map(d=>[d.id,d.model]),previous);
    inspect();
  }

  function inspect() {
    current=dots.find(v=>v.d.id===el("device").value);
    const d=current.d;
    setText("selected",d.group+" · "+d.id);
    el("result").className="signal "+current.status;
    setText("result","Mean error was "+shift(current.probe.mae/current.direct.mae)+
      " and suite speed was "+shift(current.y)+" with six probes.");
    empty(el("operator"));
    d.pairs.forEach((pair,i)=>{
      const [a,b]=pair;
      const l=a[2][budgetIndex], r=b[2][budgetIndex];
      const chosen=t=>t[2]===t[3] ? "Keep" : "#"+t[3];
      row("operator",[active.operators[i],fmt(a[0]),fmt(b[0]),l[1],r[1],speed(l[0]),speed(r[0]),chosen(l),chosen(r)],direction(r[0]/l[0]));
    });
    purchases();
    price();
    plot();
  }

  function price() {
    const scale=Number(el("overhead").value);
    const all=dots.map(p=>{
      const [direct,probe,base,quality]=p.d.prices[budgetIndex];
      const units=100*active.operators.length;
      const extra=scale*base*active.caps[budgetIndex];
      const a=units*probe+extra, b=units*direct+extra;
      if(!Number.isSafeInteger(2*a)||!Number.isSafeInteger(b)) throw new Error("Price outside exact range");
      return {p,ratio:a/b,half:2*a<=b,pass:quality&&2*a<=b};
    });
    const qualified=all.filter(r=>r.pass), n=all.length;
    const ordered=all.map(r=>r.ratio).sort((a,b)=>a-b);
    const median=(ordered[Math.floor(n/2)]+ordered[Math.floor((n-1)/2)])/2;
    const selected=all.find(r=>r.p===current);
    setText("priceSummary","Median price with probes was "+speed(median)+" the direct price. "+
      all.filter(r=>r.half).length+" of "+n+" halved the price. "+
      qualified.length+" of "+n+" also matched speed and accepted settings.");
    setText("profilePrice",selected.p.d.model+" · "+speed(selected.ratio)+" the direct price · "+
      (selected.pass?"Meets all three conditions.":selected.half?"Misses on quality.":"Misses on price."));
    const btn=el("priceCase");
    btn.hidden=qualified.length===0;
    btn.textContent=selected.pass&&qualified.length>1?"Inspect next qualifying profile":"Inspect a qualifying profile";
    btn.onclick=()=>{
      if(!qualified.length)return;
      const choice=qualified[(qualified.indexOf(selected)+1)%qualified.length];
      el("device").value=choice.p.d.id;
      inspect();
    };
  }

  function purchases(){
    const task = Number(el("task").value), profile=current.d;
    const [fields,keys]=active.setting[task];
    setText("history",profile.model+" · "+active.operators[task]);
    empty(el("purchased"));
    for(const [m,record] of profile.pairs[task].entries()){
      const [,n,,choice]=record[2][budgetIndex];
      const offered=record[3].slice(0,n+1);
      for(const [j,[k,expected,observed]] of offered.entries()){
        const values=keys[k].split(",");
        const params=fields.map((f,i)=>f+"="+values[i]).join("  ·  ");
        const tr=row("purchased",[m?"Probes":"Direct",j?"Trial "+j:"Start","#"+k,
          speed(expected),speed(observed)+(k===choice?" ✓":""),params]);
        tr.className=(j===0&&m?"begin ":"")+(k===choice?"chosen":"");
      }
    }
  }

  function plot() {
    const slot=el("chart");
    const w=Math.max(218,slot.clientWidth||610), h=w<440?310:334;
    const x0=46,y0=27,x1=w-22,y1=h-49;
    const colors={win:"#00665f",loss:"#aa461d",tie:"#516a74"};
    empty(slot);
    const svg=(tag,props,parent=slot)=>{
      const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
      for (const [key,value] of Object.entries(props)) n.setAttribute(key,String(value));
      parent.appendChild(n);
      return n;
    };
    const root=svg("svg",{viewBox:"0 0 "+w+" "+h,height:h,width:w});
    const mark=(tag,props)=>svg(tag,props,root);
    const label=(x,y,v,anchor="middle")=>{
      const n=mark("text",{x,y,"font-size":11,"text-anchor":anchor,fill:"#425d6c"});
      n.textContent=String(v);
    };
    const axis=(nums,a,b,minSpan)=>{
      const extent=Math.max(minSpan,...nums.map(Math.abs));
      const low=Math.min(-.09*extent,...nums)-.09*extent;
      const high=Math.max(.09*extent,...nums)+.09*extent;
      const f=x=>a+(b-a)*(x-low)/(high-low);
      const ticks=[0];
      const ideal=(high-low)/(w<440?3:4);
      const power=10**Math.floor(Math.log10(ideal));
      const step=power*[1,2,2.5,5,10].find(x=>power*x>=ideal);
      for(let t=step; t<=high; t+=step) ticks.push(t);
      for(let t=-step; t>=low; t-=step) ticks.push(t);
      return {f,ticks};
    };
    const X=axis(prop(dots,"x"),x0,x1,.01);
    const Y=axis(dots.map(d=>100*(d.y-1)),y1,y0,1);
    const tick=v=>String(Number(v.toFixed(4)));
    for(const t of X.ticks) {
      const x=X.f(t);
      mark("line",{x1:x,x2:x,y1:y0,y2:y1,stroke:t?"#dbe4e6":"#698491"});
      label(x,y1+18,tick(t));
    }
    for(const t of Y.ticks) {
      const y=Y.f(t);
      mark("line",{x1:x0,x2:x1,y1:y,y2:y,stroke:t?"#dbe4e6":"#698491"});
      label(x0-6,y+4,tick(t)+"%","end");
    }
    label(x0,13,"Suite speed change","start");
    label((x0+x1)/2,h-5,"Reduction in prediction error →");
    const ordered=dots.filter(d=>d!==current).concat(current);
    for(const item of ordered) {
      const x=X.f(item.x), y=Y.f((item.y-1)*100);
      const win=item.status==="win", tie=item.status==="tie";
      const attrs=win ? {cx:x,cy:y,r:4.6} : {x:x-4,y:y-4,width:8,height:8};
      if(!win && !tie) attrs.transform="rotate(45 "+x+" "+y+")";
      const n=mark(win?"circle":"rect",{...attrs,fill:colors[item.status],stroke:"#fff","stroke-width":.7,opacity:item===current?1:.76,"data-id":item.d.id});
      svg("title",{},n).textContent=item.d.model+" · Suite speed "+shift(item.y);
      n.onclick=()=>{el("device").value=item.d.id;inspect();};
      if(item===current) mark("circle",{cx:x,cy:y,r:8,fill:"none",stroke:"#122e3d","stroke-width":2,"pointer-events":"none"});
    }
  }

  function reset() {
    options("group",[["all","All hardware groups"],...groups.map(v=>[v,v])],"all");
    el("mode").value="familiar";
    el("overhead").value="0";
    empty(el("device"));
    empty(el("cap"));
    mode();
  }
  el("group").onchange=filter;
  el("cap").onchange=filter;
  el("mode").onchange=mode;
  el("device").onchange=inspect;
  el("task").onchange=purchases;
  el("overhead").onchange=price;
  el("reset").onclick=reset;
  reset();
  if(typeof ResizeObserver!=="undefined") new ResizeObserver(plot).observe(el("chart"));
})();
