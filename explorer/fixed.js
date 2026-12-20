(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const study = JSON.parse($("study").textContent);
  const names = {
    minimal: "Minimal prompt", portfolio: "Portfolio", evolution: "Evolution",
    oe_database: "OpenEvolve adapter", budgeted: "Atlas", allocation: "Pooled allocation",
    atlas: "Original transfer", atlas_full: "No stopping", atlas_no_model: "No model",
    atlas_sparse: "No model or layout check", specs: "Descriptors only", forced: "Forced reuse",
    fixed: "Fixed probes", kt_mls: "Multi-start search", autotune: "Ordered grid",
    gp: "Scratch GP", scratch: "Random scratch"
  };
  const tests = ["Suite speed","Admissions","Worker time","Model tokens","All four"];
  const miss = ["speed","admissions","worker time","model tokens"];
  const labels = {gemm:"Matrix product", distance:"Distance", axpby:"Weighted sum",
    transpose:"Transpose", bias_relu:"Bias + ReLU", silu_gate:"SiLU gate"};
  const number = x => x.toLocaleString("en-US");
  const sec = x => x.toFixed(2) + " s";
  const speed = x => x.toFixed(5) + "×";
  const text = (id,value) => { $(id).textContent = value; };
  const tag = (name, value, style) => {
    const el = document.createElement(name);
    if (value !== undefined) el.textContent = value;
    if (style) el.className = style;
    return el;
  };
  const add = (id,value,label) => {
    const option = tag("option",label);
    option.setAttribute("value",String(value));
    $(id).appendChild(option);
  };
  const input = $("agent"), draw = $("draw"), horizon = $("horizon");
  add("agent","fixed","Fixed across draws · " + names[study.champion]);
  add("agent","best","Fastest in each draw");
  study.agents.forEach(key => add("agent",key,names[key]));
  const groups = new Map();
  study.draws.forEach((d,i) => {
    if (!groups.has(d.profile)) groups.set(d.profile,[]);
    const group = groups.get(d.profile);
    group.push(i);
    add("draw",i,d.profile + " · " + group.length + " · Seed " + d.seed);
  });
  const reference = d => input.value === "fixed" ? study.champion :
    input.value === "best" ? d.fastest : input.value;
  function pair(d) {
    const a = d.points.budgeted, b = d.points[reference(d)];
    const archive = horizon.value === "available" ? 0 : study.archive / Number(horizon.value);
    const bill = a.worker + archive;
    const ok = [a.speed >= b.speed, a.admitted >= b.admitted, 2*bill <= b.worker, 2*a.tokens <= b.tokens];
    ok.push(ok.every(Boolean));
    return {a,b,bill,archive,ok};
  }
  function selectDraw(i) {
    draw.value=String(i);
    render(true);
  }
  function grid(result) {
    const counts=tests.map((_,j) => result.filter(x => x.ok[j]).length);
    text("headline",counts[4] + " of " + result.length + " draws met every target");
    const scope=input.value==="best" ? "The reference changes with the draw." :
      names[input.value==="fixed" ? study.champion : input.value] + " supplies all four reference values in every draw.";
    text("caption",scope + " The archive adds " + sec(result[0].archive) + " per suite.");
    const matrix=$("matrix");
    matrix.textContent="";
    const labels=tag("div",undefined,"labels");
    labels.appendChild(tag("h3","Targets met"));
    const body=tag("div");
    body.appendChild(tag("span",""));
    tests.forEach((t,j)=>{
      const cell=tag("strong",t);
      cell.appendChild(tag("b",String(counts[j])));
      body.appendChild(cell);
    });
    labels.appendChild(body);
    matrix.appendChild(labels);
    for(const [p,ids] of groups) {
      const section=tag("div",undefined,"profiles");
      section.style.flexGrow=String(ids.length);
      section.appendChild(tag("h3",p));
      const group=tag("div",undefined,"bucket");
      group.style.setProperty("--size",String(ids.length));
      ids.forEach((idx,j)=>{
        const cell=tag("button");
        cell.type="button";
        cell.setAttribute("data-idx",String(idx));
        cell.setAttribute("aria-pressed",String(Number(draw.value)===idx));
        const d=study.draws[idx], marks=result[idx].ok;
        const message=p+" draw "+(j+1)+", seed "+d.seed+". "+tests.map((x,k)=>x+" "+(marks[k]?"met":"missed")).join(", ");
        cell.setAttribute("aria-label",message);
        cell.title=message;
        cell.appendChild(tag("span",String(j+1),"number"));
        marks.forEach(m=>cell.appendChild(tag("span",m?"✓":"×",m?"yes":"no")));
        cell.onclick=()=>selectDraw(idx);
        group.appendChild(cell);
      });
      section.appendChild(group);
      matrix.appendChild(section);
    }
  }
  function taskView() {
    const d=study.draws[Number(draw.value)];
    const item=d.tasks[Number($("task").value)];
    const kind=item.split==="novel"?"unseen operator family":"familiar operator";
    const title=labels[item.op]+" · "+kind+" · "+item.category;
    const link=$("save");
    $("sourceBox").hidden=!item.source;
    $("sourceBox").querySelector("details").removeAttribute("open");
    if(!item.source) {
      text("decision","Keep the existing kernel · 1.00000×");
      text("why",title+". "+(item.offered ? "The offered schedule did not clear both builds." : "No schedule was submitted at this checkpoint."));
      text("launch","This fallback counts toward suite speed and adds no generated admission.");
      text("code",""); text("hash","");
      link.removeAttribute("href"); link.removeAttribute("download");
      return;
    }
    const source=study.kernels[item.source];
    text("decision",item.winner+" · "+speed(item.speed)+" in simulation");
    text("why",title+". Both simulated comparison builds passed.");
    text("launch","Launch geometry for "+d.target.replace("_"," ")+" · "+number(item.grid)+" blocks × "+item.block+" threads · FP32");
    text("code",source);
    text("hash","SHA-256 "+item.sha256);
    link.setAttribute("download",item.source);
    link.setAttribute("href","data:text/plain;charset=utf-8,"+encodeURIComponent(source));
  }
  function detail(d,x) {
    const label=names[reference(d)];
    text("selected",d.profile+" · Seed "+d.seed);
    const misses=miss.filter((_,j)=>!x.ok[j]);
    text("verdict",misses.length?"Missed "+misses.join(", ")+" against "+label+".":"All four conditions met against "+label+".");
    const table=$("prices");
    table.textContent="";
    const header=tag("thead"), titles=tag("tr");
    ["Measure","Atlas","Reference","Needed","Result"].forEach(t=>titles.appendChild(tag("th",t)));
    header.appendChild(titles); table.appendChild(header);
    const body=tag("tbody");
    const rows=[
      ["Speed",speed(x.a.speed),speed(x.b.speed),"≥ "+speed(x.b.speed)],
      ["Admitted",x.a.admitted+"/24",x.b.admitted+"/24","≥ "+x.b.admitted],
      ["Worker",sec(x.bill),sec(x.b.worker),"≤ "+sec(x.b.worker/2)],
      ["Tokens",number(x.a.tokens),number(x.b.tokens),"≤ "+number(Math.floor(x.b.tokens/2))]
    ];
    rows.forEach((row,j)=>{
      const r=tag("tr");
      row.forEach((t,i)=>r.appendChild(tag(i?"td":"th",t)));
      const result=tag("td");
      result.appendChild(tag("span",x.ok[j]?"Met":"Missed",x.ok[j]?"yes":"no"));
      r.appendChild(result);body.appendChild(r);
    });
    table.appendChild(body);
    const n=d.minimum[reference(d)];
    const threshold=n===null?"No finite sharing count meets the worker ceiling." :
        "The time limit needs at least "+number(n)+(n===1?" deployment.":" deployments sharing that archive.");
    text("charge","Search cost "+sec(x.a.worker)+" plus "+sec(x.archive)+" for the archive. "+threshold);
    text("first","Atlas spent "+sec(x.a.first+x.archive)+" through its first result and averaged "+sec(x.bill/24)+" per task. "+label+" spent "+sec(x.b.first)+" through its first result.");
    const payback=d.payback[horizon.value];
    text("application",payback===null ? "The simulated application does not recover its search cost." :
      "The simulated four-stage application needs "+number(payback)+" calls to repay the suite cost.");
    text("counts",x.a.admitted+" simulated admissions and "+(24-x.a.admitted)+" fallbacks after "+x.a.attempts+" trials, including "+x.a.failed+" failures.");
  }
  function frontier(d) {
    const key=horizon.value, mode=$("filter").value, name=reference(d), b=d.points[name];
    const rows=d.grid.map(p=>{
      const fee=p.fees[key], front=p.front.includes(key);
      const within=2*fee<=b.worker && 2*p.tokens<=b.tokens;
      const pass=within && p.speed>=b.speed && p.admitted>=b.admitted;
      return {...p,fee,efficient:front,within,pass,all:true};
    });
    const count=k=>rows.filter(p=>p[k]).length;
    const visible=rows.filter(p=>p[mode]).sort((p,q)=>q.speed-p.speed ||
      q.admitted-p.admitted || p.fee-q.fee || p.tokens-q.tokens);
    text("frontInfo", d.profile+" · Seed "+d.seed+" · "+names[name]+" at 16 trials. "+
      count("efficient")+" of 51 points lie on the frontier, "+count("within")+
      " fit both spending limits and "+count("pass")+" meet all four targets.");
    const table=$("frontRows");table.textContent="";
    const head=tag("thead"),tr=tag("tr");
    ["Policy","Cap","Speed","Admitted","Worker","Tokens","Frontier","Half cost","All four"].forEach(s=>{
      const col=tag("th",s);col.setAttribute("scope","col");tr.appendChild(col);
    });
    head.appendChild(tr);table.appendChild(head);
    const body=tag("tbody");
    for(const p of visible) {
      const row=tag("tr");
      row.setAttribute("data-policy",p.policy);
      row.setAttribute("data-cap",String(p.cap));
      if(p.policy==="budgeted" && p.cap===16)row.className="chosen";
      const method=tag("th",names[p.policy]);method.setAttribute("scope","row");row.appendChild(method);
      [String(p.cap),speed(p.speed),p.admitted+"/24",sec(p.fee),number(p.tokens),
        p.efficient?"Yes":"No",p.within?"Yes":"No"].forEach(t=>row.appendChild(tag("td",t)));
      const last=tag("td");last.appendChild(tag("span",p.pass?"Met":"Missed",p.pass?"yes":"no"));
      row.appendChild(last);body.appendChild(row);
    }
    if(!visible.length) {
      const row=tag("tr"), cell=tag("td","No checkpoint qualifies for this filter.","empty");
      cell.setAttribute("colspan","9");row.appendChild(cell);body.appendChild(row);
    }
    table.appendChild(body);
  }
  function render(updateFocus=false) {
    const index=Number(draw.value),d=study.draws[index];
    const points=study.draws.map(pair);
    const oldTask=$("task").value;
    grid(points); detail(d,points[index]); frontier(d);
    $("task").textContent="";
    d.tasks.forEach((v,i)=>add("task",i,v.task+" · "+(v.source?v.winner:"keep")));
    const pick=d.tasks.findIndex(v=>v.source);
    $("task").value=oldTask==="" || updateFocus? String(Math.max(0,pick)) : oldTask;
    taskView();
    const active=$("matrix").querySelector('button[aria-pressed="true"]');
    if (updateFocus && typeof active.focus==="function") active.focus({preventScroll:true});
    if (typeof active.scrollIntoView==="function" && $("matrix").parentElement.scrollWidth>$("matrix").parentElement.clientWidth) {
      const holder=$("matrix").parentElement;
      const left=active.getBoundingClientRect().left-holder.getBoundingClientRect().left;
      if (left<160 || left+active.offsetWidth>holder.clientWidth) holder.scrollLeft+=left-holder.clientWidth/2;
    }
  }
  function reset() {
    input.value="fixed";horizon.value="available";draw.value="0";$("filter").value="efficient";
    $("task").textContent="";
    render();
  }
  $("filter").onchange=()=>frontier(study.draws[Number(draw.value)]);
  $("reset").onclick=reset;
  $("task").onchange=taskView;
  input.onchange=()=>render();
  horizon.onchange=()=>render();
  draw.onchange=()=>{ $("task").textContent="";render(); };
  reset();
})();
