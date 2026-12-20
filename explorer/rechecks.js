"use strict";
// The page carries only aggregates. All timing streams live in the release.
function rechecks(){
  const key=get("clock-mode").value+"_"+get("repeat-ref").value;
  const entries=record.studies.map((study,index)=>({study,index,row:study.repeat[key]}));
  const readout=entries.find(e=>e.study===current);
  const {row,study}=readout;
  const rate=(n,d=record.repeat.n)=>fmt(100*n/d,1)+"%";
  const matched=point(study.primary);
  const original=point(row.fixed+"-"+matched.cap);
  const overall=record.repeat.views[key];
  const count=record.repeat.n;
  const minimum=record.repeat.required;
  const mark=100*minimum/count;
  get("cutoff").textContent="The line marks the required "+fmt(minimum)+" passes ("+fmt(mark,2)+"%).";
  const complete=record.studies.length===23;
  const wins=entries.filter(e=>e.row.was_passed);
  get("next-win").hidden=!wins.length;
  get("repeat-overall").textContent=complete ?
    "The original policies passed on "+wins.length+" of 23 draws. The repeats averaged "+
      fmt(overall.mean_joint,2)+" passes out of 23. The middle 95% of counts ranged from "+
      fmt(overall.low)+" to "+fmt(overall.high)+"." :
    "This export includes only the primary H100 draw.";
  const list=get("frequency");
  list.innerHTML=entries.map(({study:s,row:r,index})=>{
    const name=s.label.replace(" · repeat "," · ").replace(" · draw "," · ");
    const value=rate(r.joint);
    const marker=r.was_passed?"● ":"";
    return '<button type="button" data-study="'+index+'" aria-pressed="'+(s===current)+'" aria-label="'+
      s.label+', '+value+' of repeats passed'+(r.was_passed?', original win':'')+'">'+
      '<span>'+marker+name+'</span><span class="bar-rail" style="--cutoff:'+mark+'%"><i style="width:'+(100*r.joint/count)+
      '%"></i></span><span>'+value+'</span></button>';
  }).join("");
  for(const el of Array.from(list.querySelectorAll("button"))){
    el.onclick=()=>{
      get("profile").value=el.dataset.study;
      profile();
      const active=get("frequency").querySelector('[aria-pressed="true"]');
      if(active&&typeof active.focus==="function")active.focus({preventScroll:true});
    };
  }
  get("repeat-label").textContent=study.label;
  get("repeat-detail").textContent=nameOf(matched)+" vs. "+nameOf(original)+
    " in the original comparison. "+(row.was_passed?"All four targets were met.":"At least one target was missed.");
  verdict("repeat-count",row.at_least_95,fmt(row.joint)+" of "+fmt(count)+" repeats passed");
  get("repeat-lower").textContent="Observed "+fmt(100*row.joint/count,2)+"% · Adjusted lower bound "+
    fmt(row.lower*100,2)+"%. "+(row.at_least_95?"Clears the 95% threshold in this view.":
    fmt(minimum-row.joint)+" more passes needed for a 95% lower bound.");
  get("repeat-kpis").innerHTML=[
    ["Suite speed",row.speed],["Admissions",row.coverage],["Half worker time",row.half_time],
    ["Half tokens",row.half_tokens],["All four · warm",row.joint],["All four · cold",row.cold]
  ].map(([label,n])=>tableRow([label,fmt(n),rate(n)])).join("");
  const same=row.identical_choices;
  get("repeat-identity").textContent="The two methods ended with identical programs and fallbacks in "+
    fmt(same)+" repeats. "+fmt(row.identical_on_pass)+" of these met all four targets.";
  get("repeat-reference").textContent=get("repeat-ref").value==="fixed" ?
    "The original reference stayed fixed. The independent calculation gives a "+
      rate(row.analytic_coverage,1)+" chance of matching its admission count." :
    "A different agent led on "+fmt(row.changed_agent)+" of the "+fmt(count)+" repeats.";
  get("repeat-interval").textContent="The middle 95% of suite speed ratios ranged from "+
    ratio(row.speed_low)+" to "+ratio(row.speed_high)+".";
  const rule=get("repeat-ref").value;
  const [lo,hi]=study.headroom_s[rule];
  const atLeast=x=>fmt(Math.floor(x*100)/100,2)+" s";
  const verdictText=hi<0?"Over budget by at least "+atLeast(-hi):
    lo>=0?"Within budget by at least "+atLeast(lo):"The outcome depends on the reference or timing";
  get("repeat-budget").textContent=verdictText+(rule==="fixed"?" against the original leader.":" across all possible leaders.")+
    " This check varies each final launch from half to twice nominal time. Search and compilation charges stay fixed.";
  get("next-win").onclick=()=>{
    if(!wins.length)return;
    const next=wins.find(e=>e.index>readout.index)||wins[0];
    get("profile").value=String(next.index);
    profile();
  };
}
get("clock-mode").value="shared";
get("repeat-ref").value="reselected";
get("clock-mode").onchange=get("repeat-ref").onchange=rechecks;
get("inspect-pair").onclick=()=>{
  get("axis").value="worker";
  show("frontier");
  profile();
};
