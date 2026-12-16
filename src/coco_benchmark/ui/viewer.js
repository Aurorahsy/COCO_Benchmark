"use strict";
const $ = id => document.getElementById(id);
const snapshot = JSON.parse($("snapshot").textContent);
const fmt = (x,n=2) => x == null ? "未知" : x.toLocaleString("zh-CN",{maximumFractionDigits:n,minimumFractionDigits:n});
const pct = x => x == null ? "未知" : fmt(x*100,1)+"%";
const statusText = {pass:"达标",fail:"未达标",error:"请求失败",unknown:"未知",late:"截止未完成",verified:"证据一致",partial:"部分核验"};
function el(tag,text,cls) {
  const node=document.createElement(tag);
  if(text!=null) node.textContent=text;
  if(cls) node.className=cls;
  return node;
}
function badge(status,text=statusText[status]) {return el("span",text,"badge "+status)}
function pressed(button,active){button.setAttribute("aria-pressed",String(active))}
async function read(url){
  const response=await fetch(url);
  if(!response.ok) throw new Error("无法读取运行记录，请检查目录和文件完整性。");
  return response.json();
}
let data, selected, view, measured, page, filtered=[], quantile=90, mode="rate", sortKey="plan", asc=true;
let domain, chart, drag, revision=0;
const perPage=15;
function message(text,kind=""){
  $("notice").hidden=!text;
  $("notice").className=kind;
  $("notice").textContent=text;
}
function modal(title,text){
  $("title").textContent=title;
  $("detail").textContent=text;
  $("info").showModal();
}
$("close").onclick=()=>$("info").close();
async function load(){
  const id=++revision;
  selected=$("runs").selectedIndex;
  $("viewer").hidden=true;
  message("正在核验运行证据…");
  try {
    const entry=snapshot?snapshot[selected]:await read("/run/"+selected);
    if(id!==revision)return;
    data=entry;
    if(data.status==="invalid"){
      message(data.id+" · 证据不一致，已停止展示指标\n"+data.issues.join("\n"),"invalid");
      return;
    }
    message(data.status==="partial"?"仅部分核验 · "+data.limitations.map(reason=>
      reason.startsWith("minimal")?"精简采样未保存正文，工具参数与内容有效性沿用原判定。":"旧版回执缺少独立校验文件。").join(" "):"");
    $("demo").hidden=!data.demo;
    $("meta").textContent=[data.id,data.model,new Date(data.date).toLocaleString("zh-CN",{hour12:false})].join("　/　");
    $("window").disabled=!data.window;
    data.rows.forEach((r,i)=>r.index=i);
    for(const [id,key,label] of [["length","target","目标输入"],["cap","cap","输出预算"],["group","group","前缀组"]]){
      const choices=[...new Set(data.rows.map(r=>r[key]).filter(v=>v!=null))].sort((a,b)=>a-b);
      $(id).replaceChildren(new Option(label+" · 全部",""));
      choices.forEach(v=>$(id).add(new Option(label+" "+v,v)));
      $(id).disabled=!choices.length;
    }
    $("viewer").hidden=false;
    switchScope(!!data.window);
  }catch(e){message(e.message,"invalid")}
}
function switchScope(useWindow){
  measured=useWindow;
  view=measured?data.window:data.trace;
  pressed($("window"),measured);pressed($("trace"),!measured);
  const w=data.window, s=view.sla, rates=view.throughput, c=view.cohort;
  const count=c?c.planned:view.request_counts.total;
  const success=c?c.successful:view.request_counts.successful;
  const complete=c?view.events.completed:count;
  const valid=c?view.events.successful:success;
  const start=measured?w.start:0, end=measured?w.end:view.duration_ms;
  domain=Math.max(data.trace.duration_ms,w?.end||0,0.001);
  $("scope").textContent=fmt(start/1000,3)+" – "+fmt(end/1000,3)+" s　·　计划 "+count+" 条　·　成功 "+success+" 条";
  $("badges").replaceChildren(badge(data.status),badge(view.decision,(s.steady?(view.require_cache?"综合判定（含缓存） ":"本轮判定（不含缓存） "):"SLA ")+statusText[view.decision]),
    badge(data.client.healthy?"pass":"fail",data.client.healthy?"客户端正常":"调度迟到"));
  const stop=view.early_stop;
  $("trace").textContent=stop?"已完成部分":"整轮";
  if(stop){
    $("badges").prepend(badge("partial","提前终止 · 部分报告"));
    $("scope").textContent=fmt(end/1000,3)+" s　·　计划 "+stop.planned+" 条　·　已发出 "+stop.started+"　·　已完成 "+count+"（成功 "+success+"，失败 "+(count-success)+"）　·　已取消 "+stop.cancelled+"　·　未发出 "+stop.not_started;
  }
  if(data.backpressure)$("badges").append(badge("partial","事件队列背压"));
  const box=$("waves"), steady=s.steady;
  box.hidden=!steady;
  if(steady){
    const t=view.cache_target, line=el("div",null,"tools");
    line.append(el("h2","并发稳态"),badge(view.client_sla||steady.sla,"客户端 SLA "+statusText[view.client_sla||steady.sla]),badge(steady.cache,"缓存 "+statusText[steady.cache]));
    if(steady.forced_output)line.append(badge(steady.forced_output,"强制输出 "+statusText[steady.forced_output]+" · 不符 "+steady.output_mismatch+" · 未知 "+steady.output_unknown));
    box.replaceChildren(line,el("p","每请求目标 "+pct(t.ratio)+" ± "+fmt(t.tolerance*100,2)+" 个百分点　·　实测 "+pct(steady.low)+" – "+pct(steady.high)+"　·　"+steady.observed+" 条有缓存用量"));
    if(stop)box.append(el("p",count?"下方指标与图表只统计已完成的请求（含预热），吞吐按开始至终止的时长计算。取消不计为失败，部分结果不能证明整轮达标。":"没有已完成的请求，无法判定性能。"));
    if(view.adjustments){
      box.append(el("p","本轮手动调整过，SLA 统一按最终阈值重算。吞吐覆盖全部已完成请求，本轮不用于确定最大并发。"));
      for(const change of view.adjustments){
        const diffs=Object.entries(change.sla_changes).map(([key,[from,to]])=>key+" "+(from??"未设")+" → "+(to??"未设"));
        box.append(el("p",fmt(change.elapsed_ms/1000)+" s · 已完成 "+change.completed+" 条 · 并发 "+change.previous_concurrency+" → "+change.concurrency+(diffs.length?" · "+diffs.join(" · "):"")));
      }
    }
    if(view.adaptive_search){
      const a=view.adaptive_search;
      const stage=a.confirmation?(a.lowest_fail!=null?"边界复测 · "+a.lowest_fail+" 并发超限":"搜索上限复测"):"搜索第 "+a.trial+" 轮";
      box.append(el("p",stage+" · 本轮目标并发 "+t.concurrency+" · 客户端峰值在途 "+fmt(rates.peak_in_flight,0)+" · 起始 "+a.start+" · 最大步进 "+a.max_step+" · 搜索上限 "+a.max_concurrency+" · 成功 QPS "+fmt(view.throughput.successful_qps)+" · 输出 TPS "+fmt(view.throughput.output_tps)));
    }
    if(steady.session)box.append(el("p","多轮会话 · 每链最多 "+steady.session.turns+" 轮 · 轮间等待 "+steady.session.think_ms+" ms · 实际续接 "+steady.session.continued+" · 阻断未发送 "+steady.session.blocked));
    if(view.server)box.append(el("p","服务端运行峰值 "+fmt(view.server.peak,0)+" · 有效采样 "+view.server.samples+" · 缺失 "+view.server.missed+" · 指标端点范围内的运行数，可能包含其他流量"));
    if(t.prefix_offset)box.append(el("p","本轮共享前缀调整 "+fmt(t.prefix_offset*100)+" 个百分点，缓存目标不变。"));
    const limits=s.thresholds;
    box.append(el("p","SLA · TTFT ≤ "+limits.ttft_ms+" ms · TPOT ≤ "+limits.tpot_ms+" ms · E2E ≤ "+limits.e2e_ms+" ms · 输出间隔 P99 ≤ "+limits.inter_output_p99_ms+" ms"+
      (limits.min_decode_tps!=null?" · 解码 ≥ "+limits.min_decode_tps+" TPS":"")+
      (limits.ttft_p90_ms!=null?" · 整轮 TTFT P90 ≤ "+limits.ttft_p90_ms+" ms":"")+
      (limits.min_goodput_ratio!=null?" · 联合达标率 ≥ "+pct(limits.min_goodput_ratio):"")));
    if(steady.buckets){
      const wrap=el("div",null,"scroll"), table=el("table");
      function row(tag,values){
        const tr=el("tr");
        for(const value of values)tr.append(el(tag,value));
        table.append(tr);
      }
      const staged=steady.buckets.some(b=>b.stage);
      row("th",[...(staged?["最大输入 · 阶段"]:[]),"输入 → 上限","档位占比","前缀","预热","测量","成功","缓存达标","缓存未知","TTFT P90 · ms","TPOT P90 · ms","输入偏差 / 未知","强制输出偏差 / 输出未知"]);
      for(const b of steady.buckets){
        row("td",[...(staged?[fmt(b.maximum,0)+" · "+b.stage+"%"]:[]),fmt(b.input_tokens,0)+" → "+fmt(b.max_output_tokens,0),pct(b.weight),b.shared,
          b.warmup_completed+" / "+b.warmup,b.completed+" / "+b.measured,b.successful,b.hits,b.unknown,
          fmt(b.ttft_p90_ms),fmt(b.tpot_p90_ms),b.input_mismatch+" / "+b.input_unknown,
          (b.output_mismatch??"—")+" / "+b.output_unknown]);
      }
      wrap.append(table);
      box.append(el("h3","分档测量"),el("p","预热和测量显示已完成数 / 计划数。缓存统计只含测量请求，延迟和用量偏差只含成功的测量请求。"),wrap);
    }
    const detail=el("details");
    const mode=t.schedule||"waves", unit=mode==="waves"?"轮":"组";
    const label={continuous:"持续并发",waves:"同步轮次",steady:"等间隔",poisson:"泊松到达"}[mode];
    const pacing=t.requests_per_second?" · "+t.requests_per_second+" RPS":"";
    detail.append(el("summary",label+pacing+" · 并发 "+t.concurrency+" · 测量 "+steady.waves.length+" "+unit+" · 预热"+(steady.warmup_ok==null?"未完成":steady.warmup_ok?"成功":"失败")+"。下方指标含预热。展开明细"));
    if(mode!=="waves")detail.append(el("p","每 "+t.concurrency+" 条测量请求按计划编号归为一组，仅用于统计，各组可重叠。"));
    for(const w of steady.waves)detail.append(el("p","第 "+w.wave+" "+unit+"　缓存达标 "+w.hits+"/"+(w.size??t.concurrency)+"　未知 "+w.unknown+"　范围 "+pct(w.low)+" – "+pct(w.high)+"　SLA "+statusText[w.sla]+"　发起时间差 "+fmt(w.skew_ms)+" ms"));
    box.append(detail);
  }
  $("stats").replaceChildren();
  const source=measured?"测量窗":stop?"终止前":"整轮";
  const gates=Object.entries(s.window_checks).map(([k,v])=>k+" · "+statusText[v]).join("\n");
  const cards=[
    ["完成 QPS",fmt(rates.completed_qps),"共 "+complete+" 条完成",source+"内终止的请求数（含失败）除以 "+fmt(view.duration_ms,3)+" ms 对应的秒数。"],
    ["Goodput QPS",fmt(rates.goodput_qps),(measured?view.events.goodput:s.goodput_requests)+" 条达标完成",source+"内成功且满足单请求延迟门槛的完成数除以时长（秒）。分子按完成时间归属。"],
    ["联合达标率",pct(count?s.goodput_ratio:null),s.goodput_requests+" / "+count+(stop?" 条已完成":" 条计划"),(stop?"已完成请求":"计划组")+"中满足全部必需门槛的请求比例。未知 "+s.goodput_unknown+" 条。"+(c?"排空完成 "+c.completed_in_drain+" 条，截止未完成 "+c.unfinished+" 条。":"")+"\n"+gates],
    ["TTFT p90",fmt(s.ttft_p90_ms),s.ttft_samples+" 条有效样本","成功计划样本从尝试开始到首个有效输出的第 90 百分位（ms）。单请求上限 "+s.thresholds.ttft_ms+" ms。","ms"],
    ["输出 TPS",fmt(rates.output_tps),rates.output_usage_samples+" / "+valid+" 条有用量","成功完成的输出 token 总量除以时长（秒）。缺少 usage 时显示未知。"],
    ["平均在途",fmt(rates.mean_in_flight),"峰值 "+(rates.peak_in_flight??"未知"),"客户端尝试区间与"+source+"的交集累计时长除以观察时长。不能据此推断服务端运行数。\n整轮最大调度迟到 "+fmt(data.client.max_dispatch_lag_ms)+" ms。"]
  ];
  for(const [label,value,hint,desc,unit] of cards){
    const b=el("button",label+"  ⓘ"),strong=el("strong",value);
    if(unit)strong.append(el("span"," "+unit,"unit"));
    b.append(strong,el("small",hint));b.onclick=()=>modal(label+" · "+value,desc);
    $("stats").append(b);
  }
  clearFilters();
}
$("window").onclick=()=>switchScope(true);
$("trace").onclick=()=>switchScope(false);
function resetTime(){
  $("from").value=measured?view.start:0;
  $("to").value=measured?view.end:Math.ceil(domain) || 1;
}
function clearFilters(){
  for(const id of ["query","state","length","cap","group"])$(id).value="";
  resetTime();filter();
}
$("reset").onclick=clearFilters;
$("resetTime").onclick=()=>{resetTime();filter()};
function verdict(r){
  return measured && view.drain_end!=null && r.end>=view.drain_end?"late":r.decision;
}
function filter(){
  const a=$("from").valueAsNumber,b=$("to").valueAsNumber;
  if(!(a>=0 && b>a)){
    $("rangeHint").textContent="请输入非负起点，结束时间须大于起点。";return;
  }
  $("rangeHint").textContent="拖选图表筛选计划样本，概要与 SLA 保持不变。";
  const term=$("query").value.trim().toLowerCase();
  filtered=data.rows.filter(r=>r.plan>=a && r.plan<b &&
    (!measured || (r.plan>=view.start && r.plan<view.end)) &&
    (!$("state").value || verdict(r)===$("state").value) &&
    (!$("length").value || String(r.target)===$("length").value) &&
    (!$("cap").value || String(r.cap)===$("cap").value) &&
    (!$("group").value || String(r.group)===$("group").value) &&
    (!term || [r.id,r.chain,r.error].join(" ").toLowerCase().includes(term)));
  page=0;draw();bars();table();
}
for(const id of ["query","state","length","cap","group","from","to"])$(id).oninput=filter;
function bars(){
  for(const btn of $("quantile").children)pressed(btn,btn.textContent==="p"+quantile);
  const ok=filtered.filter(r=>r.decision!=="error" && verdict(r)!=="late");
  const series=[["TTFT","ttft"],["TPOT","tpot"],["E2E","e2e"],["分片间隔 p99","gap","chunk"],["ITL p99","gap","token"]];
  const values=[];
  for(const [label,key,kind] of series){
    if(kind && !data.rows.some(r=>r.kind===kind))continue;
    const list=ok.filter(r=>!kind||r.kind===kind).map(r=>r[key]).filter(Number.isFinite).sort((a,b)=>a-b);
    const pos=(list.length-1)*quantile/100, lo=Math.floor(pos);
    const v=list.length?list[lo]+(list[Math.ceil(pos)]-list[lo])*(pos-lo):null;
    values.push([label,v,list.length]);
  }
  const max=Math.max(0.0001,...values.map(v=>v[1]||0));
  $("bars").replaceChildren();
  for(const [label,value,n] of values){
    const bar=el("div",null,"bar"),line=el("div",null,"line"),track=el("div",null,"track"),fill=el("div");
    const name=el("span",label);name.append(el("small","　n="+n));
    line.append(name,el("b",fmt(value)));fill.style.width=100*(value||0)/max+"%";
    track.append(fill);bar.append(line,track);$("bars").append(bar);
  }
  $("sampleCount").textContent="筛选组成功样本 "+ok.length+" / "+filtered.length+"　·　按请求统计";
}
for(const btn of $("quantile").children)btn.onclick=()=>{quantile=Number(btn.textContent.slice(1));bars()};
const columns=[["请求 ID","id"],["状态","result"],["缓存命中","cache"],["计划 ms","plan"],["发起 ms","start"],["排队 ms","wait"],["TTFT ms","ttft"],["TPOT ms","tpot"],["E2E ms","e2e"],["终止 ms","end"],["输入","input"],["输出 / 预算","output"],["工具调用","calls"],["错误","error"]];
function table(){
  $("columns").replaceChildren();
  for(const [name,key] of columns){
    const th=el("th"),btn=el("button",name+(sortKey===key?(asc?" ↑":" ↓"):""));
    btn.onclick=()=>{asc=sortKey===key?!asc:true;sortKey=key;page=0;table()};
    th.append(btn);$("columns").append(th);
  }
  const value=r=>sortKey==="result"?verdict(r):r[sortKey];
  filtered.sort((left,right)=>{
    const a=value(left),b=value(right);
    if(a==null||b==null)return (a==null)-(b==null);
    return (asc?1:-1)*(typeof a==="number"?a-b:String(a).localeCompare(String(b)));
  });
  $("rows").replaceChildren();
  for(const r of filtered.slice(page*perPage,(page+1)*perPage)){
    const tr=el("tr");tr.onclick=()=>details(r);
    for(const [,key] of columns){
      const td=el("td");
      if(key==="id")td.append(el("button",r.id));
      else if(key==="result")td.append(badge(verdict(r)));
      else if(key==="cache")td.textContent=pct(r.cache);
      else if(key==="output")td.textContent=(r.output??"—")+" / "+(r.cap??"—");
      else if(key==="error"||key==="input"||key==="calls")td.textContent=r[key]??"—";
      else td.textContent=fmt(r[key]);
      tr.append(td);
    }
    $("rows").append(tr);
  }
  if(!filtered.length){
    const td=el("td","没有符合条件的请求");td.colSpan=columns.length;
    const tr=el("tr");tr.append(td);$("rows").append(tr);
  }
  const pages=Math.max(1,Math.ceil(filtered.length/perPage));
  $("matches").textContent=filtered.length+" 条";
  $("page").textContent=(page+1)+" / "+pages;
  $("prev").disabled=!page;$("next").disabled=page+1>=pages;
}
$("prev").onclick=()=>{page--;table()};
$("next").onclick=()=>{page++;table()};
async function details(row){
  const id=revision;
  modal(row.id,"正在加载事件…");
  try{
    const events=snapshot?data.events[row.attempt]:await read("/run/"+selected+"/events/"+row.index);
    if(id!==revision||$("title").textContent!==row.id)return;
    const d=$("detail");
    d.textContent="链 "+row.chain+"　·　"+statusText[verdict(row)]+"\n调度迟到 "+fmt(row.lag)+" ms　·　首输出 "+fmt(row.ttft==null?null:row.start+row.ttft)+" ms\n输出预算 "+(row.cap??"未知")+"　·　"+(row.budget??"未知")+"\n事件序号与类型 / 距尝试开始";
    if(row.parent)d.textContent="上轮 "+row.parent+" · 续接输入 "+row.actual_input+" tokens\n"+d.textContent;
    if(row.history_calls!=null){
      const info=(row.stage?"阶段 "+row.stage+"% · ":"")+"历史调用 "+row.history_calls+" 次"+(row.text_row?" · 文本第 "+row.text_row+" 行":"");
      d.textContent=info+"\n"+d.textContent;
    }
    for(const [seq,type,time] of events){
      const line=el("div",null,"line");line.append(el("span",seq+"　"+type),el("span",fmt(time,3)+" ms"));d.append(line);
    }
  }catch(e){$("detail").textContent=e.message}
}

// Integrate concurrency over each bin with a difference array for complete bins.
function bins(count){
  const step=domain/count, diff=Array(count+1).fill(0);
  const out=Array.from({length:count},()=>({plan:0,start:0,end:0,busy:0}));
  const index=t=>Math.min(count-1,Math.max(0,Math.floor(t/step)));
  for(const r of data.rows){
    for(const key of ["plan","start","end"])out[index(r[key])][key]+=1000/step;
    const first=index(r.start),last=index(r.end);
    if(first===last)out[first].busy+=(r.end-r.start)/step;
    else{
      out[first].busy+=first+1-r.start/step;
      out[last].busy+=r.end/step-last;
      diff[first+1]++;diff[last]--;
    }
  }
  let depth=0;
  out.forEach((r,i)=>{depth+=diff[i];r.busy+=depth});
  return out;
}
function draw(){
  if(!data?.rows||$("viewer").hidden)return;
  const svg=$("chart"), width=svg.clientWidth, height=230, x0=42, x1=width-12, top=31, bottom=201;
  if(width<100)return;
  pressed($("rate"),mode==="rate");pressed($("busy"),mode==="busy");
  const series=mode==="rate"?[["plan","计划","#9b77cd"],["start","发起","#099f91"],["end","完成","#395bef"]]:[["busy","平均在途","#395bef"]];
  const count=Math.max(6,Math.min(120,Math.floor((x1-x0)/12),Math.round(data.rows.length/5)));
  const points=bins(count);
  const peak=Math.max(1,...points.flatMap(p=>series.map(([key])=>p[key])));
  const unit=10**Math.floor(Math.log10(peak/4)),max=Math.ceil(peak/4/unit)*unit*4;
  const x=t=>x0+(x1-x0)*Math.min(1,Math.max(0,t/domain)), y=v=>bottom-v/max*(bottom-top);
  const stamp=t=>fmt(t/(domain>=1000?1000:1),domain<10?3:2);
  const suffix=domain>=1000?"s":"ms";
  $("legend").replaceChildren();
  for(const [key,name,color] of series){
    const item=el("span"),swatch=el("i");
    swatch.style.borderColor=color;
    if(key==="plan")swatch.style.borderTopStyle="dashed";
    item.append(swatch,name);$("legend").append(item);
  }
  $("legend").append(el("span",mode==="rate"?"请求 / 秒":"请求数"));
  chart={points,series,x0,x1,stamp,suffix};
  let html='<defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#5676ff" stop-opacity=".19"/><stop offset="1" stop-color="#5676ff" stop-opacity=".015"/></linearGradient></defs>';
  const w=data.window;
  if(w){
    const phases=[[0,w.start,"预热","#f4f2fa"],[w.start,w.end,"测量","#f7faff"],[w.end,w.drain_end??domain,"排空","#eff9f6"]];
    if(w.drain_end!=null && w.drain_end<domain)phases.push([w.drain_end,domain,"后续","#f3f4f7"]);
    for(const [a,b,text,color] of phases){
      const span=x(b)-x(a);
      if(span<=0)continue;
      html+='<rect x="'+x(a)+'" y="2" width="'+span+'" height="'+(bottom-2)+'" fill="'+color+'"/>';
      if(span>33)html+='<text x="'+(x(a)+span/2)+'" y="17" text-anchor="middle">'+text+'</text>';
      if(a>0)html+='<path stroke="#abb9cd" stroke-dasharray="4 4" d="M'+x(a)+' 2 V'+bottom+'"/>';
    }
  }
  for(let i=0;i<=4;i++){
    const v=i*max/4;
    html+='<text text-anchor="end" x="35" y="'+(y(v)+4)+'">'+Number(v.toPrecision(4))+'</text><path stroke="#dce3ee" stroke-dasharray="3 3" d="M'+x0+' '+y(v)+' H'+x1+'"/>';
  }
  const ticks=width>550?6:3;
  for(let i=0;i<=ticks;i++){
    const time=domain*i/ticks;
    html+='<text text-anchor="'+(i===ticks?"end":i===0?"start":"middle")+'" x="'+x(time)+'" y="221">'+stamp(time)+suffix+'</text>';
  }
  for(const [key,,color] of series){
    const coords=points.map((p,i)=>x((i+0.5)*domain/count)+","+y(p[key])).join(" ");
    if(key==="end"||key==="busy")html+='<polygon fill="url(#area)" points="'+x(domain/count/2)+','+bottom+' '+coords+' '+x(domain-domain/count/2)+','+bottom+'"/>';
    html+='<polyline fill="none" stroke="'+color+'" stroke-width="'+(key==="start"?3:2)+'" stroke-linejoin="round" '+(key==="plan"?'stroke-dasharray="5 4"':'')+' points="'+coords+'"/>';
  }
  const a=x($("from").valueAsNumber),b=x($("to").valueAsNumber);
  if(Number.isFinite(a+b)){
    html+='<path stroke="#405ae5" stroke-width="3" d="M'+a+' '+bottom+' H'+b+'"/>';
  }
  svg.innerHTML=html+'<line id="cursor" y1="22" y2="'+bottom+'" stroke="#8295c2" visibility="hidden"/>';
}
function position(e){
  return Math.max(0,Math.min(1,(e.clientX-$("chart").getBoundingClientRect().left-chart.x0)/(chart.x1-chart.x0)));
}
$("chart").onpointerdown=e=>{
  drag=position(e);$("chart").setPointerCapture(e.pointerId);
};
$("chart").onpointermove=e=>{
  const p=position(e),n=chart.points.length,i=Math.min(n-1,Math.floor(n*p)),x=chart.x0+p*(chart.x1-chart.x0);
  const tip=$("tip");
  tip.hidden=false;
  tip.textContent=[chart.stamp(domain*i/n)+" – "+chart.stamp(domain*(i+1)/n)+" "+chart.suffix,
    ...chart.series.map(([key,label])=>label+"　"+fmt(chart.points[i][key]))].join("\n");
  tip.style.left=Math.max(0,Math.min(x+10,chart.x1-tip.offsetWidth))+"px";
  $("cursor").setAttribute("visibility","visible");
  for(const a of ["x1","x2"])$("cursor").setAttribute(a,x);
};
$("chart").onpointerup=e=>{
  const p=position(e);
  if(drag!=null&&Math.abs(p-drag)>.01){
    const a=Math.max(measured?view.start:0,domain*Math.min(p,drag));
    const b=Math.min(measured?view.end:domain,domain*Math.max(p,drag));
    if(b>a){$("from").value=a.toFixed(6);$("to").value=b.toFixed(6);filter()}
  }
  drag=null;
};
$("chart").onpointercancel=()=>{drag=null};
$("chart").onpointerleave=()=>{$("tip").hidden=true;$("cursor")?.setAttribute("visibility","hidden")};
for(const key of ["busy","rate"])$(key).onclick=()=>{mode=key;draw()};
new ResizeObserver(draw).observe($("graph"));
async function init(){
  if(snapshot)$("local").textContent="离线快照";
  const names=snapshot?snapshot.map(item=>item.id):await read("/runs");
  if(!names.length){message("暂无运行记录，请先在 Studio 创建压测。");return}
  names.forEach((name,i)=>$("runs").add(new Option(name,i)));
  const index=Number(location.hash.slice(1));
  if(Number.isInteger(index)&&index>=0&&index<names.length)$("runs").selectedIndex=index;
  $("runs").onchange=()=>{location.replace("#"+$("runs").selectedIndex);load()};
  await load();
}
init().catch(e=>message(e.message,"invalid"));
