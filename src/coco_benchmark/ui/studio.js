"use strict";
const $=id=>document.getElementById(id);
const keys=["concurrency","input_tokens","max_output_tokens","ratio","tolerance"];
const fmt=(x,n=2)=>Number.isFinite(x)?x.toLocaleString("zh-CN",{maximumFractionDigits:n}):"—";
let configs={}, aliases={}, profiles={}, preview=null, running=false;
function note(text,cls=""){$("note").className=cls;$("note").textContent=text}
async function post(route,data={}){
  const res=await fetch("/"+route,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
  if(!res.ok)throw Error("本地服务请求失败，请检查工作台连接");
  const info=await res.json();
  if(info.error)throw Error(info.error);
  return info;
}
function sources(){
  $("source").replaceChildren(new Option("Hugging Face 或兼容仓库","repo"),new Option("开发词表 · Simple","simple"));
  for(const name of Object.keys(aliases))$("source").add(new Option("已保存 · "+name,"@"+name));
}
function authOptions(){
  $("auth").replaceChildren(new Option("临时输入 API Key","prompt"),new Option("匿名访问","disabled"));
  for(const name of Object.keys(profiles))$("auth").add(new Option("常用密钥 · "+name,"@"+name));
}
function fillPresets(selected,label="未保存的配置"){
  $("preset").replaceChildren();
  if(!selected)$("preset").add(new Option(label,""));
  for(const [name,c] of Object.entries(configs))$("preset").add(new Option(c.description||name,name));
  $("preset").value=selected;
}
function apply(raw){
  const v=raw.load, tok=raw.tokenizer;
  $("context").value=raw.context?JSON.stringify(raw.context,null,2):"";
  $("toolPanel").open=!!raw.context;
  $("endpoint").value=raw.api_url||raw.endpoint;$("kind").value=raw.api_url?"api_url":"endpoint";
  $("model").value=raw.model;$("key").value="";
  const profile=raw.auth?.profile;
  $("auth").value=profile&&Object.hasOwn(profiles,profile)?"@"+profile:raw.auth?.disabled?"disabled":"prompt";
  $("countMode").value=tok.body_only?"body":"auto";
  $("source").value=tok.simple?"simple":tok.alias?"@"+tok.alias:"repo";
  $("repo").value=tok.repo||"";$("alias").value="";
  $("sizeMode").value=v.total_requests!=null?"total":"rounds";
  $("total_requests").value=v.total_requests??v.concurrency*(1+v.rounds);
  $("rounds").value=v.rounds??Math.ceil(v.total_requests/v.concurrency)-1;
  $("force").value=v.force_max?"on":"off";
  for(const k of keys)$(k).value=Number((v[k]*(["ratio","tolerance"].includes(k)?100:1)).toFixed(10));
  update();
  if(profile&&!Object.hasOwn(profiles,profile))note("未找到密钥配置 "+profile+"，请重新选择。","error");
  if(!$("source").value)note("未找到词表别名，请重新选择。","error");
}
function target(){return {[$("kind").value]:$("endpoint").value.trim()}}
function config(){
  const source=$("source").value;
  const tokenizer=source==="simple"?{simple:true}:source==="repo"?{repo:$("repo").value.trim()}:{alias:source.slice(1)};
  if(source!=="simple"&&$("countMode").value==="body")tokenizer.body_only=true;
  const size=$("sizeMode").value==="total"?"total_requests":"rounds";
  const load=Object.fromEntries([...keys,size].map(k=>[k,$(k).valueAsNumber/(["ratio","tolerance"].includes(k)?100:1)]));
  load.force_max=$("force").value==="on";
  const choice=$("auth").value;
  const auth=choice.startsWith("@")?{profile:choice.slice(1)}:{[choice]:true};
  return {...target(),model:$("model").value.trim(),tokenizer,load,auth};
}
function completeConfig(){
  const cfg=config();
  if($("context").value.trim())cfg.context=JSON.parse($("context").value);
  return cfg;
}
function update(e){
  const id=e?.target.id;
  if(["endpoint","kind","auth"].includes(id))$("key").value="";
  if(["endpoint","kind"].includes(id))$("auth").value="prompt";
  if(["key","alias"].includes(id))return;
  const a=$("auth").value;
  $("keyArea").hidden=a!=="prompt";
  $("authHint").textContent=a.startsWith("@")?"密钥仅用于 "+profiles[a.slice(1)]:a==="disabled"?"不发送认证信息。":"常用密钥写入系统凭据库，模板仅保存名称。";
  preview=null;$("run").disabled=true;$("export").hidden=true;note("");
  const s=$("source").value;
  $("remote").hidden=s!=="repo";
  $("modeField").hidden=s==="simple";
  if(id==="source")$("countMode").value="auto";
  $("hint").textContent=s==="simple"?"开发词表只适合演练，不能代表部署模型的真实输入长度。":s==="repo"?"只下载分词与模板文件。别名保存在本地，不包含 API Key。":aliases[s.slice(1)]||"请选择词表";
  if(s!=="simple"&&$("countMode").value==="body")$("hint").textContent="仅用于单条正文估算，服务端实际输入还包含模板开销。";
  const byTotal=$("sizeMode").value==="total";
  $("roundField").hidden=byTotal;$("totalField").hidden=!byTotal;
  const v=config().load,n=byTotal?v.total_requests:v.concurrency*(1+v.rounds);
  const valid=Number.isInteger(n)&&Number.isInteger(v.concurrency)&&n>v.concurrency&&v.concurrency>0;
  const tail=n%v.concurrency;
  if(valid&&byTotal)$("rounds").value=Math.ceil(n/v.concurrency)-1;
  if(valid&&!byTotal)$("total_requests").value=n;
  $("forceHint").hidden=!v.force_max;
  $("total").textContent=fmt(n);
  $("mix").textContent=valid?fmt(v.concurrency)+" 条预热  +  "+fmt(n-v.concurrency)+" 条测量"+(tail?" · 末轮 "+tail+" 条":""):"总条数须大于并发数";
  $("shared").textContent="约 "+fmt(Math.round(v.input_tokens*v.ratio))+" tokens";
  $("limit").textContent=fmt(n*v.max_output_tokens)+" tokens";
  $("band").textContent=fmt(v.ratio*100)+"% ± "+fmt(v.tolerance*100)+" pp";
}
async function busy(task){
  const controls=[...$("setup").querySelectorAll("input,select,button,textarea")];
  controls.forEach(x=>x.disabled=true);
  try{await task()}catch(e){note(e.message,"error");$("note").scrollIntoView({block:"nearest"})}
  finally{
    controls.forEach(x=>x.disabled=false);
    $("run").disabled=!preview;$("export").hidden=!preview;
  }
}
$("preset").onchange=()=>{if($("preset").value)apply(configs[$("preset").value])};
$("new").onclick=()=>{
  fillPresets("","新建 · 未保存");
  apply({...configs.silicon,model:"",tokenizer:{repo:""},load:{...configs.silicon.load,total_requests:8}});
  $("model").focus();
};
$("importBtn").onclick=()=>$("upload").click();
$("upload").onchange=()=>busy(async()=>{
  const file=$("upload").files[0];$("upload").value="";
  if(!file)return;
  if(file.size>131072)throw Error("文件不能超过 128 KiB");
  const cfg=await post("import",{yaml:await file.text()});
  fillPresets("","已导入 · "+file.name);apply(cfg);
});
function nameDialog(key){
  $("dialogTitle").textContent=key?"保存为常用密钥":"另存为压测模板";
  $("dialogHint").textContent=key?"将写入系统凭据库，并绑定当前端点 "+$("endpoint").value:"模板保存在本机，包含工具与历史内容，不包含 API Key 原文。";
  $("saveName").value="";
  $("naming").returnValue="";
  $("naming").onclose=()=>{
    if($("naming").returnValue!=="save")return;
    busy(async()=>{
      const name=$("saveName").value.trim();
      if(key){
        profiles=await post("key",{name,target:target(),key:$("key").value.trim()});
        authOptions();$("auth").value="@"+name;$("key").value="";update();
        note("常用密钥已保存 · "+name,"ready");
      }else{
        const cfg=await post("template",{name,config:completeConfig()});
        configs[name]=cfg;fillPresets(name);note("模板已保存 · "+name,"ready");
      }
    });
  };
  $("naming").showModal();
}
$("saveKey").onclick=()=>nameDialog(true);
$("savePlan").onclick=()=>nameDialog(false);
$("save").onclick=()=>busy(async()=>{
  const name=$("alias").value.trim();
  aliases=await post("alias",{name,repo:$("repo").value.trim()});sources();
  $("source").value="@"+name;update();note("已保存词表别名 "+name,"ready");
});
$("preview").onclick=()=>busy(async()=>{
  preview=null;note("正在构建请求并逐条校验前缀…");
  preview=await post("preview",completeConfig());
  $("shared").textContent=preview.shared+" tokens";
  note("校验通过 · "+preview.total+" 条请求 · "+preview.tools+" 个工具 · "+preview.history_calls+" 次历史调用\n"+preview.counting_mode+"\n工具与历史增量 "+preview.context_delta_tokens.join(" – ")+" tokens\n"+preview.model+"\n"+preview.endpoint+"\n"+preview.tokenizer,"ready");
});
$("export").onclick=()=>{
  const url=URL.createObjectURL(new Blob([preview.yaml],{type:"text/yaml"}));
  const a=document.createElement("a");a.download="steady.yaml";a.href=url;a.click();URL.revokeObjectURL(url);
};

const series=[
  ["active","实时在途",s=>"峰值 "+s.peak+(s.external?"":" / 上限 "+s.concurrency)],
  ["ttft_ms","平均 TTFT · ms",s=>s.firsts+" 条首输出"],
  ["tpot_ms","平均 TPOT · ms",s=>s.decodes+" 条有效样本"],
  ["output_tps","输出 TPS",s=>s.usage+" 条有效用量"],
  ["completed_qps","完成 QPS",s=>s.done+" 条终止"]
];
const history=[];
function display(s){
  running=s.state==="running";
  $("live").hidden=false;
  if(running)$("setup").hidden=true;
  if(history.length&&history[0].job_id!==s.job_id)history.length=0;
  $("liveTitle").textContent=running?"压测进行中":s.state==="failed"?"执行中断":"压测完成";
  $("liveModel").textContent=s.external?"只读跟踪 · "+s.job_id:s.model+" · 任务 "+s.job_id.slice(0,8)+" · 输入 "+fmt(s.input_tokens)+" · 输出上限 "+fmt(s.max_output_tokens)+(s.force_max?" · 强制输出":" · 允许提前结束");
  $("livePhase").textContent=running?(s.done===s.total?"正在核验报告":s.wave?"测量第 "+s.wave+" / "+s.rounds+" 轮":"预热中"):({pass:"达标",fail:"未达标",unknown:"证据不足"}[s.decision]||"");
  if(s.external){
    $("liveTitle").textContent=running?"跟踪已有压测":"已生成回执";
    $("livePhase").textContent=running?(s.wave?"测量第 "+s.wave+" 轮":"预热"):"请打开报告核验";
  }
  $("liveCount").textContent="已完成 "+s.done+(s.total?" / "+s.total:"")+"　成功 "+(s.done-s.failed)+"　失败 "+s.failed;
  $("track").hidden=!s.total;
  if(s.total)$("fill").style.width=100*s.done/s.total+"%";
  $("elapsed").textContent="已用 "+fmt(s.elapsed,1)+" 秒";
  $("reportLink").hidden=s.state!=="finished";
  if(s.state==="finished")$("reportLink").href="/#"+s.index;
  history.push(s);if(history.length>60)history.shift();
  $("readings").replaceChildren();
  for(const [key,title,hint] of series){
    const card=document.createElement("div");card.className="reading";
    for(const [tag,text] of [["small",title],["strong",fmt(s[key])],["small",hint(s)]]){
      const node=document.createElement(tag);node.textContent=text;card.append(node);
    }
    const vals=history.map(row=>row[key]);
    const max=Math.max(1,...vals.filter(Number.isFinite));
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 180 44");svg.setAttribute("preserveAspectRatio","none");
    const line=document.createElementNS(svg.namespaceURI,"polyline");
    line.setAttribute("points",vals.map((v,i)=>v==null?"":(180*i/Math.max(1,vals.length-1))+","+(41-38*v/max)).join(" "));
    line.setAttribute("fill","none");line.setAttribute("stroke",key==="active"?"#07877d":"#455ce0");
    line.setAttribute("stroke-width","2.5");svg.append(line);card.append(svg);$("readings").append(card);
  }
  $("liveHint").textContent=s.message||"每秒更新 · 曲线保留最近 60 次采样。含预热，TPS 按已成功完成请求的输出用量累计计算。— 表示尚无有效样本。";
}
async function monitor(){
  let state;
  try{state=await post("status")}
  catch{
    ($("live").hidden?$("connecting"):$("liveHint")).textContent="连接暂时中断，正在重连。不会重新发压。";
    setTimeout(monitor,1000);return;
  }
  $("connecting").hidden=true;
  if(state.state==="idle"){
    running=false;$("live").hidden=true;
  }else display(state);
  if(running){setTimeout(monitor,state.catching_up?50:1000);return}
  $("setup").hidden=false;
  if(!configs.silicon)await busy(async()=>{
    const options=await post("options");configs=options.presets;aliases=options.aliases;profiles=options.profiles;
    sources();authOptions();fillPresets("silicon");apply(configs.silicon);
  });
  if(state.message&&state.state==="idle")note(state.message,"error");
  if(state.state!=="idle"&&configs.silicon)note("执行已结束，重新校验后可再次运行。");
}
$("run").onclick=()=>busy(async()=>{
  if($("auth").value==="prompt"&&!$("key").value.trim())throw Error("请填写 API Key 或选择认证方式");
  if(!confirm("即将向 "+preview.endpoint+" 发送 "+preview.total+" 条 "+preview.model+" 请求，可能产生费用。确认启动？"))return;
  const payload={ticket:preview.ticket,key:$("key").value.trim()};
  preview=null;$("key").value="";
  try{await post("execute",payload)}
  catch(error){
    await monitor();
    if(!running)throw error;
    return;
  }
  history.length=0;running=true;window.scrollTo(0,0);await monitor();
});
$("form").oninput=update;
monitor();
