"use strict";
const $=id=>document.getElementById(id);
const keys=["concurrency","rounds","input_tokens","max_output_tokens","ratio","tolerance"];
let configs,aliases,preview=null;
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
function selectPreset(){
  const raw=configs[$("preset").value];
  $("context").value=raw.context?JSON.stringify(raw.context,null,2):"";
  $("toolPanel").open=!!raw.context;
  $("endpoint").value=raw.endpoint;$("kind").value="endpoint";$("model").value=raw.model;
  $("key").value="";$("anonymous").checked=false;
  $("countMode").value=raw.tokenizer.body_only?"body":"auto";
  $("source").value=raw.tokenizer.simple?"simple":"repo";$("repo").value=raw.tokenizer.repo||"";
  for(const k of keys)$(k).value=raw.load[k]*(["ratio","tolerance"].includes(k)?100:1);
  update();
}
function config(){
  const source=$("source").value;
  const tokenizer=source==="simple"?{simple:true}:source==="repo"?{repo:$("repo").value.trim()}:{alias:source.slice(1)};
  if(source!=="simple"&&$("countMode").value==="body")tokenizer.body_only=true;
  const load=Object.fromEntries(keys.map(k=>[k,$(k).valueAsNumber/(["ratio","tolerance"].includes(k)?100:1)]));
  return {[$("kind").value]:$("endpoint").value.trim(),model:$("model").value.trim(),tokenizer,load};
}
function update(e){
  if(["endpoint","kind","anonymous"].includes(e?.target.id))$("key").value="";
  $("key").disabled=$("anonymous").checked;
  if(["key","anonymous"].includes(e?.target.id))return;
  preview=null;$("run").disabled=true;$("export").hidden=true;note("");
  const s=$("source").value;
  $("remote").hidden=s!=="repo";
  $("modeField").hidden=s==="simple";
  if(e?.target.id==="source")$("countMode").value="auto";
  $("hint").textContent=s==="simple"?"开发词表只适合演练，不能代表部署模型的真实输入长度。":s==="repo"?"只下载分词与模板文件。别名保存在本地，不包含 API Key。":aliases[s.slice(1)];
  if(s!=="simple"&&$("countMode").value==="body")$("hint").textContent="仅用于单条正文估算，服务端实际输入还包含模板开销。";
  const v=config().load,n=v.concurrency*(1+v.rounds);
  const fmt=x=>Number.isFinite(x)?x.toLocaleString("zh-CN"):"—";
  $("total").textContent=fmt(n);
  $("mix").textContent=fmt(v.concurrency)+" 条预热  +  "+fmt(n-v.concurrency)+" 条测量";
  $("shared").textContent="约 "+fmt(Math.round(v.input_tokens*v.ratio))+" tokens";
  $("limit").textContent=fmt(n*v.max_output_tokens)+" tokens";
  $("band").textContent=fmt(v.ratio*100)+"% ± "+fmt(v.tolerance*100)+" pp";
}
async function busy(task){
  const controls=[...document.querySelectorAll("input,select,button,textarea")];
  const before=controls.map(x=>x.disabled);
  controls.forEach(x=>x.disabled=true);
  try{await task()}catch(e){note(e.message,"error")}
  finally{
    controls.forEach((x,i)=>x.disabled=before[i]);
    $("run").disabled=!preview;$("export").hidden=!preview;
  }
}
$("save").onclick=()=>busy(async()=>{
  const name=$("alias").value.trim();
  aliases=await post("alias",{name,repo:$("repo").value.trim()});sources();
  $("source").value="@"+name;update();note("已保存词表别名 "+name,"ready");
});
$("preview").onclick=()=>busy(async()=>{
  preview=null;note("正在构建请求并逐条校验前缀…");
  const cfg=config();
  if($("context").value.trim())cfg.context=JSON.parse($("context").value);
  preview=await post("preview",cfg);
  $("shared").textContent=preview.shared+" tokens";
  note("校验通过 · "+preview.total+" 条请求 · "+preview.tools+" 个工具 · "+preview.history_calls+" 次历史调用\n"+preview.counting_mode+"\n工具与历史增量 "+preview.context_delta_tokens.join(" – ")+" tokens\n"+preview.model+"\n"+preview.endpoint+"\n"+preview.tokenizer,"ready");
});
$("export").onclick=()=>{
  const url=URL.createObjectURL(new Blob([preview.yaml],{type:"text/yaml"}));
  const a=document.createElement("a");a.download="steady.yaml";a.href=url;a.click();URL.revokeObjectURL(url);
};
$("run").onclick=()=>busy(async()=>{
  if(!$("anonymous").checked&&!$("key").value.trim())throw Error("请填写 API Key 或选择匿名访问");
  if(!confirm("即将向 "+preview.endpoint+" 发送 "+preview.total+" 条 "+preview.model+" 请求，可能产生费用。确认启动？"))return;
  note("正在执行压测。请保持工作台服务运行，完成后将打开报告。");
  const payload={ticket:preview.ticket,key:$("key").value.trim(),anonymous:$("anonymous").checked};
  preview=null;$("key").value="";
  const result=await post("execute",payload);
  location.assign("/#"+result.index);
});
$("form").oninput=update;
$("preset").onchange=selectPreset;
busy(async()=>{
  const options=await post("options");configs=options.presets;aliases=options.aliases;sources();
  for(const [name,c] of Object.entries(configs))$("preset").add(new Option(c.description,name));
  $("preset").value="silicon";selectPreset();
});
