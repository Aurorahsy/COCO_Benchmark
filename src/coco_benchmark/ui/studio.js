"use strict";
const $=id=>document.getElementById(id);
const slaKeys=["ttft_ms","tpot_ms","e2e_ms","inter_output_p99_ms","min_decode_tps","ttft_p90_ms","min_goodput_ratio"];
let composing=false,legacyLevels=[];
function searchSummary(budget){
  if(!budget.max_step)return "并发 "+budget.levels.join(" → ");
  return "起始并发 "+budget.start+" · 最大步进 "+budget.max_step+" · 搜索范围 "+budget.min_concurrency+"–"+budget.max_concurrency;
}
$("clearLegacy").onclick=()=>{
  legacyLevels=[];
  update();
};
const keys=["concurrency","input_tokens","max_output_tokens","ratio","tolerance"];
const fmt=(x,n=2)=>Number.isFinite(x)?x.toLocaleString("zh-CN",{maximumFractionDigits:n}):"—";
const scheduleNames={continuous:"持续并发",waves:"同步轮次",steady:"等间隔",poisson:"泊松到达"};
function scheduleText(plan){
  return scheduleNames[plan.schedule]+(plan.requests_per_second!=null?" · "+fmt(plan.requests_per_second,6)+" RPS":"");
}
function currentPhase(row){
  if(row.state==="failed")return "执行中断";
  if(row.state==="finished")return row.early_stop?"已提前终止":"已完成";
  if(row.stopping)return row.early_stop?"正在核验部分报告":"正在终止";
  if(row.external)return row.wave?"测量中":"预热中";
  if(row.done===row.total)return "正在核验报告";
  if(row.schedule==="waves")return row.wave?"测量第 "+row.wave+" / "+row.rounds+" 轮":"预热中";
  if(row.started===row.total)return "全部已发出 · 等待剩余请求";
  const warmup=row.warmup??row.concurrency;
  if(row.warmup_done<warmup)return (row.started>warmup?"测量中 · ":"")+"预热完成 "+row.warmup_done+" / "+warmup;
  return "测量中";
}
let configs={}, aliases={}, profiles={}, owners={}, saved=[], preview=null, running=false;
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
function group(select,label,entries){
  if(!entries.length)return;
  const g=document.createElement("optgroup");
  g.label=label;
  for(const [text,value,disabled] of entries){
    const option=new Option(text,value);
    option.disabled=!!disabled;
    g.append(option);
  }
  select.append(g);
}
function currentEndpoint(){
  let address=$("endpoint").value.trim();
  if(!address)return "";
  if(!address.includes("://"))address="http://"+address;
  if($("kind").value==="api_url")return address;
  return address.replace(/\/+$/,"").replace(/\/v1(?:\/chat\/completions)?$/,"")+"/v1/chat/completions";
}
function authOptions(){
  const auth=$("auth"), choice=auth.value, endpoint=currentEndpoint();
  auth.replaceChildren(new Option("临时输入 API Key","prompt"),new Option("匿名访问","disabled"));
  const byOwner=new Map();
  for(const [name,url] of Object.entries(profiles)){
    const owner=owners[name]||name;
    if(!byOwner.has(owner))byOwner.set(owner,[]);
    const label=owner===name?"属主 · "+owner:owner+" · "+name;
    byOwner.get(owner).push([label+(url===endpoint?"":"（其他端点）"),"@"+name,url!==endpoint]);
  }
  for(const [owner,keys] of byOwner)group(auth,"属主 · "+owner,keys);
  if(!byOwner.size)group(auth,"属主密钥",[["尚未保存属主密钥","",true]]);
  auth.value=choice==="disabled"||choice?.startsWith("@")&&profiles[choice.slice(1)]===endpoint?choice:"prompt";
  $("ownerList").replaceChildren(...Array.from(byOwner.keys(),name=>new Option(name,name)));
}
function fillPresets(selected,label="未保存的配置"){
  const select=$("preset");
  select.replaceChildren();
  if(!selected)select.add(new Option(label,""));
  group(select,"我的模板",saved.map(name=>[name,name]));
  group(select,"完整配置示例",Object.entries(configs).filter(([name])=>name!=="tools"&&!saved.includes(name)).map(([name,c])=>[c.description||name,name]));
  select.value=selected;
}
async function loadOptions(initial=false){
  const options=await post("options");
  const preset=$("preset").value, source=$("source").value, auth=$("auth").value;
  configs=options.presets;saved=options.saved;aliases=options.aliases;profiles=options.profiles;owners=options.owners;
  sources();authOptions();
  if(initial){
    fillPresets("silicon");apply(configs.silicon);return;
  }
  fillPresets(Object.hasOwn(configs,preset)?preset:"");
  $("source").value=source;
  update();
  if(!$("source").value||$("auth").value!==auth)note("原密钥或词表已移除，请重新选择。","error");
  else note("列表已更新 · "+saved.length+" 个模板 · "+Object.keys(profiles).length+" 个常用密钥","ready");
}
function selectTemplate(name){
  $("preset").value=name;
  apply(configs[name]);
}
let bucketRows=[], distributionVersion=0, distributionTimer;
function addBucket(b={}){
  const row=document.createElement("div");
  function field(title,value,max){
    const label=document.createElement("label"), input=document.createElement("input");
    label.textContent=title;
    input.type="number";input.value=value??"";input.max=max;
    input.min=max===100?"0.000001":"1";
    input.step=max===100?"any":"1";
    label.append(input);row.append(label);
    return {label,input};
  }
  const length=field("输入",b.input_tokens,131072);
  const share=field("占比 %",b.weight==null?"":Number((b.weight*100).toFixed(10)),100);
  const cap=field("输出上限",b.max_output_tokens??$("max_output_tokens").value,131072);
  const remove=document.createElement("button");
  remove.type="button";remove.textContent="移除";
  remove.onclick=()=>{
    bucketRows=bucketRows.filter(item=>item.row!==row);
    $("bucketRows").replaceChildren(...bucketRows.map(item=>item.row));
    update();
  };
  row.append(remove);
  bucketRows.push({row,length,share,cap,remove});
  $("bucketRows").append(row);
}
$("addBucket").onclick=()=>{if(bucketRows.length<128){addBucket();update();bucketRows.at(-1).length.input.focus()}};
function renderDistribution(data){
  $("inputTotal").textContent=fmt(data.input_total)+" tokens";
  $("limit").textContent=fmt(data.output_limit)+" tokens";
  $("bucketSummary").replaceChildren(...data.distribution.map(b=>{
    const line=document.createElement("div"), detail=document.createElement("small");
    line.textContent=(b.stage?fmt(b.maximum)+" 档 · "+b.stage+"% · ":"")+fmt(b.input_tokens)+" → "+fmt(b.max_output_tokens)+" tokens · "+fmt(b.weight*100,6)+"%";
    detail.textContent=fmt(b.warmup)+" 条预热 + "+fmt(b.measured)+" 条测量 · 前缀 "+fmt(b.shared)+(b.history_calls!=null?" · "+b.history_calls+" 次历史调用":"");
    line.append(detail);
    return line;
  }));
}
function updateBuckets(){
  const mixed=$("lengthMode").value==="mixed", per=$("outputMode").value==="per";
  $("bucketEditor").hidden=$("outputModeField").hidden=!mixed;
  $("bucketSummary").hidden=!mixed&&$("growth").value!=="steps";
  $("capField").hidden=mixed&&per;
  $("fixedField").hidden=mixed;
  distributionVersion++;
  if(distributionTimer)clearTimeout(distributionTimer);
  if(!mixed)return;
  if(!bucketRows.length){
    const length=$("input_tokens").valueAsNumber||512;
    addBucket({input_tokens:length,weight:.7});
    addBucket({input_tokens:length<=32768?length*4:Math.floor(length/4),weight:.3});
  }
  for(const {row,cap,remove} of bucketRows){
    cap.label.hidden=!per;
    row.className=per?"bucketRow":"bucketRow uniform";
    remove.hidden=bucketRows.length<=2;
  }
  $("addBucket").hidden=bucketRows.length>=128;
}
function estimateDistribution(load){
  const version=distributionVersion;
  $("shared").textContent="分档计算";
  $("inputTotal").textContent=$("limit").textContent="—";
  $("bucketSummary").textContent="正在计算分档…";
  distributionTimer=setTimeout(async()=>{
    try{
      const info=await post("distribution",load);
      if(version===distributionVersion)renderDistribution(info);
    }catch(e){
      if(version===distributionVersion)$("bucketSummary").textContent=e.message;
    }
  },150);
}
function warmupCount(v){
  return Math.max(v.concurrency,(v.buckets?.length??1)*(v.stages?.length??1));
}
function textRows(){return $("texts").value.split(/\r?\n/).filter(s=>s.trim())}
$("readTexts").onclick=()=>$("textFile").click();
$("textFile").onchange=()=>busy(async()=>{
  const file=$("textFile").files[0];$("textFile").value="";
  if(!file)return;
  if(file.size>131072)throw Error("工作台支持 128 KiB 以内的文件。大文件请用 CLI --dataset 或 --texts-file。");
  const format=file.name.split(".").pop().toLowerCase(),text=await file.text();
  const fields=$("dataFields").value.split(/[,，]/).map(k=>k.trim());
  $("texts").value=format==="txt"?text:(await post("dataset",{format,text,fields})).texts.join("\n");
  update();
});
$("matchRows").onclick=()=>{
  const rows=textRows().length;
  if(!rows){note("请先填写测量文本","error");return}
  if($("maxStep").value!==""||legacyLevels.length){
    note("升压时各档预热数可能不同，请设置能覆盖全部测量文本的总条数。","error");
    return;
  }
  $("sizeMode").value="total";
  $("total_requests").value=warmupCount(config().load)+rows;
  update();
};
function apply(raw){
  const v=raw.load, tok=raw.tokenizer, previousEndpoint=currentEndpoint();
  for(const k of slaKeys)$(k).value=raw.sla?.[k]==null?"":raw.sla[k]*(k==="min_goodput_ratio"?100:1);
  legacyLevels=Array.isArray(raw.search)?raw.search:[];
  $("maxStep").value=raw.search?.max_step??"";
  $("searchLimit").value=raw.search?.max_concurrency??"";
  if(legacyLevels.length||raw.search?.max_step)$("searchPanel").open=true;
  $("cache_retries").value=raw.cache_retries??0;
  $("requireCache").value=raw.search?.require_cache?"on":"off";
  $("session_turns").value=v.session_turns??1;
  $("think_ms").value=v.think_ms??0;
  $("session_limit").value=v.session_limit??131072;
  $("textMode").value=raw.texts?"custom":"auto";
  $("texts").value=(raw.texts||[]).join("\n");
  const {auto,grow,...manual}=raw.context||{};
  $("toolMode").value=auto?"auto":raw.context?"json":"none";
  $("context").value=raw.context&&!auto?JSON.stringify(manual,null,2):"";
  $("growth").value=v.stages?"steps":"off";
  $("stages").value=(v.stages||[50,75,100]).join(",");
  $("growTools").value=grow?"grow":"fixed";
  $("endpoint").value=raw.api_url||raw.endpoint;$("kind").value=raw.api_url?"api_url":"endpoint";
  $("model").value=raw.model;
  // The workload owns the model, tokenizer and load. Credentials belong to the operator.
  if(previousEndpoint!==currentEndpoint()){
    $("key").value="";
    $("auth").value="prompt";
  }
  authOptions();
  $("countMode").value=tok.body_only?"body":"auto";
  $("source").value=tok.simple?"simple":tok.alias?"@"+tok.alias:"repo";
  $("repo").value=tok.repo||"";$("alias").value="";
  $("schedule").value=v.schedule||"continuous";
  $("rps").value=v.requests_per_second??1;
  $("seed").value=v.seed??42;
  $("sizeMode").value=v.total_requests!=null||(!raw.search&&$("schedule").value!=="waves")?"total":"rounds";
  const warmup=warmupCount(v);
  $("total_requests").value=v.total_requests??warmup+v.concurrency*v.rounds;
  $("rounds").value=v.rounds??Math.ceil((v.total_requests-warmup)/v.concurrency);
  $("lengthMode").value=v.buckets?"mixed":"fixed";
  $("outputMode").value=v.buckets&&v.buckets[0].max_output_tokens==null?"uniform":"per";
  bucketRows=[];$("bucketRows").replaceChildren();
  $("force").value=v.force_max?"on":"off";
  const defaults={input_tokens:512,max_output_tokens:32,...v};
  for(const k of keys)$(k).value=Number((defaults[k]*(["ratio","tolerance"].includes(k)?100:1)).toFixed(10));
  for(const b of v.buckets||[])addBucket(b);
  update();
  if(!$("source").value)note("未找到词表别名，请重新选择。","error");
}
function target(){return {[$("kind").value]:$("endpoint").value.trim()}}
function config(){
  const source=$("source").value;
  const tokenizer=source==="simple"?{simple:true}:source==="repo"?{repo:$("repo").value.trim()}:{alias:source.slice(1)};
  if(source!=="simple"&&$("countMode").value==="body")tokenizer.body_only=true;
  const size=$("sizeMode").value==="total"?"total_requests":"rounds";
  const load=Object.fromEntries([...keys,size].map(k=>[k,$(k).valueAsNumber/(["ratio","tolerance"].includes(k)?100:1)]));
  if($("lengthMode").value==="mixed"){
    delete load.input_tokens;
    const per=$("outputMode").value==="per";
    if(per)delete load.max_output_tokens;
    load.buckets=bucketRows.map(({length,share,cap})=>({
      input_tokens:length.input.valueAsNumber,
      weight:Number((share.input.valueAsNumber/100).toFixed(12)),
      ...(per?{max_output_tokens:cap.input.valueAsNumber}:{})
    }));
  }
  if($("growth").value==="steps")load.stages=$("stages").value.split(/[,，]/).map(Number);
  load.schedule=$("schedule").value;
  if(["steady","poisson"].includes(load.schedule))load.requests_per_second=$("rps").valueAsNumber;
  if(load.schedule==="poisson")load.seed=$("seed").valueAsNumber;
  load.force_max=$("force").value==="on";
  const choice=$("auth").value;
  const auth=choice.startsWith("@")?{profile:choice.slice(1)}:{[choice]:true};
  return {...target(),model:$("model").value.trim(),tokenizer,load,auth};
}
function completeConfig(){
  const cfg=config();
  for(const k of slaKeys)if($(k).value!==""){
    cfg.sla??={};
    cfg.sla[k]=$(k).valueAsNumber/(k==="min_goodput_ratio"?100:1);
  }
  for(const k of ["session_turns","think_ms","session_limit"])cfg.load[k]=$(k).valueAsNumber;
  if($("maxStep").value!==""){
    cfg.search={max_step:$("maxStep").valueAsNumber};
    if($("requireCache").value==="on")cfg.search.require_cache=true;
    if($("searchLimit").value!=="")cfg.search.max_concurrency=$("searchLimit").valueAsNumber;
  }else if($("searchLimit").value!==""){
    throw Error("请填写最大步进并发，或清空搜索并发上限");
  }else if(legacyLevels.length)cfg.search=legacyLevels;
  if($("cache_retries").valueAsNumber)cfg.cache_retries=$("cache_retries").valueAsNumber;
  if($("textMode").value==="custom")cfg.texts=textRows();
  const mode=$("toolMode").value;
  if(mode==="auto")cfg.context={auto:true};
  if(mode==="json"){
    try{cfg.context=JSON.parse($("context").value)}
    catch{throw Error("请填写有效的工具 JSON，包含 tools 或 history。")}
    if(!cfg.context||Array.isArray(cfg.context)||typeof cfg.context!=="object"||
       Object.keys(cfg.context).some(k=>!["tools","history"].includes(k)))throw Error("手写工具 JSON 只支持 tools 和 history");
  }
  if(cfg.context&&cfg.load.stages&&$("growTools").value==="grow")cfg.context.grow=true;
  return cfg;
}
function update(e){
  const id=e?.target.id;
  if(["endpoint","kind","auth"].includes(id))$("key").value="";
  if(["endpoint","kind"].includes(id)){
    $("auth").value="prompt";authOptions();
  }
  if(["key","alias"].includes(id))return;
  const a=$("auth").value;
  $("keyArea").hidden=a!=="prompt";
  $("authHint").textContent=a.startsWith("@")?"属主「"+owners[a.slice(1)]+"」 · 密钥「"+a.slice(1)+"」 · 仅用于 "+profiles[a.slice(1)]:
    a==="disabled"?"不发送认证信息。":"输入后可按属主保存密钥。同一密钥可搭配不同模型、词表和压测模板使用。";
  preview=null;$("run").disabled=true;$("export").hidden=true;note("");
  const s=$("source").value;
  $("remote").hidden=s!=="repo";
  $("modeField").hidden=s==="simple";
  if(id==="source")$("countMode").value="auto";
  $("hint").textContent=s==="simple"?"开发词表只适合演练，不能代表部署模型的真实输入长度。":s==="repo"?"只下载分词与模板文件。别名保存在本地，不包含 API Key。":aliases[s.slice(1)]||"请选择词表";
  if(s!=="simple"&&$("countMode").value==="body")$("hint").textContent="仅用于单条正文估算，服务端实际输入还包含模板开销。";
  const byTotal=$("sizeMode").value==="total";
  $("roundField").hidden=byTotal;$("totalField").hidden=!byTotal;
  updateBuckets();
  const v=config().load;
  const adaptive=$("maxStep").value!=="";
  $("cacheGate").hidden=!adaptive;
  const first=!adaptive&&legacyLevels[0];
  $("legacySearch").hidden=!first;
  $("legacyLevels").textContent="沿用旧版并发列表 "+legacyLevels.join(" → ")+"。填写最大步进后改用自动搜索。";
  $("searchHint").textContent="起始并发 "+fmt(v.concurrency)+"（在第 4 步修改）"+
    (adaptive?" · 每次最多增加 "+fmt($("maxStep").valueAsNumber):" · 填写最大步进即可按 SLA 自动搜索");
  if(Number.isInteger(first)&&first>0)v.concurrency=first;
  const warmup=warmupCount(v);
  const n=byTotal?v.total_requests:warmup+v.concurrency*v.rounds;
  const valid=Number.isInteger(n)&&Number.isInteger(v.concurrency)&&n>warmup&&v.concurrency>0;
  const staged=!!v.stages,custom=$("textMode").value==="custom",tools=$("toolMode").value;
  $("textsPanel").hidden=!custom;
  $("toolPanel").hidden=tools!=="json";
  $("toolHint").hidden=tools==="none";
  $("toolHint").textContent=(tools==="auto"?"生成 lookup 函数定义、查询参数与返回记录。":"保留提供的工具定义、调用参数和匹配的返回。")+"只回放历史，不执行工具。";
  $("contentHint").hidden=!custom&&tools!=="json";
  $("stageField").hidden=$("stageHint").hidden=!staged;
  $("growField").hidden=!staged||tools==="none";
  const count=custom?textRows().length:0;
  $("textCount").textContent=fmt(count)+" 行文本 · "+fmt(n-warmup)+" 条测量"+(count>n-warmup?" · 请增加条数":count&&count<n-warmup?" · 循环取用":"");
  $("contentSummary").textContent=(custom?fmt(count)+" 行文本":"合成问题")+(tools==="none"?"":tools==="auto"?" · 合成工具":" · 自定义工具")+(staged?" · "+v.stages.length+" 阶段":"");
  const waves=v.schedule==="waves",paced=["steady","poisson"].includes(v.schedule);
  $("concurrencyLabel").textContent=adaptive?"起始并发":paced?"并发上限":"目标并发";
  $("groupsOption").textContent=waves?"按测量轮数":"按测量组数";
  $("groupsLabel").textContent=waves?"测量轮数":"测量组数";
  $("rateField").hidden=!paced;
  $("seedField").hidden=v.schedule!=="poisson";
  $("scheduleHint").textContent=waves?(staged?"每档每阶段使用独立前缀。":v.buckets?"每档使用独立前缀。":"每个线程使用独立前缀。")+"等本轮全部结束，再同时发下一轮。":
    (paced?"按目标速率安排请求，并发达到上限时排队，实际在途数可能低于上限。":"先填满并发，任一请求结束就补下一条。全部发出后，在途数自然下降。")+
    (staged?"按各档阶段预热，先前阶段预热结束后可补位。":v.buckets?"每档首条预热结束后即可测量该档。":"前 "+fmt(v.concurrency)+" 条预热同一前缀，测量按计划编号分组，组间无需等待。");
  if((v.buckets||staged)&&!waves)$("scheduleHint").textContent+="若只剩未预热的档位，在途数会暂时降低。";
  $("scheduleSummary").textContent=scheduleText(v)+(first?" · 首档 ":" · ")+fmt(v.concurrency)+" 并发";
  const tail=(n-warmup)%v.concurrency;
  if(valid&&byTotal)$("rounds").value=Math.ceil((n-warmup)/v.concurrency);
  if(valid&&!byTotal)$("total_requests").value=n;
  $("forceHint").hidden=!v.force_max;
  $("total").textContent=fmt(n);
  $("mix").textContent=valid?fmt(warmup)+" 条预热  +  "+fmt(n-warmup)+" 条测量"+(tail&&waves?" · 末轮 "+tail+" 条":""):"总条数须大于预热条数";
  $("shared").textContent="约 "+fmt(Math.round(v.input_tokens*v.ratio))+" tokens";
  $("inputTotal").textContent=fmt(n*v.input_tokens)+" tokens";
  $("limit").textContent=fmt(n*v.max_output_tokens)+" tokens";
  if(v.buckets||staged)estimateDistribution(v);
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
$("preset").onchange=()=>{if($("preset").value)selectTemplate($("preset").value)};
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
$("refreshOptions").onclick=()=>busy(()=>loadOptions());
$("cancelName").onclick=()=>$("naming").close("cancel");
function nameDialog(key){
  if(key&&!$("key").value.trim()){
    $("key").focus();$("authHint").textContent="请先输入 API Key，再保存为属主密钥。";return;
  }
  $("dialogTitle").textContent=key?"保存为属主密钥":"另存为压测模板";
  $("dialogHint").textContent=key?"密钥保存在系统凭据库，仅用于 "+$("endpoint").value+"。同一属主可保存多个不同名称的密钥。":
    "保存模型、词表、负载和工具历史。认证方式单独选择，模板不保存属主或 API Key。";
  $("ownerRow").hidden=!key;
  $("saveOwner").required=key;
  $("saveOwner").value="";
  $("saveNameLabel").textContent=key?"密钥名称（可选）":"模板名称";
  $("saveName").required=!key;
  $("saveName").placeholder=key?"留空使用属主名，例如张三":"输入模板名称";
  $("saveName").value="";
  $("naming").returnValue="";
  $("naming").onclose=()=>{
    if($("naming").returnValue!=="save")return;
    busy(async()=>{
      const owner=$("saveOwner").value.trim();
      const name=$("saveName").value.trim()||(key?owner:"");
      if(key){
        if(!owner)throw Error("请填写密钥属主");
        profiles=await post("key",{name,owner,target:target(),key:$("key").value.trim()});
        owners[name]=owner;
        $("key").value="";authOptions();$("auth").value="@"+name;update();
        note("已保存属主「"+owner+"」的密钥「"+name+"」","ready");
      }else{
        const config=completeConfig();
        delete config.auth;
        const cfg=await post("template",{name,config});
        configs[name]=cfg;saved.push(name);fillPresets(name);update();
        note("模板已保存 · "+name+"。认证方式独立选择。","ready");
      }
    });
  };
  $("naming").showModal();
  $(key?"saveOwner":"saveName").focus();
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
  distributionVersion++;
  if(preview.plan.buckets||preview.plan.stages)renderDistribution(preview);
  else $("shared").textContent=preview.shared+" tokens";
  const limits=preview.sla;
  const slaInfo="客户端 SLA · TTFT "+limits.ttft_ms+" / TPOT "+limits.tpot_ms+" / E2E "+limits.e2e_ms+" / 间隔 P99 "+limits.inter_output_p99_ms+" ms"+
    (limits.min_decode_tps!=null?" · 解码 ≥ "+limits.min_decode_tps+" TPS":"")+
    (limits.ttft_p90_ms!=null?" · TTFT P90 ≤ "+limits.ttft_p90_ms+" ms":"")+
    (limits.min_goodput_ratio!=null?" · 达标率 ≥ "+fmt(limits.min_goodput_ratio*100)+"%":"");
  note("校验通过 · 最多 "+preview.budget.max_runs+" 轮 / "+preview.budget.max_requests+" 条 · "+searchSummary(preview.budget)+(preview.budget.max_step?(preview.require_cache?" · 同时要求缓存达标":" · 缓存单列"):"")+"\n"+slaInfo+"\n首档基线 "+preview.total+" 条请求 · "+preview.tools+" 个工具 · "+(preview.grow_tools?preview.history_call_range.join(" – "):preview.history_calls)+" 次历史调用\n"+preview.counting_mode+"\n工具与历史增量 "+preview.context_delta_tokens.join(" – ")+" tokens\n"+preview.model+"\n"+preview.endpoint+"\n"+preview.tokenizer,"ready");
});
$("export").onclick=()=>{
  const url=URL.createObjectURL(new Blob([preview.yaml],{type:"text/yaml"}));
  const a=document.createElement("a");a.download="steady.yaml";a.href=url;a.click();URL.revokeObjectURL(url);
};

const series=[
  ["active","实时在途","条",s=>"峰值 "+s.peak+(s.external?"":" / 上限 "+s.concurrency)],
  ["ttft_ms","平均 TTFT","ms",s=>s.firsts+" 条首输出"],
  ["tpot_ms","平均 TPOT","ms",s=>s.decodes+" 条有效样本"],
  ["output_tps","输出 TPS","tokens/s",s=>s.usage+" 条有效用量"],
  ["completed_qps","完成 QPS","请求/s",s=>s.done+" 条终止"]
];
const samples=[];
const tip=$("sampleTip");
let selection=null;
const clamp=(n,min,max)=>Math.max(min,Math.min(max,n));
const sampleX=i=>samples.length===1?90:180*i/(samples.length-1);

function hideSample(){
  if(!selection)return;
  selection.chart.card.classList.remove("inspecting");
  selection.chart.svg.removeAttribute("aria-describedby");
  selection=null;
  tip.hidden=true;
  for(const chart of charts)chart.cursor.setAttribute("visibility","hidden");
}
function showSample(chart,index,ratio=null){
  if(!samples.length)return;
  if(selection?.chart!==chart)hideSample();
  const row=samples[index];
  selection={chart,row,ratio};
  chart.card.classList.add("inspecting");
  chart.svg.setAttribute("aria-describedby","sampleTip");
  const x=sampleX(index);
  for(const c of charts){
    c.svg.setAttribute("aria-valuenow",index+1);
    c.cursor.setAttribute("visibility","visible");
    c.cursor.setAttribute("transform","translate("+x+",0)");
    const y=c.heights[index];
    c.dot.setAttribute("visibility",y==null?"hidden":"inherit");
    if(y!=null)c.dot.setAttribute("cy",y);
  }
  const value=row[chart.key];
  const digits=chart.key==="completed_qps"?4:2;
  const phase=currentPhase(row);
  $("sampleTime").textContent=row.clock+" · 已用 "+fmt(row.elapsed,1)+" 秒";
  $("sampleValue").textContent=chart.title+"　"+(Number.isFinite(value)?fmt(value,digits)+" "+chart.unit:"暂无有效样本");
  $("sampleDetail").textContent=chart.hint(row)+" · "+phase;
  $("sampleProgress").textContent="完成 "+row.done+(row.total?" / "+row.total:"")+"　失败 "+row.failed+"　在途 "+fmt(row.active);
  tip.hidden=false;
  const rect=chart.svg.getBoundingClientRect();
  const left=rect.left+rect.width*x/180-tip.offsetWidth/2;
  const top=rect.top-tip.offsetHeight-10;
  tip.style.left=clamp(left,8,window.innerWidth-tip.offsetWidth-8)+"px";
  tip.style.top=clamp(top>=8?top:rect.bottom+10,8,window.innerHeight-tip.offsetHeight-8)+"px";
}
function svgNode(tag,attrs){
  const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);
  return node;
}
// Keep the SVG and its handlers mounted while new measurements arrive.
function createChart([key,title,unit,hint]){
  const card=document.createElement("div");card.className="reading";
  const label=document.createElement("small"),value=document.createElement("strong"),detail=document.createElement("small");
  label.textContent=title+(unit==="ms"?" · ms":"");
  const color=key==="active"?"#07877d":"#455ce0";
  const svg=svgNode("svg",{viewBox:"0 0 180 44",preserveAspectRatio:"none",tabindex:0,
    role:"slider","aria-label":title+"采样点","aria-valuemin":1});
  const line=svgNode("path",{fill:"none",stroke:color,"stroke-width":2.5,"stroke-linecap":"round","stroke-linejoin":"round"});
  const cursor=svgNode("g",{visibility:"hidden"});
  const dot=svgNode("circle",{cx:0,r:4,fill:color,stroke:"white","stroke-width":1.5});
  cursor.append(svgNode("line",{x1:0,y1:0,x2:0,y2:44,stroke:color,"stroke-opacity":.55,"stroke-dasharray":"3 2"}),dot);
  svg.append(line,cursor);card.append(label,value,detail,svg);$("readings").append(card);
  const chart={key,title,unit,hint,card,value,detail,svg,line,cursor,dot,heights:[]};
  function point(e){
    const rect=svg.getBoundingClientRect();
    const ratio=clamp((e.clientX-rect.left)/rect.width,0,1);
    showSample(chart,Math.round(ratio*(samples.length-1)),ratio);
  }
  svg.onpointerenter=svg.onpointermove=svg.onpointerdown=point;
  svg.onpointerleave=e=>{if(e.pointerType!=="touch"&&selection?.chart===chart)hideSample()};
  svg.onpointercancel=svg.onblur=()=>{if(selection?.chart===chart)hideSample()};
  svg.onfocus=()=>{if(selection?.chart!==chart)showSample(chart,samples.length-1)};
  svg.onkeydown=e=>{
    if(e.key==="Escape"){hideSample();return}
    const last=samples.length-1;
    const i=selection?.chart===chart?samples.indexOf(selection.row):last;
    const next={ArrowLeft:i-1,ArrowRight:i+1,Home:0,End:last}[e.key];
    if(next==null)return;
    e.preventDefault();showSample(chart,clamp(next,0,last));
  };
  return chart;
}
const charts=series.map(createChart);
document.addEventListener("pointerdown",e=>{if(!e.target.closest(".reading svg"))hideSample()});
window.addEventListener("scroll",hideSample,{passive:true});
window.addEventListener("resize",hideSample);

function updateCharts(s){
  if(samples.length&&(samples[0].job_id!==s.job_id||samples[0].trial!==s.trial)){
    hideSample();samples.length=0;
  }
  samples.push({...s,clock:new Date().toLocaleTimeString("zh-CN",{hour12:false})});
  if(samples.length>60)samples.shift();
  for(const chart of charts){
    const {key,svg}=chart;
    chart.value.textContent=fmt(s[key]);
    chart.detail.textContent=chart.hint(s);
    const vals=samples.map(row=>row[key]);
    const max=Math.max(0,...vals.filter(Number.isFinite))||1;
    chart.heights=vals.map(v=>Number.isFinite(v)?41-38*v/max:null);
    // A gap denotes missing evidence. Draw even a single isolated sample.
    const path=chart.heights.map((y,i)=>y==null?"":(chart.heights[i-1]==null?"M":"L")+sampleX(i)+" "+y+"h0").join(" ");
    chart.line.setAttribute("d",path);
    svg.setAttribute("aria-valuemax",samples.length);
  }
  if(selection){
    const {chart,row,ratio}=selection;
    // Hover tracks the pointer. Keyboard navigation retains the chosen timestamp.
    showSample(chart,ratio==null?Math.max(0,samples.indexOf(row)):Math.round(ratio*(samples.length-1)),ratio);
  }
  if(!selection)for(const c of charts)c.svg.setAttribute("aria-valuenow",samples.length);
}
let stopPending=null, currentJob=null, liveState=null, editing=null;
$("adjustRun").onclick=()=>{
  const s=liveState;
  if(!s?.adjustable||s.stopping||s.job_id!==currentJob)return;
  editing={job_id:s.job_id,trial:s.trial,revision:s.revision};
  $("tuningTarget").textContent="任务 "+s.job_id.slice(0,8)+" · 第 "+s.trial+" 轮 · 可调并发 "+s.min_target+"–"+s.max_target;
  $("tuningSearch").textContent=s.budget?.max_step?"本轮不参与最大并发判定。将在原请求预算内从新目标重新搜索，预算不足时保留已有结果。":s.budget?.max_runs>1?"手动调整后本轮结束即停止旧版分档或缓存校准。":"";
  $("tuningError").textContent="";
  const input=$("live_concurrency");
  input.value=s.concurrency;input.min=s.min_target;input.max=s.max_target;
  input.disabled=s.started>=s.total||s.min_target===s.max_target;
  for(const k of slaKeys)$("live_"+k).value=s.sla[k]==null?"":s.sla[k]*(k==="min_goodput_ratio"?100:1);
  $("tuning").showModal();
};
$("cancelTune").onclick=()=>$("tuning").close();
$("tuneForm").onsubmit=async e=>{
  e.preventDefault();
  if(!editing||$("applyTune").disabled)return;
  const sla={};
  for(const k of slaKeys){
    const field=$("live_"+k);
    sla[k]=field.value===""?null:field.valueAsNumber/(k==="min_goodput_ratio"?100:1);
  }
  const body={...editing,sla,concurrency:$("live_concurrency").valueAsNumber};
  $("applyTune").disabled=true;
  try{
    const ack=await post("adjust",body);
    $("tuning").close();
    $("adjustStatus").textContent="已应用 · 第 "+ack.trial+" 轮 · 目标并发 "+ack.concurrency;
  }catch(err){$("tuningError").textContent=err.message}
  finally{$("applyTune").disabled=false}
};
$("stopRun").onclick=async()=>{
  const job=currentJob;
  if(!running||!job||stopPending===job||$("stopRun").disabled)return;
  if(!confirm("提前终止任务 "+job.slice(0,8)+"？将停止发送新请求，取消在途请求，并只用已完成的请求生成报告。已发出的请求仍可能产生费用。"))return;
  stopPending=job;
  $("stopRun").disabled=true;
  $("livePhase").textContent="正在终止";
  try{await post("stop",{job_id:job})}
  catch(e){
    if(currentJob===job&&running){
      stopPending=null;
      $("stopRun").disabled=false;
      $("livePhase").textContent="未确认终止";
      $("liveHint").textContent=e.message+"，请检查任务状态后重试。";
    }
  }
};
$("prepareNext").onclick=()=>busy(async()=>{
  if(!configs.silicon)await loadOptions(true);
  composing=true;$("setup").hidden=false;$("run").textContent="加入队列";
  $("setup").scrollIntoView({block:"start"});
});
function jobs(s){
  $("jobs").hidden=!!s.external;
  $("prepareNext").hidden=!running;
  $("queueTitle").textContent="等待队列 · "+(s.queue||[]).length+" / 8"+(s.pid?"　当前进程 "+s.pid:"");
  const rows=[];
  for(const q of s.queue||[]){
    const row=document.createElement("div"),cancel=document.createElement("button");
    row.className="line";row.textContent=q.model+" · "+q.job_id.slice(0,8)+" · 最多 "+q.max_requests+" 条";
    cancel.textContent="取消排队";
    cancel.onclick=async()=>{try{await post("cancel",{job_id:q.job_id});cancel.disabled=true}catch(e){$("liveHint").textContent=e.message}};
    row.append(cancel);rows.push(row);
  }
  $("queue").replaceChildren(...rows);
  $("recent").replaceChildren(...(s.recent||[]).filter(j=>j.job_id!==s.job_id).map(j=>{
    const item=document.createElement(j.index!=null?"a":"span");
    item.className="line";item.textContent=j.model+" · "+j.job_id.slice(0,8)+(j.index!=null?" · 查看报告 →":" · 执行中断");
    if(j.index!=null)item.href="/#"+j.index;
    return item;
  }));
  const checks=s.client_checks;
  const outcome={pass:"达标",fail:"未达标",unknown:"证据不足"};
  $("clientStatus").textContent=checks?
    "客户端 SLA"+(s.client_sla?" · "+outcome[s.client_sla]:" · 测量中")+
    "　单请求通过 "+checks.passed+" / "+checks.measured+"　未达标 "+checks.failed+
    "　未知 "+checks.unknown+"　（不含预热）"+(s.cache?"　缓存 "+outcome[s.cache]:""):"";
  const labels={ttft_ms:"TTFT",tpot_ms:"TPOT",e2e_ms:"E2E",inter_output_p99_ms:"输出间隔 P99",ttft_p90_ms:"TTFT P90",min_decode_tps:"解码 TPS",min_goodput_ratio:"联合达标率"};
  const info=(s.trials||[]).map(t=>{
    const breaches=Object.entries(t.violations||{}).map(([k,v])=>labels[k]+" "+(k==="min_goodput_ratio"?fmt(v*100)+"%":fmt(v)+(k.endsWith("_ms")?" ms":"")));
    const state=t.underfilled?"客户端峰值仅 "+fmt(t.peak_in_flight)+"，未达到目标并发":!t.valid?"无效":breaches.length?"SLA 超限 · "+breaches.join("、"):"客户端 SLA "+outcome[t.client_sla||t.decision];
    return (t.adjusted?"手动调整":t.confirmation?"复测":"测试")+" · "+t.concurrency+(t.adjusted&&t.final_concurrency!==t.concurrency?" → "+t.final_concurrency:"")+" 并发 · "+state+(t.cache?" · 缓存 "+outcome[t.cache]:"")+" · 有效 QPS "+fmt(t.goodput_qps)+" · 输出 TPS "+fmt(t.output_tps)+(t.prefix_offset?" · 前缀调整 "+fmt(t.prefix_offset*100)+" pp":"");
  });
  const c=s.capacity,b=s.best;
  const messages={underfilled:"客户端在途峰值未达到目标并发，无法确认最大并发",budget:"已到本次请求预算上限，尚未确认最大并发",inconclusive:"证据不足，未确认最大并发",unconfirmed:"复测未通过，未确认最大并发",stopped:"搜索已终止",no_pass:"搜索范围内没有达标并发"};
  let summary=messages[c?.status]||"";
  if(b){
    const title=c?.status==="boundary"?"最大达标并发":c?.status==="ceiling"?"已到搜索上限 · 最高已验证并发":"复测通过 · 并发";
    summary=title+" "+b.concurrency+(c?.lowest_fail?"（"+c.lowest_fail+" 并发超限）":"")+
      (b.confirmed_peak!=null?" · 客户端峰值在途 "+fmt(b.confirmed_peak):"")+" · 复测成功 QPS "+fmt(b.confirmed_successful_qps)+" · 输出 TPS "+fmt(b.confirmed_output_tps)+" · 有效 QPS "+fmt(b.confirmed_qps)+(b.stable?"":" · 稳定性证据不足");
  }else if(s.state==="running"&&s.budget?.max_step)summary=searchSummary(s.budget);
  $("capacity").textContent=summary;
  if(s.blocked)info.push("会话阻断 "+s.blocked+" 条，未发出");
  $("trials").textContent=info.join("\n");
}
function display(s){
  running=s.state==="running";
  currentJob=running&&!s.external?s.job_id:null;
  liveState=s;
  $("adjustRun").hidden=!currentJob||!s.adjustable||s.stopping;
  $("adjustStatus").textContent=s.revision?"本轮已调整 "+s.revision+" 次 · 当前目标并发 "+s.concurrency+" · TTFT ≤ "+s.sla.ttft_ms+" ms · TPOT ≤ "+s.sla.tpot_ms+" ms":"";
  $("stopRun").hidden=!currentJob||(s.done===s.total&&!(s.budget?.max_runs>1));
  $("stopRun").disabled=!!s.stopping||stopPending===currentJob;
  $("live").hidden=false;
  jobs(s);
  if(running&&!composing)$("setup").hidden=true;
  $("run").textContent=running?"加入队列":"开始压测";
  $("liveTitle").textContent=running?"压测进行中":s.state==="failed"?"执行中断":"压测完成";
  const sizes=s.distribution?(s.distribution[0].stage?"渐进输入":"长短混合")+" · 输入 → 输出上限 "+s.distribution.map(b=>(b.stage?b.stage+"% 阶段 ":"")+fmt(b.input_tokens)+" → "+fmt(b.max_output_tokens)+" ("+fmt(b.weight*100)+"%)").join(" / "):"输入 "+fmt(s.input_tokens)+" · 输出上限 "+fmt(s.max_output_tokens);
  $("liveModel").textContent=s.external?"只读跟踪 · "+s.job_id:s.model+" · 任务 "+s.job_id.slice(0,8)+" · "+sizes+(s.force_max?" · 强制输出":" · 允许提前结束");
  if(!s.external)$("liveModel").textContent+=" · "+scheduleText(s)+(s.budget?.max_runs>1?" · 第 "+s.trial+" 轮 · 并发 "+s.concurrency:"");
  $("livePhase").textContent=running?currentPhase(s):({pass:"达标",fail:"未达标",unknown:"证据不足"}[s.decision]||"");
  if(running&&stopPending===s.job_id&&!s.stopping)$("livePhase").textContent="正在终止";
  if(s.external){
    $("liveTitle").textContent=running?"跟踪已有压测":"已生成回执";
    $("livePhase").textContent=running?currentPhase(s):"请打开报告核验";
  }
  $("liveCount").textContent=(s.external?"":"已发出 "+s.started+" / "+s.total+"　")+"已完成 "+s.done+(s.total?" / "+s.total:"")+"　成功 "+(s.done-s.failed)+"　失败 "+s.failed;
  $("track").hidden=!s.total;
  if(s.total)$("fill").style.width=100*s.done/s.total+"%";
  $("elapsed").textContent="已用 "+fmt(s.elapsed,1)+" 秒";
  $("reportLink").hidden=s.state!=="finished";
  $("reportLink").textContent=s.early_stop?"查看部分报告 →":s.external?"查看报告 →":"查看完整报告 →";
  if(s.state==="finished")$("reportLink").href="/#"+s.index;
  updateCharts(s);
  $("liveHint").textContent=s.message||"每秒更新 · 曲线保留最近 60 次采样。含预热，TPS 按已成功完成请求的输出用量累计计算。— 表示尚无有效样本。";
  if(s.early_stop&&s.state!=="failed"){
    $("liveCount").textContent+="　已取消 "+s.early_stop.cancelled+"　未发出 "+s.early_stop.not_started;
    if(!running){
      $("liveTitle").textContent="压测已提前终止";
      $("livePhase").textContent="部分报告已核验";
    }
    $("liveHint").textContent=s.done?"仅统计已完成请求，含预热。取消的请求不计入失败，未完成整个计划。":"尚无已完成请求。报告仅记录终止情况，无法判定性能。";
  }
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
    hideSample();running=false;$("live").hidden=true;
  }else display(state);
  if(running){setTimeout(monitor,state.catching_up?50:1000);return}
  $("setup").hidden=false;
  if(!configs.silicon)await busy(()=>loadOptions(true));
  if(state.message&&state.state==="idle")note(state.message,"error");
  if(state.state!=="idle"&&configs.silicon)note("执行已结束，重新校验后可再次运行。");
}
$("run").onclick=()=>busy(async()=>{
  if($("auth").value==="prompt"&&!$("key").value.trim())throw Error("请填写 API Key 或选择认证方式");
  const queued=running;
  if(!confirm(scheduleText(preview.plan)+" · "+searchSummary(preview.budget)+" · 向 "+preview.endpoint+" 最多发送 "+preview.budget.max_requests+" 条 "+preview.model+" 请求，可能产生费用。"+(queued?"确认排队并自动执行？":"确认启动？")))return;
  const payload={ticket:preview.ticket,key:$("key").value.trim(),queue:queued};
  preview=null;$("key").value="";
  try{await post("execute",payload)}
  catch(error){
    if(queued)throw error;
    await monitor();
    if(!running)throw error;
    return;
  }
  composing=false;$("setup").hidden=true;window.scrollTo(0,0);
  if(queued&&running)return;
  running=true;await monitor();
});
$("form").oninput=update;
monitor();
