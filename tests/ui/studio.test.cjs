// Run with node --test tests/ui/studio.test.cjs. No browser or inference API required.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

function dashboard() {
  const nodes = new Map();
  function element() {
    return {
      children: [], attributes: {}, style: {}, value: "",
      replaceChildren(...items){this.children=items},
      add(item){this.append(item)},
      get valueAsNumber(){return Number(this.value)},
      querySelectorAll(){return []},
      showModal(){},
      focus(){},
      scrollIntoView(){},
      classList: {add() {}, remove() {}},
      append(...items) { this.children.push(...items); },
      setAttribute(k, v) { this.attributes[k] = String(v); },
      removeAttribute(k) { delete this.attributes[k]; },
      getBoundingClientRect: () => ({ left: 20, width: 180, top: 200, bottom: 244 }),
      offsetWidth: 200, offsetHeight: 110,
    };
  }
  function get(id) {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  }
  const ctx = vm.createContext({
    Option: class {constructor(text,value){this.text=text;this.value=value}},
    window: { innerWidth: 400, innerHeight: 500, addEventListener() {} },
    document: { getElementById: get, createElement: element, createElementNS: element, addEventListener() {} },
    fetch: () => new Promise(() => {}), // Keep the normal status poll pending.
  });
  vm.runInContext(readFileSync(join(__dirname, "../../src/coco_benchmark/ui/studio.js"), "utf8"), ctx);
  const push = (i, extra) => ctx.updateCharts({
    job_id: "A", state: "running", total: 100, done: i, failed: 0, elapsed: i,
    active: 2, peak: 3, concurrency: 4, firsts: i, ttft_ms: i * 10, ...extra,
  });
  return { ctx, get, push, phase: ctx.currentPhase, charts: get("readings").children.map(card => card.children.at(-1)) };
}

test("hover uses the closest historical reading, including its own sample count", () => {
  const { get, push, charts } = dashboard();
  push(1); push(2); push(3);
  const ttft = charts[1];
  ttft.onpointerenter({clientX: 107});
  assert.match(get("sampleValue").textContent, /20 ms/);
  assert.match(get("sampleDetail").textContent, /2 条首输出/);
  assert.match(get("sampleProgress").textContent, /完成 2 \/ 100/);
  assert.equal(charts.length, 5);
  for (const svg of charts) assert.equal(svg.children[1].attributes.transform, "translate(90,0)");
  push(4); push(5);
  assert.equal(get("sampleTip").hidden, false);
  assert.match(get("sampleValue").textContent, /30 ms/);
  ttft.onpointerleave({pointerType: "mouse"});
  assert.equal(get("sampleTip").hidden, true);
  for (const svg of charts) assert.equal(svg.children[1].attributes.visibility, "hidden");
});

test("single sample, gaps, rolling window, keyboard navigation and task reset", () => {
  const { get, push, charts } = dashboard();
  const ttft = charts[1], press = key => ttft.onkeydown({key, preventDefault() {}});
  push(1);
  ttft.onfocus();
  assert.match(get("sampleValue").textContent, /10 ms/);
  push(2, {ttft_ms: null}); push(3);
  press("ArrowRight");
  assert.match(get("sampleValue").textContent, /暂无有效样本/);
  assert.equal(ttft.children[1].children[1].attributes.visibility, "hidden");
  assert.equal(ttft.children[0].attributes.d.match(/M/g).length, 2);
  for (let i = 4; i <= 65; i++) push(i);
  assert.equal(ttft.attributes["aria-valuemax"], "60");
  press("Home");
  assert.match(get("sampleValue").textContent, /60 ms/);
  press("End"); press("ArrowLeft"); push(66);
  assert.match(get("sampleValue").textContent, /640 ms/);
  press("Escape");
  assert.equal(get("sampleTip").hidden, true);
  ttft.onpointerdown({clientX: 200});
  push(1, {job_id: "B"});
  assert.equal(get("sampleTip").hidden, true);
  assert.equal(ttft.attributes["aria-valuemax"], "1");
});


test("continuous mode reports overlapping warmups, then drain without a wave barrier", () => {
  const {phase} = dashboard();
  const current = {state: "running", schedule: "continuous", concurrency: 10, started: 18,
    done: 8, warmup_done: 8, total: 40, wave: 1, rounds: 3};
  assert.equal(phase(current), "测量中 · 预热完成 8 / 10");
  assert.equal(phase({...current, warmup_done: 10}), "测量中");
  assert.match(phase({...current, started: 40}), /全部已发出/);
  assert.equal(phase({...current, schedule: "waves"}), "测量第 1 / 3 轮");
});

test("stop requires confirmation, sends the current job once and opens the partial report", async () => {
  const {ctx, get} = dashboard();
  const job = {job_id:"current", state:"running", schedule:"continuous", total:8, started:5,
    done:3, failed:0, active:2, firsts:5, concurrency:2, warmup_done:2, elapsed:12};
  const stop = get("stopRun");
  ctx.display({...job, external:true});
  assert.equal(stop.hidden, true);
  ctx.display(job);
  assert.equal(stop.hidden, false);
  let calls=0;
  ctx.fetch=async (url, config)=>{
    calls++;
    assert.equal(url,"/stop");
    assert.deepEqual(JSON.parse(config.body), {job_id:"current"});
    return {ok:true, json:async()=>({stopping:true})};
  };
  ctx.confirm=()=>false;
  await stop.onclick();
  assert.equal(calls,0);
  ctx.confirm=()=>true;
  await stop.onclick();
  ctx.display(job);
  await stop.onclick();
  assert.equal(calls,1);
  ctx.display({...job, stopping:true});
  assert.equal(stop.disabled,true);
  assert.match(get("livePhase").textContent,/正在终止/);
  ctx.display({...job, state:"finished", index:2, active:0, early_stop:{cancelled:2,not_started:3}});
  assert.equal(stop.hidden,true);
  assert.match(get("liveCount").textContent,/已取消 2.*未发出 3/);
  assert.match(get("reportLink").textContent,/部分报告/);
  assert.equal(get("reportLink").href,"/#2");
  ctx.display({...job, job_id:"new"});
  assert.equal(stop.disabled,false);
});

function savedOptions(){
  const builtin={endpoint:"https://one.invalid/v1",model:"default",auth:{prompt:true},
    tokenizer:{simple:true},load:{concurrency:2,rounds:3,input_tokens:512,max_output_tokens:32,ratio:.75,tolerance:.02}};
  const custom={...builtin,endpoint:"https://one.invalid",model:"custom",auth:{profile:"old"},
    tokenizer:{alias:"v4"},load:{...builtin.load,concurrency:10,total_requests:40,force_max:true}};
  const target="https://one.invalid/v1/chat/completions",other="https://two.invalid/v1/chat/completions";
  return {presets:{silicon:builtin,custom,different:{...custom,api_url:other}},
    saved:["custom","different"],profiles:{qa:target,dev:target,old:other},
    owners:{qa:"张三",dev:"李四",old:"张三"},aliases:{v4:"org/model"}};
}

test("switching owner, tokenizer and workload are independent within an endpoint",async()=>{
  const {ctx,get}=dashboard();
  const options=savedOptions();
  ctx.fetch=async()=>({ok:true,json:async()=>options});
  await ctx.loadOptions(true);
  const auth=get("auth");
  assert.equal(get("preset").children[0].label,"我的模板");
  assert.equal(auth.children[2].label,"属主 · 张三");
  assert.deepEqual(auth.children[2].children.map(o=>o.value),["@qa","@old"]);
  assert.equal(auth.children[2].children[1].disabled,true);
  auth.value="@qa";
  ctx.update({target:{id:"auth"}});
  ctx.selectTemplate("custom");
  assert.equal(auth.value,"@qa");
  assert.equal(get("source").value,"@v4");
  assert.equal(ctx.config().load.total_requests,40);
  assert.equal(ctx.config().load.force_max,true);
  const before=ctx.config();
  auth.value="@dev";
  ctx.update({target:{id:"auth"}});
  assert.deepEqual({...ctx.config(),auth:null},{...before,auth:null});
  assert.equal(ctx.config().auth.profile,"dev");
  get("source").value="simple";
  ctx.update({target:{id:"source"}});
  assert.equal(auth.value,"@dev");
  get("model").value="edited";
  await ctx.loadOptions();
  assert.equal(auth.value,"@dev");
  assert.equal(get("model").value,"edited");
  ctx.selectTemplate("different");
  assert.equal(auth.value,"prompt");
  assert.equal(auth.children[2].children[0].disabled,true);
  assert.equal(auth.children[2].children[1].disabled,false);
});

test("saving a credential records its owner and saving a plan excludes credentials",async()=>{
  const {ctx,get}=dashboard(), options=savedOptions(), requests=[];
  ctx.fetch=async(url,body)=>{
    if(url==="/options")return {ok:true,json:async()=>options};
    const payload=JSON.parse(body.body);
    requests.push([url,payload]);
    return {ok:true,json:async()=>url==="/key"?{...options.profiles,fresh:options.profiles.qa}:payload.config};
  };
  await ctx.loadOptions(true);
  ctx.selectTemplate("custom");
  get("key").value="temp";
  async function save(key,name){
    ctx.nameDialog(key);
    if(key)get("saveOwner").value="测试组";
    get("saveName").value=name;
    get("naming").returnValue="save";
    get("naming").onclose();
    await new Promise(resolve=>setImmediate(resolve));
  }
  await save(true,"fresh");
  assert.equal(requests[0][0],"/key");
  assert.equal(requests[0][1].owner,"测试组");
  assert.equal(requests[0][1].target.endpoint,"https://one.invalid");
  assert.equal(requests[0][1].tokenizer,undefined);
  assert.equal(get("auth").value,"@fresh");
  assert.equal(get("key").value,"");
  assert.equal(get("source").value,"@v4");
  await save(false,"reusable");
  assert.equal(requests[1][0],"/template");
  assert.equal(requests[1][1].config.auth,undefined);
  assert.equal(requests[1][1].key,undefined);
  assert.equal(get("auth").value,"@fresh");
  assert.equal(get("preset").value,"reusable");
});

test("mixed template, uniform output and dynamic buckets retain the chosen owner",async()=>{
  const {ctx,get}=dashboard(), options=savedOptions();
  const buckets=[{input_tokens:512,weight:.7,max_output_tokens:128},
    {input_tokens:2048,weight:.3,max_output_tokens:32}];
  options.presets.mixed={...options.presets.silicon,
    load:{buckets,concurrency:1,rounds:10,ratio:.75,tolerance:.02}};
  let scheduled,request;
  ctx.setTimeout=callback=>{scheduled=callback;return 1};
  ctx.clearTimeout=()=>{};
  ctx.fetch=async(url,init)=>{
    if(url==="/options")return {ok:true,json:async()=>options};
    assert.equal(url,"/distribution");
    request=JSON.parse(init.body);
    return {ok:true,json:async()=>({input_total:12288,output_limit:1152,
      distribution:buckets.map((b,i)=>({...b,shared:b.input_tokens*.75,warmup:1,measured:i?3:7}))})};
  };
  await ctx.loadOptions(true);
  get("auth").value="@qa";
  ctx.selectTemplate("mixed");
  assert.equal(get("total_requests").value,12);
  assert.equal(get("capField").hidden,true);
  assert.match(get("mix").textContent,/2 条预热.*10 条测量/);
  await scheduled();
  assert.deepEqual(request.buckets,buckets);
  assert.equal(request.auth,undefined);
  assert.equal(request.input_tokens,undefined);
  assert.equal(request.max_output_tokens,undefined);
  assert.match(get("bucketSummary").children[1].children[0].textContent,/3 条测量/);
  get("outputMode").value="uniform";
  get("max_output_tokens").value=64;
  get("schedule").value="poisson";
  ctx.update();
  const load=ctx.config().load;
  assert.equal(load.max_output_tokens,64);
  assert.equal(load.buckets[1].max_output_tokens,undefined);
  assert.equal(load.buckets[0].weight,.7);
  assert.equal(get("capField").hidden,false);
  get("addBucket").onclick();
  assert.equal(ctx.config().load.buckets.length,3);
  get("bucketRows").children[2].children.at(-1).onclick();
  assert.equal(ctx.config().load.buckets.length,2);
  get("lengthMode").value="fixed";
  ctx.update();
  assert.equal(ctx.config().load.buckets,undefined);
  assert.equal(get("bucketEditor").hidden,true);
  assert.equal(get("auth").value,"@qa");
  get("lengthMode").value="mixed";
  get("outputMode").value="per";
  ctx.update();
  assert.deepEqual(JSON.parse(JSON.stringify(ctx.config().load.buckets)),buckets);
});

test("compose custom texts, staged tool history, mixed lengths and timed arrivals independently",async()=>{
  const {ctx,get}=dashboard(), options=savedOptions();
  ctx.setTimeout=()=>1;ctx.clearTimeout=()=>{};
  ctx.fetch=async()=>({ok:true,json:async()=>options});
  await ctx.loadOptions(true);
  get("auth").value="@dev";
  get("source").value="@v4";
  get("lengthMode").value="mixed";
  get("growth").value="steps";
  get("toolMode").value="auto";
  get("growTools").value="grow";
  get("textMode").value="custom";
  get("texts").value="A\nB\n\nC";
  get("total_requests").value=26;
  get("schedule").value="poisson";
  get("rps").value=4;
  ctx.update();
  assert.match(get("mix").textContent,/6 条预热.*20 条测量/);
  const composed=JSON.parse(JSON.stringify(ctx.completeConfig()));
  assert.deepEqual(composed.context,{auto:true,grow:true});
  assert.deepEqual(composed.texts,["A","B","C"]);
  assert.equal(composed.tokenizer.alias,"v4");
  assert.equal(composed.auth.profile,"dev");
  assert.equal(composed.load.schedule,"poisson");
  assert.deepEqual(composed.load.stages,[50,75,100]);
  assert.equal(composed.load.buckets.length,2);
  ctx.apply(composed);
  assert.deepEqual(JSON.parse(JSON.stringify(ctx.completeConfig())),composed);
  get("matchRows").onclick();
  assert.equal(get("total_requests").value,9);
  get("toolMode").value="json";
  get("context").value='{"tools":[{"name":"lookup"}]}';
  get("growTools").value="fixed";
  ctx.update();
  assert.equal(ctx.completeConfig().context.tools[0].name,"lookup");
  get("toolMode").value="none";
  ctx.update();
  assert.equal(ctx.completeConfig().context,undefined);
  assert.equal(get("growField").hidden,true);
  assert.equal(get("auth").value,"@dev");
  assert.equal(ctx.completeConfig().load.requests_per_second,4);
  get("growth").value="off";
  ctx.update();
  assert.equal(ctx.completeConfig().load.stages,undefined);
  assert.match(get("mix").textContent,/2 条预热.*7 条测量/);
});

test("SLA, sessions and search survive edits while old server settings are removed",async()=>{
  const {ctx,get}=dashboard(), options=savedOptions();
  ctx.fetch=async()=>({ok:true,json:async()=>options});
  await ctx.loadOptions(true);
  const raw=options.presets.silicon;
  ctx.apply({...raw,load:{...raw.load,session_turns:3,think_ms:120,session_limit:4096},
    sla:{ttft_ms:1200,min_goodput_ratio:0.95},search:[1,2,4],cache_retries:2,
    metrics:{endpoint:"http://demo.invalid/metrics",model:"A",interval:2}});
  assert.equal(get("min_goodput_ratio").value,95);
  const saved=JSON.parse(JSON.stringify(ctx.completeConfig()));
  assert.deepEqual(saved.sla,{ttft_ms:1200,min_goodput_ratio:0.95});
  assert.deepEqual(saved.search,[1,2,4]);
  assert.equal(saved.cache_retries,2);
  assert.equal(saved.load.session_turns,3);
  assert.equal(saved.load.think_ms,120);
  assert.equal(saved.load.rounds,3);
  assert.equal(saved.metrics,undefined);
  ctx.apply(raw);
  const plain=ctx.completeConfig();
  assert.equal(plain.sla,undefined);
  assert.equal(plain.search,undefined);
  assert.equal(plain.metrics,undefined);
  assert.equal(plain.load.session_turns,1);
});

test("queued work cancels by id and client SLA counts are separate",async()=>{
  const {ctx,get}=dashboard();
  const calls=[];
  ctx.fetch=async(url,req)=>{calls.push([url,JSON.parse(req.body)]);return {ok:true,json:async()=>({})}};
  ctx.jobs({queue:[{job_id:"second",model:"A",max_requests:42}],client_checks:{passed:3,failed:1,unknown:1,measured:5}});
  assert.match(get("clientStatus").textContent,/单请求通过 3 \/ 5.*未达标 1.*未知 1/);
  assert.match(get("queueTitle").textContent,/1 \/ 8/);
  await get("queue").children[0].children[0].onclick();
  assert.deepEqual(calls,[["/cancel",{job_id:"second"}]]);
});

test("adaptive settings reuse starting concurrency and show the adjacent SLA boundary",async()=>{
  const {ctx,get}=dashboard(),options=savedOptions();
  ctx.fetch=async()=>({ok:true,json:async()=>options});
  await ctx.loadOptions(true);
  const raw=options.presets.silicon;
  ctx.apply({...raw,load:{...raw.load,concurrency:16,total_requests:100},sla:{tpot_ms:20},search:{max_step:16,max_concurrency:64}});
  const saved=JSON.parse(JSON.stringify(ctx.completeConfig()));
  assert.deepEqual(saved.search,{max_step:16,max_concurrency:64});
  assert.equal(saved.load.concurrency,16);
  ctx.apply({...raw,load:{...raw.load,concurrency:256,total_requests:1024},search:{max_step:256,require_cache:true}});
  const large=JSON.parse(JSON.stringify(ctx.completeConfig()));
  assert.deepEqual(large.search,{max_step:256,require_cache:true});
  assert.equal(large.load.concurrency,256);
  assert.equal(get("concurrencyLabel").textContent,"起始并发");
  assert.equal(get("legacySearch").hidden,true);
  assert.match(ctx.searchSummary({start:16,max_step:16,min_concurrency:1,max_concurrency:64}),/起始并发 16 · 最大步进 16/);
  ctx.jobs({capacity:{status:"boundary",lowest_fail:32},best:{concurrency:31,confirmed_qps:21,confirmed_output_tps:234,confirmed_successful_qps:22,stable:true},
    trials:[{concurrency:32,valid:true,decision:"fail",violations:{tpot_ms:21}}]});
  assert.match(get("trials").textContent,/TPOT 21 ms/);
  assert.match(get("capacity").textContent,/最大达标并发 31（32 并发超限）.*输出 TPS 234/);
  ctx.apply(raw);
  assert.equal(ctx.completeConfig().search,undefined);
});

test("live adjustment keeps edit-time job, trial and revision while monitoring continues",async()=>{
  const {ctx,get}=dashboard(),calls=[];
  get("tuning").close=()=>{};
  const row={job_id:"first",state:"running",model:"test",trial:2,revision:1,adjustable:true,concurrency:16,min_target:1,max_target:64,
    started:16,total:100,done:0,failed:0,elapsed:1,active:16,peak:16,schedule:"continuous",sla:{tpot_ms:20,min_goodput_ratio:.9}};
  ctx.display(row);
  get("adjustRun").onclick();
  assert.equal(get("live_min_goodput_ratio").value,90);
  get("live_concurrency").value="31";
  get("live_tpot_ms").value="19";
  ctx.display({...row,trial:3});
  ctx.fetch=async(url,request)=>{calls.push([url,JSON.parse(request.body)]);return {ok:true,json:async()=>({error:"轮次已变化"})}};
  await get("tuneForm").onsubmit({preventDefault(){}});
  assert.equal(calls[0][0],"/adjust");
  const body=calls[0][1];
  assert.equal(body.trial,2);
  assert.equal(body.revision,1);
  assert.equal(body.concurrency,31);
  assert.equal(body.sla.tpot_ms,19);
  assert.equal(body.sla.min_goodput_ratio,.9);
  assert.equal(get("tuningError").textContent,"轮次已变化");
});
