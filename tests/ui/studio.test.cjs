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
      children: [], attributes: {}, style: {}, classList: {add() {}, remove() {}},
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
