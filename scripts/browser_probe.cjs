// Local development page probe. No credentials or reference answers in this process.
"use strict";
const fs = require("node:fs");
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

const [folder, ...flags] = process.argv.slice(2);
const port = Number((flags.find(f => f.startsWith("--port=")) || "--port=8501").slice(7));
assert(Number.isInteger(port) && port > 1023 && port < 65536);
const url = "http://127.0.0.1:" + port;
const deepseek = flags.includes("--deepseek");
const mode = deepseek ? "在线模型" : "本地规则";
const get = p => JSON.parse(fs.readFileSync(p,"utf8"));
const cases = get("experiments/v04/questions.json");
const tasks = [1, 5, 6, 7, 20, 12];
const report = {
  node: process.version, playwright: require("playwright/package.json").version,
  viewport: {width:1440, height:1000}, started: new Date().toISOString(),
  mode, tasks, rows: []
};
fs.mkdirSync(folder);
const file = p => path.join(folder,p);
const save = (p,v) => fs.writeFileSync(file(p), JSON.stringify(v,null,2)+"\n", {flag:"wx"});
async function run(browser) {
  report.browser = browser.version();
  const ctx = await browser.newContext({viewport: report.viewport, serviceWorkers:"block", locale:"zh-CN"});
  await ctx.route("**/*", r => new URL(r.request().url()).origin === url ? r.continue() : r.abort());
  const page = await ctx.newPage();
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on("pageerror", err => errors.push(err.name));
  const start = performance.now();
  await page.goto(url);
  const input = page.getByRole("textbox");
  const submit = page.getByRole("button",{name:"开始复盘",exact:true});
  await submit.waitFor();
  await page.locator(".ft-flow").waitFor();
  report.navigation_ms = performance.now()-start;
  if (deepseek) {
    await page.getByText("在线模型", {exact:true}).first().click();
    await page.getByText(/deepseek-flash.*提交/).waitFor();
  }
  await page.locator(".ft-path b",{hasText: mode}).waitFor();
  const capture = async name => {
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({path:file(name+".png"),animations:"disabled"});
  };
  await capture("home");
  if (flags.includes("--layout")) {
    await page.setViewportSize({width:390,height:844});
    await page.waitForFunction(() => document.querySelector(".ft-flow").clientWidth < 390);
    await capture("mobile");
    console.log("Layout only, no submissions");
    return;
  }
  for (const task of tasks) {
    const test = cases[task - 1];
    assert(!test.fixture && !test.timeout_once);
    if (report.rows.length) {
      await page.getByRole("button", {name:"清空当前会话",exact:true}).click();
      await page.locator(".ft-flow").waitFor();
      await page.locator("[data-ft-run]").waitFor({state:"detached"});
    }
    for (const [i, q] of test.turns.entries()) {
      assert.equal(await page.locator(".ft-path b").innerText(),mode);
      await input.fill(q);
      await submit.evaluate(button => {
        window.ftPrevious = document.querySelector("[data-ft-run]")?.dataset.ftRun;
        window.ftStart = undefined;
        button.addEventListener("click", () => {window.ftStart=performance.now()}, {capture:true,once:true});
      });
      await submit.click();
      const observation = await page.waitForFunction(() => {
        const node = document.querySelector("[data-ft-run]");
        const rid = node?.dataset.ftRun;
        const summary = document.querySelector(".st-key-verified [data-testid=stText]");
        const visible = el => el && el.getBoundingClientRect().top >= 0
            && el.getBoundingClientRect().bottom < innerHeight && el.checkVisibility();
        if (!window.ftStart || !rid || rid === window.ftPrevious || !visible(node)) return false;
        const failed = document.querySelector('[data-testid="stMain"] [data-testid="stAlert"]');
        if (!(visible(summary) && summary.innerText) && !visible(failed)) return false;
        return new Promise(resolve => requestAnimationFrame(()=> requestAnimationFrame(() =>
          resolve({rid, ms:performance.now()-window.ftStart, summary:summary?.innerText || null}))));
      },null,{timeout:120000});
      const {rid,ms,summary} = await observation.jsonValue();
      assert.match(rid,/^[0-9a-f]{16}$/);
      const record = get("runs/development/"+rid+".json");
      assert.equal(rid,record.run_id);
      assert.equal(record.source,deepseek ? "llm_remote":"rules");
      assert.equal(record.user_input,q.normalize("NFKC"));
      const a = record.answer;
      const shown = a && a.assessments.length === 1 && a.assessments[0].finding === a.summary
          ? a.assessments[0].event_id+"　"+a.summary : (a?.summary || null);
      assert.equal(summary,shown);
      assert(ms>=record.processing_ms);
      assert.equal(await page.locator("[data-testid=stException]").count(),0);
      if (task===6 || task===20) {
        await page.locator("[data-testid=stVegaLiteChart] canvas, [data-testid=stVegaLiteChart] svg").first().waitFor();
        await capture("task-"+task);
      }
      const row = {case:task,turn:i+1,run_id:rid,visible_ms:ms,processing_ms:record.processing_ms,
                   status:record.status,requests:record.provider_calls.length};
      report.rows.push(row);
      save("turn-"+report.rows.length+".json",row);
      console.log(task,i+1,record.status,ms.toFixed(1));
    }
  }
  assert.deepEqual(errors,[]);
  report.ended = new Date().toISOString();
  save("timings.json",report);
}
(async () => {
  const browser = await chromium.launch({channel:"chrome",headless:true});
  try {await run(browser)} finally {await browser.close()}
})().catch(e=> {console.error(e); process.exitCode=1;});
