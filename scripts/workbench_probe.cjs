// Local UI acceptance. Run only against an isolated, credential-free workbench.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const [folder, port = "8501"] = process.argv.slice(2);
assert(folder && /^\d+$/.test(port) && +port > 1023 && +port < 65536);
const url = "http://127.0.0.1:" + port;
fs.mkdirSync(folder);
async function test(browser) {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 }, locale: "zh-CN", serviceWorkers: "block"
  });
  const errors = [], screenshots = [];
  page.on("pageerror", e => errors.push(e.name));
  page.setDefaultTimeout(9000);
  await page.route("**/*", route =>
    new URL(route.request().url()).origin === url ? route.continue() : route.abort());
  const el = selector => page.locator(selector);
  const exact = text => page.getByText(text, { exact:true }).first();
  const find = text => page.getByText(text, { exact:false }).first();
  async function snap(name) {
    await el("[data-testid=stMain]").evaluate(e=>e.scrollTo(0,0));
    await page.mouse.move(380,1);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    assert.equal(await el('[data-testid="stException"]').count(),0);
    assert(await el("[data-testid=stMain]").evaluate(e=>e.scrollWidth<=e.clientWidth+1));
    await page.screenshot({path:path.join(folder,name+".png"), animations:"disabled"});
    screenshots.push(name);
  }
  const question=page.getByRole("textbox",{name:"复盘问题"});
  async function send(text,expected) {
    await question.fill(text);
    await page.getByRole("button",{name:"开始复盘"}).click();
    await find(expected).waitFor();
    await page.waitForTimeout(250);
  }
  async function select(label,option) {
    const box=el("[data-testid=stSelectbox]").filter({has:page.getByText(label,{exact:true})});
    await box.locator('input').click();
    await page.getByRole("option",{name:option,exact:true}).click();
    await page.waitForTimeout(450);
  }
  try {
    await page.goto(url);
    await el(".ft-welcome").waitFor({timeout:24000});
    await exact("本地规则 · 离线").waitFor();
    await snap("home");
    await exact("使用大模型调度").click();
    await find("未配置可用接口").waitFor();
    await find("uv run --locked --env-file .env streamlit run workbench.py").waitFor();
    await exact("使用大模型调度").click();
    await exact("本地规则 · 离线").waitFor();
    await el(".ft-welcome").waitFor();
    await send("请用全部记录复盘 E7K2。","完整记录倾向底部碰撞");
    const bands=el(".ft-cursor");
    assert.equal(await bands.count(),15);
    await bands.last().hover();
    await el(".ft-indicator:visible").first().waitFor();
    assert.match(await el(".ft-indicator").last().innerText(),/-406/);
    assert(await el(".ft-plot img").evaluate(i=>i.naturalWidth>0));
    await snap("workbench");
    await send("只看 E7K2 前五点是否齐全，不用判断类别。","未进行分类");
    assert.equal(await bands.count(),5);
    assert.equal(await el(".ft-ranks").count(),0);
    assert(!(await el(".ft-plot").innerText()).includes("-406"));
    await select("数据来源","折外模型 · 六例演示");
    await el(".ft-welcome").waitFor();
    await exact("102 条训练").waitFor();
    await send("先给 E6R5 前五点做初筛，等我确认。","初筛证据不足");
    await send("补全刚才那条。","完整记录倾向底部阻挡");
    await find("查看执行记录").click();
    await find("新增 10 点").waitFor();
    const download=page.waitForEvent("download");
    await exact("导出本轮执行记录").click();
    const receipt=JSON.parse(fs.readFileSync(await (await download).path(),"utf8"));
    assert.equal(receipt.data_source,"fold_demo");
    assert.equal(receipt.calls[0].output.fetched_points,10);
    assert(!/window_ref|samples|user_input/.test(JSON.stringify(receipt)));
    await find("查看执行记录").click();
    await select("复盘方式","事件对比");
    await select("事件 A","E4N8");
    await select("事件 B","E5T4");
    assert.match(await question.inputValue(),/E4N8.*E5T4/);
    await send(await question.inputValue(),"证据有分歧");
    assert.equal(await el(".ft-lane").count(),2);
    assert.equal(await bands.count(),30);
    const title=el("[data-testid=stMain] [data-testid=stSelectbox] input");
    assert.match(await title.inputValue(),/本轮.*对比 E4N8 与 E5T4/);
    await page.setViewportSize({width:1440,height:1170});
    await snap("comparison");
    await page.setViewportSize({width:1440,height:1000});
    await el("[data-testid=stMain] [data-testid=stSelectbox] input").click();
    await page.getByRole("option",{name:/前 1 轮/}).click();
    await find("这是只读历史").waitFor();
    assert.match(await title.inputValue(),/前 1 轮.*补全刚才那条/);
    await find("完整记录倾向底部阻挡").waitFor();
    await send("补全刚才那条。","当前无法唯一确定");
    await send("如何判断分级规则？","独立评测已完成");
    await select("数据来源","正式模型 · 本地 CSV");
    const upload=el('input[type=file]');
    await upload.setInputFiles([{name:"bad.csv",mimeType:"text/csv",buffer:Buffer.from("Fx\n1")}]);
    await find("数据或模型校验失败").waitFor();
    await exact("清空会话").click();
    await find("请从侧栏选择").waitFor();
    const buffer=fs.readFileSync("examples/workbench/synthetic.csv");
    await upload.setInputFiles(["a","b"].map(s=>({name:s+".csv",mimeType:"text/csv",buffer})));
    await el(".ft-welcome").waitFor();
    assert.equal(await find("使用大模型调度").count(),0);
    await send("对比 EX01 与 EX02 的完整记录。","两条记录的观测与判断");
    assert.equal(await el(".ft-lane").count(),2);
    await exact("研究结果").click();
    await el(".ft-kpis").waitFor();
    await el(".st-key-overview img").waitFor();
    await snap("research");
    await page.setViewportSize({width:390,height:844});
    await page.reload();
    await el(".ft-welcome").waitFor();
    await send("完整复盘 E7K2","完整记录倾向底部碰撞");
    assert.equal(await bands.count(),15);
    await snap("mobile");
    const nav=el('[data-testid=stSidebarCollapsedControl] button, [data-testid=stExpandSidebarButton]');
    await nav.first().click();
    await exact("数据来源").waitFor();
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({browser:browser.version(),playwright:require("playwright/package.json").version,
      mode:"offline",screenshots,errors}));
  } catch(e) {
    console.error((await el("body").innerText()).slice(0,480));
    await page.screenshot({path:path.join(folder,"failure.png")});
    throw e;
  }
}
(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try { await test(browser); } finally { await browser.close(); }
})();
