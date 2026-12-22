// No model keys or grading data in the browser. Time the frozen Streamlit presentation.
"use strict";
const fs = require("node:fs"), assert = require("node:assert/strict");
const { chromium } = require("playwright");
const out = "runs/" + process.env.FT_ARM;
const dir = out + "/browser-" + Date.now();
const origin = "http://127.0.0.1:" + process.argv[2];
fs.mkdirSync(dir);
const save = (n,x)=>fs.writeFileSync(dir+"/"+n+".json",JSON.stringify(x)+"\n",{flag:"wx"});
async function drive(browser) {
  const ctx = await browser.newContext({viewport:{width:1440,height:1080},locale:"zh-CN",serviceWorkers:"block"});
  await ctx.route("**/*", r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
  const page = await ctx.newPage();
  page.setDefaultTimeout(125000);
  const start = performance.now();
  await page.goto(origin+"/?access="+process.env.FT_ACCESS);
  const button=page.getByRole("button",{name:"提交复盘",exact:true});
  const end=page.getByText("本批已结束",{exact:true});
  await button.or(end).first().waitFor({timeout:40000});
  save("environment",{chrome:browser.version(),node:process.version,playwright:require("playwright/package.json").version,
                      load_ms:performance.now()-start,utc:new Date().toISOString()});
  let old="",count=0;
  while (!await end.isVisible()) {
    assert(++count<=150);
    await button.evaluate(b=>{
      window.started=0;
      b.addEventListener("click",()=>{window.started=performance.now()},{capture:true,once:true});
    });
    await button.click();
    const ready=await page.waitForFunction(prev=>{
      const node=document.querySelector("[data-ft-run]");
      const run=node?.dataset.ftRun;
      const summary=document.querySelector(".st-key-verified [data-testid=stText]");
      const alert=document.querySelector('[data-testid="stMain"] [data-testid="stAlert"]');
      const visible=el=>el && el.checkVisibility() && el.getBoundingClientRect().top>=0 &&
        el.getBoundingClientRect().bottom<innerHeight;
      if(!window.started||!run||run===prev||!visible(node)||!(visible(summary)||visible(alert))||
          document.querySelector("[data-finished]")?.dataset.finished!==run)return false;
      return new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>
         resolve({run,ms:performance.now()-window.started,summary:summary?.innerText||null}))));
    },old);
    const {run,ms,summary}=await ready.jsonValue();
    assert.match(run,/^[0-9a-f]{16}$/);
    const slot=fs.readdirSync(out).find(k=>/^\d+-\d+-\d+$/.test(k)&&fs.existsSync(out+"/"+k+"/"+run+".json"));
    assert(slot);
    const record=JSON.parse(fs.readFileSync(out+"/"+slot+"/"+run+".json","utf8"));
    const a=record.answer;
    const expected=a && a.assessments.length===1 && a.assessments[0].finding===a.summary ?
       a.assessments[0].event_id+"　"+a.summary : a?.summary || null;
    save(run,{run,slot,ms,matched:expected===summary,log_present:record.run_id===run});
    if(count%5===0)console.log("turns",count,new Date().toISOString());
    old=run;
    await page.waitForTimeout(180);
  }
  save("end",{count,utc:new Date().toISOString()});
  console.log("finished",count);
}
(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{await drive(browser)}finally{await browser.close()}
})().catch(e=>{console.error("Browser failure",e.name,e.stack?.split("\n").filter(x=>x.includes("drive.cjs")).at(0));process.exitCode=1});
