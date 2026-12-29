const {chromium} = require("playwright-core");
const {pathToFileURL} = require("node:url");
const assert = require("node:assert/strict");
const fs = require("node:fs");
(async()=>{
 const browser = await chromium.launch({headless:true});
 try {
  const page = await browser.newPage({offline:true,acceptDownloads:true});
  const errors = [];
  page.on("pageerror",e=>errors.push(e.message));
  await page.goto(pathToFileURL(__dirname+"/report.html").href);
  await page.selectOption("#seed","NE1");
  await page.selectOption("#group","P2+");
  assert.match(await page.innerText("#nodes"),/5.0000e-8/);
  assert.match(await page.innerText("#readout"),/严格成功 0/);
  await page.selectOption("#group","P3");
  assert.match(await page.innerText("#readout"),/严格成功 1/);
  await page.click("#play");
  await page.waitForFunction(()=>Number(document.getElementById('step').value)>2 && Number(document.getElementById('step').value)<100);
  await page.click("#play");
  await page.click("#end");
  await page.selectOption("#group","B");
  await page.selectOption("#split","random");
  await page.check("#fail");
  assert.equal(await page.locator("#seed option").count(),13);
  for (const key of ["png","csv"]){
    const [download]=await Promise.all([page.waitForEvent("download"),page.click("#"+key)]);
    const bytes=fs.readFileSync(await download.path());
    if(key==="csv")assert.equal(bytes.toString().split("\n").length,14);
    else assert.equal(bytes.readUInt32BE(0),0x89504e47);
    console.log(key,bytes.length,"bytes");
  }
  assert.deepEqual(errors,[]);
  console.log("Offline Chromium",browser.version(),"NE1 switch, playback, random failures, PNG and CSV downloads OK");
 } finally {await browser.close()}
})().catch(e=>{console.error(e.message.split("\n")[0]); process.exitCode=1});
