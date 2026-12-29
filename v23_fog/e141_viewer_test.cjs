// Offline JS behavior test. Native browser layout and downloads are out of scope.
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
async function verify(folder, hold) {
 const html=fs.readFileSync(folder+"/report.html","utf8");
 const script=html.split("<script>")[1].split("</script>")[0];
 const nodes={},get=id=>nodes[id]??={value:"",replaceChildren(...v){this.items=v;this.value=v[0]?.value||""},
    getContext(){return new Proxy({},{get(){return ()=>{}}})}};
 let payload=null,tick=null;
 const c={document:{getElementById:get,createElement:()=>({click(){}})},
    Option:function(name,value){this.value=value},Blob,Response,DecompressionStream,
    URL:{createObjectURL(b){payload=b}},clearInterval(){},setInterval(f){tick=f;return 1},setTimeout(){}};
 vm.runInNewContext(script,c);
 assert.equal(get("seed").items.length,hold?40:50);
 if(hold){get("arm").value="A4";get("failed").checked=true;get("arm").onchange();assert.equal(get("seed").items.length,4)}
 get("save").onclick();assert.equal((await payload.text()).split("\n").length,hold?5:51);
 get("file").files=[new Blob([fs.readFileSync(folder+(hold?"/runs.jsonl.gz":"/dev_trace.jsonl.gz"))])];
 await get("file").onchange();get("play").onclick();tick();
 assert.match(get("readout").textContent,/ · 1\//);
 get("play").onclick();get("end").onclick();
 console.log(get("meter").textContent,get("readout").textContent);
 get("failed").checked=false;get("pool").value=get("arm").value="全部";get("pool").onchange();
 assert.equal(get("seed").items.length,hold?2208:50);
 for(const option of get("seed").items){
   get("seed").value=option.value;get("seed").onchange();get("end").onclick();
   assert.match(get("readout").textContent,/ · (\d+)\/\1 步/);
 }
 console.log("PASS",get("seed").items.length,"episodes, Node VM with mocked DOM/canvas/timers, real gzip, filters, CSV payload, play, end. Browser launch failed, rendering and file download not verified.");
}
const folder=process.argv[2];
verify(folder,folder.includes("E141")).catch(e=>{console.error(e);process.exitCode=1});
