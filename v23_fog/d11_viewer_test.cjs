// Local fallback for hosts where native Chromium cannot launch.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const source=fs.readFileSync(process.argv[2]+"/report.html","utf8");
const program=source.split("<script>")[1].split("</script>")[0];
const nodes={},get=id=>nodes[id]??={value:"",replaceChildren(...opts){this.items=opts;this.value=opts[0].value},
 getContext(){return new Proxy({},{get:()=>()=>{}})}};
let tick,blob;
const context={document:{getElementById:get,createElement:()=>({click(){}})},
 Option:function(name,value){this.value=value},Blob,URL:{createObjectURL(b){blob=b}},setInterval(f){tick=f;return 1},clearInterval(){},setTimeout(){}};
vm.runInNewContext(program,context);
(async()=>{
 let count=0;
 for(const [arm,failed] of Object.entries({B:49,R0:43,R2:49,R5:49,F:50,O:28})){
  get("arm").value=arm; get("failed").checked=false; get("arm").onchange();
  assert.equal(get("seed").items.length,50);
  for(const option of get("seed").items){
   get("seed").value=option.value;get("seed").onchange();get("play").onclick();tick();
   assert.match(get("readout").textContent,/^1 \/ /);get("end").onclick();
   assert.match(get("readout").textContent,/^(\d+) \/ \1 步/);count++;
  }
  get("failed").checked=true;get("failed").onchange();assert.equal(get("seed").items.length,failed);
  get("save").onclick();const lines=(await blob.text()).split("\n");assert.equal(lines.length,failed+1);
  assert.ok(lines.slice(1).every(line=>line.split(",")[1]===arm && line.split(",")[4]==="0"));
  console.log(arm,"50 traces; failed CSV rows",failed);
 }
 console.log("PASS Node VM",count,"traces, filter, playback, end, exported CSV contents. Mock DOM/canvas/timer, no browser rendering or real download.");
})().catch(e=>{console.error(e);process.exitCode=1})
