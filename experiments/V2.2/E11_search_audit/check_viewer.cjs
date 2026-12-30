const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const text=fs.readFileSync(__dirname+'/report.html','utf8'),dom={},downloads=[],blobs=[];
let tick;
function element(){
 return {value:'',checked:false,replaceChildren(...opts){this.options=opts;this.value=opts[0]?.value??''},
 getContext:()=>new Proxy({},{get:()=>()=>{}}),toDataURL:()=>'mock',click(){downloads.push(this.download)}}
}
for(const m of text.matchAll(/id="([^"]+)"/g))dom[m[1]]=element();
const {scene,arm,seed,fail,play,start,end,step,csv,png}=dom;
scene.value='dev';
const context={document:{getElementById:id=>dom[id],createElement:element},
 Option:function(a,b){this.value=b},Blob,URL:{createObjectURL:b=>blobs.push(b),revokeObjectURL(){}},
 setInterval:f=>tick=f,clearInterval:()=>tick=null,setTimeout(){}};
vm.runInNewContext(text.split('<script>')[1].split('</script>')[0],context);
let n=0;
for(const s of ['dev','cluster','wide','split','history']){
 scene.value=s;scene.onchange();
 assert.equal(dom.rows.innerHTML.split('<tr>').length-1,arm.options.length);
 for(const g of arm.options){
  arm.value=g.value;arm.onchange();assert.equal(seed.options.length,50);
  for(const k of seed.options){
   seed.value=k.value;seed.onchange();n++;assert.ok(dom.title.textContent.includes(k.value));
  }
 }
}
assert.equal(n,1600);scene.value='dev';scene.onchange();arm.value='Q2';arm.onchange();
fail.checked=true;fail.onchange();assert.equal(seed.options.length,2);
start.onclick();play.onclick();tick();tick();play.onclick();assert.equal(+step.value,2);
end.onclick();assert.equal(+step.value,584);png.onclick();csv.onclick();assert.equal(downloads.length,2);
arm.value='Frontier';arm.onchange();assert.equal(seed.options.length,0);assert.equal(play.disabled,true);
blobs[0].text().then(s=>{assert.equal(s.split('\n').length,3);console.log('PASS Node VM mock DOM/canvas: all 1600 selections, filters, playback/pause, start/end, export handlers, CSV count. No real browser rendering or downloads.')});
