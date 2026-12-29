const assert=require("node:assert/strict"),fs=require("fs"),vm=require("vm");
const text=fs.readFileSync(process.argv[2],"utf8");
const elements={},links=[],blobs=[];
let tick;
function element(){return {value:'',checked:false,replaceChildren(...items){this.options=items;this.value=items[0]?.value??''},getContext(){return new Proxy({}, {get:()=>()=>{}})},click(){links.push(this.download)},toDataURL(){return "test"}}}
for(const m of text.matchAll(/id="([^"]+)"/g))elements[m[1]]=element();
elements.split.value='random';elements.overlay.checked=true;
let scope={document:{getElementById:id=>elements[id],createElement:element},Option:function(a,b){this.value=b},Blob,URL:{createObjectURL:b=>blobs.push(b),revokeObjectURL(){}},clearInterval:()=>tick=null,setInterval:f=>tick=f,setTimeout(){}};
vm.runInNewContext(text.split('<script>')[1].split('</script>')[0],scope);
const {split,seed,group,fail,play,back,next,end,step,png,csv}=elements;
assert.equal(seed.value,'137000');
for(const [s,n] of [['dev',50],['old',20],['random',20]]){
 split.value=s;split.onchange();
 for(const g of group.options){
  group.value=g.value;group.onchange();assert.equal(seed.options.length,n);
  for(const opt of seed.options){seed.value=opt.value;seed.onchange();assert.ok(elements.title.textContent.includes(seed.value));}
 }
}
group.value='B';fail.checked=true;fail.onchange();assert.equal(seed.options.length,13);
play.onclick();tick();tick();play.onclick();assert.equal(+step.value,2);back.onclick();assert.equal(+step.value,1);next.onclick();end.onclick();assert.equal(+step.value,600);
png.onclick();csv.onclick();assert.equal(links.length,2);
blobs[0].text().then(s=>{assert.equal(s.split('\n').length,14);console.log('CSV payload 13 rows + header')});
group.value='C';group.onchange();assert.equal(play.disabled,true);
console.log('Node VM, mocked DOM, canvas and timers. 18 conditions, 540 selections, B failures=13, empty C failure filter, playback, step, end, export handlers OK. Browser downloads/rendering not tested.')
