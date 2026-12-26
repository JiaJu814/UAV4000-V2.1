from pathlib import Path
import zipfile,subprocess,json,csv,os
os.chdir(Path(__file__).resolve().parent)
html=Path('diagnosis.html').read_text(encoding='utf8')
js=html.split('<script>')[1].split('</script>')[0]
mock="""const elems={},ctx=new Proxy({canvas:{width:450}},{get:(o,k)=>o[k]||(()=>{})});
class Option{constructor(t,v){this.value=v}}
const document={getElementById:id=>elems[id]??=( {checked:true, value:id==='at'?520:null,add(a){this.value??=a.value}, getContext(){return ctx}} )};
"""
test="""
for(let k of Object.keys(D).filter(k=>k!='scan')){
 sel.value=k;
 for(let i=0;i<50;i++){
 m.value=i;at.value=600;draw();
 if(D[k].original[i].length!==600||D[k].probe[i].length!==201||$('facts').textContent.includes('NaN'))throw Error(k)
 }}
for(let i=0;i<W.length;i++){win.value=i;win.onchange(); if(W[i].path_m.length!==121)throw Error(i)}
console.log('OK',W.length, $('facts').textContent);
"""
subprocess.run(['node','-'],input=(mock+js+test).encode(),check=True)
assert len(list(csv.DictReader(open('evidence.csv',encoding='utf-8-sig'))))==300
with zipfile.ZipFile('ABC_diagnosis.zip','w',zipfile.ZIP_DEFLATED) as z:
 for ext in ('py','html','csv','png','json','npz','npy','md','txt'):
  for f in Path().glob('*.'+ext):z.write(f)
with zipfile.ZipFile('ABC_diagnosis.zip') as z:
 assert z.testzip() is None
 print(len(z.namelist()),Path('ABC_diagnosis.zip').stat().st_size)

