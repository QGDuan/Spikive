'use strict';
// No model fitting, no invented predictions. Verify signed record replay and guards against a stale manifest.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),A=require('node:assert/strict'),crypto=require('node:crypto');
const root=path.join(__dirname,'../../gsn-v01-direct-release/ray'),old=path.join(__dirname,'../../gsn-v0-1-release/ray');
const get=n=>fs.readFileSync(path.join(root,n),'utf8'),prev=JSON.parse(fs.readFileSync(path.join(old,'joint01.js'),'utf8').trim().split('=',2)[1].slice(0,-1));
const select={teacher:{value:'sam2'},scene:{value:'scan97'},decoder28:{value:'v0.0'}};
const context=vm.createContext({document:{getElementById:k=>select[k]}});context.window=context;
for(const k of ['boot12.js','boot33.js','joint01.js','plans30.js'])vm.runInContext(get(k),context,{filename:k});
const {api,manifest}=vm.runInContext('({api:Plans30,manifest:Joint01})',context);
const intro=process.argv[2]==='early',scenes=Object.keys(prev['v0.1-m']);
const d={completed:!intro,recordMatches:0,negativeControls:0,archived:0,fresh:0,scenes:scenes.length,protected:[],rejected:0,pinned:0};
const sha=buf=>crypto.createHash('sha256').update(buf).digest('hex');
const seen=new Set();
for(const s of scenes){
 select.scene.value=s;
 const orig=prev['v0.1-m'][s],free=prev['v0.1'][s];
 const record={scene:s,teacher:'sam2',decoder:'v0.1-m',variant:'V0.1-M',gate:'V0.1-M',release:'V0.1-M',instanceRelease:'V0.1-M',synapseSha:orig.sha};
 const historical=api.historical(record);
 A.equal(historical.decoder,'v0.0-wb');
 for(const k of ['variant','gate','release','instanceRelease'])A.equal(historical[k],'V0.0-WB');
 A.equal(historical.synapseSha,orig.sha);A.equal(record.decoder,'v0.1-m');d.recordMatches++;
 for(const override of [{scene:'other'},{synapseSha:null},{teacher:'sam1'},{synapseSha:free.sha},{decoder:'v0.1'},{weightsSha:free.sha}]){
  const row={...record,...override};A.equal(api.historical(row),row);d.negativeControls++
 }
 for(const v of ['v0.1','v0.0-wb','v0.1-m']){
  const p=manifest[v]?.[s];select.decoder28.value=v;
  if(intro&&(!p||v==='v0.1-m'&&p.mode!=='direct01')){A.throws(()=>api.graph(s));d.rejected++;continue}
  const checked=api.graph(s);A.equal(checked,p);
  A.equal(p.mode,v==='v0.1-m'?'direct01':'joint01');
  A.equal(p.version,v);A.equal(p.scene,s);
  A.equal(p.xyzSha,orig.xyzSha);A.equal(p.featureSha,orig.featureSha);A.equal(p.geometrySha,orig.geometrySha);
  if(v==='v0.1-m'){
   A.notEqual(p.sha,free.sha);A.notEqual(p.sha,orig.sha);
   for(const key of ['codes','W','temporal','end14','beta01'])A.ok(!(key in p.map),s+' '+key);
   d.fresh++
  }else{
   const old=(v==='v0.1'?free:orig);A.deepEqual({...JSON.parse(JSON.stringify(p)),version:old.version},old);d.archived++
  }
  for(const x of [p,p.shared].filter(Boolean)){
   if(seen.has(x.sha))continue;seen.add(x.sha);
   const folder='joint01/';
   const h=crypto.createHash('sha256');let bytes=0;
   for(const [i,part]of x.parts.entries()){
    A.equal(part,s+'-'+x.sha.slice(0,20)+'-'+i+'.bin');
    const chunk=fs.readFileSync(path.join(root,folder,part));bytes+=chunk.length;h.update(chunk)
   }
   A.equal(h.digest('hex'),x.sha);A.equal(bytes,x.packedNet||x.packed);d.pinned++
  }
 }
}
for(const k of ['boot12.js','boot33.js','colors29.js','graph18.js','heads18.js','w10splat.js','lineage32.js','views31.js','rays31.js']){
 A.equal(sha(Buffer.from(get(k))),sha(fs.readFileSync(path.join(old,k))));d.protected.push(k)
}
const html=get('index.html');for(const [,name,digest] of html.matchAll(/(?:src|href)="([\w-]+\.(?:js|css))\?v=([a-f0-9]+)"/g))A.equal(sha(Buffer.from(get(name))).slice(0,16),digest,name);
A.equal(scenes.length,28);A.equal(d.recordMatches,28);
if(!intro){A.equal(d.archived,56);A.equal(d.fresh,28)}
d.pass=true;fs.writeFileSync(path.join(__dirname,intro?'precheck.json':'verified.json'),JSON.stringify(d,null,2)+'\n');
console.log(JSON.stringify(d))
