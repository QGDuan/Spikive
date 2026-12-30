'use strict';
// Verify replay hashes by reading the stored browser exports and inference records.
// This checks deployment fidelity only. No IoU is inferred from counts here.
const A=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const root=path.join(__dirname,'../../gsn-v0-1-release/ray');
const parse=f=>JSON.parse(fs.readFileSync(path.join(root,f),'utf8').split('\n')[0].replace(/^[^=]+=/,'').replace(/;$/,''));
const pkg=parse('joint01.js'),boot=parse('boot12.js'),extra=parse('boot33.js');
const sha=buf=>crypto.createHash('sha256').update(buf).digest('hex');
const workerSha=sha(fs.readFileSync(path.join(root,'worker29.js')));
const read=f=>JSON.parse(fs.readFileSync(path.join(__dirname,f+'.json'),'utf8'));
const dir=process.env.DIR||'preview';
const report=read(dir+'/audit');
A.equal(report.pass,true);A.deepEqual(report.errors,[]);A.deepEqual(report.retired,[]);A.equal(report.release,'gsn-v0-1-release');
const source=fs.readFileSync(path.join(__dirname,'../judge/rays.csv'),'utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(',')).filter(x=>x[0]==='main'&&x[3]==='1');
const group=new Map(),scenes=new Set();
let comparable=0,baseline=0;
for(const t of report.tests){
 const {scene:s,i,key}=t,run=read('../runtime/'+s),gold=run.rows.find(r=>r.batch==='main'&&r.i===i&&r.arm===key.toUpperCase());
 A.equal(run.worker,workerSha);A.ok(gold);
 A.equal(t.seed,gold.seed);A.equal(t.sha,gold.sha);A.equal(t.member,gold.member);A.equal(t.n,gold.selected);
 const ray=source.find(x=>x[1]===s&&+x[2]===i),u=new URL(t.url).searchParams;
 for(const [k,v]of Object.entries({scene:s,teacher:'sam2',decoder:key,view:ray[4],x:ray[5],y:ray[6]}))A.equal(u.get(k),v);
 const packet=key==='v0.0'?(extra.w14[s]||boot.packs[s+'-sam2-syn']):pkg[key][s];
 A.equal(t.weights,packet.sha);
 if(key!=='v0.0'){
  A.equal(run.arms[key.toUpperCase()].packet,packet.sha);
  A.equal(t.feature,run.base.f);A.equal(packet.featureSha,run.base.f);A.equal(packet.xyzSha,run.base.xyz);comparable++
 }else{
  if(extra.w14[s])A.equal(t.feature,run.base.f);
  else A.equal(t.feature,boot.packs[s+'-sam2'].featureSha);
  baseline++
 }
 const id=s+'/'+i;if(!group.has(id))group.set(id,[]);group.get(id).push(t);scenes.add(s)
}
for(const rows of group.values()){
 A.deepEqual(rows.map(t=>t.key).sort(),['v0.0','v0.1','v0.1-m']);
 A.equal(new Set(rows.map(t=>t.geometry)).size,1);
 A.equal(new Set(rows.map(t=>t.weights)).size,3);
 A.equal(new Set(rows.map(t=>t.seed)).size,1)
}
A.equal(group.size,29);A.equal(scenes.size,28);A.equal(baseline,29);A.equal(comparable,58);
const summary={release:report.release,browser:report.version,base:report.base,workerSha,scenes:scenes.size,points:group.size,
 exact:{number:report.tests.length,orderedIDs:report.tests.length,membership:report.tests.length,baseline,candidates:comparable},requestsToLegacy:report.retired.length,
 rowsSha:sha(fs.readFileSync(path.join(__dirname,dir,'audit.json')))};
fs.writeFileSync(path.join(__dirname,dir,'confirmed.json'),JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary))

