'use strict';
// Hot path on one CPU process. No file reads, SHA processing, GPU draw, semantic classifier or picking in timed region.
const {w,lib,A,fs,sha,tensors,optics}=require('./io.cjs');
const mb=require(w+'/budget14.js'),many=require(w+'/multi29.js').predictMany29;
const bank=require('./catalog.json'),rays=require('./input/rays.json');
const rows=[];
const graphText=fs.readFileSync(w+'/graph18.js','utf8').trim();
const graph=JSON.parse(graphText.slice(graphText.indexOf('=')+1,-1));
async function measure(s,index){
  const {n,xyz,adj,f}=tensors(s),points=rays.filter(x=>x.scene===s);
  const m=require('./play/'+s+'.w14.matched.json');
  const list=[];
  const g=GSN29.w14[s];
  const bytes=await global.W10read(g?g.edges:graph[s+'-sam2'],g?'w14d/':'');
  const edgeSha=g?g.graphSha:graph[s+'-sam2'].graph;
  for(const version of mb.versions){
    const p=mb.resolve(bank[s],version,'matched','w14');
    const d=await lib.loadJoint01(p,()=>{});
    const net=lib.makePure11({n,xyz,adj,...d},f,'learned-odds');
    A.ok(net.hydrate18(bytes));A.equal(sha(net.d.local),edgeSha);list.push({version,net});
  }
  for(const [i,ray] of points.entries()){
    const prompts=[{id:ray.seed,label:1}];
    for(let j=0;j<list.length;j++){
      const {net,version}=list[(index+i+j)%list.length];
      const u=process.cpuUsage(),t=performance.now(),o=many(net,prompts),ms=performance.now()-t,cpu=process.cpuUsage(u);
      const a=m.result.find(r=>r.version===version&&r.i===ray.i&&r.batch===ray.batch);
      A.equal(sha(o.ids),a.sha);
      rows.push({scene:s,i:ray.i,batch:ray.batch,version,seed:ray.seed,ms,cpu:(cpu.user+cpu.system)/1000,anchor:o.anchorMs,propagate:o.propagateMs})
    }
  }
  console.log(s,rows.length)
}
(async()=>{for(const [i,s] of Object.keys(bank).entries()){await measure(s,i);global.gc?.()}
A.equal(rows.length,465*mb.versions.length);fs.writeFileSync('timing.json',JSON.stringify(rows)+'\n')})().catch(e=>{console.error(e);process.exitCode=1});
