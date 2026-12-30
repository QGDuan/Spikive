'use strict';
const fs=require('fs'),path=require('path'),zlib=require('zlib'),crypto=require('crypto');
const {Pulses,expand,decodeArrays,bindTeacher}=require('../ray/decode9.js');
const out=process.env.GSN_RAY_TMP||'/dev/shm/gsn9/ray',target=out+'/ids';
fs.mkdirSync(target,{recursive:true});
process.chdir(path.join(__dirname,'../ray'));
const cams=JSON.parse(fs.readFileSync('cameras9.json'));
const tasks=JSON.parse(fs.readFileSync(out+'/tasks.json'));
function load(tag){
 const m=JSON.parse(fs.readFileSync('data9/'+tag+'.json'));
 const bytes=Buffer.concat(m.parts.map(p=>fs.readFileSync('data9/'+p)));
 if(bytes.length!==m.packed||crypto.createHash('sha256').update(bytes).digest('hex')!==m.sha)throw Error(tag+' checksum');
 return {d:decodeArrays(m,zlib.inflateSync(bytes)),n:m.n};
}
function weights(name){
 const src=fs.readFileSync(name+'.bin');
 return new Float32Array(Uint8Array.from(src).buffer);
}
const teachers=process.env.TEACHERS?.split(',')||['sam1','sam2','dinov3','radio','live'];
for(const sc of (process.argv.length>2?process.argv.slice(2):Object.keys(cams))){
 const {d,n}=load(sc),net=new Pulses(n,expand(n,d),cams[sc]),ref=load(sc+'-pick').d;
 const hold=['room','lounge'].includes(sc)?'room_lounge':sc;
 const queries=tasks[sc];
 for (const teacher of teachers){
  const live=teacher==='live',p={};
  if(live){for(const k of ['joint','boundary','surface','base','stop','selector','cascade'])p[k]=weights(k)}
  else {p.general=weights('heads/'+teacher+'-'+hold);p.stableGain=weights('heads/'+teacher+'-'+hold+'-r')}
  bindTeacher(net,teacher,load(sc+'-'+teacher).d,ref,p);
  const start=performance.now();
  for(const [tag,method] of Object.entries(live?{V:'observed',U:'cascade'}:{A:'cascade',B:'relax',C:'general',R:'stable',I:'confirm'})){
   if(process.env.TAGS&&!process.env.TAGS.split(',').includes(tag))continue;
   const dest=path.join(target,sc+'_'+teacher+'_'+tag),parts=[],timing=[];
   for(const q of queries){
    const w=cams[sc].find(c=>c.view===q.src).size[0];
    const seed=net.d['pick'+q.src][q.x+q.y*w],t=performance.now(),cpu=process.cpuUsage();
    const {ids,waves}=net.predict(seed,method);
    const ms=performance.now()-t,usage=process.cpuUsage(cpu);
    if(ids.length&&waves.at(-1)!==ids.length)throw Error('wave count');
    parts.push(Buffer.from(ids.buffer));
    timing.push([seed,ids.length,ms,(usage.user+usage.system)*.001,waves.length]);
   }
   fs.writeFileSync(dest+'.bin',Buffer.concat(parts));fs.writeFileSync(dest+'.json',JSON.stringify(timing))
  }
  console.log(sc,teacher,queries.length,Math.round(performance.now()-start))
 }
}
