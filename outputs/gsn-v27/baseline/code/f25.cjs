'use strict';
// Load the actual V25 release through its graph and capacity construction.
// Replace only the final I/O loop. The release's own net.predict is timed inline.
const fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const {dirname}=require('node:path'),{createRequire}=require('node:module');
const where=process.argv[2],front=process.argv[3],src=fs.readFileSync(front,'utf8');
const digest=a=>crypto.createHash('sha256').update(a).digest('hex');
const hwm=()=>Number(fs.readFileSync('/proc/self/status','utf8').match(/VmHWM:\s*(\d+)/)[1]);
function emit(net,r,n,t) {
  assert.equal(r.method,'F25');assert.equal(r.teacher,'sam2');assert.equal(r.check,false);
  const seeds=r.seeds,expected=[],raw=[],initial=hwm();
  for(let round=-3;round<7;round++)for(let k=0;k<seeds.length;k++){
    const q=(k+round+3)%seeds.length,seed=seeds[q];
    assert(Number.isInteger(seed)&&seed>=-1&&seed<n);
    const c0=process.cpuUsage(),t0=process.hrtime.bigint();
    const y=net.predict(seed);
    const ns=Number(process.hrtime.bigint()-t0),cpu=process.cpuUsage(c0);
    raw.push({q,round,ms:y.anchorMs+y.propagateMs,cpu_ms:(cpu.user+cpu.system)*.001,
              wall_ms:ns*1e-6,anchor_ms:y.anchorMs,propagation_ms:y.propagateMs});
    const z=y.events||{},ids=y.ids,contacts=y.contacts||[];
    const sig={seed,same:z.same||0,cross:z.cross||0,terminal:z.terminal||0,touched:contacts.length+(seed>=0),
               waves:y.waves.length,events:z.events||0,ids:digest(ids),contacts:digest(y.contacts||new Int32Array())};
    const active=ids.length-sig.terminal;
    assert.equal(active,+(seed>=0)+sig.same+sig.cross);
    assert.equal(contacts.length,z.touched||0);
    if(round===-3) {
      expected[q]=sig;
      const touch=new Uint8Array(Math.ceil(n/8));
      if(seed>=0)touch[seed>>3]|=128>>(seed&7);
      for(const j of contacts)touch[j>>3]|=128>>(j&7);
      fs.writeFileSync(where+'/ids'+q,ids);fs.writeFileSync(where+'/touch'+q,touch);
    } else assert.deepEqual(sig,expected[q]);
  }
  const out={n,raw,expected,engine:process.version,release:digest(src),graph_ms:t[1]-t[0],capacity_ms:t[2]-t[1],
             build_ms:t[2]-t[0],prepared_kib:initial,peak_kib:hwm(),weights:r.w,readout:r.end,graph:net.stats};
  fs.writeFileSync(where+'/timing.json',JSON.stringify(out));
}
const marker='for(let q=0;q<r.seeds.length;q++){';
assert.equal(src.split(marker).length,2);
const wrapper=src.slice(0,src.indexOf(marker))+'\nemit(net,r,n,[t0,t1,t2]);\n';
new Function('module','require','__filename','__dirname','emit',wrapper)({exports:{}},createRequire(front),front,dirname(front),emit);
