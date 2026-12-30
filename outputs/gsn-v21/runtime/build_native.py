"""Specialize only the first synchronous stage of the locked wbCentered path.
The optional kernel is checked against all resulting IDs/events on replay."""
from build import *
U=J.parent/'gsn-v20/code'
gate=(U/'gate20.cjs').read_text().replace('require("./pulse20.cjs")','require("../../gsn-v20/code/pulse20.cjs")')
before="  const mod={exports:{}};new Function('module','arch',s)(mod,{...arch,"
assert gate.count(before)==1
after=r"""
  if(!parts.includes('pulse')||!parts.includes('wbCentered')||!parts.includes('axWCentered')||diagnose)
    throw Error('Only the frozen centered model is supported by this kernel.');
  const x=s.indexOf('  while(a<b&&b<n){',s.indexOf('function predict(seed){'));
  const y=s.indexOf('  return {ids:queue.slice(0,b),waves,blocked,events,learned:true',x);
  if(x<0||y<0)throw Error('Native ABI drift');
  s=s.slice(0,x)+`
  if(!compiled21)throw Error('Call finish before queries');
  arch.native21.walk(
     Uint32Array.of(n,seed,epoch,local.length,long18.length),Float64Array.of(z,unc,cut,threshold),
     f,adj,codes,row,local,Uint32Array.from(long18),W,evidence,post,valid,done,coreEpoch14,queue,readout14,bounds21,
     stamp,time21,inbox,pending,memory14,bias17,release17,anchorBias,anchorGain,stopmask,jfeature,soma,
     weights21,read21,g21,b21,addr21,rank21,charge21,stats21);
  b=stats21[0];waves.length=0;
  for(let i=0;i<stats21[1];i++)waves.push(bounds21[i]);
  num14=stats21[2];invalid=stats21[10];blocked=stats21[11];
  const events={same:stats21[3],cross:stats21[4],stop:stats21[5],wait:stats21[6],touched:num14,
      events:stats21[7],recycled:stats21[8],maxGap:stats21[9],decay:weights21[4],invalid,
      terminalStop:stats21[12],terminalWait:stats21[13],terminal:stats21[12]+stats21[13]};
`+s.slice(y);
  edit('const gate=arch.pulse.build({weights,n,memory14,codes,evidence,K,parts:arch.parts,model:arch.model});',`
  const params21=arch.model.wbCentered;
  const g21=Float64Array.from(params21.w),b21=Float64Array.from(params21.b),rank21=Uint8Array.of(+!!params21.byRank);
  const weights21=Float64Array.from(weights.w||weights),read21=Float64Array.from(read14),addr21=Float64Array.from(params21.soma);
  const time21=new Uint32Array(n),charge21=new Float64Array(n*8),bounds21=new Uint32Array(n+1),stats21=new Uint32Array(14);
  const gate={decay:weights21[4],begin(){}};let compiled21=false;
  `);
  edit('finish(){for(let i=0;i<n;i++)if(!ready[i])compile(i)}','finish(){for(let i=0;i<n;i++)if(!ready[i])compile(i);compiled21=true}');
  const mod={exports:{}};new Function('module','arch',s)(mod,{...arch,native21:require('./march.node'),"""
(R/'nativegate.cjs').write_text(gate.replace(before,after))
(R/'nativebase.cjs').write_text(source(J/'code/base21.cjs').replace("require('../../gsn-v20/code/gate20.cjs')","require('./nativegate.cjs')"))
(R/'nativefield.cjs').write_text((R/'fastfield.cjs').read_text().replace('../code/base21.cjs','./nativebase.cjs'))
(R/'native.cjs').write_text((R/'fast.cjs').read_text().replace('./fastfield.cjs','./nativefield.cjs'))
subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-fPIC','-fno-fast-math','-Wall','-Wextra',
                '-shared','-I/usr/include/node',R/'march.cpp','-o',R/'march.node'],check=True)

