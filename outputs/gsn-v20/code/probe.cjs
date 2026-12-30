'use strict';
const fs=require("fs"),dir=process.argv[2], {field,sha}=require("./field20.cjs");
const {make,m}=field(dir),cfg=m.pulse20;
let h=1;
cfg.rng=count=>{h^=h<<13;h^=h>>>17;h^=h<<5;return Math.floor((h>>>0)*count/4294967296)};
cfg.log=new Float32Array(cfg.limit*22);
const {predict,validate}=make(m.methods.Probe);
const records=[],fd=fs.openSync(dir+"/trace","wx");
for(let cycle=0;cycle<m.train.length;cycle++){
  const seed=m.train[cycle];
  for(let pattern=0;pattern<cfg.patterns.length;pattern++){
    cfg.n=0;cfg.stimulus=cfg.patterns[pattern];cfg.cycle=cycle;cfg.pattern=pattern;
    h=((cycle+1)*4241)>>>0;
    const y=predict(seed), take=Math.min(cfg.n,cfg.limit);
    if(pattern===0&&y.events.same+y.events.cross!==0)throw Error("Rest stimulus self-fired");
    fs.writeFileSync(fd,Buffer.from(cfg.log.buffer,0,take*22*4));
    records.push({cycle,seed,pattern,decisions:cfg.n,take,n:y.ids.length,
                  ids:sha(Buffer.from(y.ids.buffer,y.ids.byteOffset,y.ids.byteLength)),...y.events});
  }
}
fs.closeSync(fd);
validate();
fs.writeFileSync(dir+"/records.json",JSON.stringify(records));
