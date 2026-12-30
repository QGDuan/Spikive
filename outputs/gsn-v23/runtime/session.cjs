'use strict';
// One ready model in one worker. No HTTP route or online site.
const fs=require('node:fs'),readline=require('node:readline');
const [dir,method,state,backend]=process.argv.slice(2);
const lib=method==='U23P'?(backend==='fast'?require('./fastPfield.cjs'):backend==='native'?require('./peerfield.cjs'):require('../peer/code/field23.cjs')):backend==='fast'?require('./fastfield.cjs'):
  method==='U23S'?(backend==='native'?require('./scalefield.cjs'):require('../recheck/code/field23.cjs')):
  ['U23V','Pair23','View23'].includes(method)?(backend==='native'?require('./pairfield.cjs'):require('../confirm/code/field23.cjs')):
  backend==='native'?require('./nativefield.cjs'):require('../code/field23.cjs');
const service=require('./bind.cjs').open(dir,method,lib);
const current=service.bind(state);
console.log(JSON.stringify({...current.meta,method,backend,state}));
const rl=readline.createInterface({input:process.stdin});
rl.on('line',line=>{
    try {
        const prompt=JSON.parse(line);
        const out=current.query(prompt);
        console.log(JSON.stringify(out))
    }catch(error){console.log(JSON.stringify({error:error.message}))}
});
rl.on('close',service.verify)
