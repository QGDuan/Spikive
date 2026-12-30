'use strict';
// One ready model in one worker. No HTTP route or online site.
const fs=require('node:fs'),readline=require('node:readline');
const [dir,method,state,backend]=process.argv.slice(2);
const lib=method==='U22R'?(backend==='native'?require('./nativeR.cjs'):require('../rate/code/fieldR.cjs')):method==='U22C'?(backend==='native'?require('./nativeC.cjs'):require('../confirm/code/fieldC.cjs')):backend==='native'?require('./nativefield.cjs'):require('../code/field22.cjs');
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
