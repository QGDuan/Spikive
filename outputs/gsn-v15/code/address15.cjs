// Collect the continuous pre-propagation scores for exactly F15 and U15.
// This subprocess only receives seed IDs. It never gets the targets or their masks.
'use strict';
const fs0=require('fs'),dir0=require('path').resolve(__dirname,'../pulse');
let src=fs0.readFileSync(dir0+'/decode.cjs','utf8');
function patch(a,b){require('assert/strict').equal(src.split(a).length,2,a);src=src.replace(a,b)}
patch("const branches=['','b','c','m','r'];","const branches=['r'];");
patch("condition==='U14'||condition==='U15'?branches:['']","true?branches:['']");
patch("if(!valid[j]||j===seed)continue;","if(!valid[j])continue;");
patch("if(!lookup[codes[j]])continue;","");
patch("let eligible=0;", "const assigned=new Float64Array(n);assigned.fill(-1);let eligible=0;");
patch('if(p2>=.5)queue[b++]=j;', 'assigned[j]=p2;if(j!==seed&&p2>=.5)queue[b++]=j;');
patch("events:{eligible}","assigned,post,events:{eligible}");
patch("const rec=[],fd=", "fs.writeFileSync(dir+'/codeIDs',Buffer.from(link.codes.buffer,link.codes.byteOffset,link.codes.byteLength));const rec=[],fd=");
patch("const N=out.ids.length,e=out.events||{};",`
   const N=out.ids.length,e=out.events||{};
   assert(seed>=0);
   fs.writeFileSync(dir+'/'+rec.length+'.static',Buffer.from(out.assigned.buffer));
   fs.writeFileSync(dir+'/'+rec.length+'.query',Buffer.from(out.post.buffer));`);
new Function('require','__dirname',src)(require,dir0);
