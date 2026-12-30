/* Run exactly the U14 decoder on input seed IDs translated to the parent graph. */
'use strict';
const fs=require('fs'), dir=require('path').resolve(__dirname,'../pulse');
const src=fs.readFileSync(dir+'/decode.cjs','utf8'), pattern="const branches=['','b','c','m','r'];";
require('assert/strict').equal(src.split(pattern).length,2);
new Function('require','__dirname',src.replace(pattern,"const branches=[''];"))(require,dir);
