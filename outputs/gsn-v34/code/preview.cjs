'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
// Dedicated loopback server. Serve only the selected static release. Old bookmarks keep their query.
const fs=require('node:fs'),http=require('node:http'),path=require('node:path'),{pipeline}=require('node:stream');
const mime={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'application/javascript; charset=utf-8','.json':'application/json; charset=utf-8','.wasm':'application/wasm','.png':'image/png','.ico':'image/x-icon','.webp':'image/webp','.jpg':'image/jpeg','.bin':'application/octet-stream'};
const preview33=true;
const preview32=process.argv.includes('--stage-v32');
const preview30=process.argv.includes('--stage-v30');
const stage=preview33||preview32||preview30||process.argv.includes('--stage-v29'), mainPort=preview33?18734:preview32?18732:preview30?18730:stage?18729:8793;
const current=path.join((_spRoot+'/local-gsn'),preview33?'../outputs/gsn-v34/ray':preview32?'../outputs/gsn-v32/studio/ray':preview30?'../outputs/gsn-v29/upgrade/ray':stage?'../outputs/gsn-v29/ray':'current');
const decode33=require((_spRoot+'/local-gsn/v33.cjs'));
const decode28=require((_spRoot+'/local-gsn/v28.cjs')),decode29=require((_spRoot+'/local-gsn/v29.cjs'));
const releases=fs.realpathSync(path.join((_spRoot+'/local-gsn'),'../outputs'));
function route(req,res){
 const fail=(s=404)=>{res.writeHead(s,{'Cache-Control':'no-store'});res.end()};

 if(!/^(localhost|127\.0\.0\.1):\d+$/.test(req.headers.host||''))return fail(400);
 try{
 const u=new URL(req.url,'http://127.0.0.1');
 if(req.socket.localPort===mainPort&&u.pathname.startsWith('/api/v28/')){
    const root=fs.realpathSync(current);
    if(preview33||preview32||preview30||['gsn-v30','gsn-v31','gsn-v32','gsn-v33','gsn-v34'].some(v=>root===path.join(releases,v,'ray'))){
      res.gsnRelease=preview33?'gsn-v34':preview32?'gsn-v32':preview30?'gsn-v30':path.basename(path.dirname(root));
      return (['gsn-v33','gsn-v34'].includes(res.gsnRelease)?decode33:decode29)(req,res,u.pathname.slice('/api/v28/'.length))
    }
    if(root===path.join(releases,'gsn-v29/ray'))return decode29(req,res,u.pathname.slice('/api/v28/'.length));
    if(root!==path.join(releases,'gsn-v28/ray'))return fail(404);
    return decode28(req,res,u.pathname.slice('/api/v28/'.length))
 }
 if(!['GET','HEAD'].includes(req.method))return fail(405);
 if(req.socket.localPort!==mainPort){
    if(u.pathname!=='/'&&u.pathname!=='/index.html')return fail();
    res.writeHead(302,{Location:'http://127.0.0.1:8793/'+u.search,'Cache-Control':'no-store'});return res.end()
 }
 const rel=decodeURIComponent(u.pathname.slice(1))||'index.html';
 const type=/^vendor\/[\w-]+\.LICENSE\.txt$/.test(rel)?'text/plain; charset=utf-8':mime[path.extname(rel)];
 if(!type||!/^([\w-]+\/)*[\w.-]+$/.test(rel)||rel.includes('..'))return fail();
 const root=fs.realpathSync(current),file=fs.realpathSync(path.join(root,rel));
 if(!root.startsWith(releases+'/gsn-v')||!root.endsWith('/ray')||!file.startsWith(root+'/'))return fail();
 const stat=fs.statSync(file);
 if(!stat.isFile())return fail();
 const key='"'+stat.ino+'-'+stat.size+'-'+stat.mtimeMs+'"',immutable=/-[a-f\d]{12}(-\d+)?\.bin$/.test(rel);
 const headers={'Cache-Control':immutable?'public,max-age=31536000,immutable':'no-cache, must-revalidate','X-Content-Type-Options':'nosniff','Cross-Origin-Resource-Policy':'same-origin',ETag:key,'X-GSN-Release':preview33?'gsn-v34':preview32?'gsn-v32':preview30?'gsn-v30':path.basename(path.dirname(root))};
 if(req.headers['if-none-match']===key){res.writeHead(304,headers);return res.end()}
 res.writeHead(200,{...headers,'Content-Type':type,'Content-Length':stat.size});
 if(req.method==='HEAD')return res.end();
 pipeline(fs.createReadStream(file,{highWaterMark:256*1024}),res,()=>{});
 }catch{if(res.headersSent)res.destroy();else fail()}
}
for(const port of (stage?[mainPort]:[8793,8792,8791,8789])){
 const s=http.createServer(route);
 s.on('error',e=>{console.error(port,e.code);if(port===mainPort)process.exit(1)});
 s.listen(port,'127.0.0.1',()=>console.log('Ready http://127.0.0.1:'+port+'/'));
}
