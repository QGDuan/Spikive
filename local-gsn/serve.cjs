'use strict';
// Dedicated loopback server. Serve only the selected static release. Old bookmarks keep their query.
const fs=require('node:fs'),http=require('node:http'),path=require('node:path'),{pipeline}=require('node:stream');
const mime={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'application/javascript; charset=utf-8','.json':'application/json; charset=utf-8','.wasm':'application/wasm','.png':'image/png','.ico':'image/x-icon','.webp':'image/webp','.jpg':'image/jpeg','.bin':'application/octet-stream'};
const preview33=process.argv.includes('--stage-v33');
const preview32=process.argv.includes('--stage-v32');
const preview30=process.argv.includes('--stage-v30');
const stage=preview33||preview32||preview30||process.argv.includes('--stage-v29'), mainPort=preview33?18733:preview32?18732:preview30?18730:stage?18729:8793;
const current=path.join(__dirname,preview33?'../outputs/gsn-v33/studio/ray':preview32?'../outputs/gsn-v32/studio/ray':preview30?'../outputs/gsn-v29/upgrade/ray':stage?'../outputs/gsn-v29/ray':'current');
const free30=require('./v30.cjs');
const decode33=require('./v33.cjs');
const decode28=require('./v28.cjs'),decode29=require('./v29.cjs');
const releases=fs.realpathSync(path.join(__dirname,'../outputs'));
function route(req,res){
 const fail=(s=404)=>{res.writeHead(s,{'Cache-Control':'no-store'});res.end()};

 if(!/^(localhost|127\.0\.0\.1):\d+$/.test(req.headers.host||''))return fail(400);
 try{
 const u=new URL(req.url,'http://127.0.0.1');
 const production33=path.join(releases,'gsn-v33s-release','ray');
 if(req.socket.localPort===mainPort&&u.pathname.startsWith('/api/free33/')){
   if(fs.realpathSync(current)!==production33)return fail();
   res.gsnRelease='gsn-v33s-release';
   return require('../outputs/spikive-v33/code/v33s.cjs')(req,res,u.pathname.slice('/api/free33/'.length))
 }
 const production32=path.join(releases,'gsn-v32c-release','ray');
 if(req.socket.localPort===mainPort&&u.pathname.startsWith('/api/free32/')){
   if(![production32,production33].includes(fs.realpathSync(current)))return fail();
   res.gsnRelease=path.basename(path.dirname(fs.realpathSync(current)));
   return require('../outputs/spikive-v32/code/v32c.cjs')(req,res,u.pathname.slice('/api/free32/'.length))
 }
 const production31=path.join(releases,'gsn-v31-release','ray');
 if(req.socket.localPort===mainPort&&u.pathname.startsWith('/api/free31/')){
   if(![production31,production32,production33].includes(fs.realpathSync(current)))return fail();
   res.gsnRelease=path.basename(path.dirname(fs.realpathSync(current)));
   return require('../outputs/spikive-v31/code/v31c.cjs')(req,res,u.pathname.slice('/api/free31/'.length))
 }
 const production30=path.join(releases,'gsn-v30-release','ray');
 if(req.socket.localPort===mainPort&&u.pathname.startsWith('/api/free30/')){
   const chosen=fs.realpathSync(current);
   if(![production30,production31,production32,production33].includes(chosen))return fail();
   res.gsnRelease=path.basename(path.dirname(chosen));
   return free30(req,res,u.pathname.slice('/api/free30/'.length))
 }
 if(req.socket.localPort===mainPort&&u.pathname.startsWith('/api/v28/')){
    const root=fs.realpathSync(current);
    if(preview33||preview32||preview30||['gsn-v30','gsn-v31','gsn-v32','gsn-v33','gsn-v34','gsn-v35'].some(v=>root===path.join(releases,v,'ray'))){
      res.gsnRelease=preview33?'gsn-v33':preview32?'gsn-v32':preview30?'gsn-v30':path.basename(path.dirname(root));
      return (['gsn-v33','gsn-v34','gsn-v35'].includes(res.gsnRelease)?decode33:decode29)(req,res,u.pathname.slice('/api/v28/'.length))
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
 const key='"'+stat.ino+'-'+stat.size+'-'+stat.mtimeMs+'"',immutable=/-[a-f\d]{12}(?:[a-f\d]{4}){0,2}(-\d+)?\.bin$/.test(rel);
 const headers={'Cache-Control':immutable?'public,max-age=31536000,immutable':'no-cache, must-revalidate','X-Content-Type-Options':'nosniff','Cross-Origin-Resource-Policy':'same-origin',ETag:key,'X-GSN-Release':preview33?'gsn-v33':preview32?'gsn-v32':preview30?'gsn-v30':path.basename(path.dirname(root))};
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
