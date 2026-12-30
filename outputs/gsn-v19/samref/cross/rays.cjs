'use strict';
const fs=require('node:fs'),p=require('node:path'),a=require('node:assert/strict');
const native=require('../../../gsn-v18/robot/picker.node');
const {boot,sha}=require('../../../gsn-v18/robot/webfield.cjs');
const {pixelRay}=require('../../runtime/camera.cjs');
const query=JSON.parse(fs.readFileSync(process.argv[2]));
const out=[];
for(const [scene,rows]of Object.entries(query)){
  const registry=new Map(boot.catalog[scene].map(c=>[c.view,c]));
  function project(X,c){
    const p=[0,1,2].map(i=>X[0]*c.R[i*3]+X[1]*c.R[i*3+1]+X[2]*c.R[i*3+2]+c.T[i]);
    return [p[0]*c.K[0]/p[2]+c.K[2]-.5,p[1]*c.K[1]/p[2]+c.K[3]-.5,p[2]]
  }
  for(const teacher of ['sam1','sam2','dinov3','radio'])for(const geom of ['U14','U16']){
    const name=p.join(geom==='U14'?p.resolve(__dirname,'../../../gsn-v14/ply'):'/dev/shm/gsn18/ply',scene,teacher);
    const m=JSON.parse(fs.readFileSync(name+'.json')),b=fs.readFileSync(name+'.ply');
    a.equal(sha(b),m.ply_sha);
    const tree=native.prepare(b.subarray(m.header));
    for(const {x,y,src,q,views} of rows){
      const srcCam=registry.get(src),ray=pixelRay({view:src,x,y},registry);
      const [seed,w,runner,z,zc,filtered]=native.pick(tree,ray.frame,false);
      a(seed>=0);
      // EWA screen filter winners have no uniquely determined surface depth.
      const d=filtered?zc:z;
      const X=[0,1,2].map(i=>ray.origin[i]+d*((x+.5-srcCam.K[2])/srcCam.K[0]*srcCam.R[i]+(y+.5-srcCam.K[3])/srcCam.K[1]*srcCam.R[3+i]+srcCam.R[6+i]));
      const check=project(X,srcCam);
      a(Math.hypot(check[0]-x,check[1]-y)<1e-5);
      for(const view of views){
         if(view===src)continue;
         const c=registry.get(view),[u,v,depth]=project(X,c);
         const tx=Math.round(u),ty=Math.round(v),inside=depth>=.2&&tx>=0&&ty>=0&&tx<c.size[0]&&ty<c.size[1];
         let peak=-1,pt=-1,tw=0,td=0,tfilter=-1;
         if(inside){
            const probe=Float64Array.from([...c.R,...c.T,...c.K,u,v]);
            pt=native.pick(tree,probe,false)[0];
            const vals=native.pick(tree,pixelRay({view,x:tx,y:ty},registry).frame,false);
            peak=vals[0];tw=vals[1];td=vals[3];tfilter=vals[5];
         }
         out.push({scene,teacher,geom,q,x,y,src,view,seed,w,d,filtered,X0:X[0],X1:X[1],X2:X[2],u,v,depth,tx,ty,
           inside:+inside,continuous:pt,peak,tw,td,tfilter,matched:+(peak===seed),
           strict:+(peak===seed&&pt===seed&&!filtered&&!tfilter)})
      }
    }
  }
  console.log(scene,out.length);
}
fs.writeFileSync(process.argv[3],JSON.stringify(out));

