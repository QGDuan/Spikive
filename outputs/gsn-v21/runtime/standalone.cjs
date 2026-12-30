'use strict';
// Native, single-model, self-contained reader. No test cases or trained models
// from another branch are needed in this process.
const boot=performance.now();
const fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const root=__dirname, index=JSON.parse(fs.readFileSync(root+'/index.json'));
const [scene,teacher]=process.argv.slice(2);
assert.equal(scene,index.scene,'scene mismatch');assert.equal(teacher,index.teacher,'model mismatch');
assert.equal(index.method,'U21');assert.equal(index.state,'Support21');
for(const [name,digest]of Object.entries(index.sha256)){
   assert(/^[A-Za-z0-9_.-]+$/.test(name));
   const file=root+'/'+name;
   assert(fs.lstatSync(file).isFile());
   assert.equal(crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex'),digest,name);
}
const net=require('./bind.cjs').open(root,'U21',require('./nativefield.cjs')),arm=net.bind('Support21');
assert.equal(arm.meta.teacher,teacher);assert.equal(arm.meta.scene,scene);assert.equal(arm.meta.feature,index.feature);
const readline=require('node:readline').createInterface({input:process.stdin});
console.log(JSON.stringify({scene,teacher,model:index.model,feature:index.feature,ply:root+'/Support21.ply',method:'U21',startup:performance.now()-boot}));
readline.on('line',line=>{
  try{
    const p=JSON.parse(line);
    const needed=('view'in p)?['view','x','y']:('origin'in p)?['origin','direction','up','fx','fy']:['R','T','K','x','y'];
    const allow=new Set([...needed,'includeIds','includeOwners']);
    if(Object.keys(p).some(x=>!allow.has(x))||needed.some(k=>!(k in p)))throw Error('invalid prompt');
    console.log(JSON.stringify(arm.query(p)));
  }catch(err){console.log(JSON.stringify({error:err.message}))}
});
readline.on('close',net.verify);

