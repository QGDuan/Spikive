'use strict';
const wt=require('node:worker_threads'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const file=wt.workerData.file;
global.self=global;
global.location={href:file};
global.importScripts=s=>vm.runInThisContext(fs.readFileSync(path.join(path.dirname(file),s),'utf8'),{filename:s});
let posted=0;
global.postMessage=(x,t)=>wt.parentPort.postMessage({...x,childJobs:posted},t);
Object.defineProperty(global,'navigator',{value:{hardwareConcurrency:wt.workerData.hc,deviceMemory:wt.workerData.mem}});
global.Worker=class {
 constructor(file){
  if(wt.workerData.noNested)throw Error("Nested workers unavailable");
  this.worker=new wt.Worker(__filename,{workerData:{...wt.workerData,file}});
  this.worker.on('message',data=>this.onmessage?.({data}));this.worker.on('error',e=>this.onerror?.({message:e.message,preventDefault(){}}))
 }
 postMessage(x,t){posted++;this.worker.postMessage(x,t)}
 terminate(){return this.worker.terminate()}
}
vm.runInThisContext(fs.readFileSync(file,'utf8'),{filename:file});
wt.parentPort.on('message',data=>self.onmessage({data}));
