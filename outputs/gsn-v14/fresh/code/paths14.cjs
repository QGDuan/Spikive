'use strict';
const path=require('node:path');
module.exports=function(rev,location){
 const slot=['12','13','14','14A','14B','14C','14D','14E','14F'].indexOf(rev);
 if(slot<0)throw Error('invalid revision');
 const ray=path.resolve(location||path.join(__dirname,'../../../gsn-v'+rev+'/ray'));
 return {ray,port:18821+slot};
};
if(require.main===module){
 const {ray,port}=module.exports(process.argv[2],process.argv[3]);
 console.log(port);console.log(ray);
}
