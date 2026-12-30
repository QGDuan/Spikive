// All angular and log-scale inputs in the web geometry are bytes.
// Precompute their double-precision values once per geometry decode.
const angle13=(()=>{
 const f=fn=>Float64Array.from({length:256},(_,i)=>fn(i));
 return {
  azc:f(i=>Math.cos(i*Math.PI/128)),azs:f(i=>Math.sin(i*Math.PI/128)),
  thc:f(i=>Math.cos(i*Math.PI/510)),ths:f(i=>Math.sin(i*Math.PI/510)),
  rzc:f(i=>Math.cos(i*Math.PI/256)),rzs:f(i=>Math.sin(i*Math.PI/256))
 }
})();
