'use strict';
// Integrate four physical subpixels of incident radiance into one display
// pixel. This pass only filters RGB. The native, single-ray ID stays intact.
(function(host){
 function integrate(raster,w,h){
  if(raster.length!==16*w*h)throw Error('超采样尺寸不一致');
  const rgb=new Uint8ClampedArray(4*w*h);
  for(let y=0;y<h;y++){
   let i=y*16*w,j=y*4*w;
   for(let x=0;x<w;x++,i+=8,j+=4){
    const k=i+8*w;
    for(let c=0;c<3;c++)rgb[j+c]=(raster[i+c]+raster[i+4+c]+raster[k+c]+raster[k+4+c])*.25;
    rgb[j+3]=255
   }
  }
  return rgb
 }
 function expand(j){
  const {w,h,focal,camera,dx0,dy0}=j;
  // Each subpixel is one raster sample, with the original covariance and
  // screen-space camera ray. Only pixel units and Nyquist support change.
  return {...j,w:2*w,h:2*h,focal:2*focal,dx0:2*dx0,dy0:2*dy0,
    camera:{...camera,trainingSize:[w*2,h*2]}}
 }
 host.Integrate32={integrate,expand};
 if(typeof module!=='undefined'&&module.exports)module.exports=host.Integrate32
})(globalThis)
