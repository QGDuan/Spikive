from pathlib import Path
p=Path('ray/index.html')
s=p.read_text().replace('<option value="rgb">渲染颜色</option>', '<option value="rgb">渲染颜色</option><option value="kernel">传播方向核</option>')
p.write_text(s)
p=Path('ray/surface14.js')
s=p.read_text().replace('(function(){','(function(){')
s=s.replace('function initSurface14',"""// Addition theorem: (1+t)^3 = 2 P0 + 3.6 P1 + 2 P2 + 0.4 P3.
// Dividing by the sampling-density field avoids amplifying dense directions.
function kernelSH14(records){
 const num=new Array(16).fill(0),den=num.slice(),bands=[2,3.6,2,.4];
 for(const [x,y,z,w] of records){
   const ylm=Y10(x,y,z);
   for(let j=0;j<16;j++){
     const l=Math.floor(Math.sqrt(j)),t=4*Math.PI*bands[l]*ylm[j]/(2*l+1);
     num[j]+=w*t;den[j]+=t
   }
 }
 return [num,den]
}
function initSurface14""")
s=s.replace("const rgb=mode.value==='rgb',coeff=rgb?data.rgb:[data.fan.sh]", "const rgb=mode.value==='rgb',kernel=mode.value==='kernel',coeff=rgb?data.rgb:kernel?kernelSH14(data.fan.kernel):[data.fan.sh]")
s=s.replace('  const intensity=values.map',"""  if(kernel)for(const pair of values)pair[0]=pair[1]>1.e-8?sat(pair[0]/pair[1]):0;
  const intensity=values.map""")
s=s.replace('v.map(t=>sat(t)*255):v[0]<0?', 'v.map(t=>sat(t)*255):kernel?[52+185*r*r,112+105*r,219-125*r*r]:v[0]<0?')
s=s.replace("  $('terms14').textContent=", """  if(kernel)$('legend14').innerHTML='<span style="color:#7bb3f8">● 弱</span><span style="color:#fbd998">● 强</span><span>局部 12 个高斯 · 峰值 '+max.toFixed(3)+'</span>';
  $('terms14').textContent=""")
s=s.replace("(rgb?'沿相机", "(kernel?'先用 (1 + u·v)³ 对邻居的突触强度加权，再除以方向采样密度。下方两列为分子和分母，截断后显示值限于 0 到 1。近邻直通和远端边另计。':rgb?'沿相机")
s=s.replace("mode.options[0].disabled=!fan;", "mode.options[2].disabled=!fan?.kernel;mode.options[0].disabled=!fan;")
p.write_text(s)
