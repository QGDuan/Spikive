from pathlib import Path
z=Path(__file__).resolve().parents[1]
s=(z/'code/q11.js').read_text()
s=s.replace("attn=kind.startsWith(\"att\")","attn=true")
s=s.replace("const num=kind==='att1'?1:kind==='att3'?3:kind==='att16'?16:8;","const num=kind.endsWith('1')?1:kind.endsWith('3')?3:8;")
s=s.replace("if(!valid[j]||!codes[j])continue;", """if(!valid[j]||!codes[j])continue;
   const r=V[i*K+codes[seed]]/255;
   if(r<=0)continue;""")
s=s.replace("let d=kind==='attNoXYZ'?0:Math.log1p(m);","let d=-Math.log(r)+(kind.startsWith('q')?0:Math.log1p(m));")
s=s.replace("if(kind!=='attXYZ')d+=","if(!kind.startsWith('x'))d+=")
s=s.replace("if(kind!=='attF')d+=2*(1-syn(seed,j));","if(!kind.startsWith('a'))d+=2*(1-syn(seed,j));")
s=s.replace("const w=1/(best[k]+1e-6);","const w=kind.startsWith('s')?Math.exp(-best[k]):1/(best[k]+1e-6);")
s=s.replace('post[h]/=(255*tt)','post[h]/=(255*tt||1)')
s=s.replace("paired=codes[seed]&&codes[j]","paired=codes[seed]&&post[codes[seed]]>0&&codes[j]")
s=s.replace("if(codes[seed]){done","if(codes[seed]&&post[codes[seed]]>0){done")
(z/'code/q2.js').write_text(s)
