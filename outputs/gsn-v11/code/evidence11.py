from pathlib import Path
z=Path(__file__).resolve().parents[1]
j=(z/'code/q2.js').read_text()
j=j.replace("const r=V[i*K+codes[seed]]/255;","const r=V[i*K+codes[seed]]/255;")
j=j.replace("if(!kind.startsWith('a'))d+=2*(1-syn(seed,j));","if(kind.startsWith('h'))d+=2*(1-syn(seed,j));")
j=j.replace("const w=kind.startsWith('s')?Math.exp(-best[k]):1/(best[k]+1e-6);","const w=kind.startsWith('s')?Math.exp(-best[k]):1/(best[k]+1e-6);")
j=j.replace("if(!valid[j]||s<(strict?.67:.5))", "if(!valid[j]||s<(kind.startsWith('d')?1/3:.5))")
j=j.replace("needed[j]=s>=.67?4095:Math.ceil(4095*(1+(.67-s)/.17))","needed[j]=kind.startsWith('m')||s>=2/3?4095:Math.ceil(4095*(1+(2/3-s)/(kind.startsWith('d')?1/3:1/6)))")
j=j.replace('   const end=b;t++;','''   const end=b;t++;''')
# Association layers relay a single impulse to the next representative within and across response channels.
j=j.replace(' const done=new', ''' const links=kind.startsWith("l")?new Int32Array(n).fill(-1):null;
 if(links){
  const first=new Int32Array(K).fill(-1);
  for(let i=0;i<n;i++)if(valid[i]&&codes[i])first[codes[i]]=i;
  for(let c=1;c<K;c++){
   if(first[c]<0)continue;
   let id=first[c];
   for(let j=1;j<K;j++){
    if(first[j]<0||j===c||W[c*K+j]<128)continue;
    links[id]=first[j];id=local[row[id+1]-1]>>>12;if(id===first[c])break;
   }
  }
 }
 const done=new''')
j=j.replace('for(let k=row[id];k<row[id+1];k++){','for(let k=row[id]-(links&&links[id]>=0?1:0);k<row[id+1];k++){')
j=j.replace('const code=local[k],j=code>>>12','const code=k<row[id]?((links[id]<<12)|4095):local[k],j=code>>>12')
(z/'code/q3.js').write_text(j)
j=(z/'code/qbench11.cjs').read_text().replace("'./q11.js'","'./q3.js'").replace('levels!==17','levels!==16').replace('?17:11','?16:11')
i=j.index('  const revised=')
e=j.index('  const sha=hash(bytes(f))',i)
j=j[:i]+'''  const mode=tag.replace(/^(U0|W11)/,'');
  const file11=path.resolve(__dirname,'../ply/'+sc+'/'+teacher+'.ply'),mm=JSON.parse(fs.readFileSync(file11.replace('.ply','.json')));
  if(mm.n!==n||mm.geometry_sha!==keys[key].geometry_sha)throw Error('geometry');
  if(useWeb&&mm.ply_sha!==manifest[sc+'-'+teacher].plySha)throw Error('web ply');
  let fieldPly=mm.ply_sha,f;
  if(!useWeb){
    const bb=fs.readFileSync(file11);
    if(hash(bb)!==fieldPly)throw Error('hash');
    f=new Float32Array(n*32);
    for(let i=0;i<n;i++)for(let k=0;k<32;k++)f[32*i+k]=bb.readFloatLE(mm.header+440*i+244+4*k);
    if(hash(bytes(f))!==mm.feature_sha)throw Error('feature');
    unit(f)
  }else f=web.f;
'''+j[e:]
(z/'code/spikebench11.cjs').write_text(j)
