from pathlib import Path
z=Path(__file__).resolve().parents[1]
b=(z/'code/spikebench11.cjs').read_text()
b=b.replace('  const sha=hash(bytes(f));','''  if(tag.includes("H6")){
    if(teacher==="sam2"){f=exact.f;fieldPly=ply_sha}
    if(teacher==="dinov3"){
      f=unit(load('/dev/shm/gsn11/dino11/features/'+sc+'_LG.bin',Float32Array));fieldPly='LG/'+hash(bytes(f));
    }
  }
  if(tag.includes('H7perm')){
    // Shuffle entire rows (the frozen channel geometry remains unchanged).
    const copy=f.slice();for(let ix=0;ix<n;ix++){
      const j=n-ix-1;
      for(let k=0;k<32;k++)f[ix*32+k]=copy[j*32+k];
    }
  }
  const sha=hash(bytes(f));''')
(z/'code/controls11.cjs').write_text(b)
