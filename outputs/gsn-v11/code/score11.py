from pathlib import Path
z=Path(__file__).resolve().parents[1]
s=(z/'code/q3.js').read_text()
s=s.replace("kind.startsWith('d')","true").replace("kind.startsWith('s')?Math.exp(-best[k]):1/(best[k]+1e-6)","Math.exp(-best[k])")
s=s.replace("if(!kind.startsWith('x'))d+=","if(!kind.startsWith('x'))d+=")
s=s.replace('const u=dot(seed,j);','const u=dot(seed,j);')
s=s.replace("soft?.5*(v+u-threshold)+.5:v", "kind.startsWith('p')?v/(v+(1-v)*Math.exp(threshold-u)):v")
s=s.replace("1/3:.5","1/3:.5")
s=s.replace("   if(kind.startsWith('h'))d+=2*(1-syn(seed,j));","   if(kind.startsWith('h'))d+=2*(1-syn(seed,j));")
s=s.replace('const num=kind.endsWith(\'1\')?1:kind.endsWith(\'3\')?3:8;',"const num=kind.endsWith('1')?1:kind.endsWith('3')?3:kind.endsWith('5')?5:8;")
(z/'code/fusion11.js').write_text(s)
