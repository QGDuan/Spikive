"""Exact competing stimulus scores for model-level response marginalization. Encoder values untouched."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'raw/code'))
from fit import *
Y=R/'energy'
for s,te in TAGS:
 tag=f'{s}_{te}';tic=time.monotonic()
 raw,table,flags,best,tokenhash=rows(s,te)
 tokens,obs,bits,chosen=map(device,(raw,table,flags,best(ALL)))
 rival=device(np.load(D/f'graph/{tag}_rivals.npy'))
 dest=t.empty(rival.shape,device='cuda',dtype=t.float32)
 assert lib.calculate(tokens.data_ptr(),raw.shape[1],obs.data_ptr(),bits.data_ptr(),chosen.data_ptr(),ALL,None,rival.data_ptr(),5,rival.numel(),dest.data_ptr(),t.cuda.current_stream().cuda_stream)==0
 values=dest.cpu().numpy()
 h=read(D/f'learned/{tag}.json')
 assert h['tokens']==tokenhash and h['lookup']==sha(table)
 assert hd(D/f'learned/{tag}.npz')==h['file']
 avg=np.maximum(values,0).sum(1)/np.maximum((values>=0).sum(1),1)
 with np.load(D/f'learned/{tag}.npz')as z:assert np.allclose(avg,z['opposition'],atol=1.e-6)
 np.save(Y/f'models/{tag}.npy',values)
 print(tag,round(time.monotonic()-tic,3),flush=True)
