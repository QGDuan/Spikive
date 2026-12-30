"""Run the historical single-teacher, single-field bank fits in an empty workspace."""
from pathlib import Path
import sys,os,torch
import ensembles12 as cue,syn12 as syn,fit12 as f,fusion12 as vote
import release_fit12 as fit, self12_fit as heat,self12_multi as multi
K=Path(os.environ['K'])
fit.heat=K/'heat'
import spatial12,groups12,calibrate12
for mod in [spatial12,groups12,cue,syn,f,vote,fit,calibrate12]: mod.Z=K
heat.pub=multi.pub=K/"ply"
assert heat.tmp==fit.heat and f.R==K
def main(which):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30)
    if which=='cues':
        assert not cue.multi
        for s in f.plan:cue.compress(s,'sam2')
        for s in f.plan:syn.train(s,'sam2',['assoc','contrast'])
    elif which=='links':
        for kind in ['spatial','native']:
            for s in f.plan:f.training(s,'sam2',kind)
        for s in f.plan:vote.calc(s,'sam2',['vote'])
        torch.set_num_threads(1)
        with torch.no_grad():
            for s in f.plan:
                heat.run(s,'sam2',24,8)
                torch.cuda.empty_cache()
            for s in f.plan:
                multi.run(s,'sam2',(.5,4.,2.),'h')
                torch.cuda.empty_cache()
        for s in f.plan:
            fit.fit_one(s,'sam2','linked')
            print('linked',s,flush=True)
    else:raise ValueError(which)
if __name__=='__main__':main(sys.argv[1])
