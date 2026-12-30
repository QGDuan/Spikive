"""Separate retrospective re-read of the original panel. No annotations or projections."""
from ranked import *
from train import train_guard
import gc
@t.inference_mode()
def run():
    folder=T/'supplement/replay';folder.mkdir(exist_ok=True)
    for s,ii in read(T/'judge/new-seeds.json').items():
        dst=folder/f'{s}.json'
        if dst.exists():continue
        net=Ranked(s,read(T/f'runtime/{s}.json'));out=[]
        for q,i in enumerate(ii):
            m=net.multi([(i,1)],'V33','score');h=m['hierarchy']
            out.append(dict(q=q,scene=s,seed=i,sha=m['sha'],n=m['fired'],ms=m['service_ms'],**h))
        save(dst,out)
        print(s,flush=True)
        del net;gc.collect();t.cuda.empty_cache()
def guard(event,args):
    if event=='open'and isinstance(args[0],str) and any(w in args[0]for w in ('/references/','/reference_lock','/objects.json','/images.csv','/novelty.csv','/tasks/','/enrolled.csv','/predictions/','/eval/','/confirm/','/views.csv','/points.csv')):raise PermissionError(args[0])
if __name__=='__main__':sys.addaudithook(guard);setup();run()

