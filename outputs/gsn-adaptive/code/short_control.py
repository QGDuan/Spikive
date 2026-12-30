"""Additional corrected 1,500-step replicas. No previously reported checkpoint is overwritten."""
import time,subprocess,sys
from pathlib import Path
from stage import W,OUT,ROOT,STEPS,stage
def run(sc,task):
    STEPS[sc]=1500
    if task=='train':
        from train_extended import run as train
        train(sc,'short')
    else:stage(task,'short',sc)
if __name__=='__main__':
    if len(sys.argv)>1:run(*sys.argv[1:])
    else:
        for sc in ['lounge','horse','bonsai','garden']:
            if (OUT/f'metrics/results_short_{sc}.csv').exists():continue
            for task in ['train','contacts','graph','time','eval']:
                print('begin',sc,task,flush=True)
                with open(W/f'logs/{task}-short-{sc}.log','w')as f:
                    q=subprocess.run([sys.executable,'-u',__file__,sc,task],stdout=f,stderr=subprocess.STDOUT)
                print('exit',sc,task,q.returncode,flush=True)
                if q.returncode:break
