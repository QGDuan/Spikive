"""Second train-only plane sweep after verified multi-round camera registration."""
from stereo import *
import stereo
def full(s):
    p,c=read_plan(s);v=CONFIG['d_'+s]
    frames=calibrated(s,c,p,v['train'])
    addframes(s,c,frames,'_final')
    assert not set(v['held']+v['unused'])&frames.keys()
    return p,{i:c[i] for i in frames},frames
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--scenes',nargs='+',default=SCENES,choices=SCENES)
    a.add_argument('--width',type=int,default=384)
    a.add_argument('--count',type=int,default=96)
    a.add_argument('--max',type=int,default=330000)
    args=a.parse_args();cv2.setNumThreads(1);torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.14)
    stereo.load=full
    with torch.no_grad():
        wait=list(args.scenes)
        while wait:
            for s in wait.copy():
                f=N/'data'/('d_'+s)
                if (f/'camera_final.json').exists() and (f/'extra_final.npz').exists():
                    generate(s,args,output='seeds_final')
                    torch.cuda.empty_cache();wait.remove(s)
            if wait:time.sleep(5)

