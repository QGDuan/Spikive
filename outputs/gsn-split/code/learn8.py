from select8 import *
def learn(name,native):
 key=name+('_native' if native else '')
 path=TMP/'fit'/key;dest=MODELS/key
 for p in path,dest:p.mkdir(exist_ok=True,parents=True)
 for sc in plan:
  if not(path/f'cand_{sc}.npz').is_file():
   z=open_scene(sc,name,native)
   examples(z,path)
   del z;gc.collect()
 train(path,dest)
if __name__=='__main__':
 learn(sys.argv[1],'native'in sys.argv)
