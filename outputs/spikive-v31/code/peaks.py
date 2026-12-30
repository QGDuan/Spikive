"""Keep an unchanged transmittance-peak control on the new optical model."""
from layers import *
for label in sys.argv[1:] or ['main','extra']:
 prefix=''if label=='main' else label+'-'
 root=T/'judge'
 while not(root/f'{prefix}new-seeds.json').is_file():time.sleep(4)
 new=js(root/f'{prefix}new-seeds.json');tab={}
 for s,ids in new.items():
  picks=js(T/f'metrics/{label}-picks/{s}.json')['after']['picks']
  assert ids==[x['id']for x in picks]
  tab[s]=[x['peak']for x in picks]
  assert all((j>=0)==(k>=0) for j,k in zip(tab[s],ids))
 save(root/f'{prefix}peak-seeds.json',tab)
 print(label,sum(len(z)for z in tab.values()),flush=True)

