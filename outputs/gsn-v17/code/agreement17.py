"""Intersect positive transitivity evidence with responses from the same native encoder."""
from fit17 import *
def train(sc,t):
    key=job(sc,t);path=R/f'agree/{key}.npz'
    base=np.load(X/f'compact/spread/{key}.npz')['gain'].astype('f')/255
    lift=np.load(R/f'ranges/{key}.npz')['link']
    view=np.load(R/f'contrast/{key}.npz')['budget']
    assert sha(lift)==meta(Z/'train/ranges'/key)['link']
    assert sha(view)==meta(Z/'train/contrast'/key)['budget']
    delta=lift.astype('f')/255-base
    assert delta.min()>=0
    # Estimate a Bernoulli continuation rate from the supervised-by-self training views.
    exposure=view.astype('f')/255
    correction=delta*exposure
    contact=base+correction
    assert contact.max()<=1 and np.isfinite(contact).all()
    def sharp(x):return x**2/(x**2+(1-x)**2)
    prior=meta(R/'stage'/key)['weights'][1]
    current=1.5*prior*(sharp(contact)-sharp(base))
    package=dict(positive=np.rint(255*contact).astype('u1'),confirm=np.clip(np.rint(current*32),-127,127).astype('i1'))
    receipt=dict(scene=sc,teacher=t,lift=sha(lift),exposure=sha(view),positive=sha(package['positive']),confirm=sha(package['confirm']),links_changed=int((package['positive']!=np.rint(255*base)).sum()),gates_changed=int((package['confirm']!=0).sum()))
    (Z/'train/agree'/f'{key}.json').write_text(json.dumps(receipt))
    with path.with_suffix('.tmp').open('wb')as h:np.savez_compressed(h,**package)
    path.with_suffix('.tmp').replace(path)
    print(key,receipt['links_changed'])
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    (R/'agree').mkdir(exist_ok=True);(Z/'train/agree').mkdir(exist_ok=True)
    with ThreadPoolExecutor(4)as p:list(p.map(lambda x:train(*x),[(s,t)for t in FIELDS for s in SCENES]))
