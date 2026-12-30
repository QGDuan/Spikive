"""Pick against the current topology, route once through the current field's U16 IDs."""
from start import *
import sys
BRANCHES=()
def prime(s,t):
    state=meta(J/f'metrics/fits/{job(s,t)}.state.json')
    ids=np.argsort([r['core']for r in state['records']],kind='stable')
    return [state['stimulus'][i] for i in ids[np.linspace(0,len(ids)-1,12).astype(int)]]
