from budget import *
S=O/'gsn-v02-budget-release/ray'
LIVE=O.parent/'local-gsn/current'
ROUNDS=['matched']
PRIOR=['w14','clean']
def save(p,v):write(p,v)
def sha(a):return hashlib.sha256(a if isinstance(a,bytes) else np.ascontiguousarray(a)).hexdigest()
