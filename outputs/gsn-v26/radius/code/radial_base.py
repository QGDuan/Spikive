"""Only raw native slots and unlabeled physical coordinates. No prior model parameters."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]/'raw/code'))
from direct import *
Y=R/'radius'
ARMS=['Radius','Span']
def graph(tag,method):
 if method=='Radius':
  with np.load(D/f'graph/{tag}.npz')as z:return z['g']
 assert method=='Span'
 return np.load(Y/f'graph/{tag}.npy')
