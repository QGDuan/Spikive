"""Independent rerasterization of the retrained predictions on all reference cameras."""
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R.parent/'code'))
import gold14_score as g
g.Q=Path(sys.argv[1]) if len(sys.argv)>1 else R/'proof'
g.settings()
g.torch.cuda.set_per_process_memory_fraction(.15)
source=g.Q.parent/'ply'
g.evaluate(source if source.is_dir() else None)
