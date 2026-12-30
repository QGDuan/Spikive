from pathlib import Path
import sys
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'free/code'))
import score_dev
score_dev.U31=T/'association'
score_dev.dev(sys.argv[1])

