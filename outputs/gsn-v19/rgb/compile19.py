"""Reuse FHGS's native contribution tracing, building only in a private scratch directory."""
from pathlib import Path
import os
import optical_kernel as k
k.RUN=Path(os.environ['R'])/'compile'
if __name__=='__main__': k.compile_plugin()
