import sys
from pathlib import Path
import more_sfm
from regions import SPECS
if __name__=='__main__':
    more_sfm.SPECS.update(SPECS)
    more_sfm.main(Path(sys.argv[1]).resolve(), list(SPECS))
