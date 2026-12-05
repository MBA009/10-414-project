import os, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
# "sparse" is imported as a top-level package so the CSR/kernel tests need no needle install
sys.path.insert(0, str(ROOT / "python" / "needle"))
# needle itself (for ops.py): the repo's python/ dir once needle's core lives there, or a
# separate checkout given by NEEDLE_HOME, e.g. NEEDLE_HOME=~/hw4/python pytest tests
sys.path.insert(1, str(ROOT / "python"))
if os.environ.get("NEEDLE_HOME"):
    sys.path.insert(1, os.path.expanduser(os.environ["NEEDLE_HOME"]))