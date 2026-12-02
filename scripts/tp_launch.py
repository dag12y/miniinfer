"""Launch both ranks in the experiment stage's process group for bounded cleanup."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main():
    module, *args = sys.argv[1:]
    if module not in {"scripts.tp_probe", "scripts.profile_cuda"}:
        raise ValueError("Expected the TP probe or profiler")
    ranks = []
    with tempfile.TemporaryDirectory() as directory:
        uri = (Path(directory) / "store").as_uri()
        try:
            for rank in range(2):
                env = dict(os.environ, LOCAL_RANK=str(rank), RANK=str(rank), WORLD_SIZE="2",
                           MINIINFER_DIST_INIT=uri)
                ranks.append(subprocess.Popen([sys.executable, "-m", module, *args], env=env))
            while True:
                codes = [p.poll() for p in ranks]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f"TP2 rank exits {codes}")
                if codes == [0, 0]:
                    return
                time.sleep(0.1)
        finally:
            for p in ranks:
                if p.poll() is None:
                    p.kill()
                p.wait()


if __name__ == "__main__":
    main()
