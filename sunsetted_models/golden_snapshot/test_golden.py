"""ARCHIVED (sunsetted): no longer run as part of tests/. Kept for reference.

Golden snapshot: about 580 exact outputs of every agent and component must not change.

    python sunsetted_models/golden_snapshot/test_golden.py        (about 30 s on 10 cores)

See sunsetted_models/golden_snapshot/golden/probes.py. A failure means the code's behavior changed: either a bug,
or an intended change, in which case re-record sunsetted_models/golden_snapshot/golden/golden.json deliberately.

The comparison is bit for bit, so it only means something in the environment the
snapshot was recorded in (sunsetted_models/golden_snapshot/golden/environment.json; recreate it with
environment.yml). With other numpy/scipy/pandas versions, rounding differs and can
even flip a campaign's decisions, so the test skips and says why.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def environment_mismatch():
    import numpy, pandas, scipy
    ref = json.load(open(os.path.join(HERE, "golden", "environment.json")))
    have = {"python": ".".join(map(str, sys.version_info[:2])), "numpy": numpy.__version__,
            "scipy": scipy.__version__, "pandas": pandas.__version__}
    return {k: (ref[k], v) for k, v in have.items() if ref[k] != v}


def test_golden_snapshot_is_reproduced_exactly():
    diff = environment_mismatch()
    if diff:
        msg = "golden snapshot skipped: not the reference environment (" + ", ".join(
            f"{k} {want} needed, {got} found" for k, (want, got) in diff.items()) + "); see environment.yml"
        try:
            import pytest
            pytest.skip(msg)
        except ImportError:
            print(msg)
            return "skipped"
    env = {k: v for k, v in os.environ.items() if k != "AUTOLAB_RESULTS"}
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "golden", "probes.py"), "--check"],
                       capture_output=True, text=True, env=env)
    print(r.stdout[-2000:])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


if __name__ == "__main__":
    if test_golden_snapshot_is_reproduced_exactly() != "skipped":
        print("ok test_golden_snapshot_is_reproduced_exactly")
