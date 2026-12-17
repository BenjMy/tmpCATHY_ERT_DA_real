"""Dry run of nb5_DA_ERT_soil3D_nc.py (tests/nb5_dryrun_script.py), OPT-IN and in a subprocess.

The script executes nb5 with stubbed I/O; it needs pyCATHY, pyvista and pygimli, and a native crash inside them (e.g. pygimli
reading a stub mesh) must not take pytest down. Enable with NB5_DRYRUN=1.
"""
import os
import subprocess
import sys

import pytest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nb5_dryrun_script.py')


@pytest.mark.skipif(os.environ.get('NB5_DRYRUN') != '1', reason='opt-in: NB5_DRYRUN=1 (runs nb5 with stubs, needs pyCATHY + pygimli)')
def test_nb5_dryrun_in_subprocess():
    r = subprocess.run([sys.executable, SCRIPT], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, f"rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
