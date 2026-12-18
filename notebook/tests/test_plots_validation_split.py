import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import plots_synthetic_helpers as H  # noqa: E402


def test_val_boundary_from_meta(tmp_path):
    f = tmp_path / 'run_meta.json'
    t = [1.0, 2.0, 3.0, 4.0, 5.0]
    f.write_text(json.dumps({'esmda': {'n_train_surveys': 3}}))
    assert H.val_boundary(str(f), t) == 3.5                       # between survey 3 (3 h) and 4 (4 h)
    f.write_text(json.dumps({'esmda': {}}))
    assert H.val_boundary(str(f), t) is None                      # run without --n-val
    assert H.val_boundary(str(tmp_path / 'nope.json'), t) is None
    f.write_text(json.dumps({'esmda': {'n_train_surveys': 5}}))
    assert H.val_boundary(str(f), t) is None                      # nothing held out


def test_split_means_train_vs_val():
    sc = pd.DataFrame({'rmse': [1.0, 1.0, 3.0, 3.0], 'coverage': [.9] * 4, 'crps': [1.] * 4, 'spread_skill': [1.] * 4},
                      index=[1.0, 2.0, 3.0, 4.0])
    out = H.split_means(sc, 2.5)
    assert out['rmse_train'] == 1.0 and out['rmse_val'] == 3.0
    assert np.isnan(H.split_means(sc, 10.0)['rmse_val'])          # nothing after the boundary
