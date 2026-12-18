"""restore_zone: CATHY's preprocessor overwrites prepro/zone with 1s; the HC band must be written again afterwards."""
import numpy as np

import model_config as MC


class _Fake:
    def __init__(self):
        self.zone = None

    def update_zone(self, z):
        self.zone = np.asarray(z)


def test_hc_band_is_written_again():
    f = _Fake()
    z = MC.restore_zone(f, 'HC')
    assert f.zone is not None and set(np.unique(f.zone)) == {1, 2}
    assert np.array_equal(f.zone, z) and np.array_equal(f.zone, MC.zones_array(MC.get_case('HC')))


def test_nc_is_a_noop():
    f = _Fake()
    assert MC.restore_zone(f, 'NC') is None and f.zone is None
