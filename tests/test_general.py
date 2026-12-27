import numpy as np

from pobm.obm.general import OverallGeneralMeasures


def test_mad_is_median_absolute_deviation():
    signal = np.tile([85.0, 94.0, 95.0, 96.0, 97.0], 5)

    # The median is 95. The absolute deviations are 10, 1, 0, 1, 2 per block.
    assert OverallGeneralMeasures().compute(signal).MAD == 1.0
