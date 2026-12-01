"""The 'fast' method with rasters in a projected CRS.

The big raster's pixel size was the raster's pixel size scaled by a
metres-per-degree ratio, as if every raster were in degrees: a raster
in metres gave a big raster one row tall, and meshdata() failed.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from ocsmesh import Hfun


def _write_utm_raster(path):
    """Sea west, land east; 200 m pixels, UTM zone 18 (New Jersey)."""
    res, width, height = 200.0, 150, 120
    cols = np.arange(width)[None, :].repeat(height, axis=0)
    z = np.where(cols < width // 2, -40.0, 5.0).astype('float32')
    with rasterio.open(path, 'w', driver='GTiff', width=width,
                       height=height, count=1, dtype='float32',
                       crs='EPSG:32618', nodata=-99999.0,
                       transform=from_origin(560000.0, 4430000.0,
                                             res, res)) as dst:
        dst.write(z, 1)
    return str(path)


class TestFastProjectedRaster(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = _write_utm_raster(Path(cls.tmp.name) / 'utm.tif')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _hfun(self, method):
        # 'serial': every MPI rank its own collector
        hfun = Hfun([self.path], hmin=100, hmax=3000, nprocs=1,
                    method=method, execution_mode='serial')
        hfun.add_constant_value(2000, upper_bound=-20)
        hfun.add_constant_value(500, lower_bound=-20)
        return hfun

    def test_big_raster_resolution(self):
        hfun = self._hfun('fast')
        with tempfile.TemporaryDirectory() as out:
            big = hfun._create_big_raster(out)  # pylint: disable=W0212
            res = abs(big.src.transform[0])
            shape = big.src.shape
            del big
        # the raster's own 200 m pixels (hmin / 2 = 50 m is finer)
        self.assertAlmostEqual(res, 200.0, delta=1.0)
        self.assertGreater(min(shape), 100)

    def test_fast_matches_exact(self):
        stats = {}
        for method in ('exact', 'fast'):
            values = self._hfun(method).meshdata().values.ravel()
            stats[method] = (len(values), np.sum(values == 500))
        self.assertGreater(stats['fast'][1], 0)
        np.testing.assert_allclose(stats['fast'], stats['exact'], rtol=0.1)


if __name__ == '__main__':
    unittest.main()
