"""Global rasters (cut at one meridian) for domains across that meridian.

A global DEM such as GEBCO is stored in -180..180, cut at 180. A domain
across 180 needs both of its ends: the raster is read in the domain's
longitudes (a VRT, no data copied) before it is clipped. The results
must match the same DEM rolled to 0-360 beforehand
(``raster.roll_raster_lon``).

Run serially (serial, parallel) and under ``mpiexec -n 2`` or more (mpi).
"""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import MultiPolygon, Point, box

from ocsmesh import Geom, Hfun, MeshDriver, Raster
from ocsmesh.raster import roll_raster_lon
from tests.api import multitile

RES = 0.05
HMIN, HMAX = 2000.0, 20000.0
AOI_180 = box(177, -3, 183, 3)
# the same domain split at 180, in -180..180 longitudes
AOI_180_SPLIT = MultiPolygon([box(177, -3, 180, 3), box(-180, -3, -177, 3)])
ISLANDS = [(180.0, 0.0), (0.0, 0.0)]     # 2 x 2 degrees, on both seams


def _write_global(path, west=-180.0, extra_column=False, crs='EPSG:4326'):
    """Sea at -50 m with square islands (5 m) centred on ISLANDS."""
    width = int(round(360 / RES)) + (1 if extra_column else 0)
    height = int(round(10 / RES))
    x = west + RES * (np.arange(width) + 0.5)
    y = 5 - RES * (np.arange(height) + 0.5)
    lon, lat = np.meshgrid(x, y)
    z = np.full(lon.shape, -50.0, dtype='float32')
    for x0, y0 in ISLANDS:
        dx = (lon - x0 + 180.0) % 360.0 - 180.0
        z[(np.abs(dx) < 1.0) & (np.abs(lat - y0) < 1.0)] = 5.0
    with rasterio.open(path, 'w', driver='GTiff', width=width, height=height,
                       count=1, dtype='float32', crs=crs, nodata=-99999.0,
                       transform=from_origin(west, 5, RES, RES)) as dst:
        dst.write(z, 1)
    return str(path)


def _holes(geom):
    mp = geom.get_multipolygon()
    return [ring.bounds for poly in mp.geoms for ring in poly.interiors]


def _sizes(meshdata, lon, lat):
    """Size function of ``meshdata`` (linear) at EPSG:4326 points."""
    x, y = Transformer.from_crs('EPSG:4326', meshdata.crs,
                                always_xy=True).transform(lon, lat)
    interp = LinearNDInterpolator(meshdata.coords, meshdata.values.ravel())
    return interp(np.column_stack([x, y]))


def _add_coast(hfun):
    hfun.add_contour(level=0.0, expansion_rate=1e-4, target_size=HMIN)


class TestRasterRoll(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        d = Path(cls.tmp.name)
        cls.globe = _write_global(d / 'globe.tif')
        cls.grid_lines = _write_global(d / 'grid_lines.tif', extra_column=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_wraps_globe(self):
        self.assertTrue(Raster(self.globe).wraps_globe())
        self.assertTrue(Raster(self.grid_lines).wraps_globe())
        part = Raster(self.globe)
        part.clip(box(170, -3, 179, 3))
        self.assertFalse(part.wraps_globe())

    def test_roll_swaps_the_halves(self):
        raster = Raster(self.globe)
        before = raster.src.read(1)
        self.assertTrue(raster.roll_lon(0.0))
        self.assertTrue(str(raster.tmpfile).endswith('.vrt'))
        self.assertEqual(tuple(raster.src.bounds), (0.0, -5.0, 360.0, 5.0))
        half = before.shape[1] // 2
        np.testing.assert_array_equal(
            raster.src.read(1), np.hstack([before[:, half:], before[:, :half]]))
        self.assertFalse(raster.roll_lon(0.0))
        self.assertTrue(raster.roll_lon(-180.0))
        np.testing.assert_array_equal(raster.src.read(1), before)

    def test_roll_of_a_modified_raster(self):
        # a CRS given by the user makes a working copy first
        reference = Raster(self.globe)
        reference.roll_lon(0.0)
        raster = Raster(self.globe, crs='EPSG:4326')
        self.assertTrue(raster.roll_lon(0.0))
        self.assertFalse(str(raster.tmpfile).endswith('.vrt'))
        np.testing.assert_array_equal(raster.src.read(1),
                                      reference.src.read(1))

    def test_grid_lines_drop_the_repeated_column(self):
        raster = Raster(self.grid_lines)
        raster.roll_lon(0.0)
        self.assertEqual(raster.src.width, int(round(360 / RES)))
        self.assertAlmostEqual(raster.src.bounds.left, 0.0)

    def test_roll_raster_lon(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            out = Path(d) / 'rolled.tif'
            roll_raster_lon(self.globe, out)
            rolled = Raster(str(out))
            self.assertEqual(tuple(rolled.src.bounds), (0.0, -5.0, 360.0, 5.0))
            ref = Raster(self.globe)
            ref.roll_lon(0.0)
            np.testing.assert_array_equal(rolled.src.read(1),
                                          ref.src.read(1))
            regional = Path(d) / 'regional.tif'
            roll_raster_lon(self.globe, regional,
                                  lon_convention='-180..180')
            part = Raster(str(regional))
            part.clip(box(170, -3, 179, 3))
            part.save(str(Path(d) / 'part.tif'))
            with self.assertRaisesRegex(ValueError, 'not a global raster'):
                roll_raster_lon(str(Path(d) / 'part.tif'),
                                      Path(d) / 'x.tif')


class TestGlobalRasterAcross180(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        d = Path(cls.tmp.name)
        cls.globe = _write_global(d / 'globe.tif')
        cls.rolled = str(d / 'rolled.tif')
        roll_raster_lon(cls.globe, cls.rolled)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_geom_cuts_the_whole_island(self):
        ref = Geom([self.rolled], base_shape=AOI_180, zmax=0, nprocs=1)
        ref_mp = ref.get_multipolygon()
        for aoi in (AOI_180, AOI_180_SPLIT):
            geom = Geom([self.globe], base_shape=aoi, zmax=0, nprocs=1)
            mp = geom.get_multipolygon()
            with self.subTest(aoi=aoi.geom_type):
                self.assertEqual(geom.lon_convention, '0-360')
                holes = _holes(geom)
                self.assertEqual(len(holes), 1)
                self.assertAlmostEqual(holes[0][0], 179.0, delta=0.05)
                self.assertAlmostEqual(holes[0][2], 181.0, delta=0.05)
                self.assertLess(mp.symmetric_difference(ref_mp).area, 1e-6)

    def test_hfun_sizes_on_both_sides(self):
        lon = np.array([178.97, 181.03, 178.0, 182.0])
        lat = np.zeros(4)
        for method in ('exact', 'fast'):
            # 'serial': every MPI rank its own collector
            got, ref = [], []
            for path, out in ((self.globe, got), (self.rolled, ref)):
                hfun = Hfun([path], base_shape=AOI_180, hmin=HMIN, hmax=HMAX,
                            nprocs=1, method=method, execution_mode='serial')
                _add_coast(hfun)
                out.append(hfun)
            with self.subTest(method=method):
                self.assertEqual(got[0].lon_convention, '0-360')
                md, md_ref = got[0].meshdata(), ref[0].meshdata()
                sizes = _sizes(md, lon, lat)
                self.assertFalse(np.any(np.isnan(sizes)))
                # coast refined on both sides of 180
                self.assertTrue(np.all(sizes[:2] < 0.6 * HMAX))
                np.testing.assert_allclose(
                    sizes, _sizes(md_ref, lon, lat), rtol=1e-6)
                self.assertEqual(len(md.coords), len(md_ref.coords))

    def test_modes_agree(self):
        def configure(hfun):
            _add_coast(hfun)
        kwargs = {'hmin': HMIN, 'hmax': HMAX}
        # each mode against the pre-rolled raster in the same mode
        # ('fast' in 'parallel' differs from 'serial' on main too, at
        # any longitude)
        for method in ('exact', 'fast'):
            for mode in multitile.available_modes():
                ref, stats = (multitile.meshdata_stats(
                    [path], mode, aoi=AOI_180, configure=configure,
                    method=method, hfun_kwargs=kwargs)
                    for path in (self.rolled, self.globe))
                if stats is None:       # MPI worker
                    continue
                with self.subTest(method=method, mode=mode):
                    self.assertEqual(stats['nodes'], ref['nodes'])
                    self.assertAlmostEqual(stats['mean'], ref['mean'],
                                           delta=1e-6 * ref['mean'])

    def test_mesh_across_180(self):
        def mesh(path):
            geom = Geom([path], base_shape=AOI_180, zmax=0, nprocs=1)
            hfun = Hfun([path], base_shape=AOI_180, hmin=HMIN, hmax=HMAX,
                        nprocs=1, execution_mode='serial')
            _add_coast(hfun)
            return MeshDriver(geom, hfun, crs='EPSG:4326').run()
        got, ref = mesh(self.globe), mesh(self.rolled)
        x = got.coord[:, 0]
        self.assertGreater(x.min(), 176.9)
        self.assertLess(x.max(), 183.1)
        self.assertGreater(np.mean(x > 181.0), 0.2)
        tria = got.msh_t.tria
        self.assertLess(float(np.ptp(x[tria], axis=1).max()), 1.0)
        # Gmsh may place a few nodes differently from run to run
        self.assertAlmostEqual(len(x), len(ref.coord),
                               delta=0.02 * len(ref.coord))
        # no node inside the island (179..181, -1..1)
        y = got.coord[:, 1]
        inside = (x > 179.05) & (x < 180.95) & (np.abs(y) < 0.95)
        self.assertFalse(np.any(inside))


class TestOtherDomains(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        d = Path(cls.tmp.name)
        cls.globe = _write_global(d / 'globe.tif')
        cls.globe_360 = _write_global(d / 'globe_360.tif', west=0.0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_domain_away_from_the_seams(self):
        aoi = box(10, -3, 16, 3)
        geom = Geom([self.globe], base_shape=aoi, zmax=0, nprocs=1)
        self.assertEqual(geom.lon_convention, '-180..180')
        self.assertAlmostEqual(geom.get_multipolygon().area, 36.0, delta=0.01)
        hfun = Hfun([self.globe], base_shape=aoi, hmin=HMIN, hmax=HMAX,
                    nprocs=1, execution_mode='serial')
        self.assertEqual(hfun.lon_convention, '-180..180')

    def test_0_360_raster_and_domain_across_0(self):
        # the other way round: a 0-360 global raster, cut at 0
        aoi = box(-3, -3, 3, 3)
        geom = Geom([self.globe_360], base_shape=aoi, zmax=0, nprocs=1)
        self.assertEqual(geom.lon_convention, '-180..180')
        holes = _holes(geom)
        self.assertEqual(len(holes), 1)
        self.assertAlmostEqual(holes[0][0], -1.0, delta=0.05)
        self.assertAlmostEqual(holes[0][2], 1.0, delta=0.05)
        hfun = Hfun([self.globe_360], base_shape=aoi, hmin=HMIN, hmax=HMAX,
                    nprocs=1, execution_mode='serial')
        _add_coast(hfun)
        sizes = _sizes(hfun.meshdata(), np.array([-1.03, 1.03]), np.zeros(2))
        self.assertFalse(np.any(np.isnan(sizes)))
        self.assertTrue(np.all(sizes < 0.6 * HMAX))


if __name__ == '__main__':
    with warnings.catch_warnings():
        unittest.main()
