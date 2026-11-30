"""Composite size functions for domains across 180.

The multi-tile stack is moved to 179.6..180.4 E: in 0-360 longitudes,
and "mixed" (the tiles entirely east of 180 in -180..180 longitudes).
Both composites ('exact' and 'fast') cover the whole stack, the two
variants give the same size function, and the execution modes agree.
Raster inputs in a projected CRS and mesh inputs across 180 keep their
place in the priority order.

Run serially (serial, parallel) and under ``mpiexec -n 2`` or more (mpi).
"""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyproj import CRS, Transformer
from rasterio.transform import from_origin
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, box

from ocsmesh import Hfun, Mesh, geodesy, utils
from ocsmesh.hfun.collector import _Footprint
from tests.api import multitile

OFFSET = 179.6


def _shift(geom):
    return affinity.translate(geom, OFFSET)


def _split_at_180(geom):
    """``geom`` cut at 180, the eastern part in -180..180 longitudes."""
    west = geom.intersection(box(0, -90, 180, 90))
    east = affinity.translate(geom.intersection(box(180, -90, 360, 90)), -360)
    return MultiPolygon([west, east])


def _everything(hfun):
    """Every refinement type, with shapes in either convention."""
    multitile.add_depth_bands(hfun)
    hfun.add_subtidal_flow_limiter(hmin=100.0, hmax=3000.0,
                                   lower_bound=-30.0, upper_bound=0.0)
    hfun.add_contour(level=0.0, expansion_rate=0.01, target_size=500.0)
    hfun.add_channel(level=0.0, width=2000.0, target_size=500.0,
                     expansion_rate=0.01, tolerance=50)
    # across 180, split at 180
    hfun.add_patch(shape=_split_at_180(_shift(Point(0.42, 0.3).buffer(0.05))),
                   target_size=700.0, expansion_rate=None)
    # east of 180, in -180..180 longitudes
    hfun.add_feature(shape=affinity.translate(
        LineString([(0.45, 0.1), (0.6, 0.45)]), OFFSET - 360),
                     expansion_rate=0.01, target_size=300.0, crs=4326)
    hfun.add_region_constraint(value=2500.0, value_type='min',
                               shape=_shift(Point(0.5, 0.3).buffer(0.08)),
                               crs='EPSG:4326', rate=None)


def _lonlat(meshdata):
    lon, lat = Transformer.from_crs(
        meshdata.crs, 'EPSG:4326', always_xy=True).transform(
            meshdata.coords[:, 0], meshdata.coords[:, 1])
    return geodesy.wrap_lon(lon, 0.0), np.asarray(lat)


def _sample(meshdata, shape, n=60):
    """Size function of ``meshdata`` (linear) at a grid of points
    inside ``shape`` (EPSG:4326, 0-360 longitudes)."""
    x0, y0, x1, y1 = shape.bounds
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    gx, gy = gx.ravel(), gy.ravel()
    inside = shapely.contains_xy(shape.buffer(-0.02), gx, gy)
    x, y = Transformer.from_crs('EPSG:4326', meshdata.crs,
                                always_xy=True).transform(gx[inside],
                                                          gy[inside])
    interp = LinearNDInterpolator(np.asarray(meshdata.coords),
                                  np.asarray(meshdata.values).ravel())
    return interp(np.column_stack([x, y]))


class TestLonConvention(unittest.TestCase):

    def test_pick(self):
        pick = geodesy.pick_lon_convention
        cases = [
            ([(172, 50, 230, 70)], '0-360'),                    # Alaska
            ([(179, 0, 180, 1), (-180, 0, -179, 1)], '0-360'),  # split
            ([(-1, 0, 1, 1)], '-180..180'),                     # crosses 0
            ([(359, 0, 361, 1)], '-180..180'),
            ([(-75, 0, -74, 1)], '-180..180'),                  # neither
            ([(190, 0, 200, 1)], '0-360'),                      # own
            ([(-170, 0, -160, 1)], '-180..180'),
            ([(100, 0, 300, 1)], '0-360'),
            # global inputs are left out of the decision
            ([(-180, -90, 180, 90), (179, 0, 181, 1)], '0-360'),
            ([(-180, -90, 180, 90)], '-180..180'),
        ]
        for bounds, expected in cases:
            with self.subTest(bounds=bounds):
                self.assertEqual(pick(bounds), expected)
        self.assertEqual(pick([(172, 50, 230, 70)], '-180..180'),
                         '-180..180')

    def test_check(self):
        self.assertEqual(geodesy.check_lon_convention(None), 'auto')
        self.assertEqual(geodesy.check_lon_convention('0..360'), '0-360')
        with self.assertRaisesRegex(ValueError, 'lon_convention'):
            geodesy.check_lon_convention('east')

    def test_gap(self):
        self.assertIsNone(geodesy.lon_gap([(0, 100), (90, 200), (190, 370)]))
        self.assertEqual(geodesy.lon_gap([(350, 370), (5, 6)]), (10.0, 350.0))

    def test_wrap_to_is_exact(self):
        x = np.array([0.75, -0.75, 180.0, -180.0])
        np.testing.assert_array_equal(geodesy.wrap_to(x, -180.0), x)
        np.testing.assert_array_equal(
            geodesy.wrap_to([-179.5, 0.75, 360.0], 0.0), [180.5, 0.75, 360.0])
        self.assertEqual(geodesy.bounds_to_convention((-170, 0, -160, 1), 0),
                         (190.0, 0.0, 200.0, 1.0))


class TestStackAcross180(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.east = multitile.build_stack(scale=4.0, include_empty=False,
                                         lon_offset=OFFSET)
        cls.mixed = multitile.build_stack(scale=4.0, include_empty=False,
                                          lon_offset=OFFSET, mixed=True)

    @classmethod
    def tearDownClass(cls):
        multitile.cleanup(cls.east)
        multitile.cleanup(cls.mixed)

    def test_convention(self):
        for stack in (self.east, self.mixed):
            hfun = multitile.make_hfun(stack.paths, 'serial')
            if multitile.is_manager():
                self.assertEqual(hfun.lon_convention, '0-360')
        hfun = multitile.make_hfun(self.east.paths, 'serial',
                                   hfun_kwargs={'lon_convention': '-180..180'})
        self.assertEqual(hfun.lon_convention, '-180..180')

    def _stats(self, stack, method, mode='serial', configure=None, aoi=None):
        return multitile.meshdata_stats(
            stack.paths, mode, aoi=aoi, method=method,
            configure=configure or multitile.add_depth_bands)

    def test_covers_the_stack(self):
        for method in ('exact', 'fast'):
            stats = self._stats(self.mixed, method)
            if not multitile.is_manager():
                continue
            with self.subTest(method=method):
                lon, _ = _lonlat(stats['meshdata'])
                # the background tile is 179.6..180.4
                self.assertLess(lon.min(), OFFSET + 0.02)
                self.assertGreater(lon.max(), OFFSET + 0.78)
                self.assertGreater(np.mean(lon > 180.0), 0.3)
                self.assertEqual(stats['min'], 1000.0)
                self.assertEqual(stats['max'], 3000.0)

    def test_mixed_matches_0_360(self):
        # Same tiles, other convention: pixel coordinates differ by
        # rounding only, which can move a few mesh nodes by metres.
        for method in ('exact', 'fast'):
            ref = self._stats(self.east, method, aoi=self.east.aoi)
            got = self._stats(self.mixed, method,
                              aoi=_split_at_180(self.mixed.aoi))
            if not multitile.is_manager():
                continue
            with self.subTest(method=method):
                a, b = ref['meshdata'], got['meshdata']
                self.assertTrue(CRS(a.crs).equals(CRS(b.crs)))
                # The mesher can place a few nodes differently (how
                # many depends on the platform), so the node counts
                # are close, not equal ...
                self.assertLess(abs(len(a.coords) - len(b.coords)),
                                0.02 * len(a.coords))
                # ... nodes at the same place have the same size ...
                dist, idx = cKDTree(b.coords).query(a.coords)
                close = dist < 1.0
                self.assertGreater(close.mean(), 0.5)
                np.testing.assert_array_equal(
                    a.values.ravel()[close], b.values.ravel()[idx[close]])
                # ... and the size fields agree over the AOI (a part of
                # a tile lost in one convention would differ there).
                va, vb = (_sample(md, self.east.aoi) for md in (a, b))
                self.assertFalse(np.isnan(va).any() or np.isnan(vb).any())
                agree = np.isclose(va, vb, rtol=0.01)
                self.assertGreater(agree.mean(), 0.97)

    def test_modes_agree(self):
        for method in ('exact', 'fast'):
            kwargs = {'aoi': _split_at_180(self.mixed.aoi),
                      'configure': _everything, 'method': method}
            ref = multitile.meshdata_stats(self.mixed.paths, 'serial',
                                           **kwargs)
            for mode in multitile.available_modes()[1:]:
                stats = multitile.meshdata_stats(self.mixed.paths, mode,
                                                 **kwargs)
                if not multitile.is_manager():
                    continue
                with self.subTest(method=method, mode=mode):
                    self.assertEqual(stats['nodes'], ref['nodes'])
                    np.testing.assert_allclose(stats['mean'], ref['mean'],
                                               rtol=1e-9)


class TestInputsAcross180(unittest.TestCase):
    """A raster in a projected CRS and a mesh, each across 180."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        # Sea west of 180, land east of it, in UTM zone 1
        tr = Transformer.from_crs(4326, 32601, always_xy=True)
        x0, _ = tr.transform(179.6, 0.0)
        x1, y1 = tr.transform(180.4, 0.6)
        res = 400.0
        width, height = int((x1 - x0) / res), int(y1 / res)
        cols = np.arange(width)[None, :].repeat(height, axis=0)
        z = np.where(cols < width // 2, -40.0, 5.0).astype('float32')
        cls.utm = str(tmp / 'utm.tif')
        with rasterio.open(cls.utm, 'w', driver='GTiff', width=width,
                           height=height, count=1, dtype='float32',
                           crs='EPSG:32601', nodata=-99999.0,
                           transform=from_origin(x0, y1, res, res)) as dst:
            dst.write(z, 1)
        cls.background = str(multitile.write_tile(
            tmp / 'background.tif',
            multitile.TileSpec('background', 0.004, (179.5, -0.1, 180.5, 0.7)),
            lambda x, y: np.full(x.shape, -40.0, dtype='float32')))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_projected_raster_footprint(self):
        footprint = _Footprint(topo_path=self.utm)
        lon = np.array([180.2, -179.8, 179.8, 181.0])
        covered = footprint.covers(np.column_stack([lon, np.full(4, 0.3)]))
        np.testing.assert_array_equal(covered, [True, True, True, False])

    def test_projected_raster_keeps_its_nodes(self):
        for method in ('exact', 'fast'):
            # 'serial': every MPI rank its own collector
            hfun = Hfun([self.background, self.utm], hmin=50, hmax=3000,
                        nprocs=1, method=method, execution_mode='serial')
            hfun.add_constant_value(1000, upper_bound=-20)
            hfun.add_constant_value(300, lower_bound=-20)
            values = hfun.meshdata().values.ravel()
            with self.subTest(method=method):
                # land is only in the projected raster (east of 180)
                self.assertGreater(np.sum(values == 300), 100)

    def test_mesh_input_has_priority(self):
        msh = utils.create_rectangle_mesh(
            nx=13, ny=13, holes=[], x_extent=(179.8, 180.2),
            y_extent=(0.1, 0.5))
        msh.crs = CRS.from_epsg(4326)
        msh.coords[:, 0] = geodesy.wrap_lon(msh.coords[:, 0])  # split
        msh.value = np.full((len(msh.coords), 1), 500.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mesh = Mesh(msh)
        hfun = Hfun([self.background, mesh], hmin=50, hmax=3000, nprocs=1,
                    method='exact', execution_mode='serial')
        self.assertEqual(hfun.lon_convention, '0-360')
        md = hfun.meshdata()
        lon, lat = _lonlat(md)
        inside = ((lon > 179.82) & (lon < 180.18)
                  & (lat > 0.12) & (lat < 0.48))
        # only the mesh's nodes there, on both sides of 180
        self.assertEqual(int(inside.sum()), 11 * 11)
        self.assertGreater(int(np.sum(inside & (lon > 180.0))), 40)


if __name__ == '__main__':
    unittest.main()
