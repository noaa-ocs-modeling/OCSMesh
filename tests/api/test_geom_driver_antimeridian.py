"""Geometry, meshing and mesh output for domains across 180.

The multi-tile stack is moved to 179.6..180.4 E, in 0-360 longitudes
("east") and in mixed conventions (tiles entirely east of 180 in
-180..180). The geometry is one polygon across 180 in either case, a
mesh output in degrees is continuous (0-360), and inputs split at 180
(base shapes, meshes) or in a projected CRS join the rest.
"""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin
from shapely import affinity
from shapely.geometry import MultiPolygon, box

from ocsmesh import Geom, Hfun, Mesh, MeshDriver, geodesy, utils
from tests.api import multitile

OFFSET = 179.6
# Geometries with a base shape and several DEMs are built in one process:
# with nprocs > 1 on Windows (spawn), GeomCombine's workers do not share
# its lock on the base-shape file, and one can read it half-written.
SERIAL = {'nprocs': 1}


def _sea(x, y):
    del y
    return np.full(x.shape, -40.0, dtype='float32')


def _split_at_180(geom):
    """``geom`` cut at 180, the eastern part in -180..180 longitudes."""
    west = geom.intersection(box(0, -90, 180, 90))
    east = affinity.translate(geom.intersection(box(180, -90, 360, 90)), -360)
    return MultiPolygon([west, east])


def _split_mesh(x0, x1, y0=0.1, y1=0.4, value=None):
    """Rectangle mesh in EPSG:4326 with -180..180 longitudes."""
    msh = utils.create_rectangle_mesh(nx=21, ny=11, holes=[],
                                      x_extent=(x0, x1), y_extent=(y0, y1))
    msh.crs = CRS.from_epsg(4326)
    msh.coords[:, 0] = geodesy.wrap_lon(msh.coords[:, 0])
    if value is not None:
        msh.values = np.full((len(msh.coords), 1), value)
    return msh


def _max_width(x, tria):
    return float(np.ptp(np.asarray(x)[np.asarray(tria)], axis=1).max())


class TestGeomAcross180(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.east = multitile.build_stack(d / 'east', scale=4.0,
                                         include_empty=False,
                                         lon_offset=OFFSET)
        cls.mixed = multitile.build_stack(d / 'mixed', scale=4.0,
                                          include_empty=False,
                                          lon_offset=OFFSET, mixed=True)
        cls.across = str(multitile.write_tile(
            d / 'across.tif',
            multitile.TileSpec('across', 0.004, (179.6, 0.0, 180.4, 0.6)),
            _sea))
        cls.west = str(multitile.write_tile(
            d / 'west.tif',
            multitile.TileSpec('west', 0.004, (179.2, 0.0, 179.8, 0.6)),
            _sea))
        # sea, in UTM zone 1, across 180
        tr = Transformer.from_crs(4326, 32601, always_xy=True)
        x0, _ = tr.transform(179.6, 0.0)
        x1, y1 = tr.transform(180.4, 0.6)
        res = 400.0
        width, height = int((x1 - x0) / res), int(y1 / res)
        cls.utm = str(d / 'utm.tif')
        with rasterio.open(cls.utm, 'w', driver='GTiff', width=width,
                           height=height, count=1, dtype='float32',
                           crs='EPSG:32601', nodata=-99999.0,
                           transform=from_origin(x0, y1, res, res)) as dst:
            dst.write(np.full((height, width), -40.0, dtype='float32'), 1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _check_one_polygon(self, geom, x0, x1, area=None):
        mp = geom.get_multipolygon()
        self.assertEqual(geom.lon_convention, '0-360')
        self.assertEqual(len(mp.geoms), 1)
        self.assertAlmostEqual(mp.bounds[0], x0, delta=0.01)
        self.assertAlmostEqual(mp.bounds[2], x1, delta=0.01)
        if area is not None:
            self.assertAlmostEqual(mp.area, area, delta=0.01 * area)
        return mp

    def test_mixed_stack_matches_0_360(self):
        ref = Geom(self.east.paths, base_shape=self.east.aoi, zmax=10,
                   **SERIAL)
        got = Geom(self.mixed.paths, base_shape=_split_at_180(self.mixed.aoi),
                   zmax=10, **SERIAL)
        a = self._check_one_polygon(ref, 179.74, 180.16)
        b = self._check_one_polygon(got, 179.74, 180.16)
        self.assertAlmostEqual(b.area, a.area, delta=1e-6)

    def test_projected_raster(self):
        # The polygon spanned the globe; with a raster in degrees,
        # GDAL failed to warp the projected one across 180.
        self._check_one_polygon(Geom([self.utm], zmax=10),
                                179.6, 180.4, area=0.8 * 0.6)
        self._check_one_polygon(Geom([self.west, self.utm], zmax=10),
                                179.2, 180.4, area=1.2 * 0.6)

    def test_mesh_split_at_180(self):
        mesh = Mesh(_split_mesh(179.7, 180.3))
        self._check_one_polygon(Geom([mesh]), 179.7, 180.3, area=0.6 * 0.3)
        self._check_one_polygon(Geom([self.west, Mesh(_split_mesh(
            179.7, 180.3))], zmax=10), 179.2, 180.3, area=0.51)

    def test_base_shape_split_at_180(self):
        split = MultiPolygon([box(179.7, 0.1, 180, 0.5),
                              box(-180, 0.1, -179.7, 0.5)])
        self._check_one_polygon(Geom([self.across], base_shape=split,
                                     zmax=10), 179.7, 180.3, area=0.24)

    def test_explicit_convention_across_its_seam_warns(self):
        with self.assertWarnsRegex(UserWarning, 'crosses 180'):
            geom = Geom([self.across], zmax=10, lon_convention='-180..180')
        self.assertEqual(geom.lon_convention, '-180..180')

    def test_domain_away_from_180_unchanged(self):
        geom = Geom([self.west], zmax=10)
        # nothing crosses 180 or reaches past it: -180..180
        self.assertEqual(geom.lon_convention, '-180..180')
        self.assertAlmostEqual(geom.get_multipolygon().area, 0.6 * 0.6,
                               delta=0.01)


class TestDriverAndOutput(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.stack = multitile.build_stack(
            Path(cls.tmp.name) / 'mixed', scale=4.0, include_empty=False,
            lon_offset=OFFSET, mixed=True)
        cls.aoi = _split_at_180(cls.stack.aoi)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _mesh(self, **driver_kwargs):
        geom = Geom(self.stack.paths, base_shape=self.aoi, zmax=10, **SERIAL)
        hfun = Hfun(self.stack.paths, base_shape=self.aoi,
                    hmin=multitile.HMIN, hmax=multitile.HMAX, nprocs=1,
                    execution_mode='serial')
        multitile.add_depth_bands(hfun)
        return MeshDriver(geom, hfun, **driver_kwargs).run()

    def test_mesh_in_degrees_is_continuous(self):
        mesh = self._mesh(crs='EPSG:4326')
        x = mesh.coord[:, 0]
        # The domain is 179.74..180.16; the bounds are loose because
        # Gmsh on Windows (CI) has placed a node about 0.1 deg outside it.
        # What matters: 0-360 longitudes, both sides of 180, no wide
        # elements.
        self.assertGreater(x.min(), 179.5)
        self.assertLess(x.max(), 180.5)
        self.assertGreater(np.mean(x > 180), 0.2)
        self.assertLess(_max_width(x, mesh.msh_t.tria), 0.05)

    def test_write_keeps_the_mesh_continuous(self):
        mesh = self._mesh()     # metric CRS
        self.assertFalse(mesh.crs.is_geographic)
        with tempfile.TemporaryDirectory() as d:
            for conv, crosses in (('auto', False), (None, True)):
                path = Path(d) / f'{conv}.gr3'
                mesh.write(path, format='grd', lon_convention=conv)
                written = Mesh.open(path, crs='EPSG:4326')
                width = _max_width(written.coord[:, 0],
                                   written.msh_t.tria)
                with self.subTest(lon_convention=conv):
                    self.assertEqual(width > 180, crosses)

    def test_geom_and_hfun_must_agree(self):
        geom = Geom(self.stack.paths, zmax=10, lon_convention='0-360')
        hfun = Hfun(self.stack.paths, hmin=multitile.HMIN,
                    hmax=multitile.HMAX, nprocs=1, execution_mode='serial',
                    lon_convention='-180..180')
        with self.assertRaisesRegex(ValueError, 'different longitude'):
            MeshDriver(geom, hfun)
        driver = MeshDriver(geom, hfun, lon_convention='0-360')
        self.assertEqual(driver.lon_convention, '0-360')


class TestMeshOutputs(unittest.TestCase):

    def test_reproject(self):
        md = _split_mesh(179.7, 180.3)
        utils.reproject(md, 'EPSG:32601')
        utils.reproject(md, 'EPSG:4326', lon_convention='auto')
        self.assertAlmostEqual(md.coords[:, 0].min(), 179.7, places=6)
        self.assertAlmostEqual(md.coords[:, 0].max(), 180.3, places=6)

    def test_write_unchanged_away_from_180(self):
        md = utils.create_rectangle_mesh(nx=5, ny=5, holes=[],
                                         x_extent=(-75.0, -74.0),
                                         y_extent=(39.0, 40.0))
        md.crs = CRS.from_epsg(4326)
        a = utils.meshdata_to_grd(md)
        b = utils.meshdata_to_grd(md, 'auto')
        self.assertEqual(a['nodes'], b['nodes'])

    def test_merge_across_180_as_elsewhere(self):
        def merged(x0, split):
            low = _split_mesh(x0 - 0.5, x0 + 0.5, 0, 0.5, 1.0)
            high = _split_mesh(x0 - 0.1, x0 + 0.1, 0, 0.5, 2.0)
            if not split:
                for m in (low, high):
                    m.coords[:, 0] = geodesy.wrap_lon(m.coords[:, 0], 0.0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return utils.merge_meshdata(low, high)
        ref = merged(10.0, False)
        got = merged(180.0, True)
        self.assertEqual(len(got.coords), len(ref.coords))
        self.assertLess(_max_width(got.coords[:, 0], got.tria), 0.2)
        np.testing.assert_allclose(np.sort(got.values.ravel()),
                                   np.sort(ref.values.ravel()))


if __name__ == '__main__':
    unittest.main()
