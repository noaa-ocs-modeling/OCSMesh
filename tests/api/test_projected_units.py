"""Follow-ups of the review of #267/#268: inputs in a projected CRS
(metres used as they are, with a warning for a strongly distorted CRS;
other units such as US survey feet projected to a metric CRS like
geographic inputs); the warning of finalize_mesh when the default sieve
removes parts of the mesh; Raster.clip with a GeometryCollection."""

import tempfile
import unittest
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin
from scipy.interpolate import griddata
from shapely.geometry import (GeometryCollection, LineString,
                              MultiPolygon, Point, box)
from shapely.ops import transform as shp_transform

from ocsmesh import Raster, geodesy, utils
from ocsmesh.geom.base import geoseries_metric_crs
from ocsmesh.hfun.raster import HfunRaster, _within_reach
from ocsmesh.internal import MeshData

FEET = 'EPSG:2263'      # NAD83 / New York Long Island (ftUS)
UTM18 = 'EPSG:32618'


def _flat_raster(path, crs, res, ll=(-74.10, 40.55, -73.90, 40.70)):
    to = Transformer.from_crs(4326, crs, always_xy=True)
    x0, y0 = to.transform(ll[0], ll[1])
    x1, y1 = to.transform(ll[2], ll[3])
    w, h = int((x1 - x0) / res), int((y1 - y0) / res)
    with rasterio.open(path, 'w', driver='GTiff', width=w, height=h,
                       count=1, dtype='float32', crs=crs, nodata=-9999,
                       transform=from_origin(x0, y1, res, res)) as dst:
        dst.write(np.full((h, w), -20.0, 'float32'), 1)
    return str(path)


class TestIsMetric(unittest.TestCase):

    def test_is_metric(self):
        self.assertFalse(geodesy.is_metric('EPSG:4326'))
        self.assertTrue(geodesy.is_metric(UTM18))
        self.assertTrue(geodesy.is_metric('EPSG:3857'))
        self.assertFalse(geodesy.is_metric(FEET))
        self.assertTrue(geodesy.is_metric('EPSG:32618+5703'))   # compound
        self.assertAlmostEqual(geodesy.metres_per_unit(FEET), 0.3048006,
                               places=6)

    def test_utm_zone_of_feet_bounds(self):
        to = Transformer.from_crs(4326, FEET, always_xy=True)
        x0, y0 = to.transform(-74.1, 40.55)
        x1, y1 = to.transform(-73.9, 40.70)
        crs = geodesy.estimate_bounds_utm((x0, y0, x1, y1), FEET)
        self.assertTrue(geodesy.is_metric(crs))
        self.assertEqual(crs.to_dict().get('zone'), 18)
        self.assertIsNone(geodesy.estimate_bounds_utm((0, 0, 1, 1), UTM18))


class TestFeetInputs(unittest.TestCase):

    def test_feature_sizes_in_feet_match_metres(self):
        """A feature refinement on a raster in feet gives the sizes of
        the same raster in metres (distances used to be in feet)."""
        line_ll = LineString([(-74.0, 40.57), (-74.0, 40.68)])
        sizes = {}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            for name, crs, res in (('m', UTM18, 100.0),
                                   ('ft', FEET, 328.0)):
                path = _flat_raster(Path(d) / f'{name}.tif', crs, res)
                hfun = HfunRaster(Raster(path), hmin=100, hmax=5000)
                line = shp_transform(Transformer.from_crs(
                    4326, crs, always_xy=True).transform, line_ll)
                hfun.add_feature(line, expansion_rate=0.001,
                                 target_size=100)
                md = hfun.msh_t()
                self.assertTrue(geodesy.is_metric(md.crs))
                lon, lat = Transformer.from_crs(
                    md.crs, 4326, always_xy=True).transform(
                        md.coords[:, 0], md.coords[:, 1])
                sizes[name] = (np.column_stack([lon, lat]),
                               md.values.ravel())
        for km in (2.0, 5.0):
            q = [(-74.0 + km / (111.32 * np.cos(np.radians(40.62))), 40.62)]
            got = {k: float(griddata(*v, q, method='linear')[0])
                   for k, v in sizes.items()}
            with self.subTest(km=km):
                self.assertAlmostEqual(got['ft'], got['m'],
                                       delta=0.03 * got['m'])
                self.assertAlmostEqual(got['ft'], 100 * (1 + km),
                                       delta=0.05 * 100 * (1 + km))

    def test_shapes_in_feet_get_a_metric_crs(self):
        to = Transformer.from_crs(4326, FEET, always_xy=True)
        poly = shp_transform(to.transform, box(-74.1, 40.55, -73.9, 40.7))
        crs = geoseries_metric_crs(gpd.GeoSeries([poly], crs=FEET))
        self.assertTrue(geodesy.is_metric(crs))
        md = MeshData(coords=np.array(poly.exterior.coords)[:3],
                      tria=np.array([[0, 1, 2]]), crs=CRS.from_user_input(FEET))
        self.assertTrue(geodesy.is_metric(utils.mesh_metric_crs(md)))

    def test_within_reach_in_feet(self):
        """A shape 2 km from the bounds is within a 3 km reach."""
        to = Transformer.from_crs(UTM18, FEET, always_xy=True)
        x0, y0 = 580000.0, 4490000.0
        bounds = (*to.transform(x0, y0), *to.transform(x0 + 5000, y0 + 5000))
        shape = shp_transform(to.transform,
                              box(x0 + 7000, y0, x0 + 7500, y0 + 500))
        self.assertEqual(len(_within_reach([shape], bounds, FEET, 3000.0)),
                         1)
        self.assertEqual(len(_within_reach([shape], bounds, FEET, 1000.0)),
                         0)


class TestMetricWarning(unittest.TestCase):

    def test_web_mercator_warns_utm_does_not(self):
        ll = box(-150.0, 58.0, -140.0, 62.0)
        for crs, warns in (('EPSG:3857', True), ('EPSG:32606', False)):
            shape = shp_transform(Transformer.from_crs(
                4326, crs, always_xy=True).transform, ll)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                out = geoseries_metric_crs(gpd.GeoSeries([shape], crs=crs))
            self.assertIsNone(out)
            hit = [w for w in caught if 'used as metres' in str(w.message)]
            with self.subTest(crs=crs):
                self.assertEqual(bool(hit), warns)


class TestSieveWarning(unittest.TestCase):

    def _two_parts(self):
        a = utils.create_rectangle_mesh(nx=5, ny=5, holes=[],
                                        x_extent=(0, 4), y_extent=(0, 4))
        b = utils.create_rectangle_mesh(nx=3, ny=3, holes=[],
                                        x_extent=(10, 12), y_extent=(0, 2))
        coords = np.vstack([a.coords, b.coords])
        tria = np.vstack([a.tria, b.tria + len(a.coords)])
        return MeshData(coords=coords, tria=tria)

    def test_default_sieve_warns_and_keeps_largest(self):
        mesh = self._two_parts()
        with self.assertWarnsRegex(UserWarning, 'removed 1 smaller'):
            utils.finalize_mesh(mesh)
        self.assertLess(mesh.coords[:, 0].max(), 5)

    def test_sieve_zero_keeps_all_without_warning(self):
        mesh = self._two_parts()
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            utils.finalize_mesh(mesh, 0)
        self.assertGreater(mesh.coords[:, 0].max(), 10)


class TestClipCollections(unittest.TestCase):

    def _raster(self, d):
        path = Path(d) / 'r.tif'
        with rasterio.open(path, 'w', driver='GTiff', width=100, height=100,
                           count=1, dtype='float32', crs='EPSG:4326',
                           nodata=-9999,
                           transform=from_origin(0, 10, 0.1, 0.1)) as dst:
            dst.write(np.ones((100, 100), 'float32'), 1)
        return Raster(str(path))

    def test_collection_with_multipolygon_and_line(self):
        """The polygons of a nested MultiPolygon mask; the line is
        ignored (it used to fail: no polygon reached rasterio)."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            raster = self._raster(d)
            raster.clip(GeometryCollection([
                MultiPolygon([box(1, 1, 3, 3), box(5, 5, 7, 7)]),
                LineString([(0, 0), (9, 9)])]))
            valid = int((raster.src.read(1) != -9999).sum())
        self.assertEqual(valid, 2 * 20 * 20)

    def test_collection_without_polygon_raises(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            raster = self._raster(d)
            with self.assertRaisesRegex(ValueError, 'no polygon'):
                raster.clip(GeometryCollection([Point(1, 1)]))


if __name__ == '__main__':
    unittest.main()
