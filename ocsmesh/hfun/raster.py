"""This module define class for raster based size function
"""
import functools
import shutil
import gc
import logging
import os
from multiprocessing.pool import Pool
import math
import operator
import pathlib
import tempfile
from time import time
from typing import Union, List, Callable, Optional, Iterable, Tuple
from contextlib import ExitStack, contextmanager
import warnings
try:
    # pylint: disable=C0412
    from typing import Literal
except ImportError:
    # pylint: disable=C0412
    from typing_extensions import Literal

import geopandas as gpd
import numpy as np
import numpy.typing as npt
from pyproj import CRS, Transformer
import rasterio
import rasterio.warp
from rasterio.enums import Resampling
from scipy.spatial import cKDTree
import shapely
from shapely import ops
from shapely.geometry import (
    LineString, MultiLineString, GeometryCollection,
    Polygon, MultiPolygon)

from ocsmesh.internal import MeshData
from ocsmesh.engines.factory import get_mesh_engine
from ocsmesh.hfun.base import BaseHfun
from ocsmesh.raster import Raster, get_iter_windows
from ocsmesh.raster import tmpdir as raster_tmpdir
from ocsmesh.features.constraint import (
    Constraint,
    TopoConstConstraint,
    TopoFuncConstraint,
    _default_topo_func,
    CourantNumConstraint,
    RegionConstraint,
    apply_constraints_wrap
)
from ocsmesh import utils, geodesy

# supress feather warning
warnings.filterwarnings(
    'ignore', message='.*initial implementation of Parquet.*')

_logger = logging.getLogger(__name__)

tmpdir = str(pathlib.Path(os.environ.get('TMPDIR', tempfile.gettempdir())+'/ocsmesh'))+'/'
os.makedirs(tmpdir, exist_ok=True)

# Maximum number of points to pass to the gmsh background sizing field
# (gmsh.view.addListData) per window.  gmsh interpolates the field
# spatially so it does not need full-raster density — capping at 1 M
# points is sufficient for any practical hmin/hmax range and prevents
# the job from hanging or OOM-killing workers on large tiles such as
# a global GEBCO background (~114 M points at stride=1).
# Resolution-based auto-stride (computed in meshdata()) handles fine DEMs
# like CUDEM 1/9"; this cap handles the orthogonal case where the tile is
# geographically large rather than fine-resolution.
# Callers can override per-call via the explicit stride= argument.
_GMSH_MAX_SIZING_PTS: int = 10_000_000


def _within_reach(geoms: list, bounds, crs, reach_m: Optional[float]
                  ) -> list:
    """The geometries of ``geoms`` that come within ``reach_m`` metres
    of ``bounds`` (west, south, east, north in ``crs``).

    A refinement that grows from a shape at a rate reaches ``hmax`` at
    a finite distance; shapes farther than that from every pixel cannot
    change the sizes, so leaving them out gives the same result.
    The test is on bounding boxes, so it may keep a far shape but never
    drops a near one. ``reach_m=None`` keeps everything.

    In a geographic ``crs`` the geometries are first shifted by
    multiples of 360 to the copy nearest ``bounds`` (shapes in the other
    longitude convention, or across 180), and the kept ones are
    returned shifted.
    """

    if not geoms:
        return geoms
    geographic = crs is not None and CRS.from_user_input(crs).is_geographic
    if geographic:
        geoms = geodesy.align_lon(geoms, geodesy.bounds_lon_center(bounds))
    if reach_m is None or not np.isfinite(reach_m):
        return geoms
    # 1% and a metre of margin for the local projection used to
    # measure distances.
    reach_m = 1.01 * reach_m + 1.0
    # Rasters stored south-up give their bounds with south > north.
    west, east = sorted((bounds[0], bounds[2]))
    south, north = sorted((bounds[1], bounds[3]))
    if geographic:
        # A degree of latitude is more than 110 km and a degree of
        # longitude more than 111 km * cos(lat), so these pads are
        # conservative.
        pad_y = reach_m / 110_000.0
        lat = min(90.0, max(abs(south), abs(north)) + pad_y)
        if lat >= 89.0:
            return geoms
        pad_x = reach_m / (111_000.0 * math.cos(math.radians(lat)))
    else:
        # in the CRS's own units (e.g. US survey feet)
        pad_x = pad_y = reach_m / (
            geodesy.metres_per_unit(crs) if crs is not None else 1.0)
    box = shapely.bounds(np.asarray(geoms, dtype=object))
    keep = ((box[:, 0] <= east + pad_x) & (box[:, 2] >= west - pad_x)
            & (box[:, 1] <= north + pad_y) & (box[:, 3] >= south - pad_y))
    return [g for g, k in zip(geoms, keep) if k]


def _reach_m(hmax: Optional[float], target_size: float,
             expansion_rate: Optional[float]) -> Optional[float]:
    """Distance (m) at which a size growing from ``target_size`` at
    ``expansion_rate`` reaches ``hmax``; 0 without a rate, None when
    unbounded (no ``hmax`` or no growth)."""

    if hmax is None:
        return None
    if expansion_rate is None:
        return 0.0
    if expansion_rate <= 0:
        return None
    return max(0.0, (hmax - target_size) / (expansion_rate * target_size))


class HfunInputRaster:
    """Descriptor class for holding reference to the input raster"""

    def __set__(self, obj, raster: Raster) -> None:
        self.bind(obj, raster)
        # init output raster file
        with ExitStack() as stack:

            src = stack.enter_context(rasterio.open(raster.tmpfile))
            if raster.chunk_size is not None:
                windows = get_iter_windows(
                    src.width, src.height, chunk_size=raster.chunk_size)
            else:
                windows = [rasterio.windows.Window(
                    0, 0, src.width, src.height)]

            meta = src.meta.copy()
            meta.update({'driver': 'GTiff', 'dtype': np.float32})
            dst = stack.enter_context(
                    obj.modifying_raster(use_src_meta=False, **meta))
            for window in windows:
                values = src.read(window=window).astype(np.float32)
                values[:] = getattr(np.finfo(np.float32), 'max')
                dst.write(values, window=window)

    @staticmethod
    def bind(obj, raster: Raster) -> None:
        """Attach the input raster without writing a size function file."""

        if not isinstance(raster, Raster):
            raise TypeError(f'Argument raster must be of type {Raster}, not '
                            f'type {type(raster)}.')
        obj.__dict__['raster'] = raster
        obj._chunk_size = raster.chunk_size  # pylint: disable=protected-access
        obj._overlap = raster.overlap  # pylint: disable=protected-access

    def __get__(self, obj, objtype=None) -> Raster:
        return obj.__dict__['raster']


class HfunRaster(BaseHfun, Raster):
    """Raster based size function.

    Creates a raster based size function. The mesh size is specified
    at each point of the grid of the input raster, based on the
    specified criteria.

    Attributes
    ----------
    raster
    hmin
    hmax
    verbosity

    Methods
    -------
    meshdata()
        Return mesh sizes interpolated on an size-optimized
        unstructured mesh
    apply_added_constraints()
        Re-apply the existing constraint. Mostly used internally.
    apply_constraints(constraint_list)
        Apply constraint objects in the `constraint_list`.
    add_topo_bound_constraint(...)
        Add size fixed-per-point value constraint to the area
        bounded by specified bounds with expansion/contraction
        rate `rate` specified.
    add_topo_func_constraint(...)
        Add size value constraint based on function of depth/elevation
        to the area bounded by specified bounds with the expansion or
        contraction rate `rate` specified.
    add_courant_num_constraint(...)
        Add constraint based on approximated Courant number
    add_region_constraint(...)
        Add a constraint on size based on a specified region
    add_patch(...)
        Add a region of fixed size refinement with optional expansion
        rate for points outside the region to achieve smooth size
        transition.
    add_contour(level expansion_rate target_size=None, nprocs=None)
        Add refinement based on contour lines auto-extrcted from the
        underlying raster data. The size is calculated based on the
        specified `rate`, `target_size` and the distance from the
        extracted feature line.
    add_channel(...)
        Add refinement for auto-detected narrow domain regions.
        Optionally use an expansion rate for points outside detected
        narrow regions for smooth size transition.
    add_feature(...)
        Decorated method to add size refinement based on the specified
        `expansion_rate`, `target_size`, and distance from the input
        feature lines `feature`.
    get_xy_memcache(window, dst_crs)
        Get XY grid cached onto disk. Useful for when XY needs to be
        projected to UTM so as to avoid reprojecting on every call.
    add_subtidal_flow_limiter(...)
        Add mesh size refinement based on the value as well as
        gradient of the topography within the region between
        specified by lower and upper bound on topography.
    add_constant_value(value, lower_bound=None, upper_bound=None)
        Add fixed size mesh refinement in the region specified by
        upper and lower bounds on topography.

    Notes
    -----
    Currently the implementation of this size function is such that
    when an object is created, the "size" values of this object is
    set to be maximum `np.float32`, and maximum and minimum constraints
    are not applied. After application of any refinement or constrant
    these constraints are actually applied. As a result if a raster
    based size function is created and no `add_*` or `apply_*` method
    is called, the values of `hmin` and `hmax` attributes as well as
    any value on the size function grid is meaningless.

    An important distinction that must be made is between
    **refinements** and **constraints**. These two concepts are applied
    differently when it comes to calculating the sizes. Refinements
    specification guarantees that the sizes in the specified region
    is at most equal to the specified value, however it does **not**
    have any guarantee on the minimum of sizes. In other words if
    multiple refinements are specified, then the size at everypoint
    is equal to the minimum calculated from all of those refinements.
    Contraints are applied a bit differently. Constraints ensure that
    a given condition is met at a given point. A list of specified
    constraints is created and after application of any refinements
    or other constraints, all the constraint are re-applied.
    As a result constraint can be used to ensure the size at a given
    point is not smaller that a specified value. Constraint can also
    be used similar to refinements to ensure the size is smaller
    than a specified value.

    Another important different between contraints and refinements is
    that for refinements the final value is the minimum of all, but
    constraints are applied one at a time and depending on their type
    and condition, it might result on a value between all specified
    maximums and minimums.

    Note that constraints can be conflicting, currently there's no
    automatic conflict resolutions and the constrains are applied in
    the order specified, so if applicable the last one overrides all
    else.
    """

    _raster = HfunInputRaster()

    def __init__(self,
                 raster: Raster,
                 hmin: Optional[float] = None,
                 hmax: Optional[float] = None,
                 verbosity: int = 0,
                 initial_value: Optional[str] = None,
                 metric_crs: Union[str, CRS, None] = 'auto',
                 ) -> None:
        """Initialize a raster based size function object

        Parameters
        ----------
        raster : Raster
            The input raster file. The sizes are calculated on the
            grid points of the raster's grid. The input raster is
            not modified so that its elevation data can be used for
            topo-based refinement calculations.
        hmin : float or None, default=None
            Global minimum size of mesh for the size function, if not
            specified, the calculated values during refinement and
            constraint applications are not capped off.
        hmax : float or None, default=None
            Global maximum size of mesh for the size function, if not
            specified, the calculated values during refinement and
            constraint applications are not capped off.
        verbosity : int, default=0
            The verbosity of the outputs.
        initial_value : str or None, default=None
            Path of a size function raster to start from (used by the
            collectors' workers) instead of a new size function.
        metric_crs : 'auto', 'utm' or CRS, default='auto'
            Where sizes and distances are measured (see
            ``ocsmesh.geodesy``). With 'auto' and 'utm', each window
            uses its own UTM zone; an explicit CRS is used everywhere.

        Notes
        -----
        All the points in the raster grid are set to have maximum
        `np.float32` value. The `hmin` and `hmax` arguments,
        even if provided, are not applied in during initialization.
        """

        self._xy_cache = {}
        # NOTE: unlike Raster, HfunRaster has no "path" set
        # TODO: Store max and min as two separate constraints instead
        # of private attributes
        self._hmin = float(hmin) if hmin is not None else hmin
        self._hmax = float(hmax) if hmax is not None else hmax
        self._verbosity = int(verbosity)
        self._metric_crs = geodesy.check_metric_crs(metric_crs)
        self._constraints = []
        self._hold_const = False
        self._hold_const_hit = 0

        if initial_value is None:
            # A new size function: every pixel starts at float32 max.
            self._raster = raster
        else:
            # "Wrap existing" mode (workers, and the coordinator taking
            # their results): start from a copy of the size function file
            # rather than writing a blank full-resolution raster first.
            HfunInputRaster.bind(self, raster)
            tmpfd, tmppath = tempfile.mkstemp(prefix=raster_tmpdir)
            os.close(tmpfd)
            shutil.copy2(initial_value, tmppath)
            self._tmpfile = tmppath
            self._src = rasterio.open(self.tmpfile, 'r+')


    @property
    def metric_crs(self):
        """'auto', 'utm' or the CRS where sizes are measured."""
        return self._metric_crs

    def _local_metric_crs(self, bounds):
        """Metric CRS of a window: the explicit ``metric_crs``, else the
        window's UTM zone (None when the raster is metric already)."""
        return geodesy.local_metric_crs(bounds, self.crs, self._metric_crs)

    def _raster_metric_crs(self, coords):
        """Metric CRS of the whole raster, chosen from ``coords`` (in
        the raster's CRS); None when the raster is metric already
        (``geodesy.is_metric``) and no CRS is given explicitly."""
        crs_explicit = geodesy.explicit(self._metric_crs)
        if crs_explicit is not None:
            return crs_explicit
        if not self.crs.is_geographic:
            coords = np.asarray(coords, dtype=float).reshape(-1, 2)
            return geodesy.projected_metric_crs(
                coords[:, 0], coords[:, 1], self.crs, self._metric_crs,
                bounds=self.get_bbox().bounds)
        utm_crs = geodesy.estimate_bounds_utm(
            self.get_bbox().bounds, self.crs)
        if len(coords) == 0:
            return utm_crs
        return geodesy.pick_metric_crs(
            coords[:, 0], coords[:, 1], self._metric_crs,
            utm_crs=utm_crs, geo_crs=self.crs)

    def __del__(self):
        super().__del__()
        for _, memfile_path in self._xy_cache.items():
            pathlib.Path(memfile_path).unlink(missing_ok=True)


    def _resolution_m(self) -> float:
        """Approximate x pixel size in metres."""

        if self.crs.is_geographic:
            return abs(self.dx) * 111_000
        return abs(self.dx) * self.crs.axis_info[0].unit_conversion_factor

    def meshdata(
            self,
            window: Optional[rasterio.windows.Window] = None,
            verbosity : Optional[bool] = None,
            mesh_engine: str = 'gmsh',
            stride: Optional[int] = None,
            **mesh_options
            ) -> MeshData:
        """
        Interpolates mesh size function on an unstructred mesh

        Parameters
        ----------
        window : rasterio.windows.Window or None, default=None
            If provided, a single window on raster for which the
            mesh size is to be returned.
        verbosity : bool or None, default=None
            The verbosity of the output.
        mesh_engine: str, default='gmsh'
            Engine to use for generating background mesh ('gmsh' or 'triangle').
        stride: int or None
            Determines the sampling frequency in the hfun as:
            stride = int(hmin / dem_res / 2)
        mesh_options:
            Arguments for meshing options.

        Returns
        -------
        MeshData
            Size function calculated and interpolated on an unstructured mesh.
        """

        if window is None:
            iter_windows = list(self.iter_windows())
        else:
            iter_windows = [window]

        _logger.info(f'Configuring engine: {mesh_engine}...')
        # For gmsh, default the boundary representation to 'adapt' so the
        # boundary vertices are resampled to match the hfun resolution
        # (improves background mesh quality). Callers can still override.
        # TriangleOptions does not accept this kwarg, so gate on engine.
        if mesh_engine == 'gmsh':
            mesh_options.setdefault('bnd_representation', 'adapt')
        # Factory handles loading the specific engine module (abstraction safe)
        engine = get_mesh_engine(mesh_engine, **mesh_options)

        # Auto-compute stride when not provided by the caller.
        #
        # Why this matters:
        #   1/9" CUDEM tiles at ~3 m/pixel resolution produce ~65 M points per
        #   tile window. Passing all of them to gmsh.view.addListData() requires
        #   building a Python list of ~260 M floats (≈2 GB RAM per worker). With
        #   15+ workers in a Pool this stalls or OOMs the job entirely.
        #
        # The fix: subsample the sizing field so it has roughly 2 sample points
        # per minimum-element interval. Gmsh interpolates the background field
        # spatially, so sub-metre precision in the sizing function is wasted —
        # gmsh only needs enough points to capture the spatial gradient of the
        # size function (set by hmin and expansion_rate). A stride of
        #   stride = int(hmin / dem_res_m / 2)
        # keeps ~2 samples per hmin and is always >= 1.
        #
        # For hmin=1000 m and CUDEM 1/9" (≈3 m/px): stride ≈ 166 → ~2,400
        # points per tile instead of 65 M. For coarser DEMs (e.g. GEBCO 15"
        # ≈ 460 m/px): stride = 1 (no subsampling needed, field is already small).
        #
        # Resolution in metres: for a geographic CRS 1 degree ≈ 111,000 m
        # (simple and conservative: it ignores the cos(lat) shrink of dx);
        # for a projected CRS the axis unit (m, ft, ...) is converted.
        # Callers can always pass an explicit stride= to override.
        if stride is None and self.hmin is not None:
            dem_res_m = self._resolution_m()
            if dem_res_m > 0:
                stride = max(1, int(self.hmin / dem_res_m / 2))
                _logger.info(
                    f"Auto-computed stride={stride} "
                    f"(hmin={self.hmin} m, dem_res≈{dem_res_m:.1f} m/px)"
                )

        tria_list = []
        coords_list = []
        values_list = []
        idx_offset = 0

        for i_win, win in enumerate(iter_windows):
            _logger.debug(f"Processing window {i_win+1}/{len(iter_windows)}")

            x0, y0, x1, y1 = self.get_window_bounds(win)
            win_crs = self._local_metric_crs((x0, y0, x1, y1))

            # --- Stride Logic (Optional Optimization) ---
            # If stride is provided, we read a subset of data to save memory
            step = stride if stride is not None else 1

            # Per-window point-count cap: if the strided field still exceeds
            # _GMSH_MAX_SIZING_PTS, increase step further. This protects
            # against geographically large tiles (e.g. a global GEBCO
            # background) where the resolution-based auto-stride computes
            # stride=1 (correct — the DEM is coarse) but the tile covers such
            # a large geographic extent that total points are still ~100 M+.
            # Only applied when using gmsh (the engine that uses the sizing
            # field); triangle builds its own triangulation and is unaffected.
            if mesh_engine == 'gmsh':
                n_pts_strided = (win.height // step) * (win.width // step)
                if n_pts_strided > _GMSH_MAX_SIZING_PTS:
                    step = max(
                        step,
                        math.ceil(
                            math.sqrt(
                                win.height * win.width / _GMSH_MAX_SIZING_PTS
                            )
                        )
                    )
                    _logger.info(
                        f"Window {i_win+1}/{len(iter_windows)}: stride "
                        f"increased to {step} to cap gmsh sizing field at "
                        f"≤{_GMSH_MAX_SIZING_PTS:,} pts "
                        f"(tile {win.width}×{win.height} px, "
                        f"was {n_pts_strided:,} pts)"
                    )

            # Read window
            start = time()

            # Optimization: If using 'gmsh', we assume it handles point clouds.
            # We skip building the dense triangulation array in Python.
            build_triangles = (mesh_engine != 'gmsh')

            if build_triangles:
                _logger.info('Building hfun triangulation...')
                # Calculate dimensions based on stride (if any)
                dim1 = int(np.ceil(win.width / step))
                dim2 = int(np.ceil(win.height / step))

                rast_tria = np.empty((dim1 - 1, dim2 - 1, 3), dtype=int)
                i = np.arange(dim1 - 1, dtype=int)[:, None]
                j = np.arange(dim2 - 1, dtype=int)[None, :]
                rast_tria[:, :, 0] = i     + j * dim1
                rast_tria[:, :, 1] = (i+1) + j * dim1
                rast_tria[:, :, 2] = (i+1) + (j+1) * dim1
                rast_tria = rast_tria.ravel()
                gc.collect()
            else:
                _logger.info('Engine is Gmsh: Skipping python-side triangulation.')
                rast_tria = None

            # Get Coords
            _logger.info('Building hfun coords...')
            # NOTE: get_xy returns full density. If striding, we should slice.
            if step > 1:
                # Logic to subsample coords if stride is used
                # This is a basic implementation of striding on existing arrays
                full_xy = self.get_xy(win)
                # Reshape to 2D grid to slice
                full_xy = full_xy.reshape(win.height, win.width, 2)
                # Slice [::step, ::step]
                sub_xy = full_xy[::step, ::step, :].reshape(-1, 2)
                rast_coords = sub_xy

                if win_crs is not None:
                    # We have to project the subsampled points
                    transformer = Transformer.from_crs(self.crs,win_crs,
                                                       always_xy=True)
                    xt, yt = transformer.transform(rast_coords[:, 0],
                                                   rast_coords[:, 1])
                    rast_coords = np.column_stack((xt, yt))
            else:
                rast_coords = self.get_xy(win)
                if win_crs is not None:
                    rast_coords = np.array(self.get_xy_memcache(win, win_crs))

            # Get Values
            _logger.info('Building sizing values...')
            # Use out_shape in read() for efficient IO striding if supported,
            # or read and slice numpy array
            if step > 1:
                # Read full then slice (safer for now) or use rasterio decimation
                full_vals = self.get_values(window=win, band=1)
                sub_vals = full_vals[::step, ::step]
                rast_values = sub_vals.flatten().reshape(-1, 1).astype(float)
            else:
                rast_values = np.array(
                    self.get_values(window=win, band=1).flatten().reshape(-1, 1),
                    dtype=float
                )

            if self.hmin is not None:
                rast_values[rast_values < self.hmin] = self.hmin
            if self.hmax is not None:
                rast_values[rast_values > self.hmax] = self.hmax

            # Build Geom
            _logger.info('Building initial geom...')
            # get bbox data
            xgrid = self.get_x(window=win)
            ygrid = np.flip(self.get_y(window=win))
            xgrid, ygrid = np.meshgrid(xgrid, ygrid)
            bottom = xgrid[0, :]
            top = xgrid[1, :]
            del xgrid
            left = ygrid[:, 0]
            right = ygrid[:, 1]
            del ygrid

            # Create a dense polygon by walking along the edges of the grid
            bbox_poly = gpd.GeoSeries(
                Polygon([
                    *[(x, left[0]) for x in bottom][:-1],
                    *[(bottom[-1], y) for y in right][:-1],
                    *[(x, right[-1]) for x in reversed(top)][:-1],
                    *[(bottom[0], y) for y in reversed(left)][:-1]
                ]),
                crs=self.crs
            )
            if win_crs is not None:
                bbox_poly = bbox_poly.to_crs(win_crs)

            _logger.info('Building initial geom done.')
            _logger.info(f'Hfun-raster prep took {time()-start}.')

            # Create MeshData
            # If rast_tria is None (Gmsh case), MeshData handles tria=None gracefully
            win_sizes = MeshData(
                coords=rast_coords,
                tria=rast_tria.reshape(-1, 3) if rast_tria is not None else None,
                values=rast_values,
                crs=self.crs if win_crs is None else win_crs
            )

            # Call Engine
            # This is where abstraction happens. GmshEngine.generate() will handle
            # a points-only MeshData by using addListData("SP").
            win_optim_sizes = engine.generate(bbox_poly, win_sizes)

            # Post processing (Interpolation)
            # Interpolation requires source connectivity (tria) or Nearest Neighbor.
            # If we skipped triangulation, we MUST use nearest neighbor or cKDTree.
            # ocsmesh.utils.interpolate handles this check.
            kwargs = {'method': 'nearest'}
            utils.interpolate(win_sizes, win_optim_sizes, **kwargs)

            # Reproject result
            if win_crs is not None:
                win_optim_sizes.crs = win_crs
                utils.reproject(win_optim_sizes, self.crs)

            # Collect results
            if win_optim_sizes.tria is not None:
                tria_list.append(win_optim_sizes.tria + idx_offset)

            coords_list.append(win_optim_sizes.coords)
            values_list.append(win_optim_sizes.values)
            idx_offset += len(win_optim_sizes.coords)

        # Concatenate
        output_coords = np.concatenate(coords_list)
        if tria_list:
            output_tria = np.concatenate(tria_list)
        else:
            output_tria = None # Return point cloud if engine returned points

        output_values = np.concatenate(values_list)

        # Final projection to the metric CRS of the whole raster
        output_crs = self.crs
        calc_crs = self._raster_metric_crs(output_coords)
        if calc_crs is not None and not calc_crs.equals(self.crs):
            transformer = Transformer.from_crs(self.crs, calc_crs, always_xy=True)
            output_coords = np.vstack(
                transformer.transform(output_coords[:, 0], output_coords[:, 1])
            ).T
            output_crs = calc_crs

        return MeshData(
            coords=output_coords,
            tria=output_tria,
            values=output_values,
            crs=output_crs
        )


    @contextmanager
    def hold_applying_added_constratins(self):
        try:
            self._hold_const = True
            yield
        finally:
            self._hold_const = False
            if self._hold_const_hit > 0:
                self.apply_added_constraints()
                self._hold_const_hit = 0


    def refine_on(
            self,
            topo: Optional[Raster],
            apply: Callable[['HfunRaster'], None]
            ) -> None:
        """Compute refinements on another grid and add them to this one.

        ``apply(hfun)`` calls refinement methods (e.g.
        `add_subtidal_flow_limiter`) on a size function built over
        `topo`, usually the same DEM at a finer resolution than this
        size function's grid. The result is then reduced onto this grid
        keeping the smallest size of the finer pixels in each cell, and
        combined with the current sizes by taking the minimum, as any
        refinement does. Nodata cells of this grid are left unchanged
        and the added constraints are re-applied.

        Parameters
        ----------
        topo : Raster or None
            DEM to compute the refinements on. If `None` or on the same
            grid as this size function, ``apply(self)`` is called.
        apply : callable
            Called with the size function to refine.

        Returns
        -------
        None
        """

        if topo is None or _same_grid(topo, self.raster):
            apply(self)
            return

        fine = HfunRaster(topo, hmin=self._hmin, hmax=self._hmax,
                          verbosity=self._verbosity,
                          metric_crs=self._metric_crs)
        apply(fine)

        # TODO: a better reduction for flow limiters. Keeping the
        # smallest fine size in each cell makes a flow limiter computed
        # on the native DEM far too fine on a coarse grid (NJ: +224% to
        # +367% mesh nodes at 0.5-1.0 x hmin), and slopes from a coarse
        # DEM are too gentle, so no resampling setting works for flow
        # limiters yet and resampling_factor='optimum' does not cover
        # them. On NJ (serial, flow limiter on the grid itself) a finer
        # grid does not help: nodes -39% at 1.0, -21% at 0.5, -19% at
        # 0.25, -46% at 0.125, with 25-43% of the area shifted by more
        # than 10%. The limiter follows the slopes of the 3 m pixels,
        # which any resampling smooths, so keep the native slopes and
        # change the reduction: try the mean, the median or a low
        # percentile of the fine sizes per cell (or of the slopes before
        # the sizes). The two failures bracket the native run, so the
        # answer should lie between them; validate against the native
        # run as the other refinements were, then give flow limiters an
        # entry that works in resampling.OPTIMUM_REFINEMENTS.
        # Pixels with no refinement hold float32 max: treat them as
        # nodata so they never win the minimum.
        fill = getattr(np.finfo(np.float32), 'max')
        reduced = np.full((self.src.height, self.src.width), fill,
                          dtype=np.float32)
        rasterio.warp.reproject(
            source=rasterio.band(fine.src, 1),
            destination=reduced,
            src_transform=fine.src.transform,
            src_crs=fine.src.crs,
            src_nodata=fill,
            dst_transform=self.src.transform,
            dst_crs=self.src.crs,
            dst_nodata=fill,
            resampling=Resampling.min)
        del fine
        gc.collect()

        with self.modifying_raster() as dst:
            for window in self.iter_windows():
                current = self.get_values(band=1, window=window)
                values = np.minimum(
                    current, reduced[window.toslices()]).astype(
                        self.dtype(1))
                nodata = self._topo_nodata(window)
                values[nodata] = current[nodata]
                dst.write_band(1, values, window=window)

        if self._constraints:
            self.apply_added_constraints()


    def apply_added_constraints(self) -> None:
        """Apply all the added constraints

        This method is implemented for internal use. It's public
        because it needs to be called from outside the class through
        a decorator.

        Parameters
        ----------

        Returns
        -------
        None
        """

        if self._hold_const:
            self._hold_const_hit += 1
            return
        self.apply_constraints(self._constraints)


    def apply_constraints(
            self,
            constraint_list: Iterable[Constraint]
            ) -> None:
        """Applies constraints specified by the list of contraint objects.

        Applies constraints from the provided list `constraint_list`,
        but doesn't not store them in the internal size function
        constraint list. This is mostly for internal use.

        Parameters
        ----------
        constraint_list : iterable of Constraint
            List of constraint objects to be applied to (not stored in)
            the size function.

        Returns
        -------
        None
        """

        # TODO: Validate conflicting constraints

        # Apply constraints
        with self.modifying_raster() as dst:
            iter_windows = list(self.iter_windows())
            tot = len(iter_windows)

            for i, window in enumerate(iter_windows):
                hfun_values = self.get_values(band=1, window=window)
                rast_values = self.raster.get_values(band=1, window=window)
                nodata = self._topo_nodata(window)
                original = hfun_values[nodata]


                # Get locations
                local_crs = self._local_metric_crs(
                        self.get_window_bounds(window))

                if local_crs is not None:
                    xy = self.get_xy_memcache(window, local_crs)
                else:
                    # None: the CRS is metric already (geodesy.is_metric)
                    local_crs = self.crs
                    xy = self.get_xy(window)


                # Apply custom constraints
                _logger.debug(f'Processing window {i+1}/{tot}.')
                for constraint in constraint_list:
                    hfun_values = constraint.apply(
                            rast_values, hfun_values, locations=xy, crs=local_crs)
                hfun_values[nodata] = original

                # Apply global constraints
                if self.hmin is not None:
                    hfun_values[hfun_values < self.hmin] = self.hmin
                if self.hmax is not None:
                    hfun_values[hfun_values > self.hmax] = self.hmax

                dst.write_band(1, hfun_values, window=window)
                del rast_values
                gc.collect()


    @apply_constraints_wrap
    def add_topo_bound_constraint(
            self,
            value: Union[float, npt.NDArray[np.float32]],
            upper_bound: float = np.inf,
            lower_bound: float = -np.inf,
            value_type: Literal['min', 'max'] = 'min',
            rate: float = 0.01
            ) -> None:
        """Add a fixed-value or fixed-matrix constraint.

        Add a fixed-value or fixed-matrix constraint to the region
        of the size function specified by lower and upper elevation
        of the underlying DEM. Optionally a `rate` can be specified
        to relax the constraint gradually outside the bounds.

        Parameters
        ----------
        value : float or array-like
            A single fixed value or array of values to be used for
            mesh size if condition is not met based on `value_type`.
            In case of an array the dimensions must match or be
            broadcastable to the raster grid.
        upper_bound : float, default=np.inf
            Maximum elevation to cut off the region where the
            constraint needs to be applied
        lower_bound : float, default=-np.inf
            Minimum elevation to cut off the region where the
            constraint needs to be applied
        value_type : {'min', 'max'}, default='min'
            Type of contraint. If 'min', it means the mesh size
            should not be smaller than the specified `value` at each
            point.
        rate : float, default=0.01
            Rate of relaxation of constraint outside the region defined
            by `lower_bound` and `upper_bound`.

        Returns
        -------
        None

        See Also
        --------
        add_topo_func_constraint :
            Addint constraint based on function of topography
        add_courant_num_constraint :
            Add constraint based on approximated Courant number
        """

        # TODO: Validate conflicting constraints, right now last one wins
        self._constraints.append(TopoConstConstraint(
            value, upper_bound, lower_bound, value_type, rate))


    @apply_constraints_wrap
    def add_topo_func_constraint(
            self,
            func: Callable[[npt.NDArray[np.float32]], npt.NDArray[np.float32]]
                = _default_topo_func,
            upper_bound: float = np.inf,
            lower_bound: float = -np.inf,
            value_type: Literal['min', 'max'] = 'min',
            rate: float = 0.01
            ) -> None:
        """Add constraint based on a function of the topography

        Add a constraint based on the provided function `func` of
        the topography and apply to the region of the size function
        specified by lower and upper elevation of the underlying DEM.
        Optionally a `rate` can be specified to relax the constraint
        gradually outside the bounds.

        Parameters
        ----------
        func : callable
            A function to be applied on the topography to acquire the
            values to be used for mesh size if condition is not met
            based on `value_type`.
        upper_bound : float, default=np.inf
            Maximum elevation to cut off the region where the
            constraint needs to be applied
        lower_bound : float, default=-np.inf
            Minimum elevation to cut off the region where the
            constraint needs to be applied
        value_type : {'min', 'max'}, default='min'
            Type of contraint. If 'min', it means the mesh size
            should not be smaller than the value calculated from the
            specified `func` at each point.
        rate : float, default=0.01
            Rate of relaxation of constraint outside the region defined
            by `lower_bound` and `upper_bound`.

        Returns
        -------
        None

        See Also
        --------
        add_topo_bound_constraint :
            Add fixed-value or fixed-matrix constraint.
        add_courant_num_constraint :
            Add constraint based on approximated Courant number
        """

        # TODO: Validate conflicting constraints, right now last one wins
        self._constraints.append(TopoFuncConstraint(
            func, upper_bound, lower_bound, value_type, rate))

    @apply_constraints_wrap
    def add_courant_num_constraint(
            self,
            upper_bound: float = 0.9,
            lower_bound: Optional[float] = None,
            timestep: float = 150,
            wave_amplitude: float = 2
            ) -> None:
        """Add constraint based on approximated Courant number bounds


        Parameters
        ----------
        upper_bound : float, default=0.9
            Maximum Courant number to allow on this mesh size function
        lower_bound : float or None, default=None
            Minimum Courant number to allow on this mesh size function
        timestep : float
            Timestep size (:math:`seconds`) to
        wave_amplitude : float, default=2
            Free surface elevation (:math:`meters`) from the reference
            (i.e. wave height)

        Returns
        -------
        None

        See Also
        --------
        add_topo_bound_constraint :
            Add fixed-value or fixed-matrix constraint.
        add_topo_func_constraint :
            Add constraint based on a function of the topography.
        """

        # TODO: Validate conflicting constraints, right now last one wins
        if upper_bound is None and lower_bound is None:
            raise ValueError("Both upper and lower Courant bounds can NOT be None!")

        if upper_bound is not None:
            self._constraints.append(
                CourantNumConstraint(
                    value=upper_bound,
                    timestep=timestep,
                    wave_amplitude=wave_amplitude,
                    value_type='max'
                )
            )
        if lower_bound is not None:
            self._constraints.append(
                CourantNumConstraint(
                    value=lower_bound,
                    timestep=timestep,
                    wave_amplitude=wave_amplitude,
                    value_type='min'
                )
            )


    @apply_constraints_wrap
    def add_region_constraint(
            self,
            value: Union[float, npt.NDArray[np.float32]],
            shape: Union[Polygon, MultiPolygon],
            crs: Union[CRS, str] = None,
            value_type: Literal['min', 'max'] = 'min',
            rate: float = 0.01
            ) -> None:
        """Add a value contraint for the points in specified region

        Add a fixed-value constraint to the region of the size function
        specified by the input shape.  Optionally a `rate` can be
        specified to relax the constraint gradually outside the bounds.

        Parameters
        ----------
        value : float or array-like
            A single fixed value to be used for
            mesh size if condition is not met based on `value_type`.
        shape: MultiPolygon or Polygon
            Region of specified constraint
        crs: CRS or None, default=None
            The CRS of the input shape
        value_type : {'min', 'max'}, default='min'
            Type of contraint. If 'min', it means the mesh size
            should not be smaller than the specified `value` at each
            point.
        rate : float, default=0.01
            Rate of relaxation of constraint outside the specified region

        Returns
        -------
        None

        See Also
        --------
        add_topo_bound_constraint :
            Add fixed-value or fixed-matrix constraint.
        add_topo_func_constraint :
            Addint constraint based on function of topography
        add_courant_num_constraint :
            Add constraint based on approximated Courant number
        """

        if crs is None:
            warnings.warn(
                "No CRS is provided for the contraint shape."
                + " Assuming CRS is the same as size function's raster",
                category=UserWarning
            )
            crs = self.crs

        self._constraints.append(
            RegionConstraint(
                value=value,
                shape=shape,
                crs=crs,
                value_type=value_type,
                rate=rate
            )
        )


    @apply_constraints_wrap
    @utils.add_pool_args
    def add_patch(
            self,
            multipolygon: Union[MultiPolygon, Polygon],
            expansion_rate: Optional[float] = None,
            target_size: Optional[float] = None,
            *, # kwarg-only comes after this
            pool: Optional[Pool] = None,
            ) -> None:
        """Add refinement as a region of fixed size with an optional rate

        Add a refinement based on a region specified by `multipolygon`.
        The fixed `target_size` refinement can be expanded outside the
        region specified by the shape if `expansion_rate` is provided.

        Parameters
        ----------
        multipolygon : MultiPolygon or Polygon
            Shape of the region to use specified `target_size` for
            refinement.
        expansion_rate : float or None, default=None
            Optional rate to use for expanding refinement outside
            the specified shape in `multipolygon`.
        target_size : float or None, default=None
            Fixed target size of mesh to use for refinement in
            `multipolygon`
        pool : Pool
            Pre-created and initialized process pool to be used for
            parallel sections of the algorithm.

        Returns
        -------
        None

        See Also
        --------
        add_feature :
            Add refinement for specified line string
        add_contour :
            Add refinement for auto-extracted contours
        add_channel :
            Add refinement for auto-extracted narrow regions
        add_subtidal_flow_limiter :
            Add refinement based on topograph
        add_constant_value :
            Add refinement with fixed value
        """

        # pylint: disable=R0801
        # TODO: Support other shapes - call buffer(1) on non polygons(?)
        if not isinstance(multipolygon, (Polygon, MultiPolygon)):
            raise TypeError(
                    f"Wrong type \"{type(multipolygon)}\""
                    f" for multipolygon input.")

        if isinstance(multipolygon, Polygon):
            multipolygon = MultiPolygon([multipolygon])




        # check target size
        target_size = self.hmin if target_size is None else target_size
        if target_size is None:
            # pylint: disable=W0101
            raise ValueError('Argument target_size must be specified if no '
                             'global hmin has been set.')
        if target_size <= 0:
            raise ValueError("Argument target_size must be greater than zero.")

        # Nothing to refine (e.g. no channels detected on this tile):
        # leave the size function as it is.
        if multipolygon.is_empty:
            _logger.info('add_patch: empty shape, size function unchanged.')
            return

        # Polygons too far away to change this raster are left out
        # (their mask is empty and their expansion reaches hmax first).
        near = _within_reach(
            list(multipolygon.geoms), tuple(self.src.bounds),
            self.crs, _reach_m(self.hmax, target_size, expansion_rate))
        if not near:
            _logger.info('add_patch: no shape near this raster.')
            if expansion_rate is not None:
                # What the expansion of far shapes gives: hmax.
                with self.modifying_raster(driver='GTiff') as dst:
                    for window in self.iter_windows():
                        dst.write_band(
                            1, self._capped_at_hmax(window), window=window)
            return
        multipolygon = MultiPolygon(near)

        # For expansion_rate
        if expansion_rate is not None:
            exteriors = [ply.exterior for ply in multipolygon.geoms]
            interiors = [
                inter for ply in multipolygon.geoms for inter in ply.interiors]

            features = MultiLineString([*exteriors, *interiors])
            # pylint: disable=E1123, E1125
            self.add_feature(
                feature=features,
                expansion_rate=expansion_rate,
                target_size=target_size,
                pool=pool)

        with self.modifying_raster(driver='GTiff') as dst:
            iter_windows = list(self.iter_windows())
            tot = len(iter_windows)
            for i, window in enumerate(iter_windows):
                _logger.debug(f'Processing window {i+1}/{tot}.')
                # NOTE: We should NOT transform polygon, user just
                # needs to make sure input polygon has the same CRS
                # as the hfun (we don't calculate distances in this
                # method)

                _logger.info('Creating mask from shape ...')
                start = time()
                try:
                    mask, _, _ = rasterio.mask.raster_geometry_mask(
                        self.src, multipolygon.geoms,
                        all_touched=True, invert=True)
                    mask = mask[rasterio.windows.window_index(window)]

                except ValueError:
                    # If there's no overlap between the raster and
                    # shapes then it throws ValueError, instead of
                    # checking for intersection, if there's a value
                    # error we assume there's no overlap
                    _logger.debug(
                        'Polygons don\'t intersect with the raster')
                    # Every window must be written: an unwritten window
                    # of the new file reads as 0, which clamps to hmin.
                    dst.write_band(
                        1, self.get_values(window=window), window=window)
                    continue
                _logger.info(
                    f'Creating mask from shape took {time()-start}.')

                values = self.get_values(window=window).copy()
                if mask.any():
                    # NOTE: Don't continue, otherwise the final
                    # destination file might end up being empty!
                    values[mask] = target_size
                if self.hmin is not None:
                    values[np.where(values < self.hmin)] = self.hmin
                if self.hmax is not None:
                    values[np.where(values > self.hmax)] = self.hmax
                values = np.minimum(self.get_values(window=window), values)

                _logger.info('Write array to file...')
                start = time()
                dst.write_band(1, values, window=window)
                _logger.info(f'Write array to file took {time()-start}.')


    @apply_constraints_wrap
    def add_contour(
            self,
            level: Union[List[float], float],
            expansion_rate: float,
            target_size: Optional[float] = None,
            nprocs: Optional[int] = None
            ) -> None:
        """Add refinement for auto extracted contours

        Add refinement for the contour lines extracted based on
        level or levels specified by `level`. The refinement
        is relaxed with `expansion_rate` and distance from the
        extracted contour lines.

        Parameters
        ----------
        level : float or list of floats
            Level(s) at which contour lines should be extracted.
        expansion_rate : float
            Rate to use for expanding refinement with distance away
            from the extracted contours.
        target_size : float or None, default=None
            Target size to use on the extracted contours and expand
            from with distance.
        nprocs : int or None, default=None
            Number of processors to use in parallel sections of the
            algorithm

        Returns
        -------
        None

        See Also
        --------
        add_feature :
            Add refinement for specified line string
        add_patch :
            Add refinement for region specified polygon
        add_channel :
            Add refinement for auto-extracted narrow regions
        add_subtidal_flow_limiter :
            Add refinement based on topograph
        add_constant_value :
            Add refinement with fixed value

        Notes
        -----
        This method extracts contours at specified levels and
        the calls `add_feature` by passing those contour lines.
        """

        if not isinstance(level, list):
            level = [level]

        contours = []
        for _level in level:
            # pylint: disable=R1724

            _contours = self.raster.get_contour(_level)
            if isinstance(_contours, GeometryCollection):
                continue
            elif isinstance(_contours, LineString):
                contours.append(_contours)
            elif isinstance(_contours, MultiLineString):
                for _cont in _contours.geoms:
                    contours.append(_cont)

        if len(contours) == 0:
            _logger.info('No contours found!')
            return

        contours = MultiLineString(contours)

        _logger.info('Adding contours as features...')
        # pylint: disable=E1123, E1125
        self.add_feature(
                contours, expansion_rate, target_size,
                nprocs=nprocs)

    @apply_constraints_wrap
    @utils.add_pool_args
    def add_channel(
            self,
            level: float = 0,
            width: float = 1000,
            target_size: float = 200,
            expansion_rate: Optional[float] = None,
            *,
            pool: Optional[Pool] = None,
            tolerance: Optional[float] = None
            ) -> None:
        """Add refinement for auto detected channels

        Automatically detects narrow regions in the domain and apply
        refinement size with an expanion rate (if provided) outside
        the detected area.

        Parameters
        ----------
        level : float, default=0
            High water mark at which domain is extracted for narrow
            region or channel calculations.
        width : float, default=1000
            The cut-off width for channel detection.
        target_size : float, default=200
            Target size to use on the detected channels and expand
            from with distance.
        expansion_rate : float or None, default=None
            Rate to use for expanding refinement with distance away
            from the detected channels.
        pool : Pool
            Pre-created and initialized process pool to be used for
            parallel sections of the workflow.
        tolerance: float or None, default=None
            Tolerance to use for simplifying the polygon extracted
            from DEM data. If `None` don't simplify.

        Returns
        -------
        None

        See Also
        --------
        add_contour :
            Add refinement for auto-extracted contours
        add_patch :
            Add refinement for region specified polygon
        add_feature :
            Add refinement for specified line string
        add_subtidal_flow_limiter :
            Add refinement based on topograph
        add_constant_value :
            Add refinement with fixed value

        Notes
        -----
        """

        channels = self.raster.get_channels(
                level=level, width=width, tolerance=tolerance,
                metric_crs=geodesy.explicit(self._metric_crs))

        if channels is None:
            return

        self.add_patch(
            channels, expansion_rate, target_size, pool=pool)



    @apply_constraints_wrap
    @utils.add_pool_args
    def add_feature(
            self,
            feature: Union[LineString, MultiLineString],
            expansion_rate: float,
            target_size: Optional[float] = None,
            max_verts: int = 200,
            *, # kwarg-only comes after this
            pool: Optional[Pool] = None,
            ) -> None:
        """Add refinement for specified linestring `feature`

        Add refinement for the specified linestrings `feature`.
        The refinement is relaxed with `expansion_rate` and distance
        from the extracted contour lines.

        Parameters
        ----------
        feature : LineString or MultiLineString
            The user-specified line strings for applying refinement on.
        expansion_rate : float
            Rate to use for expanding refinement with distance away
            from the extracted contours.
        target_size : float or None, default=None
            Target size to use on the extracted contours and expand
            from with distance.
        max_verts : int, default=200
            Number of maximum vertices in a feature line that is
            passed to a separate process in parallel section of
            the algorithm.
        pool : Pool
            Pre-created and initialized process pool to be used for
            parallel sections of the algorithm.

        Returns
        -------
        None

        See Also
        --------
        add_contour :
            Add refinement for auto-extracted contours
        add_patch :
            Add refinement for region specified polygon
        add_channel :
            Add refinement for auto-extracted narrow regions
        add_subtidal_flow_limiter :
            Add refinement based on topograph
        add_constant_value :
            Add refinement with fixed value

        Notes
        -----
        See https://outline.com/YU7nSM for an explanation
        about tree algorithms.

        Creating a local projection allows having similar area/length
        calculations as if great circle calculations was being used.

        Another useful refererence:
        https://gis.stackexchange.com/questions/214261/should-we-always-calculate-length-and-area-in-lat-lng-to-get-accurate-sizes-leng
        """

        # TODO: Consider using BallTree with haversine or Vincenty
        # metrics instead of a locally projected window.

        # TODO: Partition features if they are too "long" which results in an
        # improvement for parallel pool. E.g. if a feature is too long, 1
        # processor will be busy and the rest will be idle.

        if not isinstance(feature, (LineString, MultiLineString)):
            raise TypeError(
                f'Argument feature must be of type {LineString} or '
                f'{MultiLineString}, not type {type(feature)}.')

        if isinstance(feature, LineString):
            feature = [feature]

        elif isinstance(feature, MultiLineString):
            feature = list(feature.geoms)

        feature = [line for line in feature if not line.is_empty]

        # check target size
        target_size = self.hmin if target_size is None else target_size
        if target_size is None:
            raise ValueError('Argument target_size must be specified if no '
                             'global hmin has been set.')
        if target_size <= 0:
            raise ValueError("Argument target_size must be greater than zero.")

        # Nothing to refine (e.g. no contour or channel on this tile):
        # leave the size function as it is.
        if not feature:
            _logger.info('add_feature: empty feature, size function unchanged.')
            return

        # `pool` may be None (sequential). KDTree still needs a worker count.
        n_workers = 1 if pool is None else pool._processes  # pylint: disable=W0212

        with self.modifying_raster(driver='GTiff') as dst:
            iter_windows = list(self.iter_windows())
            tot = len(iter_windows)
            for i, window in enumerate(iter_windows):
                _logger.debug(f'Processing window {i+1}/{tot}.')
                local_crs = self._local_metric_crs(
                        self.get_window_bounds(window))

                _logger.info('Repartitioning features...')
                start = time()
                # Lines too far away to change this window are left
                # out before the (costly) repartition and reprojection.
                near = _within_reach(
                    feature, self.get_window_bounds(window), self.crs,
                    _reach_m(self.hmax, target_size, expansion_rate))
                if not near:
                    # Every line is beyond reach: all distances are
                    # capped, which gives hmax everywhere.
                    dst.write_band(
                        1, self._capped_at_hmax(window), window=window)
                    continue
                res = utils.run_starmap(
                    pool,
                    utils.repartition_features,
                    [(linestring, max_verts) for linestring in near]
                    )
                win_feature = functools.reduce(operator.iconcat, res, [])
                _logger.info(f'Repartitioning features took {time()-start}.')

                _logger.info('Resampling features on ...')
                start = time()

                # We don't want to recreate the same transformation
                # many times (it takes time) and we can't pass
                # transformation object to subtask (cinit issue)
                transformer = None
                if local_crs is not None:
                    start2 = time()
                    transformer = Transformer.from_crs(
                        self.src.crs, local_crs, always_xy=True)
                    _logger.info(
                            f"Transform creation took {time() - start2:f}")
                    start2 = time()
                    win_feature = utils.run_starmap(
                        pool,
                        ops.transform,
                        [(transformer.transform, linestring)
                         for linestring in win_feature]
                    )
                    _logger.info(
                            f"Transform apply took {time() - start2:f}")

                transformed_features = utils.run_starmap(
                    pool,
                    utils.transform_linestring,
                    [(linestring, target_size) for linestring in win_feature]
                )
                _logger.info(f'Resampling features took {time()-start}.')
                _logger.info('Concatenating points...')
                start = time()
                points = []
                for geom in transformed_features:
                    if isinstance(geom, LineString):
                        points.extend(geom.coords)
                    elif isinstance(geom, MultiLineString):
                        for linestring in geom.geoms:
                            points.extend(linestring.coords)
                _logger.info(f'Point concatenation took {time()-start}.')

                # No feature points intersect this window (e.g. add_channel
                # detected no channels on this tile). There is nothing to
                # refine here, so skip the KDTree/query which would otherwise
                # raise "data must be of shape (n, m)" on an empty array.
                if len(points) == 0:
                    _logger.info(
                        'No feature points in this window; skipping.')
                    # Every window must be written: an unwritten window
                    # of the new file reads as 0, which clamps to hmin.
                    dst.write_band(
                        1, self.get_values(window=window), window=window)
                    continue

                _logger.info('Generating KDTree...')
                start = time()
                tree = cKDTree(np.array(points))
                _logger.info(f'Generating KDTree took {time()-start}.')
                if local_crs is not None:
                    xy = self.get_xy_memcache(window, local_crs)
                else:
                    xy = self.get_xy(window)

                _logger.info(f'Transforming points took {time()-start}.')
                _logger.info('Querying KDTree...')
                start = time()
                if self.hmax:
                    r = (self.hmax - target_size) / (expansion_rate * target_size)
                    near_dists, neighbors = tree.query(
                        xy, workers=n_workers, distance_upper_bound=r)
                    distances = r * np.ones(len(xy))
                    mask = np.logical_not(np.isinf(near_dists))
                    distances[mask] = near_dists[mask]
                else:
                    distances, _ = tree.query(xy, workers=n_workers)
                _logger.info(f'Querying KDTree took {time()-start}.')
                values = expansion_rate*target_size*distances + target_size
                values = values.reshape(window.height, window.width).astype(
                    self.dtype(1))
                if self.hmin is not None:
                    values[np.where(values < self.hmin)] = self.hmin
                if self.hmax is not None:
                    values[np.where(values > self.hmax)] = self.hmax
                values = np.minimum(self.get_values(window=window), values)
                _logger.info('Write array to file...')
                start = time()
                dst.write_band(1, values, window=window)
                _logger.info(f'Write array to file took {time()-start}.')

    def _capped_at_hmax(self, window: rasterio.windows.Window
                        ) -> npt.NDArray:
        """Window values no larger than hmax (as they are without hmax)."""
        values = self.get_values(window=window)
        if self.hmax is None:
            return values
        return np.minimum(values, np.asarray(self.hmax, dtype=values.dtype))

    def _topo_nodata(self, window: rasterio.windows.Window) -> npt.NDArray[bool]:
        """True where the input topography has no data in ``window``.

        Topography-based refinements must leave these pixels alone:
        a nodata value (e.g. -99999) is not an elevation.
        """
        with rasterio.open(self.raster.tmpfile) as src:
            return src.read_masks(1, window=window) == 0

    def get_xy_memcache(
            self,
            window : rasterio.windows.Window,
            dst_crs: Union[CRS, str]
            ) -> npt.NDArray[float]:
        """Get the transformed locations of raster points.

        Get the locations of raster points in the `dst_crs` CRS.
        This method caches these transformed values for fast retrieval
        upon multiple calls.

        Parameters
        ----------
        window : rasterio.windows.Window
            The raster window for querying location data.
        dst_crs : CRS or str
            The destination CRS for the raster points locations.

        Returns
        -------
        np.ndarray
            Locations of raster points after projecting to `dst_crs`

        See Also
        --------
        get_xy :
            Get the locations of raster points from the raster file.
        """

        tmpfile = self._xy_cache.get(f'{window}{dst_crs}')
        if tmpfile is None:
            _logger.info('Transform points to local CRS...')
            transformer = Transformer.from_crs(
                self.src.crs, dst_crs, always_xy=True)
            # pylint: disable=R1732
#            tmpfile = tempfile.NamedTemporaryFile()
            tmpfd, tmppath = tempfile.mkstemp()
            xy = self.get_xy(window)
            fp = np.memmap(tmppath, dtype='float32', mode='w+', shape=xy.shape)
            os.close(tmpfd)
            fp[:] = np.vstack(
                transformer.transform(xy[:, 0], xy[:, 1])).T
            _logger.info('Saving values to memcache...')
            fp.flush()
            _logger.info('Done!')
            self._xy_cache[f'{window}{dst_crs}'] = tmppath
            return fp[:]

        _logger.info('Loading values from memcache...')
        return np.memmap(tmpfile, dtype='float32', mode='r',
                         shape=((window.width*window.height), 2))[:]

    @apply_constraints_wrap
    def add_subtidal_flow_limiter(
            self,
            hmin: Optional[float] = None,
            hmax: Optional[float] = None,
            lower_bound: Optional[float] = None,
            upper_bound: Optional[float] = None,
            flat_areas: str = 'hmin'
            ) -> None:
        """Add mesh refinement based on topography.

        Calculates a pre-defined function of topography to use
        as values for refinement. The function values are cut off
        using `hmin` and `hmax` and is applied to the region bounded
        by `lower_bound` and `upper_bound`.

        Parameters
        ----------
        hmin : float or None, default=None
            Minimum mesh size in the refinement
        hmax : float or None, default=None
            Maximum mesh size in the refinement
        lower_bound : float or None, default=None
            Lower limit of the cut-off elevation for region to apply
            the fixed `value`.
        upper_bound : float or None, default=None
            Higher limit of the cut-off elevation for region to apply
            the fixed `value`.
        flat_areas : {'hmin', 'keep'}, default='hmin'
            Size on flat cells (zero topography gradient) inside the
            bounds, where the formula below is undefined. ``'hmin'``
            sets them to `hmin` (or the size function's ``hmin`` when
            `hmin` is None), as in earlier versions. ``'keep'`` leaves
            their size unchanged.

        Returns
        -------
        None

        See Also
        --------
        add_feature :
            Add refinement for specified line string
        add_contour :
            Add refinement for auto-extracted contours
        add_patch :
            Add refinement for region specified polygon
        add_channel :
            Add refinement for auto-extracted narrow regions
        add_constant_value :
            Add refinement with fixed value

        Notes
        -----
        The size refinement value is calculated from the topography
        using:

        .. math::
            h = {1 \\over 3} \\times {{|z|} \\over {\\left\\| \\grad z \\right\\|}}

        where :math:`z` is the elevation and :math:`h` is the value of
        the mesh size. Where the gradient is zero, `flat_areas` decides
        the size. Nodata pixels and their neighbours are always left
        unchanged.
        """

        if flat_areas not in ('hmin', 'keep'):
            raise ValueError(
                f"flat_areas must be 'hmin' or 'keep', got {flat_areas!r}")

        hmin = float(hmin) if hmin is not None else hmin
        hmax = float(hmax) if hmax is not None else hmax

        with self.modifying_raster() as dst:

            iter_windows = list(self.iter_windows())
            tot = len(iter_windows)

            for i, window in enumerate(iter_windows):

                _logger.debug(f'Processing window {i+1}/{tot}.')

                x0, y0, x1, y1 = self.get_window_bounds(window)
                local_crs = self._local_metric_crs((x0, y0, x1, y1))
                if local_crs is not None:
                    transformer = Transformer.from_crs(
                            self.crs, local_crs, always_xy=True)
                    (x0, x1), (y0, y1) = transformer.transform(
                            [x0, x1], [y0, y1])
                    dx = np.diff(np.linspace(x0, x1, window.width))[0]
                    dy = np.diff(np.linspace(y0, y1, window.height))[0]
                else:
                    dx = self.dx
                    dy = self.dy
                topobathy = self.raster.get_values(
                    band=1, window=window).astype(np.float64)
                # NaN at nodata: the gradient next to a nodata pixel is
                # then NaN (left unchanged below) instead of a huge slope
                # towards e.g. -99999 that would force hmin there.
                nodata = self._topo_nodata(window)
                topobathy[nodata] = np.nan
                dx, dy = np.gradient(topobathy, dx, dy)
                dh = np.sqrt(dx**2 + dy**2)
                # Flat (dh == 0) and nodata pixels get NaN: no size from the
                # limiter there. A plain array, not a masked one: assigning
                # into a masked array unmasks the element.
                with np.errstate(divide='ignore', invalid='ignore'):
                    hfun_values = np.abs((1./3.)*(topobathy/dh))
                hfun_values[~np.isfinite(hfun_values)] = np.nan
                if flat_areas == 'hmin':
                    flat_size = hmin if hmin is not None else self._hmin
                    if flat_size is not None:
                        hfun_values[(dh == 0) & ~nodata] = flat_size

                if hmin is not None:
                    hfun_values[np.where(hfun_values < hmin)] = hmin

                if hmax is not None:
                    hfun_values[np.where(hfun_values > hmax)] = hmax

                # Don't consider the applied values in the region
                # outside the provided bounds
                if upper_bound is not None:
                    idxs = np.where(topobathy > upper_bound)
                    hfun_values[idxs] = self.get_values(
                        band=1, window=window)[idxs]
                if lower_bound is not None:
                    idxs = np.where(topobathy < lower_bound)
                    hfun_values[idxs] = self.get_values(
                        band=1, window=window)[idxs]
                unknown = np.isnan(hfun_values)
                hfun_values[unknown] = self.get_values(
                    band=1, window=window)[unknown]


                # Apply global hmin and hmax
                if self._hmin is not None:
                    hfun_values[np.where(hfun_values < self._hmin)] = self._hmin
                if self._hmax is not None:
                    hfun_values[np.where(hfun_values > self._hmax)] = self._hmax

                hfun_values = np.minimum(
                    self.get_values(band=1, window=window),
                    hfun_values).astype(
                    self.dtype(1))
                dst.write_band(1, hfun_values, window=window)

    @apply_constraints_wrap
    def add_constant_value(
            self,
            value: float,
            lower_bound: Optional[float] = None,
            upper_bound: Optional[float] = None
            ) -> None:
        """Add refinement of fixed value in the region specified by bounds.

        Apply fixed value mesh size refinement to the region specified
        by bounds (if provided) or the whole domain.

        Parameters
        ----------
        value : float
            Fixed value to use for refinement size
        lower_bound : float or None, default=None
            Lower limit of the cut-off elevation for region to apply
            the fixed `value`.
        upper_bound : float or None, default=None
            Higher limit of the cut-off elevation for region to apply
            the fixed `value`.

        Returns
        -------
        None

        See Also
        --------
        add_feature :
            Add refinement for specified line string
        add_contour :
            Add refinement for auto-extracted contours
        add_patch :
            Add refinement for region specified polygon
        add_channel :
            Add refinement for auto-extracted narrow regions
        add_subtidal_flow_limiter :
            Add refinement based on topograph
        """

        lower_bound = -float('inf') if lower_bound is None \
            else float(lower_bound)
        upper_bound = float('inf') if upper_bound is None \
            else float(upper_bound)

        with self.modifying_raster() as dst:

            iter_windows = list(self.iter_windows())
            tot = len(iter_windows)

            for i, window in enumerate(iter_windows):

                _logger.debug(f'Processing window {i+1}/{tot}.')
                hfun_values = self.get_values(band=1, window=window)
                rast_values = self.raster.get_values(band=1, window=window)
                hfun_values[np.where(
                    (rast_values > lower_bound)
                    & (rast_values < upper_bound)
                    & ~self._topo_nodata(window))] = value
                hfun_values = np.minimum(
                    self.get_values(band=1, window=window),
                    hfun_values.astype(self.dtype(1)))
                dst.write_band(1, hfun_values, window=window)
                del rast_values
                gc.collect()

    @property
    def raster(self):
        """Read-only attribute to reference to the input raster"""

        return self._raster

    @property
    def hmin(self):
        """Read-only attribute for the minimum mesh size constraint"""

        return self._hmin

    @property
    def hmax(self):
        """Read-only attribute for the maximum mesh size constraint"""

        return self._hmax

    @property
    def verbosity(self):
        """Modifiable attribute for the verbosity of the output"""

        return self._verbosity

    @verbosity.setter
    def verbosity(self, verbosity: int):
        self._verbosity = verbosity


def _same_grid(a: Raster, b: Raster) -> bool:
    """True when two rasters share their shape and transform."""

    return (a.src.width == b.src.width and a.src.height == b.src.height
            and a.src.transform.almost_equals(b.src.transform))


def transform_point(
        x: npt.NDArray[float],
        y: npt.NDArray[float],
        src_crs: Union[CRS, str],
        utm_crs: Union[CRS, str],
        ) -> Tuple[npt.NDArray[float], npt.NDArray[float]]:
    """Transform input locations to the destination CRS `utm_crs`

    Parameters
    ----------
    x : npt.NDArray[float]
        Vector of x locations.
    y : npt.NDArray[float]
        Vector of y locations.
    src_crs : Union[CRS, str]
        Source CRS for location transformation.
    utm_crs : Union[CRS, str]
        Destination CRS for location transformation.

    Returns
    -------
    Tuple[npt.NDArray[float], npt.NDArray[float]]
        Tuplpe of transformed x and y arrays.
    """
    transformer = Transformer.from_crs(src_crs, utm_crs, always_xy=True)
    return transformer.transform(x, y)


def transform_polygon(
    polygon: Polygon,
    src_crs: CRS = None,
    utm_crs: CRS = None
    ) -> Polygon:
    """Transform the input polygon to the destination CRS `utm_crs`

    Parameters
    ----------
    polygon : Polygon
        Input polygon to be transformed from `src_crs` to `utm_crs`.
    src_crs : Union[CRS, str]
        Source CRS for location transformation.
    utm_crs : Union[CRS, str]
        Destination CRS for location transformation.

    Returns
    -------
    Polygon
        Transformed polygon in the destination `utm_crs`.
    """

    if utm_crs is not None:
        transformer = Transformer.from_crs(
            src_crs, utm_crs, always_xy=True)

        polygon = ops.transform(
                transformer.transform, polygon)
    return polygon
