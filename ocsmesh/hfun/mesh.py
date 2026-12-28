"""This module define class for mesh based size function
"""

import functools
import logging
import operator
import warnings
from collections import defaultdict
from contextlib import contextmanager
from typing import Union, Optional, Iterable, Literal
from multiprocessing.pool import Pool
from time import time

from matplotlib.transforms import Bbox
from scipy.spatial import cKDTree
import numpy as np
import numpy.typing as npt
from pyproj import CRS, Transformer
from shapely import ops
from shapely.geometry import (
    LineString, MultiLineString, Polygon, MultiPolygon)

from ocsmesh.internal import MeshData
from ocsmesh.hfun.base import BaseHfun
from ocsmesh.crs import CRS as CRSDescriptor
from ocsmesh import Mesh
from ocsmesh import utils, geodesy
from ocsmesh.features.constraint import (
    Constraint,
    RegionConstraint,
    apply_constraints_wrap
)

_logger = logging.getLogger(__name__)

class HfunMesh(BaseHfun):
    """Mesh based size function.

    Creates a mesh based size function. The mesh size is specified
    at each point of the mesh based on the specified criteria.

    Attributes
    ----------
    hmin
    hmax
    mesh
    crs

    Methods
    -------
    meshdata()
        Return mesh sizes specified on the points of the  underlying
        mesh.
    size_from_mesh()
        Calculate values of the size function at each point on the
        underlying mesh, based on the length of edges connected to
        that point.
    add_patch(multipolygon, expansion_rate=None,
              target_size=None, nprocs=None)
        Add a region of fixed size refinement with optional expansion
        rate for points outside the region to achieve smooth size
        transition.
    add_feature(feature, expansion_rate, target_size=None,
                max_verts=200, *, nprocs=None, pool=None)
        Decorated method to add size refinement based on the specified
        `expansion_rate`, `target_size`, and distance from the input
        feature lines `feature`.
    apply_added_constraints()
        Re-apply the existing constraint. Mostly used internally.
    apply_constraints(constraint_list)
        Apply constraint objects in the `constraint_list`.
    add_region_constraint(...)
        Add a constraint on size based on a specified region.
    get_bbox(**kwargs)
        Return  the bounding box of the underlying mesh.

    Notes
    -----
    Unlike raster size function, mesh based size function doesn't
    support topo-based constraint at this point.
    """

    _crs = CRSDescriptor()

    def __init__(self, mesh: Mesh,
                 metric_crs: Union[str, CRS, None] = 'auto') -> None:
        """Initialize a mesh based size function object

        Parameters
        ----------
        mesh : Mesh
            Input mesh object whose points are used for specifying
            sizes of the mesh to be generated. Note the underlying
            mesh is not copied, it is overriden by methods in the
            object of this type.
        metric_crs : 'auto', 'utm' or CRS, default='auto'
            Where sizes and distances are measured (see
            ``ocsmesh.geodesy``): an explicit CRS, else the UTM zone of
            the mesh.

        Notes
        -----
        When a size function is created from a mesh, it takes
        the values associated with the underlying mesh. Unless
        `size_from_mesh` is called or refinements are applied, the
        values can be meaningless.

        Unlike raster size function where the user defines the
        minimum and maximum, for mesh based hfun, the minimum and
        maximum is based on the values stored on the mesh.

        Note that currently object of this type holds onto a crs
        variable separate from `mesh.crs`. Because of this, if the
        user is not careful, one might run into unexpected behavior!
        """

        self._mesh = mesh
        self._crs = mesh.crs
        self._metric_crs = geodesy.check_metric_crs(metric_crs)
        self._constraints = []
        self._hold_const = False
        self._hold_const_hit = 0

    @property
    def metric_crs(self):
        """'auto', 'utm' or the CRS where sizes are measured."""
        return getattr(self, '_metric_crs', geodesy.AUTO)

    def _mesh_metric_crs(self, msh=None):
        """Metric CRS of the mesh (None when it is in it already):
        the explicit ``metric_crs``, else the mesh's UTM zone."""
        msh = self.mesh.meshdata if msh is None else msh
        crs_explicit = geodesy.explicit(self.metric_crs)
        if crs_explicit is None:
            return utils.estimate_mesh_utm(msh)
        if self.crs is not None and CRS.from_user_input(
                self.crs).equals(crs_explicit):
            return None
        return crs_explicit

    def meshdata(self) -> MeshData:
        """Return the size function specified on the underlying mesh

        Return the size function values stored on the underlying mesh.
        The return value is in a projected CRS. If the input mesh
        CRS is geographic, then a local UTM CRS is calculated and used
        for the output of this method.

        Parameters
        ----------

        Returns
        -------
        MeshData
            The size function specified on the points of input mesh.

        Notes
        -----
        This method effectively overrides the CRS of the objects and
        modifies it if the CRS is initially geographic. Note that
        this also affects the underlying mesh object which is **not**
        copied in the contructor.
        """

        calc_crs = self._mesh_metric_crs()
        if calc_crs is not None:
            transformer = Transformer.from_crs(
                self.crs, calc_crs, always_xy=True)
            # Since the coord length remains the same values are not
            # refreshed in `meshdata`
            self.mesh.meshdata.coords = np.vstack(
                transformer.transform(
                    self.mesh.meshdata.coords[:, 0],
                    self.mesh.meshdata.coords[:, 1]
                    )).T
            self.mesh.meshdata.crs = calc_crs
            self._crs = calc_crs

        return self.mesh.meshdata

    def size_from_mesh(self) -> None:
        """Calculates sizes based on the underlying mesh edge lengths.

        Get size function values based on the underlying input mesh
        This method overwrites the values in underlying `meshdata`.

        Parameters
        ----------

        Returns
        -------
        None

        Notes
        -----
        The size calculations are done in a projected CRS or a local
        UTM CRS. However, this method does not modify the
        CRS of the size function, it only updates the values and
        discard the projected CRS it used for calculations.


        """

        # Make sure it's in utm so that sizes are in meters
        hfun_msh = self.mesh.meshdata
        coord = hfun_msh.coords

        transformer = None
        calc_crs = self._mesh_metric_crs(hfun_msh)
        if calc_crs is not None:
            _logger.info('Projecting to the metric CRS...')

            transformer = Transformer.from_crs(
                self.crs, calc_crs, always_xy=True)

        # Calculate length of all edges based on acquired coords
        _logger.info('Getting length of edges...')
        len_dict = utils.calculate_edge_lengths(hfun_msh, transformer)

        # Calculate the mesh size by getting average of lengths
        # associated with each vertex (note there's not id vs index
        # distinction here). This is the most time consuming section
        # as of 04/21
        vert_to_lens = defaultdict(list)
        for verts_idx, edge_len in len_dict.items():
            for vidx in verts_idx:
                vert_to_lens[vidx].append(edge_len)

        _logger.info('Creating size value array for vertices...')
        vert_value = np.array(
            [np.average(vert_to_lens[i]) if i in vert_to_lens else 0
             for i in range(coord.shape[0])])

        # NOTE: Modifying values of underlying mesh
        hfun_msh.values = vert_value.reshape(len(vert_value), 1)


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
            # TODO: Is this relevant for mesh type?
            raise ValueError('Argument target_size must be specified if no '
                             'global hmin has been set.')
        if target_size <= 0:
            raise ValueError("Argument target_size must be greater than zero.")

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

        mesh_values = self.mesh.meshdata.values
        values = mesh_values.copy()

        verts_in = utils.get_verts_in_shape(
            self.mesh.meshdata, shape=multipolygon, from_box=False)

        if len(verts_in):
            # NOTE: Don't continue, otherwise the final
            # destination file might end up being empty!
            values[verts_in, :] = target_size

        # NOTE: unlike raster self.hmin is based on values of this
        # hfun before applying feature; it is ignored so that
        # the new self.hmin becomes equal to "target" specified
#        if self.hmin is not None:
#            values[np.where(values < self.hmin)] = self.hmin
        if self.hmax is not None:
            values[np.where(values > self.hmax)] = self.hmax
        values = values.reshape(mesh_values.shape)
        values = np.minimum(mesh_values, values)

        self.mesh.meshdata.values = values

    @apply_constraints_wrap
    @utils.add_pool_args
    def add_feature(
            self,
            feature: Union[LineString, MultiLineString],
            expansion_rate: float,
            target_size: float = None,
            max_verts=200,
            *, # kwarg-only comes after this
            pool: Optional[Pool] = None
    ):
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
        add_patch :
            Add refinement for region specified polygon

        Notes
        -----
        See https://outline.com/YU7nSM for an explanation
        about tree algorithms.

        Creating a local projection allows having similar area/length
        calculations as if great circle calculations was being used.

        Another useful refererence:
        https://gis.stackexchange.com/questions/214261/should-we-always-calculate-length-and-area-in-lat-lng-to-get-accurate-sizes-leng
        """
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

        # check target size
        target_size = self.hmin if target_size is None else target_size
        if target_size is None:
            raise ValueError('Argument target_size must be specified if no '
                             'global hmin has been set.')
        if target_size <= 0:
            raise ValueError("Argument target_size must be greater than zero.")

        calc_crs = self._mesh_metric_crs()

        # `pool` may be None (sequential). KDTree still needs a worker count.
        n_workers = 1 if pool is None else pool._processes  # pylint: disable=W0212

        _logger.info('Repartitioning features...')
        start = time()
        res = utils.run_starmap(
            pool,
            utils.repartition_features,
            [(linestring, max_verts) for linestring in feature]
            )
        feature = functools.reduce(operator.iconcat, res, [])
        _logger.info(f'Repartitioning features took {time()-start}.')

        _logger.info('Resampling features on ...')
        start = time()

        # We don't want to recreate the same transformation
        # many times (it takes time) and we can't pass
        # transformation object to subtask (cinit issue)
        transformer = None
        if calc_crs is not None:
            start2 = time()
            transformer = Transformer.from_crs(
                self.crs, calc_crs, always_xy=True)
            _logger.info(
                    f"Transform creation took {time() - start2:f}")
            start2 = time()
            feature = [
                ops.transform(transformer.transform, linestring)
                for linestring in feature]
            _logger.info(
                    f"Transform apply took {time() - start2:f}")

        transformed_features = utils.run_starmap(
            pool,
            utils.transform_linestring,
            [(linestring, target_size) for linestring in feature]
        )
        _logger.info(f'Resampling features took {time()-start}.')
        _logger.info('Concatenating points...')
        start = time()
        points = []
        for geom in transformed_features:
            if isinstance(geom, LineString):
                points.extend(geom.coords)
            elif isinstance(geom, MultiLineString):
                for linestring in geom:
                    points.extend(linestring.coords)
        _logger.info(f'Point concatenation took {time()-start}.')

        _logger.info('Generating KDTree...')
        start = time()
        tree = cKDTree(np.array(points))
        _logger.info(f'Generating KDTree took {time()-start}.')

        # We call meshdata() so that it also takes care of utm
        # transformation
        xy = self.meshdata().coords

        _logger.info(f'transforming points took {time()-start}.')
        _logger.info('querying kdtree...')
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
        _logger.info(f'querying kdtree took {time()-start}.')
        values = expansion_rate*target_size*distances + target_size
        # NOTE: unlike raster self.hmin is based on values of this
        # hfun before applying feature; it is ignored so that
        # the new self.hmin becomes equal to "target" specified
#        if self.hmin is not None:
#            values[np.where(values < self.hmin)] = self.hmin
        if self.hmax is not None:
            values[np.where(values > self.hmax)] = self.hmax
        values = np.minimum(self.mesh.meshdata.values.ravel(), values)
        values = values.reshape(self.mesh.meshdata.values.shape)

        self.mesh.meshdata.values = values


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
        # TODO:

        hfun_values = self.mesh.meshdata.values.copy()
        xy = self.mesh.meshdata.coords.copy()

        calc_crs = self._mesh_metric_crs()
        if calc_crs is not None:
            transformer = Transformer.from_crs(
                self.crs, calc_crs, always_xy=True)
            xy = np.vstack(transformer.transform(xy[:, 0], xy[:, 1])).T
        else:
            calc_crs = self.crs

        for constraint in constraint_list:
            hfun_values = constraint.apply(
                    None, hfun_values, locations=xy, crs=calc_crs)

        self.mesh.meshdata.values = hfun_values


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
        """

        if crs is None:
            warnings.warn(
                "No CRS is provided for the contraint shape."
                + " Assuming CRS is the same as size function",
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


    @property
    def hmin(self):
        """Read-only attribute for the minimum mesh size constraint"""

        return np.min(self.mesh.meshdata.values)

    @property
    def hmax(self):
        """Read-only attribute for the maximum mesh size constraint"""

        return np.max(self.mesh.meshdata.values)

    @property
    def mesh(self):
        """Read-only attribute to reference to the input mesh"""

        return self._mesh

    @property
    def crs(self):
        """Read-only attribute holding onto hfun CRS"""

        return self._crs

    def get_bbox(self, **kwargs) -> Union[Polygon, Bbox]:
        """Returns the bounding box of the underlying mesh

        Parameters
        ----------
        kwargs : dict, optional
            Arguments passed to the underlying mesh `get_bbox`

        Returns
        -------
        Polygon or Bbox
            The bounding box of the underlying mesh
        """

        return self.mesh.get_bbox(**kwargs)
