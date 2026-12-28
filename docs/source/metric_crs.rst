Metric CRS
==========

OCSMesh measures sizes, distances, slopes and areas in metres. For
geographic inputs (longitudes and latitudes) it projects to a metric
CRS first. ``metric_crs`` chooses that CRS. It is an argument of
``Hfun`` (and ``HfunCollector``, ``HfunRaster``, ``HfunMesh``) and of
``MeshDriver``, which takes the size function's value when it is not
given.

.. code-block:: python

    import ocsmesh

    hfun = ocsmesh.Hfun(tile_paths, hmin=500, hmax=5000,
                        metric_crs='auto')          # the default
    driver = ocsmesh.MeshDriver(geom, hfun)          # uses hfun's

``'auto'`` (default)
    The composite size function and the meshing use UTM, with the zone
    at the centre of the domain, when UTM's worst size error over the
    domain is at most 0.5%; small and medium domains are projected as
    before. Wider domains get the conformal projection fitted to the
    domain with the smallest worst error: transverse Mercator centred
    on the domain, Lambert conformal conic with standard parallels at
    1/6 and 5/6 of the domain's latitudes, or oblique stereographic
    centred on the domain. Conformal projections keep angles, so mesh
    elements are not stretched; their scale factor is set so that the
    size error is the same at both extremes. The choice is logged.
    Refinements (distances to features, slopes, channel widths and
    areas, constraint rates) keep the UTM zone of each window, which
    is the most accurate locally.
``'utm'``
    UTM everywhere, as before ``metric_crs`` existed.
A CRS (``'EPSG:3338'``, a PROJ string, a ``pyproj.CRS``)
    That CRS for every step, refinements included, in the parallel and
    MPI workers too. It must be projected, in metres.

Worst size error in any direction over each domain's bounding box:

=========================  ==========  ======================  ======
Domain                     UTM         ``'auto'`` picks        Error
=========================  ==========  ======================  ======
New Jersey                 0.05%       UTM (unchanged)         0.05%
Hawaii                     0.31%       UTM (unchanged)         0.31%
Gulf of Mexico             1.66%       LCC                     0.32%
Alaska (172E-130W)         4.97%       LCC                     0.92%
US Atlantic (98W-60W)      6.97%       stereographic           2.59%
South Pacific (160E-150W)  12.2%       LCC                     1.21%
=========================  ==========  ======================  ======

Inputs in a projected CRS
-------------------------

A projected CRS whose axes are in metres (UTM, EPSG:3338, ...) is used
as it is: its coordinates are taken as metres. If its worst size error
over the domain is above 5% (for example Web Mercator, EPSG:3857, away
from the equator), OCSMesh warns, since sizes, distances and rates are
then off by as much; pass ``metric_crs`` to work in a better suited CRS.
A projected CRS in other units (for example US State Plane in US survey
feet) is handled like a geographic input: the metric CRS is chosen from
the inputs' longitudes and latitudes, so ``hmin``, ``hmax``, distances
and rates stay in metres. ``geodesy.is_metric(crs)`` tells the two
apart.

Domains across 180°
-------------------

Longitudes may be in -180..180 or 0-360. The centre of the domain is
taken on the shortest arc that holds all its longitudes, so a domain
crossing 180° (Alaska, the Aleutians, the Pacific) gets the right UTM
zone or fitted projection in either convention. Bounds that cannot be
longitudes and latitudes, or that span more than 180° of longitude,
raise an error instead of computing in degrees.

Longitude convention
--------------------

``Hfun(..., lon_convention='auto')`` and ``Geom(...,
lon_convention='auto')`` set the longitudes of the collectors'
geographic results: for ``Hfun``, each input's size function before
compositing and the footprints and clip shapes that resolve overlaps
between inputs; for ``Geom``, the domain polygon (one polygon across
180°, with no boundary along it). Inputs in either convention, split at
180°, or in a projected CRS across 180° are accepted whatever it is.

``'auto'`` (default)
    Decided from the extents of the inputs (DEMs, meshes,
    ``base_shape``, ``base_mesh``): the largest arc of longitude none of
    them covers is outside the domain. A domain crossing 180° works in
    ``'0-360'``, one crossing 0 in ``'-180..180'``, and any other keeps
    its inputs' own convention (``'0-360'`` when one of them reaches past
    180). Global inputs are left out of the decision. The choice is
    logged and can be read back as ``hfun.lon_convention``.
``'0-360'`` or ``'-180..180'``
    That convention. It warns when the domain crosses the convention's
    own seam (0° for ``'0-360'``, 180° for ``'-180..180'``), where the
    geometry and the mesh would be split.

``MeshDriver`` takes the convention of ``geom`` and ``hfun`` (and raises
if they differ, unless ``lon_convention`` is passed to it), and uses it
when its output ``crs`` is geographic. Meshes are written in EPSG:4326
by ``Mesh.write``; with ``lon_convention='auto'`` (the default) a mesh
across 180° is written in 0-360, so no element straddles the seam, and
other meshes are written as before. ``utils.reproject`` and
``utils.merge_meshdata`` take the same option.

.. code-block:: python

    hfun = ocsmesh.Hfun(['ak_190.tif', 'ak_split_-179.tif'], hmin=100,
                        hmax=10000)
    hfun.lon_convention     # '0-360': the DEMs cross 180
    geom = ocsmesh.Geom(['ak_190.tif', 'ak_split_-179.tif'], zmax=10)
    mesh = ocsmesh.MeshDriver(geom, hfun).run()
    mesh.write('hgrid.gr3', format='grd')    # longitudes in 0-360

Global DEMs
~~~~~~~~~~~

A global DEM is stored cut at one meridian, usually 180° (GEBCO: -180
to 180). ``Geom`` and ``Hfun`` read it in the domain's longitudes before
clipping it to ``base_shape`` (or ``base_mesh``), through a GDAL VRT that
swaps its two halves without copying data, so a domain across the cut
gets both of its ends. Give a base shape: without one, the whole DEM is
used as it is. To write the rolled copy once (to reuse or inspect it):

.. code-block:: python

    ocsmesh.raster.roll_raster_lon('GEBCO_2026.tif', 'GEBCO_2026_360.tif',
                                  lon_convention='0-360')

.. automodule:: ocsmesh.geodesy
    :members: pick_metric_crs, check_metric_crs, estimate_bounds_utm,
              scale_error, lon_arc, pick_lon_convention,
              check_lon_convention
