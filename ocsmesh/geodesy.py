"""Metric coordinate reference systems for size functions and meshing.

OCSMesh measures sizes, distances, slopes and areas in metres. For
geographic inputs it projects to a metric CRS first. ``metric_crs``
chooses that CRS:

``'auto'`` (default)
    UTM, with the zone at the centre of the domain, when the worst
    size error of UTM over the domain is at most ``UTM_MAX_ERROR``
    (0.5%), so small and medium domains are projected as before.
    Otherwise the conformal projection fitted to the domain with the
    smallest worst error: transverse Mercator centred on the domain,
    Lambert conformal conic with standard parallels at 1/6 and 5/6 of
    the domain's latitudes, or oblique stereographic centred on the
    domain. Conformal projections keep angles, so mesh elements are
    not stretched; only their size is scaled, and the scale factor is
    set so that the error is the same at both extremes.
``'utm'``
    Always UTM at the centre of the domain (the behaviour before
    ``metric_crs`` existed).
any CRS (``'EPSG:3338'``, a PROJ string, a ``pyproj.CRS``)
    That CRS, for everything: the domain-wide steps and the tile-local
    ones (distances to features, slopes, channel widths and areas).

With ``'auto'`` and ``'utm'``, tile-local steps keep the UTM zone of
the tile or window they work on, which is the most accurate locally.

Longitudes may be in -180..180 or 0-360; the centre of the domain is
taken on the shortest arc that holds all its longitudes, so domains
crossing 180° get the right UTM zone and projection.

Inputs in a projected CRS are used as they are when its axes are in
metres (``is_metric``); a warning says when its scale error over the
domain is above ``METRIC_SCALE_WARN`` (e.g. Web Mercator away from
the equator). A projected CRS in other units (e.g. US survey feet)
is treated like a geographic one: a metric CRS is chosen from the
inputs' longitudes and latitudes, so ``hmin``, ``hmax``, distances
and rates stay in metres.
"""

import logging
import warnings
from typing import Optional, Tuple, Union

import numpy as np
import shapely
from pyproj import CRS, Proj
import utm


_logger = logging.getLogger(__name__)

AUTO = 'auto'
UTM = 'utm'

# 'auto' keeps UTM when its worst size error over the domain is at
# most this (0.5%)
UTM_MAX_ERROR = 0.005

# Points used to measure projection errors
_N_SAMPLE = 2000

# A metric input CRS whose worst size error over the domain is above
# this (5%) is used as it is, with a warning
METRIC_SCALE_WARN = 0.05

MetricCRS = Union[str, CRS, None]


def check_metric_crs(metric_crs: MetricCRS) -> Union[str, CRS]:
    """``metric_crs`` validated: ``'auto'``, ``'utm'`` or a projected
    ``CRS`` with metre units. ``None`` gives ``'auto'``."""

    if metric_crs is None:
        return AUTO
    if isinstance(metric_crs, str) and metric_crs.lower() in (AUTO, UTM):
        return metric_crs.lower()
    try:
        crs = CRS.from_user_input(metric_crs)
    except Exception as err:  # pylint: disable=broad-exception-caught
        raise ValueError(
            f"metric_crs must be 'auto', 'utm' or a CRS, got "
            f"{metric_crs!r}") from err
    if not crs.is_projected:
        raise ValueError(
            f"metric_crs must be a projected CRS (sizes are in metres), "
            f"got {crs.name}")
    unit = crs.axis_info[0].unit_name if crs.axis_info else 'metre'
    if unit not in ('metre', 'meter'):
        raise ValueError(
            f"metric_crs must have metre units, {crs.name} has {unit}")
    return crs


def explicit(metric_crs: MetricCRS) -> Optional[CRS]:
    """The CRS of an explicit ``metric_crs``, or None for 'auto'/'utm'."""

    checked = check_metric_crs(metric_crs)
    return checked if isinstance(checked, CRS) else None


def wrap_lon(lon, lon_min: float = -180.0):
    """Longitudes put in ``[lon_min, lon_min + 360)``."""

    return (np.asarray(lon, dtype=float) - lon_min) % 360.0 + lon_min


def lon_arc(lon) -> Tuple[float, float]:
    """``(west, east)``: the shortest arc holding all ``lon``.

    ``west`` is in -180..180 and ``east`` in ``west``..``west + 360``,
    so an arc crossing 180° has ``east > 180`` (e.g. 170, 200).
    """

    lon = np.unique(wrap_lon(np.asarray(lon, dtype=float).ravel()))
    if lon.size == 0:
        raise ValueError("no longitudes")
    if lon.size == 1:
        return float(lon[0]), float(lon[0])
    # The largest gap between consecutive longitudes (around the
    # circle) is outside the domain.
    gaps = np.diff(np.append(lon, lon[0] + 360.0))
    k = int(np.argmax(gaps))
    west, east = lon[(k + 1) % lon.size], lon[k]
    if east < west:
        east += 360.0
    return float(west), float(east)


def lon_center(lon) -> float:
    """Centre of the shortest arc holding all ``lon``, in -180..180."""

    west, east = lon_arc(lon)
    return float(wrap_lon((west + east) / 2.0))


def bounds_center(bounds) -> Tuple[float, float]:
    """``(lon, lat)`` centre of geographic ``bounds``, with longitudes
    in -180..180 or 0-360 (``x0 <= x1``); the longitude in -180..180."""

    x0, y0, x1, y1 = bounds
    return float(wrap_lon((x0 + x1) / 2.0)), (y0 + y1) / 2.0


def utm_crs_at(lon: float, lat: float, ellps: str = 'WGS84') -> CRS:
    """The UTM CRS of the zone holding ``(lon, lat)``; ``lon`` may be
    in 0-360. Norway and Svalbard zones as ``utm.from_latlon``."""

    _, _, number, _ = utm.from_latlon(lat, float(wrap_lon(lon)))
    # PyProj 3.2.1 throws error if letter is provided
    return CRS(proj='utm', zone=f'{number}', south=lat < 0, ellps=ellps)


def ellps_of(crs) -> str:
    """PROJ ellipsoid name of geographic ``crs`` (WGS84 or GRS80)."""

    name = CRS.from_user_input(crs).ellipsoid.name
    return {'GRS 1980': 'GRS80', 'WGS 84': 'WGS84'}.get(name, 'WGS84')


def sample_points(lon, lat, n: int = _N_SAMPLE):
    """At most ``n`` of the points, the extreme ones included."""

    lon = np.asarray(lon, dtype=float).ravel()
    lat = np.asarray(lat, dtype=float).ravel()
    ok = np.isfinite(lon) & np.isfinite(lat)
    lon, lat = lon[ok], lat[ok]
    if lon.size <= n:
        return lon, lat
    idx = set(np.linspace(0, lon.size - 1, n).astype(int).tolist())
    unwrapped = _unwrap(lon)
    for arr in (unwrapped, lat):
        idx.update((int(np.argmin(arr)), int(np.argmax(arr))))
    idx = np.array(sorted(idx))
    return lon[idx], lat[idx]


def _unwrap(lon):
    """Longitudes continuous on the shortest arc holding them."""

    west, _ = lon_arc(lon)
    return wrap_lon(lon, west)


def scale_error(crs, lon, lat, rescale: bool = True) -> Tuple[float, float]:
    """``(error, k0)``: the worst size error in any direction of ``crs``
    over the points, as a fraction (0.01 is 1%). Points the CRS cannot
    project give inf.

    ``rescale=True``: after scaling by the best constant ``k0`` (for the
    fitted projections, which are then built with that ``k0``).
    ``rescale=False``: as the CRS is (``k0`` = 1), e.g. for UTM, whose
    scale factor is fixed.
    """

    factors = Proj(CRS.from_user_input(crs)).get_factors(
        wrap_lon(lon), np.asarray(lat, dtype=float), errcheck=False)
    a = np.asarray(factors.tissot_semimajor, dtype=float)
    b = np.asarray(factors.tissot_semiminor, dtype=float)
    if a.size == 0 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return np.inf, 1.0
    hi, lo = a.max(), b.min()
    if not rescale:
        return float(max(hi - 1.0, 1.0 - lo)), 1.0
    return float((hi - lo) / (hi + lo)), float(2.0 / (hi + lo))


def _candidates(lon, lat, ellps):
    """``{name: PROJ string}`` of the conformal projections fitted to
    the points (scale factor 1; it is set afterwards)."""

    west, east = lon_arc(lon)
    lon_0 = float(wrap_lon((west + east) / 2.0))
    south, north = float(np.min(lat)), float(np.max(lat))
    lat_0 = (south + north) / 2.0
    tail = f'+ellps={ellps} +units=m +no_defs'
    cands = {
        'TM centred': f'+proj=tmerc +lat_0={lat_0} +lon_0={lon_0} +k_0=1 {tail}',
        'stereographic centred':
            f'+proj=stere +lat_0={lat_0} +lon_0={lon_0} +k_0=1 {tail}',
    }
    lat_1 = south + (north - south) / 6.0
    lat_2 = north - (north - south) / 6.0
    # A cone needs its standard parallels off the equator's mirror
    # image (lat_1 = -lat_2 is a cylinder)
    if abs(lat_1 + lat_2) > 1.0:
        cands['LCC fitted'] = (
            f'+proj=lcc +lat_1={lat_1} +lat_2={lat_2} +lat_0={lat_0} '
            f'+lon_0={lon_0} +k_0=1 {tail}')
    return cands


def pick_metric_crs(lon, lat, metric_crs: MetricCRS = AUTO,
                    utm_crs: Optional[CRS] = None,
                    geo_crs='EPSG:4326') -> CRS:
    """The metric CRS for a domain given by points (geographic).

    Parameters
    ----------
    lon, lat : array-like
        Points of the domain (e.g. mesh nodes or polygon vertices) in
        ``geo_crs``; longitudes in -180..180 or 0-360.
    metric_crs : 'auto', 'utm' or CRS, default='auto'
        See the module documentation.
    utm_crs : CRS or None
        The UTM CRS to use for 'utm' and to try first for 'auto'. When
        None, the zone at the centre of the points.
    geo_crs : CRS, default='EPSG:4326'
        The CRS of the points.
    """

    checked = check_metric_crs(metric_crs)
    if isinstance(checked, CRS):
        return checked
    ellps = ellps_of(geo_crs)
    lon, lat = sample_points(lon, lat)
    if lon.size == 0:
        raise ValueError("no points to choose a metric CRS from")
    if utm_crs is None:
        west, east = lon_arc(lon)
        utm_crs = utm_crs_at((west + east) / 2.0,
                             (np.min(lat) + np.max(lat)) / 2.0, ellps)
    if checked == UTM:
        return utm_crs

    utm_err, _ = scale_error(utm_crs, lon, lat, rescale=False)
    if utm_err <= UTM_MAX_ERROR:
        _logger.debug(
            f"metric CRS: UTM ({utm_crs.srs}), max size error "
            f"{100 * utm_err:.2f}%")
        return utm_crs

    best = ('UTM', utm_crs, utm_err)
    for name, proj in _candidates(lon, lat, ellps).items():
        err, k0 = scale_error(proj, lon, lat)
        if err < best[2]:
            best = (name, CRS.from_proj4(
                proj.replace('+k_0=1', f'+k_0={k0:.10f}')), err)
    name, crs, err = best
    _logger.info(
        f"metric CRS: {name} ({crs.srs}), max size error "
        f"{100 * err:.2f}% (UTM: {100 * utm_err:.2f}%)")
    return crs


def estimate_bounds_utm(bounds, crs='EPSG:4326') -> Optional[CRS]:
    """UTM CRS at the centre of ``bounds`` (in ``crs``), or None when
    ``crs`` is metric already (``is_metric``). A projected ``crs`` in
    other units (e.g. US survey feet) gets the UTM zone of its
    geographic bounds.

    Longitudes may be in -180..180 or 0-360; bounds of rasters stored
    south-up or east-to-west (``y1 < y0``, ``x1 < x0``) are sorted
    first. Raises ``ValueError`` for bounds that cannot be
    longitudes and latitudes, or that span more than 180° of
    longitude (no UTM zone fits; pass ``metric_crs``), instead of
    leaving the caller to compute in degrees.
    """

    in_crs = CRS.from_user_input(crs)
    if is_metric(in_crs):
        return None
    if not in_crs.is_geographic:
        # projected, not in metres (e.g. US survey feet): the UTM zone
        # of its longitudes and latitudes
        ellps = ellps_of(in_crs)
        bounds = geographic_bounds(in_crs, bounds)
        in_crs = CRS.from_epsg(4326)
    else:
        ellps = ellps_of(in_crs)
    x0, x1 = sorted((float(bounds[0]), float(bounds[2])))
    y0, y1 = sorted((float(bounds[1]), float(bounds[3])))
    if not (-90.0 <= y0 <= y1 <= 90.0 and -180.0 <= x0 and x1 <= 360.0):
        raise ValueError(
            f"Bounds {tuple(bounds)} are not longitudes and latitudes in "
            f"-180..180 or 0-360 x -90..90, although the CRS "
            f"({in_crs.name}) is geographic; check the CRS of the input.")
    if x1 - x0 > 180.0:
        raise ValueError(
            f"Bounds {tuple(bounds)} span {x1 - x0:.1f}° of longitude: no "
            f"UTM zone fits. Pass metric_crs (e.g. metric_crs='auto' with "
            f"the domain's points, or a CRS such as 'EPSG:3338').")
    lon, lat = bounds_center((x0, y0, x1, y1))
    return utm_crs_at(lon, lat, ellps)


def is_metric(crs) -> bool:
    """True for a projected CRS whose horizontal axes are in metres:
    OCSMesh uses its coordinates as metres. False for a geographic CRS
    and for a projected one in other units (e.g. US survey feet)."""

    crs = CRS.from_user_input(crs)
    if crs.is_geographic:
        return False
    horizontal = crs
    if crs.is_compound and crs.sub_crs_list:
        horizontal = crs.sub_crs_list[0]
    axes = horizontal.axis_info[:2]
    return bool(axes) and all(
        abs((axis.unit_conversion_factor or 0.0) - 1.0) < 1e-9
        for axis in axes)


def metres_per_unit(crs) -> float:
    """Metres per unit of the horizontal axes of projected ``crs`` (1
    when unknown)."""

    crs = CRS.from_user_input(crs)
    if crs.is_compound and crs.sub_crs_list:
        crs = crs.sub_crs_list[0]
    axes = crs.axis_info
    return float(axes[0].unit_conversion_factor or 1.0) if axes else 1.0


def projected_metric_crs(x, y, crs, metric_crs: MetricCRS = AUTO,
                         bounds=None) -> Optional[CRS]:
    """The metric CRS of points ``(x, y)`` in projected ``crs``.

    None for a metric ``crs``: the coordinates are used as metres, with
    a warning when its worst size error over the points is above
    ``METRIC_SCALE_WARN``. For a projected ``crs`` in other units (e.g.
    US survey feet), the metric CRS chosen from the points' longitudes
    and latitudes, as for a geographic input (``pick_metric_crs``;
    ``bounds`` in ``crs`` stand in for points when there are none). An
    explicit ``metric_crs`` is for the caller to apply first.
    """

    crs = CRS.from_user_input(crs)
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size:
        lon, lat = lonlat_of(np.column_stack([x, y]), crs)
        lon, lat = sample_points(lon, lat)
    else:
        lon = lat = np.empty(0)
    if is_metric(crs):
        if lon.size:
            err, _ = scale_error(crs, lon, lat, rescale=False)
            if np.isfinite(err) and err > METRIC_SCALE_WARN:
                warnings.warn(
                    f"Coordinates in {crs.name} are used as metres, but "
                    f"its size error over this domain is up to "
                    f"{100 * err:.0f}%: sizes, distances and rates will "
                    f"be off by as much. Pass metric_crs (e.g. 'auto') "
                    f"to work in a better suited CRS.", stacklevel=2)
        return None
    if lon.size == 0:
        if bounds is None:
            return None
        return estimate_bounds_utm(bounds, crs)
    west, east = lon_arc(lon)
    utm_crs = estimate_bounds_utm(
        (west, float(np.min(lat)), east, float(np.max(lat))), 'EPSG:4326')
    return pick_metric_crs(lon, lat, metric_crs, utm_crs=utm_crs)


def local_metric_crs(bounds, crs, metric_crs: MetricCRS = None
                     ) -> Optional[CRS]:
    """The metric CRS of a tile-local step on ``bounds`` (in ``crs``):
    an explicit ``metric_crs``, else the UTM zone of ``bounds`` (None
    when ``crs`` is metric already, ``is_metric``)."""

    crs_explicit = explicit(metric_crs)
    if crs_explicit is not None:
        return crs_explicit
    return estimate_bounds_utm(bounds, crs)


# ---------------------------------------------------------------------
# Longitude conventions: shapes and points against rasters
# ---------------------------------------------------------------------
#
# Inputs may use -180..180 or 0-360 longitudes, and PROJ returns
# -180..180 from any transformation to geographic coordinates. Before a
# geographic comparison (clip, mask, within, reach) one side is shifted
# by a multiple of 360 to the copy nearest the other.


def wrap_lon_near(lon, ref_lon: float):
    """Longitudes shifted by multiples of 360 into ``ref_lon ± 180``.

    Longitudes already there are returned exactly as they are (no
    floating point change), so points on a shape's edge stay on it.
    """

    lon = np.asarray(lon, dtype=float)
    return lon + 360.0 * np.round((ref_lon - lon) / 360.0)


def _shift_x(geom, dx: float):
    if dx == 0.0:
        return geom
    return shapely.transform(geom, lambda xy: xy + np.array([dx, 0.0]))


def align_lon(geoms, ref_lon: float) -> list:
    """Each geometry of ``geoms`` shifted by a multiple of 360 so that
    the centre of its bounds is within ``ref_lon ± 180`` (the copy
    nearest ``ref_lon``). Empty geometries are returned as they are."""

    geoms = list(geoms)
    if not geoms:
        return geoms
    bounds = shapely.bounds(np.asarray(geoms, dtype=object))
    cx = (bounds[:, 0] + bounds[:, 2]) / 2.0
    ok = np.isfinite(cx)
    shift = np.zeros(len(geoms))
    shift[ok] = np.round(
        (wrap_lon_near(cx[ok], ref_lon) - cx[ok]) / 360.0) * 360.0
    return [_shift_x(g, float(s)) for g, s in zip(geoms, shift)]


def align_geometry(geom, ref_lon: float):
    """``geom`` with each of its parts shifted by a multiple of 360 to
    the copy nearest ``ref_lon`` (see ``align_lon``): a shape given
    in either convention, or split at 180, meets a raster in its own."""

    if geom is None or geom.is_empty:
        return geom
    parts = list(shapely.get_parts(geom))
    aligned = align_lon(parts, ref_lon)
    if all(a is p for a, p in zip(aligned, parts)):
        return geom
    if len(aligned) == 1:
        return aligned[0]
    kinds = {g.geom_type for g in aligned}
    multi = {'Polygon': shapely.MultiPolygon,
             'LineString': shapely.MultiLineString,
             'Point': shapely.MultiPoint}.get(
                 kinds.pop() if len(kinds) == 1 else None,
                 shapely.GeometryCollection)
    return multi(aligned)


def bounds_lon_center(bounds) -> float:
    """Longitude at the centre of ``bounds`` (west, south, east, north;
    rasters stored east-to-west give west > east)."""

    west, east = sorted((float(bounds[0]), float(bounds[2])))
    return (west + east) / 2.0


# ---------------------------------------------------------------------
# Longitude convention of a domain
# ---------------------------------------------------------------------
#
# A domain's geographic intermediate results (meshdata of each input,
# the footprints and clip shapes of the composites, the output mesh)
# are written in one convention, chosen so that the domain does not
# cross its seam: 0-360 for a domain crossing 180, -180..180 for one
# crossing 0.

ZERO_360 = '0-360'
PM_180 = '-180..180'
LON_CONVENTIONS = (AUTO, ZERO_360, PM_180)

_LON_ALIASES = {
    '0-360': ZERO_360, '0..360': ZERO_360, '0_360': ZERO_360,
    '360': ZERO_360,
    '-180..180': PM_180, '-180-180': PM_180, '-180_180': PM_180,
    '180': PM_180,
}


def check_lon_convention(lon_convention) -> str:
    """``lon_convention`` validated: 'auto', '0-360' or '-180..180'
    (None gives 'auto')."""

    if lon_convention is None:
        return AUTO
    if isinstance(lon_convention, str):
        key = lon_convention.strip().lower()
        if key == AUTO:
            return AUTO
        if key in _LON_ALIASES:
            return _LON_ALIASES[key]
    raise ValueError(
        f"lon_convention must be one of {LON_CONVENTIONS}, got "
        f"{lon_convention!r}")


def lon_min_of(lon_convention: str) -> float:
    """Start of the longitude range of '0-360' (0) or '-180..180'
    (-180)."""

    convention = check_lon_convention(lon_convention)
    if convention == AUTO:
        raise ValueError("lon_convention 'auto' has no range; pick it first")
    return 0.0 if convention == ZERO_360 else -180.0


def wrap_to(lon, lon_min: float):
    """Longitudes put in ``[lon_min, lon_min + 360]``. Longitudes already
    there are returned exactly as they are (both ends included)."""

    return wrap_lon_near(lon, lon_min + 180.0)


def wrap_meshdata(meshdata, lon_min: float) -> None:
    """Longitudes of ``meshdata`` (geographic) put in
    ``[lon_min, lon_min + 360]``, in place."""

    coords = np.asarray(meshdata.coords)
    if coords.size == 0:
        return
    meshdata.coords = np.column_stack(
        [wrap_to(coords[:, 0], lon_min), coords[:, 1]])


def wrap_geometry(geom, lon_min: float):
    """Each vertex of ``geom`` (geographic) put in
    ``[lon_min, lon_min + 360]``: for shapes that come back from PROJ
    in -180..180, in a domain that does not cross its seam."""

    if geom is None or geom.is_empty:
        return geom

    def _wrap(xy):
        return np.column_stack([wrap_to(xy[:, 0], lon_min), xy[:, 1]])
    return shapely.transform(geom, _wrap)


def to_convention(geom, lon_min: float):
    """``geom`` with each part shifted by a multiple of 360 so that the
    centre of its bounds is in ``[lon_min, lon_min + 360]`` (parts are
    moved whole; see ``align_geometry``)."""

    return align_geometry(geom, lon_min + 180.0)


def bounds_to_convention(bounds, lon_min: float) -> Tuple[float, ...]:
    """Geographic ``bounds`` (``x0 <= x1``) shifted by a multiple of 360
    so that their centre is in ``[lon_min, lon_min + 360]``."""

    x0, y0, x1, y1 = (float(b) for b in bounds)
    x0, x1 = sorted((x0, x1))
    center = (x0 + x1) / 2.0
    shift = float(wrap_to(center, lon_min)) - center
    return x0 + shift, y0, x1 + shift, y1


def lon_gap(intervals) -> Optional[Tuple[float, float]]:
    """``(start, end)``: the largest arc of longitude no interval
    covers, with ``start`` in 0..360 and ``end > start``; None when
    the intervals cover the whole circle.

    ``intervals`` are ``(west, east)`` with ``east >= west``, in any
    convention (``(170, 200)`` and ``(-190, -160)`` are the same arc).
    """

    arcs = []
    for west, east in intervals:
        width = float(east) - float(west)
        if width >= 360.0:
            return None
        start = float(wrap_lon(west, 0.0))
        arcs.append([start, start + max(width, 0.0)])
    if not arcs:
        return None
    arcs.sort()
    merged = [arcs[0]]
    for start, end in arcs[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    # The last arc may run past 360 into the first ones
    while len(merged) > 1 and merged[-1][1] >= merged[0][0] + 360.0:
        merged[-1][1] = max(merged[-1][1], merged[0][1] + 360.0)
        merged.pop(0)
    gaps = [(merged[i][1], merged[i + 1][0]) for i in range(len(merged) - 1)]
    gaps.append((merged[-1][1], merged[0][0] + 360.0))
    start, end = max(gaps, key=lambda g: g[1] - g[0])
    if end - start <= 0.0:
        return None
    shift = float(wrap_lon(start, 0.0)) - start
    return start + shift, end + shift


def _in_arc(lon: float, arc: Tuple[float, float]) -> bool:
    start, end = arc
    return (lon - start) % 360.0 <= end - start


def pick_lon_convention(bounds_list, lon_convention='auto') -> str:
    """The longitude convention of a domain: '0-360' or '-180..180'.

    Parameters
    ----------
    bounds_list : iterable of (west, south, east, north)
        Geographic extents of the domain's inputs (``west <= east``,
        in either convention). Global inputs (360° wide) are left out
        of the decision.
    lon_convention : 'auto', '0-360' or '-180..180', default='auto'
        An explicit convention is returned as it is.

    With 'auto', the largest arc of longitude no input covers is
    outside the domain. A domain crossing 180° gets '0-360', one
    crossing 0 gets '-180..180'. A domain crossing neither (or both,
    or covering the whole circle) keeps its inputs' own convention:
    '0-360' when any of them reaches past 180, else '-180..180'.
    """

    convention = check_lon_convention(lon_convention)
    rows = [tuple(float(v) for v in b) for b in bounds_list]
    rows = [(min(r[0], r[2]), max(r[0], r[2])) for r in rows
            if np.all(np.isfinite(r))]
    gap = lon_gap([r for r in rows if r[1] - r[0] < 360.0])
    if convention != AUTO:
        seam = 0.0 if convention == ZERO_360 else 180.0
        if gap is not None and not _in_arc(seam, gap):
            warnings.warn(
                f"lon_convention={convention!r}: the domain crosses "
                f"{seam:g}°, where this convention splits longitudes; "
                f"geometry and meshes there are split in two. Use "
                f"lon_convention='auto'.")
        return convention
    own = ZERO_360 if any(east > 180.0 for _, east in rows) else PM_180
    if gap is None:
        _logger.debug(f"lon_convention: no gap, inputs' own ({own})")
        return own
    gap_180, gap_0 = _in_arc(180.0, gap), _in_arc(0.0, gap)
    if gap_180 and not gap_0:
        convention = PM_180
        why = "domain crosses 0°"
    elif gap_0 and not gap_180:
        convention = ZERO_360
        why = "domain crosses 180°"
    else:
        convention = own
        why = ("inputs' own convention" if gap_0
               else "domain crosses both 0° and 180°: inputs' own convention")
    lo, hi = gap[1], gap[0] + 360.0
    lo = float(wrap_to(lo, lon_min_of(convention)))
    _logger.info(
        f"lon_convention: {convention} ({why}; inputs span "
        f"{lo:.2f}..{lo + hi - gap[1]:.2f})")
    return convention


def points_bounds(lon, lat) -> Tuple[float, float, float, float]:
    """Bounds of geographic points, ``west <= east``: their own
    min/max, or the shortest arc holding them when that spans more
    than 180° (points on both sides of 180 in -180..180)."""

    lon = np.asarray(lon, dtype=float).ravel()
    lat = np.asarray(lat, dtype=float).ravel()
    west, east = float(lon.min()), float(lon.max())
    if east - west > 180.0:
        west, east = lon_arc(lon)
    return west, float(lat.min()), east, float(lat.max())


def geographic_bounds(crs, bounds) -> Tuple[float, float, float, float]:
    """``bounds`` in ``crs`` as EPSG:4326 bounds with ``west <= east``
    (east past 180 for bounds across 180), from densified edges."""

    # pylint: disable=import-outside-toplevel
    from rasterio.warp import transform_bounds

    if CRS.from_user_input(crs).equals(CRS.from_epsg(4326)):
        west, east = sorted((float(bounds[0]), float(bounds[2])))
        south, north = sorted((float(bounds[1]), float(bounds[3])))
        return west, south, east, north
    west, south, east, north = transform_bounds(
        crs, 'EPSG:4326', *bounds, densify_pts=21)
    if east < west:
        # rasterio gives west > east for bounds across 180
        east += 360.0
    return west, south, east, north


def lonlat_of(coords, crs):
    """``(lon, lat)`` of ``coords`` (N x 2) given in ``crs`` (EPSG:4326
    when None)."""

    # pylint: disable=import-outside-toplevel
    from pyproj import Transformer

    coords = np.asarray(coords, dtype=float)
    if crs is not None and not CRS.from_user_input(crs).equals(
            CRS.from_epsg(4326)):
        return Transformer.from_crs(
            crs, 'EPSG:4326', always_xy=True).transform(
                coords[:, 0], coords[:, 1])
    return coords[:, 0], coords[:, 1]


def geometry_bounds_list(geom, crs) -> list:
    """EPSG:4326 bounds of each part of ``geom`` (in ``crs``), for
    ``pick_lon_convention``."""

    if geom is None or geom.is_empty:
        return []
    return [geographic_bounds(crs, part.bounds)
            for part in shapely.get_parts(geom)]


def roll_to_domain(raster, shape) -> bool:
    """Show a global ``raster`` (see ``Raster.wraps_globe``) in the
    longitude convention of ``shape`` (in the raster's CRS), in-place.

    A global DEM is cut at one meridian (often ±180); a domain across
    it would only meet one side of the cut. Returns whether the raster
    changed.
    """

    if shape is None or shape.is_empty or not raster.wraps_globe():
        return False
    convention = pick_lon_convention(
        geometry_bounds_list(shape, raster.crs))
    return raster.roll_lon(lon_min_of(convention))
