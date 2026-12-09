"""
THIS MODULE WAS WRITTEN WITH THE HELP OF CLAUDE OPUS 5.5

Functions for the Little Giant Fire SNOTEL analysis of snow variables
"""
__version__ = "2026-12-07"

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------------------
# Set the Font Size for Every Figure
# ----------------------------------------------------------------------------------------

FONT_SCALE = 1.0          # 1.0 = matplotlib's default sizes; set with set_font_scale()
_BASE_RC = {"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10, "xtick.labelsize": 10,
            "ytick.labelsize": 10, "legend.fontsize": 10, "legend.title_fontsize": 10,
            "figure.titlesize": 12}


def set_font_scale(scale=1.0):
    """Makes all text on every figure the scale times its normal size"""
    global FONT_SCALE
    FONT_SCALE = scale
    plt.rcParams.update({k: v * scale for k, v in _BASE_RC.items()})


def fs(size):
    """Returns a font size in points"""
    return size * FONT_SCALE


WFIGS_URL = ("https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
             "{layer}/FeatureServer/0/query")
AWDB_DATA_URL = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data"
EARTH_RADIUS_MI = 3958.8


# ----------------------------------------------------------------------------------------
# Small Helper Functions
# ----------------------------------------------------------------------------------------

def water_year(idx):
    """Returns the water year of each date"""
    return idx.year + (idx.month >= 10)


def dowy_to_label(d):
    """Returns day of each water year, 1 = Oct 1"""
    return (pd.Timestamp("2000-10-01") + pd.Timedelta(days=int(round(d)) - 1)).strftime("%b %d")


def dowy_formatter():
    return plt.FuncFormatter(lambda d, _: dowy_to_label(d))


def tidy(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def haversine_mi(lat1, lon1, lat2, lon2):
    """Returns the Great-circle distance in miles"""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def geodesic_circle(lat, lon, radius_mi, n=361):
    """Lon and lat of points radius_mi from the (lat, lon)"""
    d = radius_mi / EARTH_RADIUS_MI
    lat1, lon1, brg = np.radians(lat), np.radians(lon), np.linspace(0, 2 * np.pi, n)
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(brg))
    lon2 = lon1 + np.arctan2(np.sin(brg) * np.sin(d) * np.cos(lat1),
                             np.cos(d) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lon2), np.degrees(lat2)


def cunnane(x):
    """Returns the sorted values and Cunnane plotting positions, 
    defined by p = (i - 0.4) / (n + 0.2)"""
    x = np.sort(np.asarray(x, dtype=float))
    x = x[~np.isnan(x)]
    i = np.arange(1, len(x) + 1)
    return x, (i - 0.4) / (len(x) + 0.2)


def station_anomaly(values, stations, kind):
    """Returns anomaly of each value from its own median

    kind = "difference": value - median (days for meltout)
    kind = "percent":    100 * (value / median - 1) (relative peak SWE)
    """
    med = values.groupby(stations).transform("median")
    if kind == "difference":
        return values - med
    if kind == "percent":
        return 100 * (values / med - 1)
    raise ValueError('kind must be "difference" or "percent"')


def add_basemap(ax, zoom, fontsize=7):
    """Esri World Topographic Map under the axes, uses contextily library"""
    try:
        import contextily as cx
        cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.Esri.WorldTopoMap,
                       attribution=False, zorder=0, zoom=zoom)
        ax.text(0.99, 0.01, "Basemap: Esri World Topographic Map", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=fs(fontsize), color="0.25", zorder=7,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    except ImportError:
        ax.set_facecolor("#f4f2ee")
    except Exception as err:
        print(f"Basemap unavailable: {err}")
        ax.set_facecolor("#f4f2ee")


def cached(path, fetch, *args, refresh=False, **kwargs):
    """Load a saved result from the path if it exists, otherwise call fetch(*args, **kwargs),
    save what it returns and returns it, with refresh=True means always downloads again"""
    path = Path(path)
    if path.exists() and not refresh:
        out = pd.read_pickle(path)
        print(f"Loaded {path.name} from the cache (saved {datetime.fromtimestamp(path.stat().st_mtime):%Y-%m-%d %H:%M})")
        return out
    out = fetch(*args, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, path)
    return out


# ----------------------------------------------------------------------------------------
# Data Cleaning and Visualization
# ----------------------------------------------------------------------------------------

def read_arcgis_geojson(layer, params):
    """Query a WFIGS ArcGIS layer and return a GeoDataFrame (EPSG:4326)

    Uses requests rather than geopandas' own URL reader, because requests bring their own
    certificate bundle (certifi), which avoids SSL CERTIFICATE_VERIFY_FAILED errors on Macos
    """
    import geopandas as gpd
    r = requests.get(WFIGS_URL.format(layer=layer), params={**params, "f": "geojson"}, timeout=120)
    r.raise_for_status()
    js = r.json()
    if "error" in js:
        raise RuntimeError(js["error"].get("message", js["error"]))
    feats = js.get("features", [])
    if not feats:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326")


def find_fire(name, state):
    """Point of origin and discovery date from NIFC WFIGS incident locations"""
    import geopandas as gpd
    where = f"UPPER(IncidentName) LIKE '%{name.upper()}%' AND POOState = '{state}'"
    params = {"where": where, "outFields": "IncidentName,FireDiscoveryDateTime,IncidentSize,POOCounty"}
    for layer in ("WFIGS_Incident_Locations_YearToDate", "WFIGS_Incident_Locations"):
        try:
            gdf = read_arcgis_geojson(layer, params)
        except Exception as err:
            print(f"  WFIGS {layer}: {err}")
            continue
        if gdf.empty:
            continue
        disc = gdf["FireDiscoveryDateTime"]
        gdf["discovered"] = (pd.to_datetime(disc, unit="ms") if pd.api.types.is_numeric_dtype(disc)
                             else pd.to_datetime(disc)).dt.tz_localize(None)
        fire = gdf.sort_values("discovered").iloc[-1]          # most recent match
        print(f"{fire.IncidentName} ({fire.POOCounty} Co.), discovered "
              f"{fire.discovered:%Y-%m-%d}, {fire.IncidentSize:,.0f} ac")
        return fire.geometry.y, fire.geometry.x, fire.discovered
    raise RuntimeError(f"No '{name}' fire found in WFIGS; set FIRE_LATLON by hand.")


def fire_perimeter(name, state, lat=None, lon=None, path=None):
    """Returns fire perimeter polygon, or None

    path: a local perimeter file (GeoJSON, shapefile, KML...) to use instead of the WFIGs lookup,
    otherwise WFIGS is searched by name, first within the state and if lat and lon are
    given, then anywhere within about half a degree of the ignition point
    """
    import geopandas as gpd
    if path:
        gdf = gpd.read_file(path).to_crs("EPSG:4326")
        print(f"Fire perimeter loaded from {path}")
        return gdf
    name_q = name.upper().replace("'", "''")
    # 1st: the original query (name + state), which is known to work
    searches = [({"where": f"UPPER(attr_IncidentName) LIKE '%{name_q}%' AND attr_POOState = '{state}'",
                  "outFields": "attr_IncidentName"}, "name and state")]
    # 2nd: same name anywhere near the ignition point, in case the state code differs
    if lat is not None and lon is not None:
        searches.append(({"where": f"UPPER(attr_IncidentName) LIKE '%{name_q}%'",
                          "outFields": "attr_IncidentName",
                          "geometry": f"{lon - 0.5},{lat - 0.5},{lon + 0.5},{lat + 0.5}",
                          "geometryType": "esriGeometryEnvelope", "inSR": "4326",
                          "spatialRel": "esriSpatialRelIntersects"}, "name near the ignition point"))
    for layer in ("WFIGS_Interagency_Perimeters_YearToDate", "WFIGS_Interagency_Perimeters"):
        for extra, how in searches:
            try:
                gdf = read_arcgis_geojson(layer, extra)
            except Exception as err:
                print(f"  Perimeter {layer} ({how}): {err}")
                continue
            if not gdf.empty:
                print(f"Fire perimeter found in {layer} by {how} ({len(gdf)} polygon(s))")
                return gdf.to_crs("EPSG:4326")
    print("No fire perimeter found in WFIGS; set PERIMETER_FILE to draw one from a file")
    return None


def draw_perimeter(ax, perimeter, zorder=3):
    """Returns the fire perimeter as a thick solid red outline with no fill"""
    if perimeter is None:
        return []
    perimeter.boundary.plot(ax=ax, color="red", linewidth=1.8, zorder=zorder)
    return [Line2D([], [], color="red", lw=1.8, label="Fire perimeter")]


def stations_within(lat, lon, radius_mi, today):
    """Returns every SNOTEL station within radius_mi of input (lat, lon), indexed by a triplet"""
    import snotelpy as sp
    st = pd.DataFrame(sp.get_stations())
    need = {"stationTriplet", "stationId", "name", "latitude", "longitude",
            "elevation", "beginDate", "endDate"}
    if missing := need - set(st.columns):
        raise KeyError(f"get_stations() lacks {missing}; it has {list(st.columns)}")
    for c in ("latitude", "longitude", "elevation"):
        st[c] = st[c].astype(float)
    st["distance_mi"] = haversine_mi(lat, lon, st.latitude, st.longitude)
    st = st[st.distance_mi <= radius_mi].sort_values("distance_mi").reset_index(drop=True)
    st["beginDate"] = pd.to_datetime(st.beginDate)
    st["endDate"] = pd.to_datetime(st.endDate).clip(upper=today)   # active stations end 2100-01-01
    st["record_yrs"] = (st.endDate - st.beginDate).dt.days / 365.25
    return st.set_index("stationTriplet")


def fetch_swe(st, today):
    """Returns daily SWE (inches) for every station, with columns labeled by triplet"""
    import snotelpy as sp
    ds = sp.fetch_snotel(stations=list(st.index), elements=["WTEQ"], duration="DAILY",
                         start_date=st.beginDate.min().strftime("%Y-%m-%d"),
                         end_date=today.strftime("%Y-%m-%d"))
    raw = ds["WTEQ"].to_pandas()
    swe = raw if isinstance(raw.index, pd.DatetimeIndex) else raw.T   # want (time, station)
    swe.index = pd.to_datetime(swe.index)

    # Label columns by triplet, whatever snotelpy named them (triplet, ID or name)
    by_id = dict(zip(st.stationId.astype(str), st.index))
    by_name = dict(zip(st["name"].astype(str), st.index))
    swe.columns = [c if c in st.index else by_id.get(c.split(":")[0], by_name.get(c, c))
                   for c in swe.columns.astype(str)]
    swe = swe.loc[:, ~swe.columns.duplicated()].dropna(axis=1, how="all")

    if no_data := list(st.index.difference(swe.columns)):
        print(f"No SWE returned for {len(no_data)} station(s), dropping: "
              + ", ".join(f"{t} ({st.at[t, 'name']})" for t in no_data))
    if swe.empty:
        raise RuntimeError("fetch_snotel returned no usable SWE columns")
    return swe.sort_index().asfreq("D").clip(lower=0)        # drop negative sensor noise


def meltout_table(swe, threshold_in, persist_days, min_peak_in, max_missing_frac):
    """Returns one row for every station-water year: peak SWE, peak date and meltout date

    Meltout is the first day after the peak that starts a run of persist_days days with
    SWE <= threshold_in. Any missing days count as not snow-free. Water years with a peak
    below min_peak_in, or missing more than max_missing_frac of Oct 1 - Jul 31, are skipped
    """
    rows = []
    for trip, s in swe.items():
        for wy, g in s.groupby(water_year(s.index)):
            wy_start = pd.Timestamp(wy - 1, 10, 1)
            season = g[wy_start:pd.Timestamp(wy, 7, 31)]
            n_expected = (pd.Timestamp(wy, 8, 1) - wy_start).days
            if season.notna().sum() < (1 - max_missing_frac) * n_expected:
                continue
            peak = g.max()
            if not peak >= min_peak_in:
                continue
            after = g[g.idxmax():]
            free = (after <= threshold_in).astype(int)          # NaN counts as not free
            run = free.rolling(persist_days).sum() == persist_days
            if not run.any():
                continue                                        # never melted out that WY
            melt = run.idxmax() - pd.Timedelta(days=persist_days - 1)
            rows.append(dict(station=trip, water_year=wy, peak_swe_in=peak,
                             peak_date=g.idxmax(), meltout=melt,
                             meltout_dowy=(melt - wy_start).days + 1))
    return pd.DataFrame(rows)


def fetch_soil_moisture(st, today):
    """Returns daily soil moisture (SMS, %) at every depth, long format: station, depth_in, date, sms_pct"""
    frames = []
    for trip in st.index:
        r = requests.get(AWDB_DATA_URL, timeout=120, params={
            "stationTriplets": trip, "elements": "SMS:*", "duration": "DAILY",
            "beginDate": st.at[trip, "beginDate"].strftime("%Y-%m-%d"),
            "endDate": today.strftime("%Y-%m-%d")})
        r.raise_for_status()
        for stn in r.json():
            for series in stn.get("data", []):
                vals = pd.DataFrame(series.get("values", []))
                if vals.empty or "value" not in vals:
                    continue
                depth = abs(float(series["stationElement"].get("heightDepth") or 0))
                frames.append(pd.DataFrame({"station": trip, "depth_in": depth,
                                            "date": pd.to_datetime(vals["date"]),
                                            "sms_pct": pd.to_numeric(vals["value"], errors="coerce")}))
    if not frames:
        return pd.DataFrame(columns=["station", "depth_in", "date", "sms_pct"])
    sm = pd.concat(frames, ignore_index=True).dropna(subset=["sms_pct"])
    return sm.groupby(["station", "depth_in", "date"], as_index=False).sms_pct.mean()


# ----------------------------------------------------------------------------------------
# OOP Makes Life Easier for Everyone
# ----------------------------------------------------------------------------------------

@dataclass
class Study:
    st: pd.DataFrame
    swe: pd.DataFrame
    melt: pd.DataFrame
    fire_lat: float
    fire_lon: float
    fire_wy: int | None
    fire_name: str
    radius_mi: float
    out_dir: Path
    melt_settings: dict
    mark_station: str = "Trinity"
    fig_dpi: int = 300
    map_dpi: int = 400
    map_zoom: int | str = 10
    cmap: object = field(default_factory=lambda: plt.get_cmap("viridis"))

    def __post_init__(self):
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(exist_ok=True)
        self.norm = colors.Normalize(self.st.elevation.min(), self.st.elevation.max())
        self.scolor = {t: self.cmap(self.norm(e)) for t, e in self.st.elevation.items()}
        self.title = (f"SNOTEL within {self.radius_mi:g} mi of the {self.fire_name} Fire "
                      f"({len(self.st)} stations)")
        hit = self.st.index[self.st["name"] == self.mark_station]
        self.mark_trip = hit[0] if len(hit) else None

    def save(self, fig, fname, dpi=None):
        fig.savefig(self.out_dir / fname, dpi=dpi or self.fig_dpi, bbox_inches="tight",
                    pad_inches=0.05, facecolor="white")

    def elevation_colorbar(self, fig, ax, **kw):
        fig.colorbar(plt.cm.ScalarMappable(self.norm, self.cmap), ax=ax,
                     label="Elevation (ft)", **kw)

    def mark_start(self):
        """Returns the first water year with a meltout/peak SWE value at the marked station, or None"""
        if self.mark_trip is None or not (self.melt.station == self.mark_trip).any():
            return None
        return int(self.melt.loc[self.melt.station == self.mark_trip, "water_year"].min())

    def mark_label(self):
        t = self.mark_trip
        return f"{self.mark_station} ({self.st.at[t, 'stationId']}, {self.st.at[t, 'elevation']:,.0f} ft)"


LABEL_OFFSETS = {"Rainy Pass": (6, -13)}   # points; nudges labels that would overlap a neighbor


def label_offset(name):
    return LABEL_OFFSETS.get(name, (5, 4))


OUTLINE = [pe.Stroke(linewidth=4.2, foreground="k"), pe.Normal()]   # marked-station style


def shade_fire_year(ax, fire_wy):
    if fire_wy is not None:
        ax.axvspan(fire_wy - 0.5, fire_wy + 0.5, color="crimson", alpha=0.12)


def mark_record_start(ax_list, study, label_ax=None):
    """Returns the dashed line where the marked station's record begins, which is labeled on label_ax"""
    start = study.mark_start()
    if start is None:
        return
    for ax in ax_list:
        ax.axvline(start - 0.5, color="0.25", ls="--", lw=1.2, zorder=1)
    if label_ax is not None:
        label_ax.annotate(f"{study.mark_station} record begins\n(WY{start})", (start - 0.5, 0.97),
                          xycoords=("data", "axes fraction"), xytext=(-6, 0),
                          textcoords="offset points", ha="right", va="top", fontsize=fs(9),
                          color="0.2", bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))


# ----------------------------------------------------------------------------------------
# Station Map and SWE Stuff
# ----------------------------------------------------------------------------------------

def plot_station_map(study, all_stations, perimeter=None, fname="station_map.png"):
    """Returns stations (colored by elevation), ignition point, search radius and fire perimeter"""
    st = all_stations
    circ_lon, circ_lat = geodesic_circle(study.fire_lat, study.fire_lon, study.radius_mi)
    map_norm = colors.Normalize(st.elevation.min(), st.elevation.max())

    fig, ax = plt.subplots(figsize=(11, 11))
    ax.plot(circ_lon, circ_lat, color="0.25", ls="--", lw=1.2, zorder=2)
    perim_handle = draw_perimeter(ax, perimeter)
    sc = ax.scatter(st.longitude, st.latitude, c=st.elevation, cmap=study.cmap, norm=map_norm,
                    s=70, edgecolor="k", lw=0.7, zorder=4)
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    for _, row in st.iterrows():
        ax.annotate(f"{row['name']} ({row['stationId']})", (row.longitude, row.latitude),
                    xytext=label_offset(row["name"]), textcoords="offset points", fontsize=fs(7.5), zorder=5,
                    path_effects=halo)
    ax.scatter(study.fire_lon, study.fire_lat, marker="*", s=420, color="crimson",
               edgecolor="k", lw=0.8, zorder=6)

    ax.set_aspect(1 / np.cos(np.radians(study.fire_lat)))   # equal distances both ways
    ax.set_xlim(circ_lon.min() - 0.05, circ_lon.max() + 0.05)
    ax.set_ylim(circ_lat.min() - 0.05, circ_lat.max() + 0.05)
    add_basemap(ax, study.map_zoom)

    handles = [Line2D([], [], marker="*", color="crimson", mec="k", ms=16, ls="none",
                      label=f"{study.fire_name} Fire ignition point"),
               Line2D([], [], color="0.25", ls="--", label=f"{study.radius_mi:g} mi radius")]
    handles += perim_handle
    ax.legend(handles=handles, loc="lower left", framealpha=0.9)
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title=f"SNOTEL stations within {study.radius_mi:g} mi of the {study.fire_name} Fire ({len(st)})")
    fig.colorbar(sc, ax=ax, label="Elevation (ft)", fraction=0.035, pad=0.02)
    study.save(fig, fname, dpi=study.map_dpi)
    plt.show()


STATION_COLOR = "#1E5BFF"   # bright blue: stands out from the green-brown-white terrain colors
TERRAIN_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
M_TO_FT = 3.28084


def _tile_xy(lat, lon, z):
    """Returns the fractional Web Mercator tile coordinates of a point"""
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n
    return x, y


def _tile_lat(y, z):
    """Returns the Latitude of a (fractional) tile row"""
    return np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * y / 2 ** z))))


def fetch_terrain(lon_min, lon_max, lat_min, lat_max, zoom=10):
    """Returns the elevation grid (meters) from the free AWS Terrarium tiles (Mapzen/Tilezen, no key needed)

    Returns (elev, lons, lats) with lats increasing and evenly spaced, so the grid can be drawn
    in plain longitude/latitude like the other maps, and Zoom 10 is about 100 m per pixel here
    """
    from io import BytesIO
    from PIL import Image
    x0, y0 = _tile_xy(lat_max, lon_min, zoom)
    x1, y1 = _tile_xy(lat_min, lon_max, zoom)
    xs, ys = range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)
    rows = []
    for ty in ys:
        row = []
        for tx in xs:
            r = requests.get(TERRAIN_URL.format(z=zoom, x=tx, y=ty), timeout=60)
            r.raise_for_status()
            px = np.asarray(Image.open(BytesIO(r.content)).convert("RGB"), dtype=float)
            row.append(px[..., 0] * 256 + px[..., 1] + px[..., 2] / 256 - 32768)
        rows.append(np.hstack(row))
    merc = np.vstack(rows)                                     # rows run north to south
    ny, nx = merc.shape
    lons = xs.start * 360 / 2 ** zoom - 180 + (np.arange(nx) + 0.5) * 360 / (256 * 2 ** zoom)
    row_lat = _tile_lat(ys.start + (np.arange(ny) + 0.5) / 256, zoom)
    lats = np.linspace(row_lat.min(), row_lat.max(), ny)       # even latitude spacing
    idx = np.interp(lats, row_lat[::-1], np.arange(ny)[::-1])  # fractional source rows
    lo = np.floor(idx).astype(int).clip(0, ny - 2)
    f = (idx - lo)[:, None]
    elev = merc[lo] * (1 - f) + merc[lo + 1] * f
    keep_x = (lons >= lon_min) & (lons <= lon_max)
    keep_y = (lats >= lat_min) & (lats <= lat_max)
    return elev[np.ix_(keep_y, keep_x)], lons[keep_x], lats[keep_y]


def plot_elevation_map(study, all_stations, perimeter=None, zoom=10, fname="elevation_map.png"):
    """Returns the shaded-relief elevation map of the search area with the stations and ignition point"""
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    st = all_stations
    circ_lon, circ_lat = geodesic_circle(study.fire_lat, study.fire_lon, study.radius_mi)
    pad = 0.05
    box = (circ_lon.min() - pad, circ_lon.max() + pad, circ_lat.min() - pad, circ_lat.max() + pad)
    elev_m, lons, lats = fetch_terrain(*box, zoom=zoom)
    elev = elev_m * M_TO_FT

    cmap = LinearSegmentedColormap.from_list("land", plt.get_cmap("terrain")(np.linspace(0.25, 1, 256)))
    vmin, vmax = np.nanpercentile(elev, [0.5, 99.9])
    dx = np.radians(np.diff(lons).mean()) * 6371000 * np.cos(np.radians(study.fire_lat))
    dy = np.radians(np.diff(lats).mean()) * 6371000
    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(elev_m[::-1], cmap=cmap, norm=colors.Normalize(vmin / M_TO_FT, vmax / M_TO_FT),
                   blend_mode="soft", vert_exag=1.5, dx=dx, dy=dy)

    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(rgb, extent=(lons[0], lons[-1], lats[0], lats[-1]), origin="upper",
              interpolation="bilinear", zorder=0)
    ax.plot(circ_lon, circ_lat, color="0.15", ls="--", lw=1.2, zorder=2)
    perim_handle = draw_perimeter(ax, perimeter)
    ax.scatter(st.longitude, st.latitude, marker="^", s=120, color=STATION_COLOR, edgecolor="k",
               lw=1.2, zorder=4)
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    for _, row in st.iterrows():
        ax.annotate(f"{row['name']} ({row['elevation']:,.0f} ft)", (row.longitude, row.latitude),
                    xytext=label_offset(row["name"]), textcoords="offset points", fontsize=fs(7.5), zorder=5,
                    path_effects=halo)
    ax.scatter(study.fire_lon, study.fire_lat, marker="*", s=420, color="crimson",
               edgecolor="k", lw=0.8, zorder=6)
    ax.set_aspect(1 / np.cos(np.radians(study.fire_lat)))
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.text(0.99, 0.01, "Elevation: AWS Terrain Tiles (Mapzen/Tilezen; USGS 3DEP and others)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=fs(7), color="0.25", zorder=7,
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))

    handles = [Line2D([], [], marker="*", color="crimson", mec="k", ms=16, ls="none",
                      label=f"{study.fire_name} Fire ignition point"),
               Line2D([], [], marker="^", color=STATION_COLOR, mec="k", ms=11, ls="none", label="SNOTEL station"),
               Line2D([], [], color="0.15", ls="--", label=f"{study.radius_mi:g} mi radius")]
    handles += perim_handle
    ax.legend(handles=handles, loc="lower left", framealpha=0.9)
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title=f"Elevation within {study.radius_mi:g} mi of the {study.fire_name} Fire")
    fig.colorbar(plt.cm.ScalarMappable(colors.Normalize(vmin, vmax), cmap), ax=ax,
                 label="Elevation (ft)", fraction=0.035, pad=0.02)
    study.save(fig, fname, dpi=study.map_dpi)
    plt.show()


def plot_swe(study, fire_date=None, fname="swe_timeseries.png"):
    """Returns the full daily SWE record (top) and each station's median seasonal SWE vs. the fire year (bottom)"""
    swe, fire_wy = study.swe, study.fire_wy
    order = study.st.sort_values("elevation").index          # high stations drawn on top
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), height_ratios=[1.3, 1])

    for trip in order:
        ax1.plot(swe.index, swe[trip], lw=0.5, alpha=0.8, color=study.scolor[trip])
    if fire_date is not None:
        ax1.axvline(fire_date, color="crimson", ls="--", lw=1.2)
        ax1.annotate(f" {study.fire_name} Fire\n {fire_date:%b %d, %Y}", (fire_date, 0.97),
                     xycoords=("data", "axes fraction"), va="top", color="crimson", fontsize=fs(9))
    ax1.set(ylabel="SWE (in)", title=f"Daily SWE, full record: {study.title}")
    import matplotlib.dates as mdates
    ax1.xaxis.set_major_locator(mdates.YearLocator(5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    dowy = (swe.index - pd.to_datetime((water_year(swe.index) - 1).astype(str) + "-10-01")).days + 1
    clim = swe.groupby(dowy).median().loc[1:365]
    for trip in order:
        ax2.plot(clim.index, clim[trip], color=study.scolor[trip], lw=1.2)
        if fire_wy is not None:
            fy = swe.loc[f"{fire_wy - 1}-10-01":f"{fire_wy}-09-30", trip]
            ax2.plot(np.arange(1, len(fy) + 1), fy.values, color=study.scolor[trip], lw=0.8, ls=":")
    ticks = [1, 32, 62, 93, 124, 152, 183, 213, 244, 274, 305, 336]
    ax2.set_xticks(ticks, [dowy_to_label(t)[:3] for t in ticks])
    ax2.set(xlim=(1, 365), ylabel="SWE (in)",
            title="Median seasonal SWE per station (solid)"
                  + (f" vs. WY{fire_wy} (dotted)" if fire_wy else ""))
    for ax in (ax1, ax2):
        tidy(ax)
        ax.set_ylim(bottom=0)
    study.elevation_colorbar(fig, [ax1, ax2], fraction=0.025, pad=0.02)
    study.save(fig, fname)
    plt.show()


# ----------------------------------------------------------------------------------------
# Meltout Date and Peak SWE by Water Year
# ----------------------------------------------------------------------------------------

def plot_meltout_peak_timeseries(study, fname="meltout_peak_swe_timeseries.png"):
    """Returns the meltout date (top) and peak SWE (bottom) timeseries by water year, marked station outlined in black"""
    melt, mtrip = study.melt, study.mark_trip
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9.5), sharex=True, layout="constrained")
    for ax, col, ylabel in ((ax1, "meltout_dowy", "Meltout date"), (ax2, "peak_swe_in", "Peak SWE (in)")):
        for trip, g in melt.groupby("station"):
            g = g.sort_values("water_year")
            hl = trip == mtrip
            ax.plot(g.water_year, g[col], color=study.scolor[trip], lw=2.6 if hl else 0.6,
                    alpha=1 if hl else 0.5, zorder=4 if hl else 2, path_effects=OUTLINE if hl else None)
            ax.scatter(g.water_year, g[col], color=study.scolor[trip], s=30 if hl else 12,
                       edgecolor="k" if hl else "none", lw=1 if hl else 0, zorder=5 if hl else 3)
        shade_fire_year(ax, study.fire_wy)
        ax.set_ylabel(ylabel)
        tidy(ax)
    mark_record_start((ax1, ax2), study, label_ax=ax1)
    ax1.yaxis.set_major_formatter(dowy_formatter())
    ax2.set_xlabel("Water year")

    handles = []
    if mtrip is not None:
        handles.append(Line2D([], [], color=study.scolor[mtrip], lw=2.6, marker="o", ms=5, mec="k",
                              path_effects=OUTLINE, label=study.mark_label()))
    if study.fire_wy is not None:
        handles.append(Patch(color="crimson", alpha=0.12,
                             label=f"WY{study.fire_wy} ({study.fire_name} Fire)"))
    for ax in (ax1, ax2):
        ax.legend(handles=handles, loc="lower left", framealpha=0.9)
    study.elevation_colorbar(fig, [ax1, ax2], shrink=0.8, pad=0.01)
    fig.suptitle(f"Meltout date and peak SWE by water year: {study.title}", fontsize=fs(13))
    study.save(fig, fname)
    plt.show()


def plot_by_year(study, col, ylabel, kind, anom_label, pos_color, neg_color, fig_title, fname,
                 trend_unit, yfmt=None, min_stations=3):
    """Returns each station's value by year (top) and the network median anomaly with its IQR (bottom)"""
    d = study.melt.copy()
    d["anom"] = station_anomaly(d[col], d.station, kind)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, height_ratios=[1.4, 1])

    for trip, g in d.groupby("station"):
        ax1.plot(g.water_year, g[col], color=study.scolor[trip], lw=0.6, alpha=0.5)
        ax1.scatter(g.water_year, g[col], color=study.scolor[trip], s=12, zorder=3)
    if yfmt is not None:
        ax1.yaxis.set_major_formatter(yfmt)
    ax1.set(ylabel=ylabel, title=fig_title)

    q = d.groupby("water_year")["anom"]
    yr = pd.DataFrame({"med": q.median(), "lo": q.quantile(0.25), "hi": q.quantile(0.75),
                       "n": q.count()})
    yr = yr[yr.n >= min_stations]
    ax2.bar(yr.index, yr.med, color=np.where(yr.med >= 0, pos_color, neg_color), width=0.8)
    ax2.errorbar(yr.index, yr.med, yerr=[yr.med - yr.lo, yr.hi - yr.med], fmt="none",
                 ecolor="0.3", lw=0.8, capsize=2)
    ax2.axhline(0, color="k", lw=0.8)
    if len(yr) >= 10:
        slope, icpt = np.polyfit(yr.index, yr.med, 1)
        ax2.plot(yr.index, icpt + slope * yr.index, "k--", lw=1,
                 label=f"Trend in median: {slope * 10:+.1f} {trend_unit} per decade")
        ax2.legend(loc="best", framealpha=0.9)
    ax2.set(xlabel="Water year", ylabel=anom_label)
    for ax in (ax1, ax2):
        tidy(ax)
        shade_fire_year(ax, study.fire_wy)
    mark_record_start((ax1, ax2), study, label_ax=ax1)
    study.elevation_colorbar(fig, [ax1, ax2], fraction=0.025, pad=0.02)
    study.save(fig, fname)
    plt.show()


# ----------------------------------------------------------------------------------------
# Empirical CDFs
# ----------------------------------------------------------------------------------------

def draw_ecdf(ax, study, col, xlabel, panel_title, xfmt=None, min_years=5, label_offset=(-60, 30)):
    """Returns one Cunnane CDF per station, with the marked station outlined and labeled, WY values are shown as diamonds"""
    fire_wy = study.fire_wy
    for trip, g in study.melt.groupby("station"):
        if len(g) < min_years:
            if trip == study.mark_trip:
                print(f"{study.mark_station} has only {len(g)} years (< {min_years}), not plotted")
            continue
        x, p = cunnane(g[col])
        hl = trip == study.mark_trip
        ax.plot(x, p, color=study.scolor[trip], lw=2.6 if hl else 1.2, marker="o",
                ms=3.5 if hl else 2.5, alpha=1 if hl else 0.85, zorder=3 if hl else 2,
                path_effects=OUTLINE if hl else None)
        fy = g.loc[g.water_year == fire_wy, col] if fire_wy is not None else pd.Series(dtype=float)
        if fy.size:
            ax.scatter(fy, np.interp(fy, x, p), marker="D", s=70 if hl else 45,
                       color=study.scolor[trip], edgecolor="crimson", lw=1.5, zorder=5)
        if hl:
            lx = fy.iloc[0] if fy.size else np.median(x)    # label at the WY point if there is one
            ax.annotate(study.mark_label(), (lx, np.interp(lx, x, p)),
                        xytext=label_offset, textcoords="offset points", fontsize=fs(9), fontweight="bold",
                        ha="right" if label_offset[0] < 0 else "left", zorder=6,
                        bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color="0.3", lw=1))
    if xfmt is not None:
        ax.xaxis.set_major_formatter(xfmt)
    ax.set(xlabel=xlabel, ylim=(0, 1), title=panel_title)
    if fire_wy is not None:
        ax.scatter([], [], marker="D", s=45, color="w", edgecolor="crimson", lw=1.5,
                   label=f"WY{fire_wy}")
        ax.legend(loc="lower right", framealpha=0.9)
    tidy(ax)


def plot_ecdf(study, col, xlabel, fig_title, fname, **kw):
    """Collects CDFs into a single plot"""
    fig, ax = plt.subplots(figsize=(11, 7))
    draw_ecdf(ax, study, col, xlabel, fig_title, **kw)
    ax.set_ylabel("Non-exceedance probability (Cunnane)")
    study.elevation_colorbar(fig, ax, pad=0.01)
    study.save(fig, fname)
    plt.show()


def plot_ecdf_pair(study, swe_label_offset=(40, 25), meltout_label_offset=(-60, 30),
                   fname="ecdf_meltout_peak_swe.png"):
    """Returns the meltout date (left) and peak SWE (right) CDFs in a side-by-side layout"""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True, layout="constrained")
    draw_ecdf(axL, study, "meltout_dowy", "Meltout date", "Meltout date", xfmt=dowy_formatter(),
              label_offset=meltout_label_offset)
    draw_ecdf(axR, study, "peak_swe_in", "Peak SWE (in)", "Peak SWE", label_offset=swe_label_offset)
    axL.set_ylabel("Non-exceedance probability (Cunnane)")
    study.elevation_colorbar(fig, [axL, axR], shrink=0.9)
    fig.suptitle(f"Empirical CDFs: {study.title}", fontsize=fs(13))
    study.save(fig, fname, dpi=study.map_dpi)
    plt.show()


def network_median_anomaly(melt, col, kind, min_years=5, min_stations=3):
    """Returns the station anomalies (stations with min_years+) and the median across stations for each year"""
    d = melt[melt.groupby("station")[col].transform("size") >= min_years].copy()
    d["anom"] = station_anomaly(d[col], d.station, kind)
    yearly = d.groupby("water_year")["anom"].agg(["median", "size"])
    return d, yearly.loc[yearly["size"] >= min_stations, "median"]


def plot_pooled_cdfs(study, col, kind, xlabel, fig_title, fname, min_years=5, min_stations=3):
    """Returns the CDF of all station-year anomalies pooled (left) and of the median of all station-year anomalies (right)"""
    fire_wy = study.fire_wy
    d, yearly = network_median_anomaly(study.melt, col, kind, min_years, min_stations)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    panels = [(ax1, d["anom"], f"All station-years pooled (n = {len(d)})",
               d.loc[d.water_year == fire_wy, "anom"].median() if fire_wy else None),
              (ax2, yearly, f"Network median per year (n = {len(yearly)} yrs)",
               yearly.get(fire_wy) if fire_wy else None)]
    out = {}
    for ax, vals, sub, fire_val in panels:
        x, p = cunnane(vals)
        ax.plot(x, p, color="0.2", lw=1.5, marker="o", ms=3)
        if fire_val is not None and pd.notna(fire_val):
            fp = np.interp(fire_val, x, p)
            out[sub.split(" (")[0]] = fp
            ax.scatter(fire_val, fp, marker="D", s=70, color="crimson", zorder=4)
            ax.annotate(f" WY{fire_wy}: P(≤) = {fp:.2f}", (fire_val, fp), color="crimson",
                        va="top", fontsize=fs(9))
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set(title=sub, xlabel=xlabel)
        tidy(ax)
    ax1.set(ylabel="Non-exceedance probability (Cunnane)", ylim=(0, 1))
    fig.suptitle(fig_title)
    study.save(fig, fname)
    plt.show()
    return yearly


# ----------------------------------------------------------------------------------------
# PCA of Peak SWE, and Meltout Date
# ----------------------------------------------------------------------------------------

MAD_TO_SD = 1.4826   # scaled MAD equals the SD for normally distributed data


def spread(X, scale):
    """Returns each column's spread, with "iqr" (interquartile range, 75th minus 25th percentile),
    "sd" (standard deviation) or "mad" (scaled median absolute deviation)"""
    if scale == "iqr":
        return X.quantile(0.75) - X.quantile(0.25)
    if scale == "sd":
        return X.std(ddof=1)
    if scale == "mad":
        return MAD_TO_SD * (X - X.median()).abs().median()
    raise ValueError('scale must be "iqr", "sd" or "mad"')


SCALE_LABEL = {"iqr": "IQR", "sd": "SD", "mad": "MAD"}


def pca(series, ref, center="median", scale="iqr"):
    """Returns the PCA results of a (station, water_year) series over the years that have a value at station ref

    Only stations with a value in every one of those years are kept, and no gaps are filled
    Each station is centered on its median (center="median") or mean (center="mean") and
    divided by its spread, z = (x - center) / spread, where the spread is the interquartile
    range (scale="iqr", 75th minus 25th percentile), the standard deviation (scale="sd") or
    the scaled median absolute deviation (scale="mad"). Then Z = U S V^T:
      EOF k = row k of V^T (unit length), PC k = Z @ EOF k, and the share of the
      total sum of squares in mode k is f_k = s_k^2 / sum(s^2)
    With median centering the modes describe
    the spread around each station's median rather than around its mean
    Signs are set so that each EOF's values add up to a positive number
    """
    X = series.unstack("station")
    X = X.loc[X[ref].notna()]
    dropped = list(X.columns[X.isna().any()])
    X = X.drop(columns=dropped)
    if center == "median":
        c = X.median()
    elif center == "mean":
        c = X.mean()
    else:
        raise ValueError('center must be "median" or "mean"')
    sp = spread(X, scale)
    if (sp <= 0).any():
        raise ValueError(f"zero spread at {list(sp.index[sp <= 0])}; use scale='sd'")
    Z = (X - c) / sp
    U, s, Vt = np.linalg.svd(Z.values, full_matrices=False)
    sign = np.where(Vt.sum(axis=1) < 0, -1.0, 1.0)
    modes = [f"Mode {k + 1}" for k in range(len(s))]
    eofs = pd.DataFrame((Vt * sign[:, None]).T, index=Z.columns, columns=modes)
    pcs = Z @ eofs
    ss = pd.Series(s ** 2, index=modes)
    return dict(X=X, Z=Z, center=c, center_kind=center, scale=sp, scale_kind=scale,
                sd=X.std(ddof=1), eofs=eofs, pcs=pcs,
                singular_values=pd.Series(s, index=modes), lam=ss / (len(Z) - 1),
                frac=ss / ss.sum(), dropped=dropped)


def pca_summary(name, res, st, n_modes=3):
    yrs = res["Z"].index
    print(f"{name}: {res['Z'].shape[1]} stations x {len(yrs)} years (WY{yrs.min()}–WY{yrs.max()}), "
          f"centered on station {res['center_kind']}s, divided by {SCALE_LABEL[res['scale_kind']]}; "
          "variance explained: "
          + ", ".join(f"mode {k + 1} {100 * v:.0f}%" for k, v in enumerate(res["frac"].iloc[:n_modes])))
    if res["dropped"]:
        print("   left out (missing at least one year): " + ", ".join(st.loc[res["dropped"], "name"]))


def mode_split(res, ref, year, unit):
    """Returns a station's anomaly in one year, split by mode: PC x EOF x spread, in the variable's own original physical units"""
    sc = res["scale"][ref]
    lab = SCALE_LABEL[res["scale_kind"]]
    part = res["pcs"].loc[year] * res["eofs"].loc[ref]
    table = pd.DataFrame({"EOF value at station": res["eofs"].loc[ref],
                          f"PC in WY{year}": res["pcs"].loc[year],
                          f"PC × EOF × {lab} ({unit})": part * sc})
    total = res["Z"].at[year, ref]
    note = (f"{lab} = {sc:.2f} {unit}; WY{year} anomaly from the station {res['center_kind']} = "
            f"{total:+.2f} {lab} ({total * sc:+.1f} {unit}); sum over all modes = {part.sum():+.2f} {lab}")
    return table, note


def draw_eof_map(ax, study, res, k, var_label, lim=None):
    """Returns the map of EOF k, with one value per station on a symmetric color scale, and black X = station not included in the PCA"""
    st, ref = study.st, study.mark_trip
    mode = f"Mode {k}"
    v = res["eofs"][mode]
    if lim is None:
        lim = np.abs(res["eofs"].values).max()
    circ_lon, circ_lat = geodesic_circle(study.fire_lat, study.fire_lon, study.radius_mi)
    ax.plot(circ_lon, circ_lat, color="0.4", ls="--", lw=1, zorder=2)
    out = st.index.difference(v.index)
    ax.scatter(st.loc[out, "longitude"], st.loc[out, "latitude"], marker="X", s=130,
               color="k", edgecolor="white", lw=1.2, zorder=3)
    sc = ax.scatter(st.loc[v.index, "longitude"], st.loc[v.index, "latitude"], c=v.values,
                    cmap="RdBu_r", vmin=-lim, vmax=lim, s=110, edgecolor="k", lw=0.7, zorder=4)
    ax.scatter(study.fire_lon, study.fire_lat, marker="*", s=300, color="crimson",
               edgecolor="k", lw=0.8, zorder=5)
    if ref in v.index:
        ax.annotate(f"{study.mark_station} ({v[ref]:+.2f})", (st.at[ref, "longitude"], st.at[ref, "latitude"]),
                    xytext=(-10, 9), textcoords="offset points", ha="right", fontsize=fs(9),
                    fontweight="bold", zorder=6,
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    ax.set_aspect(1 / np.cos(np.radians(study.fire_lat)))
    ax.set_xlim(circ_lon.min() - 0.05, circ_lon.max() + 0.05)
    ax.set_ylim(circ_lat.min() - 0.05, circ_lat.max() + 0.05)
    add_basemap(ax, study.map_zoom, fontsize=6)
    if len(out):
        ax.legend(handles=[Line2D([], [], marker="X", color="k", mec="white", ms=11, ls="none",
                                  label="Station not in the PCA")],
                  loc="lower left", framealpha=0.9, fontsize=fs(9))
    yrs = res["Z"].index
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title=f"EOF{k} of {var_label}: {100 * res['frac'][mode]:.0f}% of variance\n"
                 f"{res['Z'].shape[1]} stations, WY{yrs.min()}–WY{yrs.max()} "
                 f"(n = {len(yrs)})")
    ax.title.set_fontsize(fs(11))
    ax.tick_params(labelsize=fs(8))
    return sc


def draw_pc(ax, study, res, k, var_label):
    """Returns the bar chart of PC k by water year, and the fire year in crimson"""
    mode = f"Mode {k}"
    pc = res["pcs"][mode]
    fire_wy = study.fire_wy
    ax.bar(pc.index, pc, width=0.8, color=np.where(pc.index == fire_wy, "crimson",
                                                   np.where(pc >= 0, "#4f81bd", "#c0504d")))
    ax.axhline(0, color="k", lw=0.8)
    if fire_wy in pc.index:
        ax.text(0.01, 0.97, f"WY{fire_wy} = {pc[fire_wy]:+.2f}", transform=ax.transAxes,
                va="top", fontsize=fs(9), bbox=dict(boxstyle="round", fc="white", ec="0.8"))
        ax.set_ylim(top=ax.get_ylim()[1] + 0.2 * np.ptp(ax.get_ylim()))
    ax.set(xlabel="Water year", ylabel=f"PC{k}",
           title=f"PC{k} of {var_label}: {100 * res['frac'][mode]:.0f}% of variance")
    tidy(ax)


def plot_eof_map(study, res, k, var_label, fname, lim=None):
    """Returns EOF k on its own map"""
    fig, ax = plt.subplots(figsize=(7.5, 7), layout="constrained")
    sc = draw_eof_map(ax, study, res, k, var_label, lim)
    fig.colorbar(sc, ax=ax, label="EOF value", shrink=0.8)
    study.save(fig, fname, dpi=study.map_dpi)
    plt.show()


def plot_pc(study, res, k, var_label, fname):
    """Returns PC k on its own, as a bar chart by water year"""
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    draw_pc(ax, study, res, k, var_label)
    study.save(fig, fname)
    plt.show()


def plot_eof_pc_pairs(study, pca_results, modes=None):
    """Returns the EOF map (left) and its PC (right) for each mode, with one color scale for all modes of a given variable"""
    for name, res, label, stem, unit in pca_results:
        n_modes = res["eofs"].shape[1]
        lim = np.abs(res["eofs"].values).max()
        for k in (modes or range(1, n_modes + 1)):
            if not 1 <= k <= n_modes:
                print(f"{name}: no mode {k} (only {n_modes})")
                continue
            fig, (axm, axp) = plt.subplots(1, 2, figsize=(17, 6.8), width_ratios=[1, 1.25],
                                           layout="constrained")
            sc = draw_eof_map(axm, study, res, k, label, lim)
            fig.colorbar(sc, ax=axm, label="EOF value", shrink=0.85, pad=0.02)
            draw_pc(axp, study, res, k, label)
            study.save(fig, f"eof{k}_pc{k}_{stem}.png", dpi=study.map_dpi)
            plt.show()
            plt.close(fig)


def plot_eof_pc_stack(study, top, bottom, k, fname):
    """Returns one mode, two variables: top=(res, label) above bottom=(res, label), with EOF map on the left, and the PC on the right"""
    fig, axes = plt.subplots(2, 2, figsize=(17, 13.5), width_ratios=[1, 1.25], layout="constrained")
    for (axm, axp), (res, label) in zip(axes, (top, bottom)):
        sc = draw_eof_map(axm, study, res, k, label)
        fig.colorbar(sc, ax=axm, label="EOF value", shrink=0.85, pad=0.02)
        draw_pc(axp, study, res, k, label)
    study.save(fig, fname, dpi=study.map_dpi)
    plt.show()


def plot_scree(study, results, max_modes=10, fname="eof_scree.png"):
    """Returns the variance explained by each mode with North et al. (1982) error bars, f_k * sqrt(2 / N)"""
    tops = []
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4.5), sharey=True, squeeze=False)
    for ax, (name, res) in zip(axes[0], results):
        n_years, n_stations = res["Z"].shape
        v = res["frac"].iloc[:max_modes]
        e = v * np.sqrt(2 / n_years)
        x = np.arange(1, len(v) + 1)
        ax.errorbar(x, 100 * v, yerr=100 * e, fmt="o-", color="0.2", capsize=3, ms=5)
        ax.axhline(100, color="0.5", ls=":", lw=1)
        ax.set(title=f"{name} ({n_stations} stations, {n_years} years)", xlabel="Mode", xticks=x)
        tidy(ax)
        tops.append(100 * (v + e).max())
    axes[0, 0].set_ylabel("Variance explained (%)")
    axes[0, 0].set_ylim(0, max(100, 10 * np.ceil(max(tops) / 10) + 5))
    axes[0, 0].set_yticks(np.arange(0, 101, 20))
    fig.suptitle(f"Variance Explained by Mode: {study.title}")
    fig.tight_layout()
    study.save(fig, fname)
    plt.show()


def why_no_value(study, trip, wy):
    """Returns the reason a station-year has no meltout/peak SWE value (the screening in meltout_table)"""
    ms = study.melt_settings
    if trip not in study.swe.columns:
        return "no SWE data"
    s = study.swe[trip]
    season = s[pd.Timestamp(wy - 1, 10, 1):pd.Timestamp(wy, 7, 31)]
    if season.notna().sum() == 0:
        return "no data that year (not installed or sensor out)"
    miss = 1 - season.notna().sum() / (pd.Timestamp(wy, 8, 1) - pd.Timestamp(wy - 1, 10, 1)).days
    if miss > ms["max_missing_frac"]:
        return f"{100 * miss:.0f}% of Oct 1–Jul 31 missing"
    wy_s = s[pd.Timestamp(wy - 1, 10, 1):pd.Timestamp(wy, 9, 30)]
    if not wy_s.max() >= ms["min_peak_in"]:
        return f"peak SWE {wy_s.max():.1f} in < {ms['min_peak_in']} in"
    return f"no {ms['persist_days']}-day snow-free run found after the peak (often a data gap during melt)"


def dropout_report(study, all_stations, series):
    """Returns, tor each station left out of the PCA, which of the marked station's years have no value and why

    Returns (summary line, table by station and reason, stations lost per year)"""
    X = series.unstack("station")
    X = X.reindex(columns=X.columns.union(all_stations.index))   # stations with no values at all
    X = X.loc[X[study.mark_trip].notna()]
    rows = [{"Station": all_stations.at[trip, "name"], "Water year": wy,
             "Reason": why_no_value(study, trip, wy)}
            for trip in X.columns[X.isna().any()] for wy in X.index[X[trip].isna()]]
    out = pd.DataFrame(rows, columns=["Station", "Water year", "Reason"])
    n_full = X.shape[1] - out.Station.nunique()
    line = (f"{n_full} of {X.shape[1]} stations have a value in all {len(X)} years "
            f"(WY{X.index.min()}–WY{X.index.max()})")
    by_station = out.groupby(["Station", "Reason"]).agg(
        years=("Water year", lambda y: ", ".join(map(str, y))), n=("Water year", "size"))
    by_year = out.groupby("Water year").Station.nunique().sort_values(ascending=False)
    return line, by_station, by_year


# ----------------------------------------------------------------------------------------
# Station Metadata Table
# ----------------------------------------------------------------------------------------

def metadata_table(st, swe, sm):
    """Returns one row per station: ID, location, record length, SWE days and soil moisture sensors"""
    table = pd.DataFrame({
        "Station ID": st.stationId.astype(int),
        "Name": st["name"],
        "County": st.get("countyName"),
        "State": st.get("stateCode"),
        "Elevation (ft)": st.elevation.round(0).astype(int),
        "Latitude": st.latitude,
        "Longitude": st.longitude,
        "Distance (mi)": st.distance_mi.round(1),
        "Begin date": st.beginDate.dt.date,
        "Record (yrs)": st.record_yrs.round(1),
        "SWE days": swe.notna().sum().reindex(st.index).fillna(0).astype(int),
    })
    if not sm.empty:
        table["Soil moisture depths (in)"] = sm.groupby("station").depth_in.unique().map(
            lambda a: ", ".join(f"{x:g}" for x in sorted(a)))
        table["Soil moisture since"] = sm.groupby("station").date.min().dt.date
    table.index.name = "Triplet"
    return table.sort_values("Distance (mi)")
