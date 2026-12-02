"""Build forecast-initial-time geography covariates for frozen-prediction strata."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from cartopy.io import shapereader
from PIL import Image, ImageDraw
from pyproj import Geod
from scipy.ndimage import map_coordinates
from shapely import STRtree, points

P2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P2 / "src"))

from wpac_warning.protocol import sha256_array, sha256_file

P1 = Path(".")
GEO_VERSION = "frozen_strata_geo_v1"


@dataclass
class RasterLand:
    grid: np.ndarray
    bounds: np.ndarray
    lon_min: float
    lat_min: float
    resolution: float

    def owner_at(self, lon, lat) -> np.ndarray:
        lon, lat = np.broadcast_arrays(np.asarray(lon, dtype=float),
                                      np.asarray(lat, dtype=float))
        ix = np.floor((lon - self.lon_min) / self.resolution).astype(int)
        iy = np.floor((lat - self.lat_min) / self.resolution).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < self.grid.shape[1]) & (iy < self.grid.shape[0])
        out = np.full(lon.shape, -1, dtype=np.int64)
        out[inside] = self.grid[iy[inside], ix[inside]].astype(np.int64) - 1
        return out


def rasterize_land(geometries, areas, *, lon_min=90.0, lon_max=205.0,
                   lat_min=-15.0, lat_max=65.0, resolution=0.01) -> RasterLand:
    width = int(round((lon_max - lon_min) / resolution))
    height = int(round((lat_max - lat_min) / resolution))
    image = Image.new("I", (width, height), 0)
    draw = ImageDraw.Draw(image)
    bounds = np.asarray([geom.bounds for geom in geometries])

    def coordinates(ring):
        xy = np.asarray(ring.coords, dtype=float)
        xy[:, 0] = (xy[:, 0] - lon_min) / resolution
        xy[:, 1] = (xy[:, 1] - lat_min) / resolution
        return [tuple(point) for point in xy]

    for order, i in enumerate(sorted(range(len(geometries)), key=lambda k: -areas[k])):
        geom = geometries[i]
        parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for part in parts:
            draw.polygon(coordinates(part.exterior), fill=i + 1)
            for hole in part.interiors:
                draw.polygon(coordinates(hole), fill=0)
        if (order + 1) % 5000 == 0:
            print(f"  rasterized {order + 1}/{len(geometries)} polygons", flush=True)
    return RasterLand(np.asarray(image, dtype=np.int32), bounds,
                      lon_min, lat_min, resolution)


def owner_indices(index, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(index, RasterLand):
        owner = index.owner_at(lon, lat)
        valid = np.flatnonzero(owner >= 0)
        return valid, owner[valid]
    return index.query(points(lon, lat), predicate="intersects")


def load_land(path: Path) -> tuple[list, list[float], STRtree]:
    geometries, areas = [], []
    geod = Geod(ellps="WGS84")
    for geom in shapereader.Reader(str(path)).geometries():
        west, south, east, north = geom.bounds
        if east < 90 or west > 205 or north < -15 or south > 65:
            continue
        geometries.append(geom)
        areas.append(abs(geod.geometry_area_perimeter(geom)[0]) / 1e6)
    return geometries, areas, STRtree(geometries)


def read_track(path: Path) -> pd.DataFrame:
    columns = ["SID", "BASIN", "ISO_TIME", "NATURE", "USA_STATUS", "USA_LAT",
               "USA_LON", "USA_WIND", "DIST2LAND", "LANDFALL"]
    frame = pd.read_csv(path, usecols=columns, skiprows=[1],
                        na_values=["", " ", "NA", "NaN"], low_memory=False)
    frame["ISO_TIME"] = pd.to_datetime(frame["ISO_TIME"], utc=True)
    year = frame["ISO_TIME"].dt.year
    frame = frame[(frame["BASIN"] == "WP") & year.between(2000, 2024)
                  & frame["USA_WIND"].notna()].copy()
    for col in ("USA_LAT", "USA_LON", "USA_WIND", "DIST2LAND", "LANDFALL"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["row_uid"] = (frame["SID"].astype(str) + "|"
                        + frame["ISO_TIME"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    missing = frame[["USA_LAT", "USA_LON"]].isna().any(axis=1)
    frame.attrs["missing_coordinate_rows"] = sorted(
        frame.loc[missing, "row_uid"].astype(str).tolist())
    frame = frame.loc[~missing].sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)
    if frame["row_uid"].duplicated().any():
        raise ValueError("duplicate SID/time row keys")
    return frame


def land_ownership(frame: pd.DataFrame, tree: STRtree,
                   areas: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lon = frame["USA_LON"].to_numpy(dtype=float)
    lat = frame["USA_LAT"].to_numpy(dtype=float)
    rows, cols = owner_indices(tree, lon, lat)
    owner = np.full(len(frame), -1, dtype=np.int64)
    if len(rows):
        order = sorted(range(len(rows)), key=lambda k: areas[cols[k]])
        for k in order:
            owner[rows[k]] = cols[k]
    land = owner >= 0
    area = np.full(len(frame), np.nan)
    area[land] = np.asarray(areas, dtype=float)[owner[land]]
    bounds = (tree.bounds if isinstance(tree, RasterLand)
              else np.asarray([geom.bounds for geom in tree.geometries]))
    nearby = np.zeros(len(frame), dtype=np.int64)
    for start in range(0, len(frame), 512):
        stop = min(start + 512, len(frame))
        lo, la = lon[start:stop, None], lat[start:stop, None]
        candidates = ((bounds[None, :, 0] <= lo + 2.0)
                      & (bounds[None, :, 2] >= lo - 2.0)
                      & (bounds[None, :, 1] <= la + 2.0)
                      & (bounds[None, :, 3] >= la - 2.0))
        nearby[start:stop] = candidates.sum(axis=1)
    return land, owner, area, nearby


def read_dem(path: Path):
    with xr.open_dataset(path) as ds:
        if "z" not in ds or not {"lat", "lon"} <= set(ds["z"].dims):
            raise ValueError("relief file must contain z(lat, lon)")
        z = ds["z"].transpose("lat", "lon").to_numpy().astype(np.float32, copy=False)
        lat = ds["lat"].to_numpy().astype(float, copy=False)
        lon = ds["lon"].to_numpy().astype(float, copy=False)
    if (not np.allclose(np.diff(lon), np.median(np.diff(lon)), rtol=1e-6, atol=1e-8)
            or not np.allclose(np.diff(lat), np.median(np.diff(lat)), rtol=1e-6, atol=1e-8)):
        raise ValueError("relief grid must be regular")
    return z, lon, lat


def neighbourhood(frame: pd.DataFrame, tree: STRtree, owner: np.ndarray,
                  dem, batch_size: int = 256):
    z, lon, lat = dem
    dx = np.linspace(-2.0, 2.0, 41)
    xx, yy = np.meshgrid(dx, dx)
    inside = (xx * xx + yy * yy <= 4.0)
    dx, dy = xx[inside], yy[inside]
    count = len(frame)
    unique_counts = np.zeros(count, dtype=np.int64)
    land_fraction = np.full(count, np.nan)
    local_relief = np.full(count, np.nan)
    own_relief = np.full(count, np.nan)
    lons = frame["USA_LON"].to_numpy(dtype=float)
    lats = frame["USA_LAT"].to_numpy(dtype=float)
    lon_step = float(lon[1] - lon[0])
    lat_step = float(lat[1] - lat[0])
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        qlon = lons[start:stop, None] + dx[None, :]
        qlat = lats[start:stop, None] + dy[None, :]
        qlon = ((qlon + 180.0) % 360.0) - 180.0
        flat_lon, flat_lat = qlon.ravel(), qlat.ravel()
        rows, cols = owner_indices(tree, flat_lon, flat_lat)
        polygon = np.full(flat_lon.size, -1, dtype=np.int64)
        polygon[rows] = cols
        polygon = polygon.reshape(stop - start, len(dx))
        land_fraction[start:stop] = (polygon >= 0).mean(axis=1)
        lon_idx = (flat_lon - lon[0]) / lon_step
        lat_idx = (flat_lat - lat[0]) / lat_step
        values = map_coordinates(z, np.vstack([lat_idx, lon_idx]), order=0,
                                 mode="nearest").reshape(stop - start, len(dx))
        values = np.maximum(values, 0.0)
        for row in range(stop - start):
            present = polygon[row][polygon[row] >= 0]
            unique_counts[start + row] = np.unique(present).size
            local_relief[start + row] = float(
                np.nanmax(values[row]) - np.nanmin(values[row]))
            own = polygon[row] == owner[start + row]
            if owner[start + row] >= 0 and own.any():
                own_relief[start + row] = float(
                    np.nanmax(values[row, own]) - np.nanmin(values[row, own]))
        if stop % 4096 < batch_size or stop == count:
            print(f"  neighbourhoods {stop}/{count}", flush=True)
    return unique_counts, land_fraction, local_relief, own_relief


def classify(land: np.ndarray, area: np.ndarray, nearby: np.ndarray,
             own_relief: np.ndarray, local_relief: np.ndarray) -> np.ndarray:
    result = np.full(len(land), "open_ocean", dtype=object)
    water = ~land
    result[water & (nearby > 0)] = "coastal_water"
    result[water & (nearby >= 3)] = "archipelagic_water"
    result[water & (nearby > 0) & (nearby < 3)
           & (local_relief >= 1000)] = "mountainous_coastal_water"
    result[land & (area >= 1e6)] = "continental_land"
    result[land & (area < 1e6) & (own_relief >= 1000)] = "mountainous_island"
    result[land & (area < 1e6) & (own_relief < 1000)
           & (nearby >= 3)] = "archipelagic_land"
    result[land & (area < 1000) & (own_relief < 1000)
           & (nearby < 3)] = "small_island"
    result[land & (area >= 1000) & (area < 1e6)
           & (own_relief < 1000) & (nearby < 3)] = "other_island"
    return result


def add_track_history(frame: pd.DataFrame) -> None:
    grouped = frame.groupby("SID", sort=False)
    last_land = frame["ISO_TIME"].where(frame["land_at_t0"]).groupby(
        frame["SID"], sort=False).ffill()
    last_ocean = frame["ISO_TIME"].where(~frame["land_at_t0"]).groupby(
        frame["SID"], sort=False).ffill()
    frame["hours_since_land"] = (
        frame["ISO_TIME"] - last_land).dt.total_seconds() / 3600.0
    frame["hours_since_ocean"] = (
        frame["ISO_TIME"] - last_ocean).dt.total_seconds() / 3600.0
    frame["landfall_last24h"] = (frame["land_at_t0"]
                                 & frame["hours_since_ocean"].le(24)).fillna(False)
    frame["reemerged_last24h"] = (~frame["land_at_t0"]
                                  & frame["hours_since_land"].le(24)).fillna(False)
    frame["NATURE"] = frame["NATURE"].astype("string").str.strip().str.upper()


def add_transition_metadata(frame: pd.DataFrame) -> None:
    """Attach realised 24 h transition outcomes, never model-input filters."""
    nature = np.full(len(frame), "", dtype=object)
    land = np.full(len(frame), np.nan)
    for _, group in frame.groupby("SID", sort=False):
        left = group[["ISO_TIME"]].copy()
        left["target_time"] = left["ISO_TIME"] + pd.Timedelta(hours=24)
        right = group[["ISO_TIME", "NATURE", "land_at_t0"]].rename(
            columns={"ISO_TIME": "target_time", "NATURE": "nature_f24",
                     "land_at_t0": "land_f24"})
        joined = pd.merge_asof(
            left.sort_values("target_time"), right.sort_values("target_time"),
            on="target_time", direction="nearest", tolerance=pd.Timedelta(hours=6))
        nature[left.index.to_numpy()] = joined["nature_f24"].fillna("").to_numpy()
        land[left.index.to_numpy()] = joined["land_f24"].to_numpy()
    frame["NATURE_F24"] = nature
    frame["land_f24"] = pd.array(land, dtype="boolean")
    current_nontropical = frame["NATURE"].ne("TS")
    frame["transition_to_TS_24h"] = (current_nontropical
                                      & frame["NATURE_F24"].eq("TS"))
    future_land = frame["land_f24"].fillna(False).astype(bool)
    frame["land_to_tropical_ocean_24h"] = (
        frame["transition_to_TS_24h"] & frame["land_at_t0"] & ~future_land)


def build(args) -> tuple[pd.DataFrame, dict]:
    track = read_track(P1 / args.ibtracs)
    print(f"track rows: {len(track)}, systems: {track['SID'].nunique()}", flush=True)
    dem = read_dem(P1 / args.relief)
    geometries, areas, tree = load_land(P1 / args.land_shp)
    print(f"land polygons in regional domain: {len(geometries)}", flush=True)
    tree = rasterize_land(geometries, areas)
    del geometries
    land, owner, area, nearby = land_ownership(track, tree, areas)
    track["land_at_t0"] = land
    track["land_polygon_area_km2"] = area
    track["n_land_polygons_2deg"], track["land_fraction_0_2deg"], \
        track["local_relief_0_2deg_m"], track["own_land_relief_0_2deg_m"] = neighbourhood(
            track, tree, owner, dem)
    track["geography_class"] = classify(
        land, area, track["n_land_polygons_2deg"].to_numpy(),
        track["own_land_relief_0_2deg_m"].to_numpy(),
        track["local_relief_0_2deg_m"].to_numpy())
    add_track_history(track)
    add_transition_metadata(track)
    metadata = {
        "schema": GEO_VERSION,
        "source_archive": {
            "url": "https://github.com/GenericMappingTools/gshhg-gmt/releases/download/2.3.7/gshhg-shp-2.3.7.zip",
            "sha256": "8dbbe7e071e77e9e75f2d639239099ebca8d5c16d6a07df8169729d49f15cf41",
        },
        "land_shapefile": {"path": str(P1 / args.land_shp),
                           "sha256": sha256_file(P1 / args.land_shp)},
        "relief": {"path": str(P1 / args.relief),
                   "sha256": sha256_file(P1 / args.relief),
                   "product": "SRTM15 Earth Relief v2.5.5 at 02 arc minutes"},
        "ibtracs": {"path": str(P1 / args.ibtracs),
                    "sha256": sha256_file(P1 / args.ibtracs)},
        "code": {"path": "scripts/03_assets/build_row_geography.py",
                 "sha256": sha256_file(__file__)},
        "n_rows": len(track),
        "excluded_missing_coordinates": {
            "n": len(track.attrs["missing_coordinate_rows"]),
            "row_key_sha256": sha256_array(track.attrs["missing_coordinate_rows"]),
        },
        "row_key_sha256": sha256_array(sorted(track["row_uid"])),
        "land_rule": "0.01-degree rasterization of full-resolution GSHHG L1 polygons; smaller polygons take precedence on overlaps",
        "grid_resolution_deg": 0.01,
        "neighbourhood_rule": "unique raster land-polygon identities and land fraction sampled within a 2-degree circular neighbourhood at 0.1-degree spacing",
        "class_rules": {
            "continental_land": "containing polygon >= 1e6 km2",
            "mountainous_island": "containing polygon < 1e6 km2 and own-polygon relief >= 1000 m",
            "archipelagic_land": "other land with >= 3 land polygons within 2 degrees",
            "small_island": "containing polygon < 1000 km2 and fewer than 3 nearby land polygons",
            "other_island": "remaining land",
            "water": "open_ocean / coastal_water / archipelagic_water by nearby land polygons",
        },
        "history_rule": "past-only hours since land/ocean; reemergence does not split a SID",
        "transition_rule": "NATURE_F24 and land_f24 are realised outcome descriptions only, not model inputs or training filters; nearest entry within 6 hours of t+24h",
        "counts": {str(k): int(v) for k, v in
                   track["geography_class"].value_counts().items()},
    }
    return track, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ibtracs", default="data/raw/ibtracs/ibtracs.WP.list.v04r01.csv")
    parser.add_argument("--land-shp", default="data/raw/gshhg/GSHHS_shp/f/GSHHS_f_L1.shp")
    parser.add_argument("--relief", default="data/raw/gshhg/earth_relief_02m.grd")
    parser.add_argument("--out", default="data/analysis/population_review/row_geography.parquet")
    args = parser.parse_args()
    track, metadata = build(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    track.to_parquet(out, index=False)
    metadata["output"] = {"path": str(out), "sha256": sha256_file(out)}
    (out.parent / "geography_manifest.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(track["geography_class"].value_counts().to_string())
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
