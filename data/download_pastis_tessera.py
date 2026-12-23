"""Download Tessera embeddings for PASTIS tiles via the geotessera library.

Use one output directory per year. Each PASTIS patch has a single writer.
Sample all contributing 0.1-degree grids on the patch's 10 m UTM grid.
On reruns, retain finite, nonzero vectors in compatible cached patches.
Genuine source gaps stay all-zero and will be retried on the next run.
"""

import argparse
import csv
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio
from geotessera import GeoTessera
from geotessera.registry import tile_from_world
from pyproj import Transformer
from rasterio.errors import RasterioError
from rasterio.transform import Affine, array_bounds, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from tqdm import tqdm

EMBED_DIM = 128
H = W = 128
PIXEL_M = 10.0
Tile = tuple[float, float]
Paths = tuple[str, str, str]


def write_patch(output_path: Path, patch: np.ndarray, dst_crs: str, dst_transform: Affine) -> None:
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": W,
        "height": H,
        "count": EMBED_DIM,
        "crs": dst_crs,
        "transform": dst_transform,
        "compress": "zstd",
        "predictor": 3,  # floating-point predictor
        "interleave": "band",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the previous file intact until the new TIFF has closed successfully.
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        staged = Path(tmp) / output_path.name
        with rasterio.open(staged, "w", **profile) as dst:
            dst.write(patch.astype(np.float32, copy=False))
        staged.replace(output_path)


def tessera_tiles_for_bbox(
    lon_min: float, lat_min: float, lon_max: float, lat_max: float
) -> list[Tile]:
    """Enumerate inclusive grid centers using integer hundredths of a degree."""
    lo_lon, lo_lat = tile_from_world(lon_min, lat_min)
    hi_lon, hi_lat = tile_from_world(lon_max, lat_max)
    lons = range(round(lo_lon * 100), round(hi_lon * 100) + 1, 10)
    lats = range(round(lo_lat * 100), round(hi_lat * 100) + 1, 10)
    return [(lon / 100, lat / 100) for lon in lons for lat in lats]


def fetch_tessera_tile(gt: GeoTessera, tile_lon: float, tile_lat: float, year: int) -> Paths:
    """Cache paths only. Each float32 grid would otherwise take about 400 MB."""
    emb_path = gt.registry.fetch(
        year=year, lon=tile_lon, lat=tile_lat, is_scales=False, progressbar=False
    )
    scales_path = gt.registry.fetch(
        year=year, lon=tile_lon, lat=tile_lat, is_scales=True, progressbar=False
    )
    lm_path = gt.registry.fetch_landmask(lon=tile_lon, lat=tile_lat, progressbar=False)
    return emb_path, scales_path, lm_path


def _warp(paths: Paths, dst_crs: str, dst_transform: Affine) -> np.ndarray:
    """Dequantize the source window with a bilinear halo and warp all bands together."""
    emb_path, scales_path, lm_path = paths
    with rasterio.open(lm_path) as lm:
        bounds = transform_bounds(dst_crs, lm.crs, *array_bounds(H, W, dst_transform))
        window = from_bounds(*bounds, transform=lm.transform)
        y, x = window.toslices()
        rows = slice(max(0, y.start - 2), min(lm.height, y.stop + 2))
        cols = slice(max(0, x.start - 2), min(lm.width, x.stop + 2))
        layer = np.zeros((EMBED_DIM, H, W), dtype=np.float32)
        if rows.start >= rows.stop or cols.start >= cols.stop:
            return layer
        emb = np.load(emb_path, mmap_mode="r")
        scales = np.load(scales_path, mmap_mode="r")
        if emb.shape != (*lm.shape, EMBED_DIM) or scales.shape != lm.shape:
            raise ValueError(f"Tessera grid shape mismatch for {emb_path}")
        src = emb[rows, cols].astype(np.float32) * scales[rows, cols, None]
        reproject(
            source=np.moveaxis(src, -1, 0),
            destination=layer,
            src_transform=lm.window_transform(Window.from_slices(rows, cols)),
            src_crs=lm.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )
    return layer


def _valid(data: np.ndarray) -> np.ndarray:
    """Return one mask per vector. An individual zero channel is valid."""
    return np.isfinite(data).all(axis=0) & (data != 0).any(axis=0)


def _cached(path: Path, crs: str, transform: Affine) -> np.ndarray:
    if path.exists():
        try:
            with rasterio.open(path) as ds:
                if (
                    ds.shape == (H, W)
                    and ds.count == EMBED_DIM
                    and set(ds.dtypes) == {"float32"}
                    and ds.crs == crs
                    and ds.transform.almost_equals(transform)
                ):
                    return ds.read()
        except RasterioError:
            # Interrupted or concurrent writes in earlier exports can leave unreadable files.
            pass
    return np.zeros((EMBED_DIM, H, W), dtype=np.float32)


def process_patch(
    row: pd.Series, keys: list[Tile], fetch: Callable[[Tile], Paths], output_dir: Path
) -> None:
    """Preserve cached vectors and prefer the native grid at each new pixel center."""
    path = output_dir / f"S2_{int(row.id_patch)}.tif"
    crs = f"EPSG:{int(row.utm_epsg)}"
    transform = from_origin(row.utm_minx, row.utm_maxy, PIXEL_M, PIXEL_M)
    dst = _cached(path, crs, transform)
    missing = ~_valid(dst)
    if not missing.any():
        return
    dst[:, missing] = 0
    # Adjacent UTM rasters can overlap. Use the pixel center's 0.1-degree cell
    # when it has data, with the first valid neighbor as a fallback at seams.
    if len(keys) > 1:
        rows, cols = np.indices((H, W))
        lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(
            row.utm_minx + (cols + 0.5) * PIXEL_M, row.utm_maxy - (rows + 0.5) * PIXEL_M
        )
        cell_x, cell_y = np.floor(lon * 10), np.floor(lat * 10)
    unfilled = missing.copy()
    for key in keys:
        layer = _warp(fetch(key), crs, transform)
        use = missing & _valid(layer)
        if len(keys) > 1:
            native = (cell_x == np.floor(key[0] * 10)) & (cell_y == np.floor(key[1] * 10))
            use &= native | unfilled
        dst[:, use] = layer[:, use]
        unfilled[use] = False
    write_patch(path, dst, crs, transform)


def main(args: argparse.Namespace) -> None:
    tiles = pd.read_parquet(args.tiles)
    if tiles.id_patch.duplicated().any():
        raise ValueError("Expected a single row per PASTIS patch")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (row, tessera_tiles_for_bbox(row.lon_min, row.lat_min, row.lon_max, row.lat_max))
        for _, row in tiles.iterrows()
    ]
    gt = GeoTessera()
    locks = {key: threading.Lock() for _, keys in jobs for key in keys}

    @cache
    def paths(key: Tile) -> Paths:
        return fetch_tessera_tile(gt, *key, args.year)

    def fetch(key: Tile) -> Paths:
        # Concurrent cache misses for one grid must share a single download.
        with locks[key]:
            return paths(key)

    errors_csv = Path("errors_pastis_tessera.csv")
    if not errors_csv.exists():
        errors_csv.write_text("id_patch,error\n")

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {
            ex.submit(process_patch, row, keys, fetch, output_dir): int(row.id_patch)
            for row, keys in jobs
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="PASTIS patches"):
            try:
                fut.result()
            except Exception as exc:
                with errors_csv.open("a", newline="") as f:
                    csv.writer(f).writerow([futures[fut], str(exc)])

    n_done = len(list(output_dir.glob("S2_*.tif")))
    print(f"done: {n_done} tiles -> {output_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tiles", default="data/pastis_tiles.parquet")
    p.add_argument("--output", default="data/pastis-tessera")
    p.add_argument("--year", type=int, default=2019)
    p.add_argument("--num-workers", type=int, default=16)
    main(p.parse_args())
