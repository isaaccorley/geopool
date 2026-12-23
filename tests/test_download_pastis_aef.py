"""Exercise the PASTIS exporter offline with south-up AlphaEarth tiles."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import Affine


@pytest.fixture
def export(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from data import download_pastis_aef as aef

    row = pd.Series(
        {
            "id_patch": 1,
            "utm_epsg": 32631,
            "utm_minx": 500000,
            "utm_maxy": 5001280,
            "lon_min": 2,
            "lat_min": 44,
            "lon_max": 4,
            "lat_max": 46,
        }
    )
    real_open = rasterio.open

    def offline(path, *args: Any, **kwargs: Any) -> Any:
        if str(path).startswith("/vsis3/"):
            path = tmp_path / Path(path).name
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(rasterio, "open", offline)

    def run(tiles: list[tuple[int, int, int]]) -> tuple[np.ndarray, float | None]:
        hits = []
        for col, width, value in tiles:
            name = f"tile-{col}.tif"
            with rasterio.open(
                tmp_path / name,
                "w",
                driver="GTiff",
                count=64,
                height=128,
                width=width,
                dtype="int8",
                nodata=-128,
                crs="EPSG:32631",
                transform=Affine(10, 0, 500000 + 10 * col, 0, 10, 5000000),
            ) as ds:
                ds.write(np.full((64, 128, width), value, dtype=np.int8))
            # Broad WGS84 bounds deliberately include a non-overlapping candidate.
            hits.append(
                {
                    "path": f"s3://test/{name}",
                    "wgs84_west": 2,
                    "wgs84_east": 4,
                    "wgs84_south": 44,
                    "wgs84_north": 46,
                }
            )
        assert aef.process_tile(row, pd.DataFrame(hits), tmp_path) == (1, None)
        with rasterio.open(tmp_path / "S2_1.tif") as ds:
            return ds.read(), ds.nodata

    return run


def test_two_adjacent_tiles(export) -> None:
    data, _ = export([(0, 55, 23), (55, 73, -9)])
    np.testing.assert_array_equal(data[:, :, :55], 23)
    np.testing.assert_array_equal(data[:, :, 55:], -9)


def test_nonintersecting_final_candidate(export) -> None:
    data, _ = export([(0, 128, 23), (140, 128, 7)])
    np.testing.assert_array_equal(data, 23)


def test_retry_incomplete_cache_and_keep_complete_cache(export) -> None:
    data, nodata = export([(0, 55, 23)])
    assert nodata == -128
    np.testing.assert_array_equal(data[:, :, 55:], -128)
    data, _ = export([(0, 55, 23), (55, 73, -9)])
    np.testing.assert_array_equal(data[:, :, 55:], -9)
    cached, _ = export([])
    np.testing.assert_array_equal(cached, data)
