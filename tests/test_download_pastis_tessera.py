"""Exercise the PASTIS Tessera exporter with local int8 grids and real GeoTIFFs."""

import argparse
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

CRS = "EPSG:32631"
LEFT = (2.95, 45.05)
RIGHT = (3.05, 45.05)
X, Y = 499360, 4985800


@pytest.fixture
def exporter(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from data import download_pastis_tessera as module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "GeoTessera", Mock())
    return module


def _grid(name: str, start: int, width: int, value: int) -> tuple[str, str, str]:
    emb = np.full((128, width, 128), value, dtype=np.int8)
    emb[:, :, 0] = 0  # A valid vector can have zero-valued channels.
    scales = np.full((128, width), 0.5, dtype=np.float32)
    scales[0, :] = 0  # No source data along this edge.
    np.save(f"{name}.npy", emb)
    np.save(f"{name}_scales.npy", scales)
    with rasterio.open(
        f"{name}.tif",
        "w",
        driver="GTiff",
        height=128,
        width=width,
        count=1,
        dtype="uint8",
        crs=CRS,
        transform=from_origin(X + start * 10, Y, 10, 10),
    ) as ds:
        ds.write((scales > 0).astype(np.uint8), 1)
    return f"{name}.npy", f"{name}_scales.npy", f"{name}.tif"


def _run(exporter, monkeypatch, grids, ids=(1,), workers=1) -> Mock:
    rows = pd.DataFrame(
        {
            "id_patch": i,
            "utm_epsg": 32631,
            "utm_minx": X,
            "utm_maxy": Y,
            "lon_min": 2.99,
            "lon_max": 3.01,
            "lat_min": 45.014,
            "lat_max": 45.026,
        }
        for i in ids
    )
    monkeypatch.setattr(exporter.pd, "read_parquet", lambda _: rows)
    registry = exporter.GeoTessera.return_value.registry
    registry.fetch.side_effect = lambda lon, lat, is_scales, **_: grids[lon, lat][int(is_scales)]
    registry.fetch_landmask.side_effect = lambda lon, lat, **_: grids[lon, lat][2]
    exporter.main(
        argparse.Namespace(tiles="local.parquet", output="out", year=2019, num_workers=workers)
    )
    return registry


def _read(pid: int = 1) -> np.ndarray:
    with rasterio.open(f"out/S2_{pid}.tif") as ds:
        assert ds.crs == CRS
        assert ds.transform == from_origin(X, Y, 10, 10)
        assert ds.count == 128
        return ds.read()


def test_grid_enumeration(exporter) -> None:
    assert exporter.tessera_tiles_for_bbox(-1.56, 48.94, -1.54, 48.96) == [(-1.55, 48.95)]
    assert exporter.tessera_tiles_for_bbox(-1.305, 49.62, -1.295, 49.64) == [
        (-1.35, 49.65),
        (-1.25, 49.65),
    ]


@pytest.mark.parametrize("workers", [1, 4])
def test_merge_once_per_patch(exporter, monkeypatch, workers) -> None:
    left = _grid("west", 0, 66, 12)
    right = _grid("east", 64, 64, -8)
    spy = Mock(wraps=exporter.write_patch)
    monkeypatch.setattr(exporter, "write_patch", spy)
    registry = _run(exporter, monkeypatch, {LEFT: left, RIGHT: right}, ids=(1, 2), workers=workers)
    assert registry.fetch.call_count == 4  # Embeddings and scales, once per grid.
    assert spy.call_count == 2
    for pid in (1, 2):
        patch = _read(pid)
        np.testing.assert_array_equal(patch[0], 0)
        np.testing.assert_array_equal(patch[:, 0], 0)
        np.testing.assert_array_equal(patch[1:, 1:, :64], 6)
        np.testing.assert_array_equal(patch[1:, 1:, 64:], -4)


def test_overlap_falls_back_only_if_native_vector_is_missing(exporter, monkeypatch) -> None:
    left = _grid("west", 0, 66, 12)
    right = _grid("east", 62, 66, -8)
    # Native cells switch at easting 500000 (column 64). Exercise both directions.
    for paths, col in [(left, 63), (right, 2)]:
        scale = np.load(paths[1])
        scale[1, col] = 0
        np.save(paths[1], scale)
    _run(exporter, monkeypatch, {LEFT: left, RIGHT: right})
    patch = _read()
    np.testing.assert_array_equal(patch[1, 1, 62:66], [6, -4, 6, -4])
    np.testing.assert_array_equal(patch[1, 2, 62:66], [6, 6, -4, -4])


def test_cached_vectors_and_source_gaps(exporter, monkeypatch) -> None:
    path = Path("out/S2_1.tif")
    data = np.zeros((128, 128, 128), dtype=np.float32)
    data[2, :, 5] = 42
    data[:, 1, 6] = np.nan
    exporter.write_patch(path, data, CRS, from_origin(X, Y, 10, 10))
    _run(exporter, monkeypatch, {LEFT: _grid("west", 0, 64, 8), RIGHT: _grid("east", 64, 64, 16)})
    got = _read()
    np.testing.assert_array_equal(got[:, :, 5], data[:, :, 5])
    np.testing.assert_array_equal(got[1:, 1, 6], 4)
    np.testing.assert_array_equal(got[1:, 1:, 64:], 8)
    np.testing.assert_array_equal(got[:, 0, 6:], 0)


def test_skip_complete_and_rebuild_unreadable(exporter, monkeypatch) -> None:
    path = Path("out/S2_1.tif")
    data = np.ones((128, 128, 128), dtype=np.float32)
    exporter.write_patch(path, data, CRS, from_origin(X, Y, 10, 10))
    reg = _run(exporter, monkeypatch, {})
    reg.fetch.assert_not_called()
    np.testing.assert_array_equal(_read(), data)
    path.write_bytes(b"broken TIFF")
    _run(exporter, monkeypatch, {LEFT: _grid("west", 0, 64, 8), RIGHT: _grid("east", 64, 64, 16)})
    np.testing.assert_array_equal(_read()[1:, 1:, 64:], 8)


def test_failed_second_fetch_does_not_publish_partial_file(exporter, monkeypatch) -> None:
    _run(exporter, monkeypatch, {LEFT: _grid("west", 0, 64, 8)})
    assert not Path("out/S2_1.tif").exists()
    assert "1," in Path("errors_pastis_tessera.csv").read_text()


def test_duplicate_id_is_rejected_before_writing(exporter, monkeypatch) -> None:
    with pytest.raises(ValueError, match="single row"):
        _run(exporter, monkeypatch, {}, ids=(1, 1), workers=2)
    assert not Path("out/S2_1.tif").exists()
