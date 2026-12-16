"""Zone overload counts per frame, restricted to zones fully inside the view."""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pitch_replay import cli, stats
from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, Segment, save_clip
from test_position_rendering import capture_text, pixel
from test_position_stats import layout
from test_stats import point
from test_tracking import meta, rows

ROOT = Path(__file__).resolve().parents[1]
LEFT_HALF = pd.DataFrame(
    {"frame": [0], "polygon": [[-52.5, -34, 0, -34, 0, 34, -52.5, 34]]}
)
SMALL_PATCH = pd.DataFrame(
    {"frame": [0], "polygon": [[-10, -5, 10, -5, 10, 5, -10, 5]]}
)


def test_zone_counts_and_overload_grid_on_the_full_pitch():
    c = layout()
    counts, measurable = stats.zone_counts(c, 0)
    assert counts.shape == (3, 6, 2) and measurable.all()
    assert counts[1, 1, 0] == 2 and counts[1, 2, 0] == 2
    assert counts[1, 3, 1] == 2 and counts[1, 4, 1] == 2
    assert counts.sum() == 8
    overload = stats.zone_overload(c, 0)
    assert (overload["home_zones"], overload["away_zones"]) == (2, 2)
    grid = overload["grid"]
    assert grid.shape == (3, 6) and grid.dtype == np.int8
    assert grid[1, 1] == grid[1, 2] == 0
    assert grid[1, 3] == grid[1, 4] == 1
    assert grid[1, 0] == grid[1, 5] == -1
    assert grid[0].tolist() == [-1] * 6 and grid[2].tolist() == [-1] * 6


def test_zone_overload_margin_needs_clear_superiority():
    c = Clip(
        meta(1),
        rows(
            [
                point(0, -5, 0, 1, "home"),
                point(0, -6, 0, 2, "home"),
                point(0, -4, 0, 11, "away"),
            ]
        ),
    )
    overload = stats.zone_overload(c, 0)
    assert (overload["home_zones"], overload["away_zones"]) == (1, 0)
    assert overload["grid"][1, 2] == 0
    assert stats.zone_overload(c, 0, margin=2)["home_zones"] == 0
    assert stats.zone_overload(c, 0, margin=2)["grid"][1, 2] == -1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"margin": 0},
        {"margin": 2.5},
        {"nx": 0},
        {"ny": -1},
        {"nx": 1.5},
        {"ny": True},
        {"nx": 100_000},
    ],
)
def test_zone_overload_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        stats.zone_overload(layout(), 0, **kwargs)


def test_zone_outside_the_view_is_not_measurable():
    c = layout(LEFT_HALF)
    counts, measurable = stats.zone_counts(c, 0)
    assert measurable.tolist() == [[True] * 3 + [False] * 3] * 3
    overload = stats.zone_overload(c, 0)
    # The away players sit in zones behind the camera: no away overload.
    assert (overload["home_zones"], overload["away_zones"]) == (2, 0)
    assert (overload["grid"][:, 3:] == -2).all()
    assert counts[:, 3:, :].sum() == 0


def test_coverage_without_one_complete_zone_is_hidden():
    c = layout(SMALL_PATCH)
    counts, measurable = stats.zone_counts(c, 0)
    assert not measurable.any() and counts.sum() == 0
    assert stats.zone_overload(c, 0) is None


@pytest.mark.parametrize("view", [None, pd.DataFrame(columns=["frame", "polygon"])])
def test_unknown_coverage_hides_every_overload_measurement(view):
    c = layout(view)
    if view is None:
        c.meta.source_video = "camera.mp4"
    assert stats.zone_counts(c, 0) is None
    assert stats.zone_overload(c, 0) is None
    series = stats.position_series(c)
    assert series[["home_overload", "away_overload"]].isna().all().all()
    summary = stats.summary(c)
    assert summary["teams"]["home"]["mean_overload_zones"] is None
    assert summary["teams"]["home"]["overload_frames"] == 0
    json.dumps(summary, allow_nan=False)


def test_unusable_frame_has_no_overload():
    c = layout()
    c.meta.segments = [Segment(0, 0, False)]
    assert stats.zone_overload(Clip(c.meta, c.frames), 0) is None
    assert stats.zone_counts(Clip(c.meta, c.frames), 0) is None


def test_ineligible_rows_and_off_pitch_positions_count_nothing():
    c = layout(
        extras=[
            point(0, 50, 30, 99, role="unknown"),
            point(0, -50, 0, 100, observed=False),
            point(0, -50, 0, 101, role="referee"),
            point(0, -50, 0, 102, role="ball"),
            point(0, 60, 0, 103),
            point(0, 45, 0, 104, observed=False),
        ]
    )
    overload = stats.zone_overload(c, 0)
    assert (overload["home_zones"], overload["away_zones"]) == (2, 2)
    # The unobserved player at (45, 0) leaves his zone without a superiority.
    assert overload["grid"][1, 5] == -1
    assert overload["grid"][0, 5] == -1
    assert stats.zone_counts(c, 0)[0].sum() == 8


def test_series_and_summary_report_zone_overloads():
    c = layout()
    series = stats.position_series(c)
    assert {"home_overload", "away_overload"} <= set(series.columns)
    assert series.home_overload.tolist() == [2]
    assert series.away_overload.tolist() == [2]
    team = stats.summary(c)["teams"]["home"]
    assert team["mean_overload_zones"] == 2.0
    assert team["overload_frames"] == 1
    json.dumps(stats.summary(c), allow_nan=False)


def test_overload_overlay_tints_only_overloaded_zones():
    c = layout()
    r = Renderer(c)
    opts = RenderOptions(hud=False, labels=False)
    base = r.frame_image(0, opts)
    shaded = r.frame_image(0, replace(opts, overload=True))
    assert np.any(shaded != base)
    for x, role in [(-25, "home"), (25, "away")]:
        colour = np.array([int(r.colours[role][i : i + 2], 16) for i in (1, 3, 5)])
        np.testing.assert_allclose(
            pixel(r, shaded, x, 0, opts),
            0.78 * pixel(r, base, x, 0, opts) + 0.22 * colour,
            atol=3,
        )
    # No superiority in the goal-side zones or the rows without players.
    for x, y in [(45, 0), (-25, -25), (45, 25)]:
        np.testing.assert_array_equal(
            pixel(r, shaded, x, y, opts), pixel(r, base, x, y, opts)
        )


def test_overload_overlay_needs_camera_coverage():
    c = layout()
    c.meta.source_video = "camera.mp4"
    r = Renderer(c)
    opts = RenderOptions(hud=False, labels=False)
    np.testing.assert_array_equal(
        r.frame_image(0, opts), r.frame_image(0, replace(opts, overload=True))
    )


@pytest.mark.parametrize("compact", [False, True])
def test_hud_reports_visible_zone_overloads(compact, monkeypatch):
    r = Renderer(layout())
    texts = capture_text(r, monkeypatch)
    r.frame_image(0, RenderOptions(compact_hud=compact, overload=True, labels=False))
    strings = [t for t, _ in texts]
    assert any("OVERLOAD (visible now)" in t for t in strings)
    assert any(
        t == ("OVERLOAD (visible now) 2 / 2" if compact else "2 zones / 2 zones")
        for t in strings
    )
    texts.clear()
    r.frame_image(0, RenderOptions(compact_hud=compact, labels=False))
    assert not any("OVERLOAD" in t for t in texts)


@pytest.mark.parametrize("compact", [False, True])
def test_hud_overload_is_a_dash_without_coverage(compact, monkeypatch):
    c = layout()
    c.meta.source_video = "camera.mp4"
    r = Renderer(c)
    texts = capture_text(r, monkeypatch)
    r.frame_image(0, RenderOptions(compact_hud=compact, overload=True, labels=False))
    strings = [t for t, _ in texts]
    assert any("OVERLOAD (visible now)" in t for t in strings)
    assert any("—" in t for t in strings)


@pytest.mark.parametrize("command", ["view", "render"])
def test_cli_overload_option_reaches_renderer(command, tmp_path, monkeypatch):
    save_clip(layout(), tmp_path / "clip")
    called = []

    def output(c, *args, **kwargs):
        opts = args[1] if command == "render" else args[0]
        called.append(opts)
        assert Renderer(c).frame_image(
            0, replace(opts, width=320, height=180)
        ).shape == (180, 320, 3)

    monkeypatch.setattr(
        cli, "render_video" if command == "render" else "run_viewer", output
    )
    args = [command, str(tmp_path / "clip"), "--overload"]
    if command == "render":
        args += ["-o", str(tmp_path / "out.mp4")]
    assert cli.main(args) == 0
    assert called[0].overload
    plain = [command, str(tmp_path / "clip")]
    if command == "render":
        plain += ["-o", str(tmp_path / "out.mp4")]
    assert not cli._parser().parse_args(plain).overload


def test_zone_overload_frame_budget():
    c = synthetic_clip(30)
    frames = range(0, c.meta.n_frames, 5)
    stats.zone_overload(c, 0)  # warm the cached masks
    start = time.perf_counter()
    for frame in frames:
        stats.zone_overload(c, frame)
    average = (time.perf_counter() - start) / len(frames)
    assert average < 0.005, f"{average * 1000:.2f} ms/frame"


def test_zone_overload_is_documented():
    readme = (ROOT / "README.md").read_text()
    assert "--overload" in readme and "zone overload" in readme.lower()
    roadmap = (ROOT / "ROADMAP.md").read_text()
    assert "Zone overload" not in roadmap
