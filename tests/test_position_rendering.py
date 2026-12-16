from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import skia
from pitch_replay import cli
from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.tracking import Clip, save_clip
from test_position_stats import layout
from test_stats import point
from test_tracking import meta, rows


def pixel(renderer, image, x, y, opts):
    px, py = map(round, renderer.pitch_to_px(x, y, opts))
    return image[py, px].astype(float)


def test_control_tint_correct_side_and_no_spill():
    c = layout(
        pd.DataFrame({"frame": [0], "polygon": [[-40, -20, 40, -20, 40, 20, -40, 20]]})
    )
    r = Renderer(c)
    opts = RenderOptions(hud=False, labels="off")
    base = r.frame_image(0, opts)
    shaded = r.frame_image(0, replace(opts, control=True))
    for x, role in [(-30, "home"), (30, "away")]:
        colour = np.array(
            [int(r.control_colours[role][i : i + 2], 16) for i in (1, 3, 5)]
        )
        expected = pixel(r, base, x, 12, opts) * 0.72 + colour * 0.28
        np.testing.assert_allclose(pixel(r, shaded, x, 12, opts), expected, atol=3)
    np.testing.assert_array_equal(
        pixel(r, base, 45, 12, opts), pixel(r, shaded, 45, 12, opts)
    )
    # With one team entirely unobserved no control/outline can be drawn.
    c = Clip(c.meta, c.frames.assign(observed=c.frames.role.eq("home")), view=c.view)
    r = Renderer(c)
    np.testing.assert_array_equal(
        r.frame_image(0, opts), r.frame_image(0, replace(opts, control=True))
    )


def test_defensive_line_pixels_and_unknown():
    c = layout()
    r = Renderer(c)
    opts = RenderOptions(hud=False, labels=False)
    base = r.frame_image(0, opts)
    line = r.frame_image(0, replace(opts, lines=True))
    x, _ = map(round, r.pitch_to_px(-20, 0, opts))
    y0 = round(r.pitch_to_px(0, -25, opts)[1])
    y1 = round(r.pitch_to_px(0, 25, opts)[1])
    assert (
        np.count_nonzero(
            np.any(line[y0:y1, x - 2 : x + 3] != base[y0:y1, x - 2 : x + 3], axis=2)
        )
        > 30
    )
    c.meta.home_attacks = None
    df = c.frames.copy()
    df.loc[df.role == "away", "x"] *= -1
    r = Renderer(Clip(c.meta, df))
    np.testing.assert_array_equal(
        r.frame_image(0, opts), r.frame_image(0, replace(opts, lines=True))
    )


def test_speed_label_pixels_legacy_bools_and_nan(monkeypatch):
    c = Clip(meta(60), rows([point(f, f * 0.32, track=99) for f in range(60)]))
    r = Renderer(c)
    opts = RenderOptions(hud=False, labels="id")
    ids = r.frame_image(25, opts)
    speeds = r.frame_image(25, replace(opts, labels="speed"))
    assert np.any(ids != speeds)
    np.testing.assert_array_equal(ids, r.frame_image(25, replace(opts, labels=True)))
    np.testing.assert_array_equal(
        r.frame_image(25, replace(opts, labels="off")),
        r.frame_image(25, replace(opts, labels=False)),
    )
    np.testing.assert_array_equal(
        r.frame_image(0, replace(opts, labels="off")),
        r.frame_image(0, replace(opts, labels="speed")),
    )
    labels = []
    original = r._text

    def record(canvas, text, x, y, size, colour="#E9F0F2", mono=False):
        labels.append((str(text), colour))
        return original(canvas, text, x, y, size, colour, mono)

    monkeypatch.setattr(r, "_text", record)
    r.frame_image(25, replace(opts, labels="speed"))
    assert ("29 km/h", "#FFCB69") in labels


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (280, 160)])
@pytest.mark.parametrize("compact", [False, True])
def test_hud_text_bounds(size, compact, monkeypatch):
    c = layout()
    c.meta.home = replace(c.meta.home, name="An extremely long team name " * 8)
    r = Renderer(c)
    width, height = size
    opts = RenderOptions(
        width=width,
        height=height,
        compact_hud=compact,
        control=True,
        lines=True,
        overload=True,
        labels="speed",
        shape=True,
        selected_track=1,
    )
    r.frame_image(0, opts)  # small sizes must also render without exceptions
    # Every submitted string must fit before clipping, including long names.
    original = r._text

    def bounded(canvas, text, x, y, size, colour="#E9F0F2", mono=False):
        font = skia.Font(r._mono if mono else r._font, size)
        assert x + font.measureText(str(text)) <= width - 1
        return original(canvas, text, x, y, size, colour, mono)

    monkeypatch.setattr(r, "_text", bounded)
    # Check actual glyph pixels in HUD against an image with HUD drawing disabled.
    blank = Renderer(c)
    monkeypatch.setattr(blank, "_draw_hud", lambda *a: None)
    monkeypatch.setattr(blank, "_draw_compact_hud", lambda *a: None)
    img = r.frame_image(0, opts)
    base = blank.frame_image(0, opts)
    changed = np.any(img != base, axis=2)
    if not compact:
        left = int(r._geometry(opts)[3])
        assert not changed[:, : left - 1].any()  # allow the divider's stroke
    assert not changed[0].any() and not changed[-1].any()


@pytest.mark.parametrize("command", ["view", "render"])
def test_cli_overlay_options_reach_renderer(command, tmp_path, monkeypatch):
    save_clip(layout(), tmp_path / "clip")
    called = []

    def output(c, *args, **kwargs):
        opts = args[1] if command == "render" else args[0]
        called.append(opts)
        # Exercise the actual consumer, not just a mock's call arguments.
        assert Renderer(c).frame_image(
            0, replace(opts, width=320, height=180)
        ).shape == (180, 320, 3)

    monkeypatch.setattr(
        cli, "render_video" if command == "render" else "run_viewer", output
    )
    args = [
        command,
        str(tmp_path / "clip"),
        "--control",
        "--lines",
        "--labels",
        "speed",
    ]
    if command == "render":
        args += ["-o", str(tmp_path / "out.mp4")]
    assert cli.main(args) == 0
    assert called[0].control and called[0].lines and called[0].labels == "speed"
    assert cli._parser().parse_args(args + ["--no-labels"]).labels == "off"


def test_stats_direction_explanation(tmp_path, capsys):
    c = layout(direction=None)
    df = c.frames.copy()
    df.loc[df.role == "away", "x"] *= -1
    save_clip(Clip(c.meta, df), tmp_path)
    assert cli.main(["stats", str(tmp_path)]) == 0
    assert "directions: unknown" in capsys.readouterr().err.lower()


def test_extract_accepts_home_direction():
    args = cli._parser().parse_args(
        [
            "extract",
            "input.mp4",
            "-o",
            "out",
            "--calibration",
            "cal.json",
            "--home-attacks",
            "left",
        ]
    )
    assert args.home_attacks == "left"


def capture_text(renderer, monkeypatch):
    texts = []
    original = renderer._text

    def record(canvas, text, x, y, size, colour="#E9F0F2", mono=False):
        texts.append((str(text), colour))
        return original(canvas, text, x, y, size, colour, mono)

    monkeypatch.setattr(renderer, "_text", record)
    return texts


def test_old_extraction_overlays_are_pixel_identical():
    c = layout()
    c.meta.source_video = "synthetic-camera.mp4"
    r = Renderer(c)
    opts = RenderOptions(hud=False, labels=False)
    np.testing.assert_array_equal(
        r.frame_image(0, opts),
        r.frame_image(0, replace(opts, control=True, lines=True)),
    )


@pytest.mark.parametrize("compact", [False, True])
def test_inferred_direction_is_visible_in_both_huds(compact, monkeypatch):
    for direction in (None, "right"):
        r = Renderer(layout(direction=direction))
        texts = capture_text(r, monkeypatch)
        r.frame_image(0, RenderOptions(lines=True, compact_hud=compact))
        assert ("direction inferred" in [t for t, _ in texts]) == (direction is None)
        line_labels = [t for t, _ in texts if t.endswith(" m") or t.endswith(" m*")]
        assert any(t.endswith(" m*") for t in line_labels) == (direction is None)


def test_control_achromatic_tints_and_pixels():
    from pitch_replay import colours

    assert callable(getattr(colours, "control_tints", None))
    for kits in (
        {"home": "#A6A8AA", "away": "#F0F3EA"},
        {"home": "#000000", "away": "#FFFFFF"},
        {"home": "#E63946", "away": "#2A6FDB"},
    ):
        c = layout()
        c.meta.home = replace(c.meta.home, colour=kits["home"])
        c.meta.away = replace(c.meta.away, colour=kits["away"])
        r = Renderer(c)
        pair = colours.control_tints(r.colours)
        for pitch in colours.PITCH_COLOURS:
            tinted = [
                colours._hex(
                    0.28 * colours._rgb(pair[role]) + 0.72 * colours._rgb(pitch)
                )
                for role in ("home", "away")
            ]
            assert colours.delta_e(*tinted) >= 20
        opts = RenderOptions(hud=False, labels=False)
        base = r.frame_image(0, opts)
        tinted = r.frame_image(0, replace(opts, control=True))
        expected = (
            0.72 * pixel(r, base, -30, 12, opts)
            + 0.28 * colours._rgb(pair["home"]) * 255
        )
        np.testing.assert_allclose(pixel(r, tinted, -30, 12, opts), expected, atol=3)


def test_speed_labels_include_units_and_distinct_colour(monkeypatch):
    import re

    c = Clip(meta(60), rows([point(f, f * 0.2, track=99) for f in range(60)]))
    r = Renderer(c)
    texts = capture_text(r, monkeypatch)
    r.frame_image(25, RenderOptions(hud=False, labels="speed"))
    assert texts and all(re.fullmatch(r"\d+ km/h", t) for t, _ in texts)
    assert all(colour == "#A9E8F5" for _, colour in texts)
    texts.clear()
    r.frame_image(25, RenderOptions(hud=False, labels="id"))
    assert all(re.fullmatch(r"\d+", t) for t, _ in texts)


def test_shape_outline_matches_keeper_excluded_shape(monkeypatch):
    from pitch_replay import stats

    m = meta(1)
    m.home_attacks = "right"
    c = Clip(
        m,
        rows(
            [
                point(0, x, y, i + 1)
                for i, (x, y) in enumerate(
                    [(-50, 0), (-47, -5), (-30, -5), (-30, 5), (-20, 5)]
                )
            ]
        ),
    )
    r = Renderer(c)
    seen = []
    original = r.pitch_to_px

    def record(x, y, opts):
        seen.append((x, y))
        return original(x, y, opts)

    monkeypatch.setattr(r, "pitch_to_px", record)
    opts = RenderOptions(hud=False, labels=False)
    r.frame_image(0, opts)
    baseline = len(seen)
    seen.clear()
    r.frame_image(0, replace(opts, shape=True))
    # Shape vertices are the extra coordinate conversions before object dots.
    vertices = seen[2 : len(seen) - baseline + 2]
    assert (
        np.ptp(np.asarray(vertices)[:, 0]) == stats.team_shape(c, 0, "home")["length_m"]
    )
    c = Clip(m, c.frames[c.frames.track_id <= 4])
    r = Renderer(c)
    np.testing.assert_array_equal(
        r.frame_image(0, opts), r.frame_image(0, replace(opts, shape=True))
    )


def test_hud_divider_is_visible():
    r = Renderer(layout())
    opts = RenderOptions()
    image = r.frame_image(0, opts)
    left = round(r._geometry(opts)[3])
    assert np.any(image[100:900, left - 1 : left + 1] != [12, 21, 28])


@pytest.mark.parametrize("compact", [False, True])
def test_hud_wording_explains_current_visible_space(compact, monkeypatch):
    r = Renderer(layout())
    texts = capture_text(r, monkeypatch)
    r.frame_image(
        0,
        RenderOptions(
            control=True, labels="speed", compact_hud=compact, selected_track=1
        ),
    )
    strings = [t for t, _ in texts]
    assert any("SPACE (visible now)" in t for t in strings)
    assert "while on screen" not in strings
    assert any("labels: speed (km/h)" in t for t in strings)


def test_speed_styles_use_shared_sprint_threshold(monkeypatch):
    from pitch_replay import stats

    monkeypatch.setattr(stats, "SPRINT_THRESHOLD_MPS", 4.0, raising=False)
    c = Clip(meta(60), rows([point(f, f * 0.2, track=99) for f in range(60)]))
    r = Renderer(c)
    texts = capture_text(r, monkeypatch)
    r.frame_image(25, RenderOptions(hud=False, labels="speed"))
    assert texts[0][1] == "#FFCB69"
    assert len(stats.sprints(c)) == 1


def test_asymmetric_control_y_orientation_and_mask():
    data = [
        point(0, x, y, i + 1 + j * 10, role)
        for j, (role, y) in enumerate([("home", -20), ("away", 20)])
        for i, x in enumerate([-15, 0, 15])
    ]
    c = Clip(
        meta(1),
        rows(data),
        view=pd.DataFrame(
            {"frame": [0], "polygon": [[-40, -30, 40, -30, 40, 10, -40, 10]]}
        ),
    )
    r = Renderer(c)
    opts = RenderOptions(hud=False, labels=False)
    base = r.frame_image(0, opts)
    shaded = r.frame_image(0, replace(opts, control=True))
    colour = np.array(
        [int(r.control_colours["home"][i : i + 2], 16) for i in (1, 3, 5)]
    )
    np.testing.assert_allclose(
        pixel(r, shaded, 25, -15, opts),
        0.72 * pixel(r, base, 25, -15, opts) + 0.28 * colour,
        atol=3,
    )
    np.testing.assert_array_equal(
        pixel(r, shaded, 25, 20, opts), pixel(r, base, 25, 20, opts)
    )


@pytest.mark.parametrize("compact", [False, True])
def test_control_legend_swatches_are_not_clipped(compact):
    r = Renderer(layout())
    opts = RenderOptions(compact_hud=compact, control=True, labels=False)
    image = r.frame_image(0, opts)
    x = opts.width * 0.3 if compact else opts.width * 0.74 + 35
    y = opts.height - 65 + 53 if compact else 86 + 632
    for i, role in enumerate(("home", "away")):
        expected = [int(r.control_colours[role][j : j + 2], 16) for j in (1, 3, 5)]
        np.testing.assert_array_equal(
            image[round(y - 2), round(x + i * 130 + 4)], expected
        )
