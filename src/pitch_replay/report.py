"""Self-contained HTML report: embedded video, a snapshot frame and stats tables."""

import functools
import html
import json
import os
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import skia

from .renderer import Renderer, RenderOptions
from .stats import summary

DEFAULT_REPORT_OPTS = RenderOptions(
    width=1600,
    height=900,
    labels="speed",
    trails=True,
    shape=True,
    control=True,
    lines=True,
    overload=True,
)


def _rel(target: Path, base: Path) -> str:
    """Href from the report to an asset; a file URI when drives differ."""
    try:
        return Path(os.path.relpath(target, base)).as_posix()
    except ValueError:
        return target.resolve().as_uri()


def _snapshot(clip, frame: int, opts: RenderOptions, path: Path) -> Path:
    rgb = Renderer(clip).frame_image(frame, opts)
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    image = skia.Image.fromarray(
        rgba, colorType=skia.ColorType.kRGBA_8888_ColorType
    )
    path.write_bytes(bytes(image.encodeToData(skia.EncodedImageFormat.kPNG, 100)))
    return path


def _frame_index(clip, frame_time: float | None) -> int:
    if frame_time is not None:
        index = int(round(frame_time * clip.meta.fps))
    else:
        index = clip.meta.n_frames // 2
    return max(0, min(index, max(0, clip.meta.n_frames - 1)))


def _pct(value) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def _m(value) -> str:
    return "-" if value is None else f"{value:.1f}"


def _mps(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def _card(title: str, body: str, note: str) -> str:
    return (
        f'<div class="card"><div class="lbl">{title}</div>'
        f'<div class="big">{body}</div><div class="delta">{note}</div></div>'
    )


def _bar(share: float, colour: str) -> str:
    return f'<i style="width:{100 * share:.1f}%;background:{colour}"></i>'


def _team_table(home: dict, away: dict) -> str:
    rows = ""
    for role, team in (("home", home), ("away", away)):
        rows += (
            f'<tr><td><span class="dot {role}"></span></td><td>{role.title()}</td>'
            f"<td>{_m(team['mean_width_m'])}</td><td>{_m(team['mean_length_m'])}</td>"
            f"<td>{team['mean_area_m2']:.0f}</td>"
            f"<td>{_m(team['mean_line_height_m'])}</td>"
            f"<td>{_pct(team['mean_space_share'])}</td>"
            f"<td>{_m(team['mean_overload_zones'])}</td></tr>\n"
        )
    return (
        "<table>\n<tr><th></th><th>Team</th><th>Width (m)</th><th>Length (m)</th>"
        "<th>Area (m&sup2;)</th><th>Line height (m)</th><th>Space</th>"
        f"<th>Overload zones</th></tr>\n{rows}</table>"
    )


def _track_table(tracks: dict) -> str:
    rows = ""
    for track, t in sorted(tracks.items(), key=lambda kv: int(kv[0])):
        rows += (
            f"<tr><td>{track}</td>"
            f'<td><span class="dot {t["role"]}"></span>{t["role"]}</td>'
            f"<td>{_m(t['distance_m'])}</td><td>{_mps(t['top_speed_mps'])}</td>"
            f"<td>{_mps(t['top_speed_smoothed_mps'])}</td>"
            f"<td>{_mps(t['mean_speed_mps'])}</td><td>{t['sprints']}</td>"
            f"<td>{t['observed_frames']}</td></tr>\n"
        )
    return (
        "<table>\n<tr><th>Track</th><th>Team</th><th>Distance (m)</th>"
        "<th>Top (m/s)</th><th>Top smoothed</th><th>Mean (m/s)</th><th>Sprints</th>"
        f"<th>Frames</th></tr>\n{rows}</table>"
    )


def _html(clip, data: dict, video_href: str | None, frame_href: str) -> str:
    home, away = data["teams"]["home"], data["teams"]["away"]
    share = data["possession_share"]
    passes = data["pass_count"]
    tracks = data["tracks"]
    fastest = max(
        tracks.items(),
        key=lambda kv: kv[1]["top_speed_smoothed_mps"] or 0.0,
        default=None,
    )
    fastest_note = "no tracks"
    if fastest is not None:
        track, t = fastest
        fastest_note = (
            f'<span class="dot {t["role"]}"></span>#{track} '
            f"{_mps(t['top_speed_smoothed_mps'])} m/s &middot; {_m(t['distance_m'])} m covered"
        )
    duration = clip.meta.n_frames / clip.meta.fps if clip.meta.fps else 0.0
    source = html.escape(str(clip.meta.source or "tracking clip"))
    video_block = (
        f'<video controls autoplay loop muted src="{video_href}"></video>'
        if video_href
        else '<div class="card">No <code>--video</code> given; re-run with the '
        "rendered MP4 to embed the replay.</div>"
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>pitch-replay report</title>
<style>
 :root {{ --home:#E63946; --away:#2A6FDB; --bg:#0d1117; --panel:#161b22; --fg:#e6edf3; --mut:#8b949e; }}
 body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,Segoe UI,sans-serif; margin:0; padding:32px; }}
 h1 {{ font-weight:600; letter-spacing:.5px; margin:0 0 4px; }}
 h2 {{ font-size:13px; letter-spacing:1.5px; text-transform:uppercase; color:var(--mut); margin:32px 0 12px; }}
 .sub {{ color:var(--mut); margin-bottom:24px; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:16px; }}
 .card {{ background:var(--panel); border:1px solid #21262d; border-radius:10px; padding:16px 18px; }}
 .big {{ font-size:32px; font-weight:600; }}
 .lbl {{ color:var(--mut); font-size:12px; text-transform:uppercase; letter-spacing:1px; }}
 .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }}
 .dot.home {{ background:var(--home); }} .dot.away {{ background:var(--away); }}
 .bar {{ height:10px; border-radius:5px; overflow:hidden; display:flex; background:#21262d; }}
 .bar i {{ display:block; height:100%; }}
 table {{ border-collapse:collapse; width:100%; font-size:14px; }}
 th,td {{ padding:7px 10px; text-align:right; border-bottom:1px solid #21262d; }}
 th:first-child,td:first-child,th:nth-child(2),td:nth-child(2) {{ text-align:left; }}
 th {{ color:var(--mut); font-weight:500; font-size:12px; text-transform:uppercase; letter-spacing:.5px; }}
 tr:hover td {{ background:#1c2128; }}
 video,img {{ width:100%; border-radius:10px; border:1px solid #21262d; background:#000; }}
 .delta {{ color:var(--mut); font-size:13px; margin-top:6px; }}
 details {{ background:var(--panel); border:1px solid #21262d; border-radius:10px; padding:14px 18px; }}
 pre {{ overflow:auto; font-size:12px; color:var(--mut); }}
 summary {{ cursor:pointer; color:var(--mut); text-transform:uppercase; letter-spacing:1px; font-size:12px; }}
</style></head><body>
<h1>pitch-replay &mdash; report</h1>
<div class="sub">{source} &middot; {clip.meta.n_frames} frames @ {clip.meta.fps:g} fps ({duration:.1f} s)</div>

<h2>Replay</h2>
{video_block}

<h2>Snapshot</h2>
<img src="{frame_href}" alt="rendered frame">

<h2>Headline numbers</h2>
<div class="grid">
 {_card("Possession", f"{_pct(share['home'])} / {_pct(share['away'])}",
        f'<div class="bar">{_bar(share["home"], "var(--home)")}{_bar(share["away"], "var(--away)")}</div>'
        f'passes {passes["home"]} / {passes["away"]}')}
 {_card("Space share", f"{_pct(home['mean_space_share'])} / {_pct(away['mean_space_share'])}",
        f'<div class="bar">{_bar(home["mean_space_share"], "var(--home)")}{_bar(away["mean_space_share"], "var(--away)")}</div>'
        "average territorial control")}
 {_card("Overload zones (mean)",
        f"{_m(home['mean_overload_zones'])} / {_m(away['mean_overload_zones'])}",
        "of 5 zones &middot; measured on "
        f"{home['overload_frames']} / {away['overload_frames']} frames")}
 {_card("Fastest track", fastest_note, "smoothed peak speed")}
</div>

<h2>Team comparison</h2>
{_team_table(home, away)}

<h2>Per-track metrics</h2>
{_track_table(tracks)}

<h2>Raw stats</h2>
<details><summary>summary(clip) as JSON</summary>
<pre>{html.escape(json.dumps(data, indent=2, allow_nan=False))}</pre>
</details>
</body></html>
"""


def write_report(
    clip,
    html_path: Path,
    *,
    video: Path | None = None,
    frame_time: float | None = None,
    opts: RenderOptions | None = None,
) -> Path:
    """Write `html_path` plus a sibling PNG snapshot; return the HTML path."""
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    if video is not None:
        video = Path(video)
        if not video.is_file():
            raise OSError(f"Unreadable video: {video}")
    frame_path = html_path.with_name(f"{html_path.stem}-frame.png")
    _snapshot(
        clip,
        _frame_index(clip, frame_time),
        opts or DEFAULT_REPORT_OPTS,
        frame_path,
    )
    video_href = _rel(video, html_path.parent) if video else None
    html_path.write_text(
        _html(
            clip,
            summary(clip),
            video_href,
            _rel(frame_path, html_path.parent),
        ),
        encoding="utf-8",
    )
    return html_path


def make_server(
    html_path: Path, port: int = 8000, host: str = "127.0.0.1"
) -> ThreadingHTTPServer:
    """Serve the report's folder; fall back to a free port when `port` is taken."""
    handler = functools.partial(
        SimpleHTTPRequestHandler, directory=str(Path(html_path).parent)
    )
    try:
        return ThreadingHTTPServer((host, port), handler)
    except OSError:
        return ThreadingHTTPServer((host, 0), handler)


def report_url(httpd: ThreadingHTTPServer, html_path: Path) -> str:
    host, port = httpd.server_address[:2]
    return f"http://{host}:{port}/{Path(html_path).name}"


def serve_report(html_path: Path, port: int = 8000) -> str:
    """Open the report in a browser over HTTP and block until interrupted."""
    httpd = make_server(html_path, port)
    url = report_url(httpd, html_path)
    print(url, flush=True)
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return url
