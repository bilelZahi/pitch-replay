import struct

from pitch_replay.cli import main
from pitch_replay.report import write_report
from pitch_replay.renderer import RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import save_clip


def png_size(path):
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", header[16:24])


def test_report_writes_html_and_snapshot(tmp_path):
    out = write_report(synthetic_clip(0.2), tmp_path / "report.html")
    html = out.read_text(encoding="utf-8")
    assert "pitch-replay" in html
    assert "Per-track metrics" in html
    assert "Team comparison" in html
    assert "possession_share" in html
    assert png_size(tmp_path / "report-frame.png") == (1600, 900)


def test_report_embeds_video_relative_to_html(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    video = media / "demo.mp4"
    video.write_bytes(b"fake")
    out = write_report(synthetic_clip(0.2), tmp_path / "out" / "report.html", video=video)
    assert 'src="../media/demo.mp4"' in out.read_text(encoding="utf-8")


def test_report_honours_frame_time_and_size(tmp_path):
    out = write_report(
        synthetic_clip(1),
        tmp_path / "report.html",
        frame_time=0.5,
        opts=RenderOptions(width=320, height=180),
    )
    assert out.exists()
    assert png_size(tmp_path / "report-frame.png") == (320, 180)


def test_report_missing_video_returns_2(tmp_path, capsys):
    save_clip(synthetic_clip(0.2), tmp_path / "clip")
    code = main(
        ["report", str(tmp_path / "clip"), "--video", str(tmp_path / "missing.mp4")]
    )
    assert code == 2
    assert "Unreadable video" in capsys.readouterr().err


def test_report_cli_writes_default_output(tmp_path):
    save_clip(synthetic_clip(0.2), tmp_path / "clip")
    assert main(["report", str(tmp_path / "clip"), "--size", "320x180"]) == 0
    assert (tmp_path / "clip" / "report.html").is_file()
    assert png_size(tmp_path / "clip" / "report-frame.png") == (320, 180)


def test_make_server_serves_the_report(tmp_path):
    import threading
    import urllib.request

    from pitch_replay.report import make_server, report_url

    out = write_report(synthetic_clip(0.2), tmp_path / "report.html")
    httpd = make_server(out, 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(report_url(httpd, out), timeout=5) as response:
            assert response.status == 200
            assert "pitch-replay" in response.read().decode("utf-8")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_report_serve_flag_starts_server(tmp_path, monkeypatch):
    from unittest.mock import Mock

    served = Mock()
    monkeypatch.setattr("pitch_replay.report.serve_report", served)
    save_clip(synthetic_clip(0.2), tmp_path / "clip")
    assert (
        main(["report", str(tmp_path / "clip"), "--serve", "--port", "9123"]) == 0
    )
    served.assert_called_once()
    assert served.call_args.args[1] == 9123
    assert (tmp_path / "clip" / "report.html").is_file()
