from pathlib import Path
import os
import tomllib

import imageio_ffmpeg
import pytest

from pitch_replay.export import render_video
from pitch_replay.renderer import RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip
from test_tracking import meta, rows


def fake_executable(folder, name, sh, cmd):
    """A fake ffmpeg: POSIX shell script on Unix, batch file on Windows."""
    if os.name == "nt":
        executable = folder / f"{name}.cmd"
        executable.write_bytes(cmd.replace("\r\n", "\n").replace("\n", "\r\n").encode())
        return executable
    executable = folder / name
    executable.write_text(sh)
    executable.chmod(0o755)
    return executable


def opts(**kwargs):
    return RenderOptions(width=320, height=180, **kwargs)


def test_writes_expected_frame_count(tmp_path):
    out = render_video(synthetic_clip(2), tmp_path / "out.mp4", opts())
    assert out.exists()
    assert imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 50


def test_window_subset(tmp_path):
    out = render_video(synthetic_clip(2), tmp_path / "out.mp4", opts(), 0.4, 1.2)
    assert imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 20


def test_odd_size_raises(tmp_path):
    with pytest.raises(ValueError, match="even"):
        render_video(
            synthetic_clip(1),
            tmp_path / "out.mp4",
            RenderOptions(width=321, height=180),
        )


def test_empty_window_raises(tmp_path):
    with pytest.raises(ValueError, match="nothing to render"):
        render_video(synthetic_clip(1), tmp_path / "out.mp4", opts(), 1, 1)


def test_empty_clip_with_frames_renders(tmp_path):
    out = render_video(Clip(meta(), rows([])), tmp_path / "out.mp4", opts())
    assert imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 10


def test_progress_called(tmp_path):
    calls = []
    render_video(
        synthetic_clip(0.2),
        tmp_path / "out.mp4",
        opts(),
        progress=lambda i, n: calls.append((i, n)),
    )
    assert calls == [(i, 5) for i in range(1, 6)]


def test_ffmpeg_failure_has_stderr_and_no_partial_file(tmp_path, monkeypatch):
    executable = fake_executable(
        tmp_path,
        "fake-ffmpeg",
        '#!/bin/sh\ncase "$1" in -L) echo "GNU Lesser General Public License"; exit 0;; -encoders) echo "libopenh264"; exit 0;; esac\necho "encoder exploded" >&2\nexit 1\n',
        '@echo off\r\n'
        'if "%~1"=="-L" (echo GNU Lesser General Public License & exit /b 0)\r\n'
        'if "%~1"=="-encoders" (echo libopenh264 & exit /b 0)\r\n'
        '>&2 echo encoder exploded\r\n'
        'exit /b 1\r\n',
    )
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(executable))
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="encoder exploded"):
        render_video(synthetic_clip(1), out, opts())
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial*"))


def test_stock_wheel_dependency_and_no_build_script():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text())
    assert "imageio-ffmpeg>=0.8.1" in config["project"]["dependencies"]
    assert "no-binary-package" not in config.get("tool", {}).get("uv", {})
    assert "allow-direct-references" not in config.get("tool", {}).get("hatch", {}).get(
        "metadata", {}
    )
    assert not (root / "scripts/build_ffmpeg.py").exists()


def test_ffmpeg_override_uses_x264_without_licence_probe(tmp_path, monkeypatch):
    # An arbitrary executable is accepted: only encoding should be attempted.
    log = tmp_path / "args"
    executable = fake_executable(
        tmp_path,
        "ffmpeg-override",
        '#!/bin/sh\nprintf "%s\\n" "$@" > "' + str(log) + '"\ncat > /dev/null\n',
        '@echo off\r\n'
        f'set "LOG={log}"\r\n'
        ':loop\r\n'
        'if "%~1"=="" goto done\r\n'
        '>>"%LOG%" echo(%~1\r\n'
        'shift\r\n'
        'goto loop\r\n'
        ':done\r\n'
        'more >nul\r\n'
        'exit /b 0\r\n',
    )
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(executable))
    before = dict(os.environ)
    render_video(synthetic_clip(0.08), tmp_path / "out.mp4", opts())
    args = log.read_text().splitlines()
    for flag, value in [
        ("-c:v", "libx264"),
        ("-crf", "16"),
        ("-preset", "medium"),
        ("-pix_fmt", "yuv420p"),
    ]:
        assert args[args.index(flag) + 1] == value
    unchanged = dict(os.environ) == before
    assert unchanged, "export modified environment"


def test_ffmpeg_resolution_does_not_set_environment(tmp_path, monkeypatch):
    import pitch_replay.export as exporter

    local = tmp_path / ".pitch-replay-cache/ffmpeg/bin/ffmpeg"
    local.parent.mkdir(parents=True)
    local.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", lambda: str(local))
    # Isolate resolution from the old licence check to expose environment mutation.
    if hasattr(exporter, "_check_ffmpeg"):
        monkeypatch.setattr(exporter, "_check_ffmpeg", lambda *a: None)
    assert exporter._ffmpeg_executable() == str(local)
    override_was_set = "IMAGEIO_FFMPEG_EXE" in os.environ
    assert not override_was_set, "resolution set override"


def test_failed_export_preserves_existing_destination(tmp_path, monkeypatch):
    out = tmp_path / "out.mp4"
    out.write_bytes(b"existing video")

    def fail(*args):
        raise RuntimeError("renderer failed")

    monkeypatch.setattr("pitch_replay.export.Renderer.frame_image", fail)
    with pytest.raises(RuntimeError, match="renderer failed"):
        render_video(synthetic_clip(0.08), out, opts())
    assert out.read_bytes() == b"existing video"
