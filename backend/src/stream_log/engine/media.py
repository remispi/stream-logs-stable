"""What the analysis needs from the source video: probe info and a small proxy copy."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from stream_log.engine.audio import ffmpeg_exe

PROXY_HEIGHT = 540
PROXY_MAX_FPS = 30


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    width: int | None
    height: int | None
    fps: float | None
    video_codec: str | None
    audio_tracks: int

    def to_dict(self) -> dict:
        return asdict(self)


def _fraction(text: str | None) -> float | None:
    if not text or text in ("0/0", "N/A"):
        return None
    num, _, den = text.partition("/")
    try:
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None


def probe(path: Path) -> MediaInfo:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise FileNotFoundError("ffprobe not found on PATH")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
         str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video = next(
        (s for s in streams
         if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    audio_tracks = sum(s.get("codec_type") == "audio" for s in streams)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    return MediaInfo(
        duration=duration,
        width=video.get("width") if video else None,
        height=video.get("height") if video else None,
        fps=_fraction(video.get("avg_frame_rate")) if video else None,
        video_codec=video.get("codec_name") if video else None,
        audio_tracks=audio_tracks,
    )


def _run_ffmpeg(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def make_proxy(source: Path, dest: Path, info: MediaInfo, *, audio_track: int = 0) -> str:
    """540p H.264 proxy with a keyframe every second, read by the visual stage and the game
    detector.

    Uses NVENC when it works and falls back to libx264. Returns the encoder used.
    """
    fps = min(info.fps or PROXY_MAX_FPS, PROXY_MAX_FPS)
    gop = max(1, round(fps))
    tmp = dest.with_suffix(".part.mp4")
    common_in = ["-i", str(source), "-map", "0:v:0", "-map", f"0:a:{audio_track}?"]
    video_filter = ["-vf", f"scale=-2:{PROXY_HEIGHT},fps={fps:g}", "-pix_fmt", "yuv420p"]
    audio = ["-c:a", "aac", "-b:a", "96k", "-ac", "2"]
    tail = ["-movflags", "+faststart", str(tmp)]
    encoders = {
        "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "28",
                       "-b:v", "0", "-g", str(gop)],
        "libx264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-g", str(gop)],
    }
    errors = []
    for name, codec in encoders.items():
        result = _run_ffmpeg([*common_in, *video_filter, *codec, *audio, *tail])
        if result.returncode == 0:
            tmp.replace(dest)
            return name
        errors.append(f"{name}: {result.stderr.strip()[-300:]}")
    tmp.unlink(missing_ok=True)
    raise RuntimeError("proxy encode failed: " + " | ".join(errors))
