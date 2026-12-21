"""Video ingest: sniff → ffprobe → validate → repair strategies → H.264 CFR MP4 normalisation.

All external commands use argument lists (never a shell). The original file is never modified.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

from crossmatch.config import get_settings

ALLOWED_EXTS = {
    ".mp4", ".m4v", ".avi", ".mov", ".mkv", ".wmv", ".asf", ".flv", ".mpeg", ".mpg", ".mpe", ".vob",
    ".ts", ".mts", ".m2ts", ".dav", ".h264", ".264", ".h265", ".265", ".hevc", ".3gp", ".webm", ".mxf",
}


# --------------------------------------------------------------------------- sniffing

@dataclass
class Sniff:
    kind: str  # mp4 | avi | mkv | asf | flv | mpeg_ps | mpeg_ts | dhav | hik_imkh | raw_h264 | raw_hevc | exe | non_video | unknown
    brand: Optional[str] = None  # dahua | hikvision | cpplus | None
    detail: str = ""


def sniff(path: Path, original_name: str = "") -> Sniff:
    with open(path, "rb") as f:
        head = f.read(4096)
    ext = os.path.splitext(original_name or path.name)[1].lower()
    name_l = (original_name or path.name).lower()
    brand: Optional[str] = None
    if "cpplus" in name_l or "cp_plus" in name_l or "cp-plus" in name_l:
        brand = "cpplus"
    if b"HIKVISION" in head.upper() or head[:4] == b"IMKH":
        brand = "hikvision"
    if head[:4] == b"DHAV" or b"DHAV" in head[:1024]:
        return Sniff("dhav", brand or "dahua", "Dahua DHAV container")
    if head[:4] == b"IMKH":
        return Sniff("hik_imkh", "hikvision", "Hikvision IMKH header")
    if head[:2] == b"MZ":
        return Sniff("exe", brand, "Windows executable (export player bundle?)")
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return Sniff("mp4", brand, head[8:12].decode("latin-1"))
    if len(head) >= 8 and head[4:8] in (b"moov", b"mdat", b"wide", b"free", b"skip"):
        return Sniff("mp4", brand, "QuickTime atom")
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return Sniff("avi", brand)
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return Sniff("mkv", brand)
    if head[:16] == bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c"):
        return Sniff("asf", brand)
    if head[:3] == b"FLV":
        return Sniff("flv", brand)
    if head[:4] == b"\x00\x00\x01\xba":
        return Sniff("mpeg_ps", brand)
    if len(head) > 377 and head[0] == 0x47 and head[188] == 0x47 and head[376] == 0x47:
        return Sniff("mpeg_ts", brand)
    if head[:4] == b"\x00\x00\x00\x01" or head[:3] == b"\x00\x00\x01":
        nal = head[4] if head[:4] == b"\x00\x00\x00\x01" else head[3]
        if ext in (".h265", ".265", ".hevc") or (nal >> 1) & 0x3F in (32, 33, 34):
            return Sniff("raw_hevc", brand, "Annex-B HEVC")
        return Sniff("raw_h264", brand, "Annex-B H.264")
    # non-video signatures
    non_video = {
        b"%PDF": "PDF document", b"PK\x03\x04": "ZIP archive", b"\x89PNG": "PNG image",
        b"\xff\xd8\xff": "JPEG image", b"GIF8": "GIF image", b"Rar!": "RAR archive", b"7z\xbc\xaf": "7z archive",
    }
    for sig, desc in non_video.items():
        if head.startswith(sig):
            return Sniff("non_video", brand, desc)
    return Sniff("unknown", brand, f"extension {ext or 'none'}")


# --------------------------------------------------------------------------- probing

class FFError(RuntimeError):
    pass


def _run(args: list[str], timeout: Optional[float] = None) -> subprocess.CompletedProcess[str]:
    assert isinstance(args, list) and all(isinstance(a, str) for a in args)
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout or get_settings().get("ingest.timeout_s", 1800),
                          check=False, errors="replace")


@dataclass
class ProbeInfo:
    ok: bool
    container: Optional[str] = None
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    avg_fps: Optional[float] = None
    duration_s: Optional[float] = None
    nb_frames: Optional[int] = None
    pix_fmt: Optional[str] = None
    creation_time: Optional[str] = None
    is_cfr: bool = False
    error: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def _fps(s: Optional[str]) -> Optional[float]:
    if not s or s in ("0/0", "N/A"):
        return None
    try:
        v = float(Fraction(s))
        return v if 0 < v < 1000 else None
    except (ValueError, ZeroDivisionError):
        return None


def _float(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if f == f else None  # NaN check
    except (TypeError, ValueError):
        return None


def parse_probe(data: dict[str, Any]) -> ProbeInfo:
    """Pure function over ffprobe JSON."""
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    v = next((s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    info = ProbeInfo(ok=v is not None, raw=data)
    info.container = fmt.get("format_name")
    if a:
        info.audio_codec = a.get("codec_name")
    if not v:
        info.error = "No video stream found"
        return info
    info.video_codec = v.get("codec_name")
    info.width = v.get("width")
    info.height = v.get("height")
    info.pix_fmt = v.get("pix_fmt")
    r = _fps(v.get("r_frame_rate"))
    avg = _fps(v.get("avg_frame_rate"))
    info.fps = avg or r
    info.avg_fps = avg
    info.is_cfr = bool(r and avg and abs(r - avg) / max(r, avg) < 0.01)
    info.duration_s = _float(v.get("duration")) or _float(fmt.get("duration"))
    nb = v.get("nb_frames") or v.get("nb_read_packets")
    info.nb_frames = int(nb) if nb and str(nb).isdigit() else None
    tags = {**(fmt.get("tags") or {}), **(v.get("tags") or {})}
    info.creation_time = tags.get("creation_time")
    if not info.width or not info.height:
        info.ok = False
        info.error = "Video stream has no resolution (undecodable header)"
    return info


def probe(path: Path, input_format: Optional[str] = None, extra_in: Optional[list[str]] = None,
          count_packets: bool = False) -> ProbeInfo:
    s = get_settings()
    args = [s.get("ingest.ffprobe", "ffprobe"), "-v", "error", "-hide_banner"]
    if input_format:
        args += ["-f", input_format]
    args += extra_in or []
    if count_packets:
        args += ["-count_packets"]
    args += ["-show_format", "-show_streams", "-of", "json", str(path)]
    try:
        p = _run(args, timeout=300)
    except subprocess.TimeoutExpired:
        return ProbeInfo(ok=False, error="ffprobe timed out")
    if p.returncode != 0 or not p.stdout.strip():
        return ProbeInfo(ok=False, error=(p.stderr or "ffprobe failed").strip()[-500:])
    try:
        data = json.loads(p.stdout)
    except json.JSONDecodeError:
        return ProbeInfo(ok=False, error="ffprobe returned invalid JSON")
    info = parse_probe(data)
    if p.stderr.strip() and not info.error:
        info.error = p.stderr.strip()[-300:]
    return info


def decode_check(path: Path, frames: int = 5, input_format: Optional[str] = None,
                 extra_in: Optional[list[str]] = None, seek_s: Optional[float] = None) -> tuple[bool, str]:
    """Decode a few frames; return (ok, stderr tail). Ok means at least one frame decoded."""
    s = get_settings()
    args = [s.get("ingest.ffmpeg", "ffmpeg"), "-v", "error", "-hide_banner", "-nostdin"]
    if seek_s is not None and seek_s > 0:
        args += ["-ss", f"{seek_s:.3f}"]
    if input_format:
        args += ["-f", input_format]
    args += extra_in or []
    args += ["-i", str(path), "-map", "0:v:0", "-frames:v", str(frames), "-f", "framemd5", "-"]
    try:
        p = _run(args, timeout=300)
    except subprocess.TimeoutExpired:
        return False, "decode timed out"
    n = sum(1 for line in p.stdout.splitlines() if line and not line.startswith("#"))
    return n > 0, f"decoded {n} frame(s)" + (f"; {p.stderr.strip()[-300:]}" if p.stderr.strip() else "")


def packet_timing_is_cfr(path: Path, max_packets: int = 2000, tol: float = 0.1) -> tuple[bool, str]:
    """Check presentation-time spacing of video packets (sorted) over the whole file or first N packets."""
    s = get_settings()
    args = [s.get("ingest.ffprobe", "ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
            "packet=pts_time", "-of", "csv=p=0", str(path)]
    p = _run(args, timeout=300)
    ts = sorted(float(x) for x in p.stdout.split() if x.strip() not in ("", "N/A"))[:max_packets]
    if len(ts) < 3:
        return False, "too few timestamps"
    d = [b - a for a, b in zip(ts, ts[1:])]
    med = sorted(d)[len(d) // 2]
    if med <= 0:
        return False, "non-increasing timestamps"
    bad = sum(1 for x in d if abs(x - med) > tol * med)
    return bad <= max(1, len(d) // 100), f"{bad}/{len(d)} irregular frame intervals"


# --------------------------------------------------------------------------- repair strategies

@dataclass
class Strategy:
    name: str
    description: str
    input_format: Optional[str] = None
    input_args: list[str] = field(default_factory=list)
    copy: bool = False


def plan_strategies(sn: Sniff, info: ProbeInfo, user_fps: Optional[float] = None) -> list[Strategy]:
    """Ordered repair strategies. Pure."""
    default_fps = float(get_settings().get("ingest.default_raw_stream_fps", 25))
    fps = user_fps or (info.fps if info.ok and info.fps else None) or default_fps
    out: list[Strategy] = []
    if info.ok and info.video_codec == "h264" and info.is_cfr and info.pix_fmt in ("yuv420p", "yuvj420p", None):
        out.append(Strategy("remux", "Plain remux of the H.264 stream into MP4 (no re-encode)", copy=True))
    out.append(Strategy("ignore_errors", "Transcode with -err_detect ignore_err (tolerate corrupt packets)",
                        input_args=["-err_detect", "ignore_err"]))
    out.append(Strategy("drop_audio", "Ignore audio at demux (-an); fixes Hikvision pcm_mulaw/broken audio",
                        input_args=["-an", "-sn", "-dn", "-err_detect", "ignore_err"]))
    forced: list[tuple[str, str]] = []
    if sn.kind == "dhav":
        forced.append(("dhav", "Force FFmpeg's Dahua DHAV demuxer"))
    if sn.kind == "hik_imkh":
        forced.append(("mpeg", "Force MPEG-PS demuxer (Hikvision IMKH payload is usually PS)"))
    if sn.kind in ("raw_h264", "hik_imkh", "dhav", "unknown"):
        forced.append(("h264", f"Force raw H.264 demuxer at {fps:g} fps"))
    if sn.kind in ("raw_hevc", "hik_imkh", "dhav", "unknown"):
        forced.append(("hevc", f"Force raw HEVC demuxer at {fps:g} fps"))
    for fmt, desc in forced:
        args = ["-r", f"{fps:g}"] if fmt in ("h264", "hevc") else []
        out.append(Strategy(f"force_{fmt}", desc, input_format=fmt,
                            input_args=["-fflags", "+genpts"] + args + ["-an", "-err_detect", "ignore_err"]))
    out.append(Strategy("reencode", "Full re-encode with regenerated timestamps, corrupt frames discarded",
                        input_args=["-fflags", "+genpts+igndts+discardcorrupt", "-err_detect", "ignore_err", "-an"]))
    return out


def hw_encoder() -> Optional[str]:
    """ingest.video_encoder: "auto" = Apple VideoToolbox H.264 when this ffmpeg has it (many times faster, little CPU),
    "libx264" = software. Normalised copies are for analysis/playback; the original file is never modified."""
    import functools

    @functools.lru_cache
    def _probe(ff: str) -> bool:
        try:
            return "h264_videotoolbox" in subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            return False

    s = get_settings()
    want = str(s.get("ingest.video_encoder", "auto"))
    if want == "libx264":
        return None
    if want in ("auto", "h264_videotoolbox") and _probe(str(s.get("ingest.ffmpeg", "ffmpeg"))):
        return "h264_videotoolbox"
    return None


def build_ffmpeg_cmd(src: Path, dst: Path, st: Strategy, target_fps: float, encoder: Optional[str] = None,
                     size: Optional[tuple[int, int]] = None) -> list[str]:
    s = get_settings()
    args = [s.get("ingest.ffmpeg", "ffmpeg"), "-v", "error", "-hide_banner", "-nostdin", "-y"]
    if st.input_format:
        args += ["-f", st.input_format]
    args += st.input_args
    if encoder == "h264_videotoolbox" and not st.copy and not st.input_format:
        args += ["-hwaccel", "videotoolbox"]  # hardware H.264/H.265 decode; falls back to software per frame if unsupported
    args += ["-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1"]
    if st.copy:
        args += ["-c:v", "copy"]
    else:
        if encoder == "h264_videotoolbox":
            w, h = size or (1280, 720)
            kbps = int(max(1500, min(12000, w * h * target_fps * 0.16 / 1000)))  # ≈ 3.7 Mbit/s for 720p25
            enc = ["-c:v", "h264_videotoolbox", "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.5)}k", "-bufsize", f"{kbps * 2}k", "-allow_sw", "1"]
        else:
            enc = ["-c:v", "libx264", "-preset", str(s.get("ingest.x264_preset", "veryfast")), "-crf", str(s.get("ingest.x264_crf", 18))]
        args += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", *enc, "-fps_mode", "cfr", "-r", f"{target_fps:.6g}"]
    args += ["-movflags", "+faststart", str(dst)]
    return args


# --------------------------------------------------------------------------- unsupported messages

EXPORT_HELP = {
    "dahua": ("This looks like a Dahua DAV export. Re-export as MP4/AVI from the recorder menu "
              "(Backup → file type MP4) or convert with Dahua SmartPSS / Smart Player (File → Convert), then upload again."),
    "hikvision": ("This looks like a Hikvision export. Re-export as MP4 from the NVR (Playback → Video Clip → MP4) "
                  "or open it in iVMS-4200 / the VSPlayer bundled with the export and use 'Convert'/'Clip' to save MP4, then upload again."),
    "cpplus": ("This looks like a CP Plus DVR/NVR export. CP Plus recorders are Dahua-based: re-export as MP4/AVI from the recorder "
               "or convert using CP Plus KVMS / Smart Player, then upload again."),
    "exe": ("This is a Windows program (an 'export player' bundle), not a video. Open the bundle on a Windows PC, "
            "play the clip in the bundled player and use its 'Export/Convert to AVI/MP4' option, or copy the video "
            "file that sits next to the player (often .dav/.264/.mp4) and upload that instead."),
    "non_video": "This file is not a video ({detail}). Upload the CCTV clip itself.",
    "generic": ("The file could not be decoded by FFmpeg after all repair strategies. Re-export the clip from the DVR/NVR "
                "as MP4 (H.264) or AVI, or use the manufacturer's player to convert it, then upload again. "
                "If this is a raw .h264/.265 stream, enter the recorder frame rate and retry."),
}


def unsupported_message(sn: Sniff) -> str:
    if sn.kind == "exe":
        return EXPORT_HELP["exe"]
    if sn.kind == "non_video":
        return EXPORT_HELP["non_video"].format(detail=sn.detail)
    if sn.brand in EXPORT_HELP:
        return EXPORT_HELP[sn.brand]
    if sn.kind == "dhav":
        return EXPORT_HELP["dahua"]
    if sn.kind == "hik_imkh":
        return EXPORT_HELP["hikvision"]
    return EXPORT_HELP["generic"]


# --------------------------------------------------------------------------- main entry

@dataclass
class IngestResult:
    status: str  # ready | unsupported
    sniff: dict[str, Any]
    probe: dict[str, Any]
    repair_steps: list[dict[str, Any]]
    normalized: Optional[str] = None
    out_probe: Optional[dict[str, Any]] = None
    message: str = ""
    creation_time: Optional[str] = None


def _probe_summary(p: ProbeInfo) -> dict[str, Any]:
    d = asdict(p)
    d.pop("raw", None)
    return d


def normalize(src: Path, dst: Path, original_name: str, user_fps: Optional[float] = None,
              progress: Optional[Any] = None) -> IngestResult:
    sn = sniff(src, original_name)
    steps: list[dict[str, Any]] = [{"step": "sniff", "ok": sn.kind not in ("exe", "non_video"), "detail": f"{sn.kind} {sn.detail}".strip()}]
    if sn.kind in ("exe", "non_video"):
        return IngestResult("unsupported", asdict(sn), {}, steps, message=unsupported_message(sn))

    info = probe(src)
    if not info.ok and sn.kind in ("raw_h264", "raw_hevc"):
        info = probe(src, input_format="h264" if sn.kind == "raw_h264" else "hevc")
    steps.append({"step": "probe", "ok": info.ok, "detail": info.error or
                  f"{info.container} {info.video_codec} {info.width}x{info.height} @ {info.fps and round(info.fps, 3)} fps, "
                  f"{info.duration_s and round(info.duration_s, 2)} s, {'CFR' if info.is_cfr else 'VFR/unknown'}"})

    target_fps = user_fps or (info.fps if info.ok and info.fps else None) or float(get_settings().get("ingest.default_raw_stream_fps", 25))
    target_fps = round(target_fps, 3)
    dst.parent.mkdir(parents=True, exist_ok=True)
    strategies = plan_strategies(sn, info, user_fps)
    for i, st in enumerate(strategies):
        if progress:
            progress(i / len(strategies), f"Trying {st.name}")
        tmp = dst.with_suffix(".part.mp4")
        tmp.unlink(missing_ok=True)
        hw = None if st.copy else hw_encoder()
        cmd = build_ffmpeg_cmd(src, tmp, st, target_fps, hw, (info.width or 0, info.height or 0) if info.ok and info.width else None)
        try:
            p = _run(cmd)
            rc, err = p.returncode, (p.stderr or "").strip()
            if rc != 0 and hw:  # hardware encoder refused this input: same strategy in software
                p = _run(build_ffmpeg_cmd(src, tmp, st, target_fps))
                rc, err = p.returncode, (p.stderr or "").strip()
        except subprocess.TimeoutExpired:
            rc, err = -1, "timed out"
        rec: dict[str, Any] = {"step": st.name, "description": st.description, "ok": False, "detail": err[-400:]}
        if rc == 0 and tmp.exists() and tmp.stat().st_size > 0:
            out = probe(tmp, count_packets=True)
            ok1, d1 = decode_check(tmp, frames=5)
            ok2, d2 = (True, "")
            if out.ok and out.duration_s and out.duration_s > 2:
                ok2, d2 = decode_check(tmp, frames=2, seek_s=max(0.0, out.duration_s - 1.0))
            dur_ok = bool(out.duration_s and out.duration_s > 0)
            codec_ok = out.video_codec == "h264"
            cfr_ok, cfr_d = packet_timing_is_cfr(tmp) if st.copy else (True, "")
            if st.copy and not cfr_ok:
                rec["detail"] = f"remux output has variable frame timing ({cfr_d}); falling back to CFR transcode"
                steps.append(rec)
                tmp.unlink(missing_ok=True)
                continue
            if out.ok and ok1 and ok2 and dur_ok and codec_ok:
                rec.update(ok=True, detail=f"output {out.width}x{out.height} h264 @ {out.fps} fps, {out.duration_s:.2f} s, {d1}")
                steps.append(rec)
                os.replace(tmp, dst)
                return IngestResult("ready", asdict(sn), _probe_summary(info), steps, normalized=str(dst),
                                    out_probe=_probe_summary(out), creation_time=info.creation_time)
            rec["detail"] = (f"output failed validation: probe_ok={out.ok} codec={out.video_codec} "
                             f"duration={out.duration_s} start_decode={d1} end_decode={d2}. {err[-200:]}")
        steps.append(rec)
        tmp.unlink(missing_ok=True)
    return IngestResult("unsupported", asdict(sn), _probe_summary(info), steps, message=unsupported_message(sn))
