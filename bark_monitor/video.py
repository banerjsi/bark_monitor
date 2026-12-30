from __future__ import annotations

import importlib
import logging
import math
import queue
import subprocess
import tempfile
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Callable, Protocol

if TYPE_CHECKING:
    import numpy as np

from bark_monitor.recorders.session_report import SessionReport

_STITCH_BATCH_SIZE = 8


class _VideoWriter(Protocol):
    def isOpened(self) -> bool: ...

    def write(self, frame: np.ndarray) -> None: ...

    def release(self) -> None: ...


@dataclass(frozen=True)
class _AudioPacket:
    data: bytes
    sample_rate: int
    channels: int
    start_time: float

    @property
    def end_time(self) -> float:
        return self.start_time + len(self.data) / (
            2 * self.channels * self.sample_rate
        )


@dataclass
class _PendingClip:
    temporary_directory: tempfile.TemporaryDirectory[str]
    video_path: Path
    output_path: Path
    started_at: float
    duration: float
    audio_packets: list[_AudioPacket]


def _write_timestamp_overlay(
    cv2_module: ModuleType,
    clip_path: Path,
    output_path: Path,
    timestamp: str,
) -> tuple[int, int, float]:
    capture = cv2_module.VideoCapture(str(clip_path))
    writer = None
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video clip {clip_path}")
        width = int(capture.get(cv2_module.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2_module.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2_module.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 20.0
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Could not determine video dimensions for {clip_path}")

        writer = cv2_module.VideoWriter(
            str(output_path),
            cv2_module.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create timestamped video {output_path}")

        font_scale = max(0.5, min(1.0, width / 1280))
        text_y = max(24, int(height * 0.06))
        frames_written = 0
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                break
            text_size, baseline = cv2_module.getTextSize(
                timestamp,
                cv2_module.FONT_HERSHEY_SIMPLEX,
                font_scale,
                max(2, int(font_scale * 3)),
            )
            padding = max(4, int(font_scale * 8))
            background = frame.copy()
            cv2_module.rectangle(
                background,
                (12 - padding, max(0, text_y - text_size[1] - padding)),
                (
                    min(width - 1, 12 + text_size[0] + padding),
                    min(height - 1, text_y + baseline + padding),
                ),
                (0, 0, 0),
                cv2_module.FILLED,
            )
            frame = cv2_module.addWeighted(background, 0.6, frame, 0.4, 0)
            cv2_module.putText(
                frame,
                timestamp,
                (12, text_y),
                cv2_module.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                max(2, int(font_scale * 3)),
                cv2_module.LINE_AA,
            )
            writer.write(frame)
            frames_written += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frames_written == 0:
        raise RuntimeError(f"Video clip contains no readable frames: {clip_path}")
    return width, height, frames_written / fps


def _encode_stitch_batch(
    cv2_module: ModuleType,
    ffmpeg_executable: str,
    clips: list[tuple[datetime, Path]],
    batch_index: int,
    batch_count: int,
    temporary_directory: str,
    output_size: tuple[int, int] | None,
    progress_callback: Callable[[int, int, float], None] | None,
) -> tuple[Path, tuple[int, int]]:
    overlay_paths: list[Path] = []
    batch_duration = 0.0
    try:
        for clip_index, (started_at, clip_path) in enumerate(clips):
            logging.getLogger("bark_monitor").info(
                "Preparing clip %d/%d in batch %d/%d",
                clip_index + 1,
                len(clips),
                batch_index + 1,
                batch_count,
            )
            overlay_path = Path(
                temporary_directory,
                f"overlay-{batch_index:04d}-{clip_index:04d}.mp4",
            )
            clip_width, clip_height, clip_duration = _write_timestamp_overlay(
                cv2_module,
                clip_path,
                overlay_path,
                started_at.strftime("%Y-%m-%d %H:%M:%S"),
            )
            batch_duration += clip_duration
            if output_size is None:
                width, height = clip_width, clip_height
                output_size = (width + width % 2, height + height % 2)
            overlay_paths.append(overlay_path)

        assert output_size is not None
        width, height = output_size
        ffmpeg_arguments = [
            ffmpeg_executable,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-filter_complex_threads",
            "1",
        ]
        for overlay_path, (_, clip_path) in zip(overlay_paths, clips, strict=True):
            ffmpeg_arguments.extend(
                [
                    "-threads",
                    "1",
                    "-i",
                    str(overlay_path),
                    "-threads",
                    "1",
                    "-i",
                    str(clip_path),
                ]
            )

        filters: list[str] = []
        concat_inputs: list[str] = []
        for index in range(len(clips)):
            video_input = index * 2
            audio_input = video_input + 1
            filters.append(
                f"[{video_input}:v:0]scale={width}:{height}:"
                f"force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                f"fps=20,setpts=PTS-STARTPTS[v{index}]"
            )
            filters.append(
                f"[{audio_input}:a:0]aresample=48000,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[a{index}]"
            )
            concat_inputs.extend([f"[v{index}]", f"[a{index}]"])

        filters.append(
            f"{''.join(concat_inputs)}concat=n={len(clips)}:v=1:a=1[outv][outa]"
        )
        output_path = Path(temporary_directory, f"part-{batch_index:04d}.mp4")
        ffmpeg_arguments.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[outv]",
                "-map",
                "[outa]",
                "-threads",
                "2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                "-progress",
                "pipe:1",
                "-stats_period",
                "1",
                str(output_path),
            ]
        )

        process = subprocess.Popen(
            ffmpeg_arguments,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if process.stdout is None:
            raise RuntimeError("Could not read FFmpeg encoding progress")

        diagnostics: list[str] = []
        try:
            for line in process.stdout:
                line = line.strip()
                key, separator, value = line.partition("=")
                if key == "out_time_us" and separator:
                    try:
                        elapsed = max(0, int(value)) / 1_000_000
                    except ValueError:
                        diagnostics.append(line)
                        continue
                    fraction = min(1.0, elapsed / batch_duration)
                    if progress_callback is not None:
                        progress_callback(batch_index + 1, batch_count, fraction)
                elif line and key not in {
                    "frame",
                    "fps",
                    "out_time",
                    "out_time_ms",
                    "total_size",
                    "dup_frames",
                    "drop_frames",
                    "speed",
                    "progress",
                }:
                    diagnostics.append(line)
            return_code = process.wait()
        except BaseException:
            if process.poll() is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise

        if return_code != 0:
            details = "\n".join(diagnostics[-10:])
            if not details:
                details = f"FFmpeg exited with status {return_code}"
            raise RuntimeError(f"Could not stitch video clips: {details}")
        if progress_callback is not None:
            progress_callback(batch_index + 1, batch_count, 1.0)
        return output_path, output_size
    finally:
        for overlay_path in overlay_paths:
            overlay_path.unlink(missing_ok=True)


def stitch_videos(
    input_folder: Path,
    output_file: Path | None = None,
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> Path:
    """Concatenate recorded clips in start-time order, with a timestamp overlay."""
    if not input_folder.is_dir():
        raise NotADirectoryError(input_folder)

    output_path = output_file or input_folder / "stitched_video.mp4"
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("The stitched video output must use the .mp4 extension")

    clips: list[tuple[datetime, Path]] = []
    for path in input_folder.rglob("video_*.mp4"):
        if path.resolve() == output_path.resolve():
            raise ValueError("The output file cannot replace an input video clip")
        try:
            started_at = datetime.strptime(path.stem, "video_%d-%m-%Y_%H-%M-%S-%f")
        except ValueError as error:
            raise ValueError(
                f"Unrecognized video clip filename: {path.name}"
            ) from error
        clips.append((started_at, path))

    if not clips:
        raise ValueError(f"No recorded video clips found under {input_folder}")
    clips.sort(key=lambda clip: (clip[0], str(clip[1])))

    try:
        cv2_module = importlib.import_module("cv2")
        imageio_ffmpeg = importlib.import_module("imageio_ffmpeg")
    except ModuleNotFoundError as error:
        if error.name not in {"cv2", "imageio_ffmpeg"}:
            raise
        raise RuntimeError(
            "Video stitching requires the video extra; install with "
            "`uv sync --extra video`"
        ) from error

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".bark-monitor-stitch-", dir=output_path.parent
    ) as temporary_directory:
        ffmpeg_executable = imageio_ffmpeg.get_ffmpeg_exe()
        batch_count = (len(clips) + _STITCH_BATCH_SIZE - 1) // _STITCH_BATCH_SIZE
        stitch_logger = logging.getLogger("bark_monitor")
        if progress_callback is None:
            last_progress: dict[int, int] = {}

            def log_progress(batch: int, total_batches: int, fraction: float) -> None:
                percentage = int(fraction * 100)
                milestone = percentage // 10 * 10
                if milestone > last_progress.get(batch, -10):
                    last_progress[batch] = milestone
                    stitch_logger.info(
                        "Stitch batch %d/%d: approximately %d%%",
                        batch,
                        total_batches,
                        milestone,
                    )

            progress_callback = log_progress

        stitch_logger.info(
            "Stitching %d video clips in %d batches",
            len(clips),
            batch_count,
        )
        part_paths: list[Path] = []
        output_size: tuple[int, int] | None = None
        for batch_index, start in enumerate(range(0, len(clips), _STITCH_BATCH_SIZE)):
            stitch_logger.info(
                "Encoding stitch batch %d/%d",
                batch_index + 1,
                batch_count,
            )
            part_path, output_size = _encode_stitch_batch(
                cv2_module,
                ffmpeg_executable,
                clips[start : start + _STITCH_BATCH_SIZE],
                batch_index,
                batch_count,
                temporary_directory,
                output_size,
                progress_callback,
            )
            part_paths.append(part_path)

        temporary_output = Path(temporary_directory, "stitched_video.mp4")
        if len(part_paths) == 1:
            part_paths[0].replace(temporary_output)
        else:
            concat_list = Path(temporary_directory, "parts.txt")
            concat_list.write_text(
                "".join(
                    "file '"
                    + str(path).replace("\\", "\\\\").replace("'", "'\\''")
                    + "'\n"
                    for path in part_paths
                ),
                encoding="utf-8",
            )
            try:
                subprocess.run(
                    [
                        ffmpeg_executable,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(concat_list),
                        "-c",
                        "copy",
                        "-movflags",
                        "+faststart",
                        str(temporary_output),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as error:
                details = error.stderr.strip() if error.stderr else str(error)
                raise RuntimeError(
                    f"Could not combine stitched video batches: {details}"
                ) from error
        temporary_output.replace(output_path)

    return output_path


class MotionVideoRecorder:
    """Record local webcam MP4 clips with audio on motion or bark events."""

    def __init__(
        self,
        output_folder: Path,
        camera_index: int = 0,
        recording_seconds: float = 10.0,
        minimum_motion_area: float = 5000.0,
        motion_threshold: int = 25,
        fps: float = 20.0,
        startup_timeout: float = 10.0,
    ) -> None:
        if recording_seconds <= 0:
            raise ValueError("recording_seconds must be greater than zero")
        if minimum_motion_area <= 0:
            raise ValueError("minimum_motion_area must be greater than zero")
        if not 0 < motion_threshold < 256:
            raise ValueError("motion_threshold must be between 1 and 255")
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        if startup_timeout <= 0:
            raise ValueError("startup_timeout must be greater than zero")

        self.output_folder = output_folder
        self.camera_index = camera_index
        self.recording_seconds = recording_seconds
        self.minimum_motion_area = minimum_motion_area
        self.motion_threshold = motion_threshold
        self.fps = fps
        self.startup_timeout = startup_timeout

        self._logger = logging.getLogger("bark_monitor")
        self._session_audio_folder: Path | None = None
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._trigger_lock = threading.Lock()
        self._audio_queue: queue.SimpleQueue[_AudioPacket] = queue.SimpleQueue()
        self._audio_history: deque[_AudioPacket] = deque()
        self._audio_sample_rate: int | None = None
        self._audio_channels: int | None = None
        self._record_until = 0.0
        self._thread: threading.Thread | None = None
        self._mux_threads: list[threading.Thread] = []
        self._error: Exception | None = None

    def start(self) -> None:
        """Start the webcam worker and fail if required local tools are missing."""
        if self._thread is not None:
            raise RuntimeError("Video recorder can only be started once")

        if self._session_audio_folder is None:
            session_name = datetime.now().strftime("%d-%m-%Y_%H%M")
            session_folder = self.output_folder / session_name
            suffix = 1
            while True:
                try:
                    session_folder.mkdir(parents=True)
                    self._session_audio_folder = session_folder
                    break
                except FileExistsError:
                    session_folder = self.output_folder / f"{session_name}_{suffix}"
                    suffix += 1
        else:
            self._session_audio_folder.mkdir(parents=True, exist_ok=True)

        for module_name, feature in (
            ("cv2", "OpenCV webcam capture"),
            ("imageio_ffmpeg", "local audio/video muxing"),
        ):
            try:
                importlib.import_module(module_name)
            except ModuleNotFoundError as error:
                if error.name != module_name:
                    raise
                raise RuntimeError(
                    f"{feature} requires the video extra; install with "
                    "`uv sync --extra video`"
                ) from error

        cv2_module = importlib.import_module("cv2")
        self._thread = threading.Thread(
            target=self._record_loop,
            args=(cv2_module,),
            name="bark-monitor-video",
            daemon=True,
        )
        self._thread.start()

        if not self._ready_event.wait(self.startup_timeout):
            self._stop_event.set()
            self._thread.join(timeout=self.startup_timeout)
            raise TimeoutError("Timed out while opening the webcam")
        if self._error is not None:
            self._thread.join()
            raise RuntimeError("Could not start webcam recording") from self._error

    def trigger(self) -> None:
        """Start or extend video recording, for example after an audio bark."""
        if self._stop_event.is_set():
            return

        deadline = time.monotonic() + self.recording_seconds
        with self._trigger_lock:
            self._record_until = max(self._record_until, deadline)

    def add_audio_chunk(
        self, data: bytes, sample_rate: int, channels: int = 1
    ) -> None:
        """Queue one int16 PCM chunk from the existing microphone stream."""
        if self._stop_event.is_set():
            return
        if (
            sample_rate <= 0
            or channels <= 0
            or len(data) == 0
            or len(data) % (2 * channels)
        ):
            raise ValueError("Audio chunks must contain interleaved int16 PCM samples")
        if (
            self._audio_sample_rate is not None
            and sample_rate != self._audio_sample_rate
        ):
            raise ValueError("Audio sample rate changed while video recording")
        if self._audio_channels is not None and channels != self._audio_channels:
            raise ValueError("Audio channel count changed while video recording")

        self._audio_sample_rate = sample_rate
        self._audio_channels = channels
        end_time = time.monotonic()
        packet = _AudioPacket(
            data=data,
            sample_rate=sample_rate,
            channels=channels,
            start_time=end_time - len(data) / (2 * channels * sample_rate),
        )
        self._audio_queue.put(packet)

    def stop(self) -> None:
        """Stop capture and wait for queued clips to be muxed."""
        if self._thread is None:
            return

        self._stop_event.set()
        self._thread.join(timeout=self.startup_timeout)
        if self._thread.is_alive():
            raise TimeoutError("Timed out while stopping webcam recording")

        for mux_thread in self._mux_threads:
            mux_thread.join()
        if self._error is not None:
            raise RuntimeError("Webcam recording failed") from self._error
        if (
            self._session_audio_folder is not None
            and (self._session_audio_folder / ".session-report.json").exists()
        ):
            SessionReport.refresh(self._session_audio_folder)

    def _save_motion_detection(self, started_at: datetime, ended_at: datetime) -> None:
        if self._session_audio_folder is None:
            return
        if ended_at <= started_at:
            ended_at = started_at + timedelta(milliseconds=1)
        SessionReport.add_detection(
            self._session_audio_folder, started_at, ended_at, "motion", "Motion"
        )

    def _record_loop(self, cv2_module: ModuleType) -> None:
        capture = None
        writer: _VideoWriter | None = None
        temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        video_path: Path | None = None
        output_path: Path | None = None
        clip_started_at = 0.0
        frame_count = 0
        clip_audio_packets: list[_AudioPacket] = []
        pending_clips: list[_PendingClip] = []
        previous_gray: np.ndarray | None = None
        motion_started_at: datetime | None = None
        latest_audio_end = 0.0
        try:
            capture = cv2_module.VideoCapture(self.camera_index)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open webcam {self.camera_index}")

            capture.set(cv2_module.CAP_PROP_FPS, self.fps)
            camera_fps = capture.get(cv2_module.CAP_PROP_FPS)
            output_fps = (
                camera_fps if math.isfinite(camera_fps) and camera_fps > 0 else self.fps
            )
            self._ready_event.set()
            self._logger.info("Started local webcam motion detection")

            while not self._stop_event.is_set():
                latest_audio_end = max(
                    latest_audio_end,
                    self._drain_audio_queue(
                        writer is not None,
                        clip_audio_packets,
                        pending_clips,
                    ),
                )
                self._flush_ready_clips(pending_clips, latest_audio_end)

                success, frame = capture.read()
                if not success or frame is None:
                    raise RuntimeError("Could not read a frame from the webcam")

                detected_motion = False
                gray = cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2GRAY)
                gray = cv2_module.GaussianBlur(gray, (21, 21), 0)
                if previous_gray is not None:
                    difference = cv2_module.absdiff(previous_gray, gray)
                    thresholded = cv2_module.threshold(
                        difference,
                        self.motion_threshold,
                        255,
                        cv2_module.THRESH_BINARY,
                    )[1]
                    thresholded = cv2_module.dilate(thresholded, None, iterations=2)
                    contours = cv2_module.findContours(
                        thresholded,
                        cv2_module.RETR_EXTERNAL,
                        cv2_module.CHAIN_APPROX_SIMPLE,
                    )[0]
                    detected_motion = any(
                        cv2_module.contourArea(contour) >= self.minimum_motion_area
                        for contour in contours
                    )
                    if detected_motion:
                        self.trigger()
                frame_time = datetime.now()
                if detected_motion:
                    if motion_started_at is None:
                        motion_started_at = frame_time
                elif motion_started_at is not None:
                    self._save_motion_detection(motion_started_at, frame_time)
                    motion_started_at = None
                previous_gray = gray

                latest_audio_end = max(
                    latest_audio_end,
                    self._drain_audio_queue(
                        writer is not None,
                        clip_audio_packets,
                        pending_clips,
                    ),
                )
                recording_active = self._is_recording_active()

                if recording_active:
                    if writer is None:
                        (
                            writer,
                            temporary_directory,
                            video_path,
                            output_path,
                        ) = self._open_writer(cv2_module, frame, output_fps)
                        clip_started_at = time.monotonic()
                        frame_count = 0
                        clip_audio_packets = list(self._audio_history)
                    writer.write(frame)
                    frame_count += 1
                elif writer is not None:
                    assert temporary_directory is not None
                    assert video_path is not None
                    assert output_path is not None
                    writer.release()
                    writer = None
                    pending_clips.append(
                        _PendingClip(
                            temporary_directory=temporary_directory,
                            video_path=video_path,
                            output_path=output_path,
                            started_at=clip_started_at,
                            duration=frame_count / output_fps,
                            audio_packets=clip_audio_packets,
                        )
                    )
                    temporary_directory = None
                    video_path = None
                    output_path = None
                    clip_audio_packets = []
                    self._logger.info("Stopped local webcam recording")

                self._flush_ready_clips(pending_clips, latest_audio_end)
        except Exception as error:
            self._error = error
            self._logger.exception("Local webcam recording stopped unexpectedly")
        finally:
            if motion_started_at is not None:
                self._save_motion_detection(motion_started_at, datetime.now())
            self._ready_event.set()
            latest_audio_end = max(
                latest_audio_end,
                self._drain_audio_queue(
                    writer is not None,
                    clip_audio_packets,
                    pending_clips,
                ),
            )
            if writer is not None:
                writer.release()
                assert temporary_directory is not None
                assert video_path is not None
                assert output_path is not None
                pending_clips.append(
                    _PendingClip(
                        temporary_directory=temporary_directory,
                        video_path=video_path,
                        output_path=output_path,
                        started_at=clip_started_at,
                        duration=frame_count / output_fps,
                        audio_packets=clip_audio_packets,
                    )
                )
            self._flush_ready_clips(pending_clips, latest_audio_end, force=True)
            if capture is not None:
                capture.release()
            self._logger.info("Stopped local webcam motion detection")

    def _is_recording_active(self) -> bool:
        with self._trigger_lock:
            return time.monotonic() < self._record_until

    def set_session_audio_folder(self, session_audio_folder: Path) -> None:
        if self._thread is not None:
            raise RuntimeError(
                "Cannot change the session folder after video has started"
            )
        self._session_audio_folder = session_audio_folder

    def _drain_audio_queue(
        self,
        clip_is_open: bool,
        clip_packets: list[_AudioPacket],
        pending_clips: list[_PendingClip],
    ) -> float:
        newest_audio_end = 0.0
        while True:
            try:
                packet = self._audio_queue.get_nowait()
            except queue.Empty:
                break

            self._audio_history.append(packet)
            newest_audio_end = max(newest_audio_end, packet.end_time)
            if clip_is_open:
                clip_packets.append(packet)
            for pending_clip in pending_clips:
                clip_end = pending_clip.started_at + pending_clip.duration
                if (
                    packet.end_time > pending_clip.started_at
                    and packet.start_time < clip_end
                ):
                    pending_clip.audio_packets.append(packet)
            while (
                self._audio_history
                and newest_audio_end - self._audio_history[0].end_time > 5.0
            ):
                self._audio_history.popleft()
        return newest_audio_end

    def _flush_ready_clips(
        self,
        pending_clips: list[_PendingClip],
        latest_audio_end: float,
        force: bool = False,
    ) -> None:
        ready_clips = [
            clip
            for clip in pending_clips
            if force or latest_audio_end >= clip.started_at + clip.duration
        ]
        for clip in ready_clips:
            pending_clips.remove(clip)
            sample_rate = self._audio_sample_rate
            channels = self._audio_channels
            if sample_rate is None or channels is None:
                clip.temporary_directory.cleanup()
                self._error = RuntimeError(
                    "Cannot add audio to video because no microphone audio was received"
                )
                self._logger.error("%s", self._error)
                continue
            try:
                pcm_data = self._make_pcm_audio(clip)
            except Exception as error:
                clip.temporary_directory.cleanup()
                self._error = error
                self._logger.exception("Could not prepare audio for video clip")
                continue
            mux_thread = threading.Thread(
                target=self._mux_clip,
                args=(clip, pcm_data, sample_rate, channels),
                name="bark-monitor-video-mux",
                daemon=True,
            )
            self._mux_threads.append(mux_thread)
            mux_thread.start()

    def _make_pcm_audio(self, clip: _PendingClip) -> bytes:
        assert self._audio_sample_rate is not None
        sample_rate = self._audio_sample_rate
        channels = self._audio_channels
        assert channels is not None
        target_samples = round(clip.duration * sample_rate)
        pcm_data = bytearray()

        for packet in sorted(clip.audio_packets, key=lambda item: item.start_time):
            if packet.sample_rate != sample_rate or packet.channels != channels:
                raise RuntimeError("Audio format changed while video recording")

            packet_offset = round((packet.start_time - clip.started_at) * sample_rate)
            source_start = max(0, -packet_offset)
            target_start = max(0, packet_offset)
            source_end = min(
                len(packet.data) // (2 * channels),
                target_samples - target_start + source_start,
            )
            if source_end <= source_start:
                continue

            current_samples = len(pcm_data) // (2 * channels)
            if target_start > current_samples:
                pcm_data.extend(
                    b"\x00\x00" * (target_start - current_samples) * channels
                )
            elif target_start < current_samples:
                source_start += current_samples - target_start

            if source_start < source_end:
                pcm_data.extend(
                    packet.data[
                        source_start * 2 * channels : source_end * 2 * channels
                    ]
                )

            if len(pcm_data) // (2 * channels) >= target_samples:
                del pcm_data[target_samples * 2 * channels :]
                break

        current_samples = len(pcm_data) // (2 * channels)
        if current_samples < target_samples:
            pcm_data.extend(
                b"\x00\x00" * (target_samples - current_samples) * channels
            )
        return bytes(pcm_data)

    def _mux_clip(
        self, clip: _PendingClip, pcm_data: bytes, sample_rate: int, channels: int
    ) -> None:
        try:
            imageio_ffmpeg = importlib.import_module("imageio_ffmpeg")
            executable = imageio_ffmpeg.get_ffmpeg_exe()
            audio_path = Path(clip.temporary_directory.name, "audio.wav")
            with wave.open(str(audio_path), "wb") as audio_file:
                audio_file.setnchannels(channels)
                audio_file.setsampwidth(2)
                audio_file.setframerate(sample_rate)
                audio_file.writeframes(pcm_data)

            subprocess.run(
                [
                    executable,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(clip.video_path),
                    "-i",
                    str(audio_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(clip.output_path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self._logger.info("Saved video with audio to %s", clip.output_path)
        except Exception as error:
            self._error = error
            clip.output_path.unlink(missing_ok=True)
            self._logger.exception("Could not mux audio into video clip")
        finally:
            clip.temporary_directory.cleanup()

    def _open_writer(
        self, cv2_module: ModuleType, frame: np.ndarray, fps: float
    ) -> tuple[
        _VideoWriter,
        tempfile.TemporaryDirectory[str],
        Path,
        Path,
    ]:
        height, width = frame.shape[:2]
        assert self._session_audio_folder is not None
        session_folder = self._session_audio_folder
        session_folder.mkdir(parents=True, exist_ok=True)
        filename = datetime.now().strftime("video_%d-%m-%Y_%H-%M-%S-%f.mp4")
        output_path = session_folder / filename
        temporary_directory = tempfile.TemporaryDirectory(
            prefix=".bark-monitor-video-",
            dir=session_folder,
        )
        video_path = Path(temporary_directory.name, "video.mp4")

        writer = cv2_module.VideoWriter(
            str(video_path),
            cv2_module.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            temporary_directory.cleanup()
            raise RuntimeError(f"Could not create temporary video file {video_path}")

        self._logger.info("Started local webcam recording")
        return writer, temporary_directory, video_path, output_path
