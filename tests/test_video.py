import subprocess
import threading
import time
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import mock

import numpy as np

from bark_monitor.fake_sync import FakeSync
from bark_monitor.recorders.wave_recorder import WaveRecorder
from bark_monitor.video import (
    MotionVideoRecorder,
    _AudioPacket,
    _PendingClip,
    stitch_videos,
)


class _Frame:
    def __init__(self, value: int) -> None:
        self.value = value
        self.shape: tuple[int, int, int] = (10, 10, 3)


class _Capture:
    def __init__(self) -> None:
        self._frame_index = 0
        self.requested_fps: float | None = None

    def isOpened(self) -> bool:
        return True

    def set(self, property_id: int, value: float) -> None:
        assert property_id == 1
        self.requested_fps = value

    def get(self, property_id: int) -> float:
        assert property_id == 1
        return 20.0

    def read(self) -> tuple[bool, _Frame]:
        time.sleep(0.001)
        frame = _Frame(0 if self._frame_index == 0 else 255)
        self._frame_index += 1
        return True, frame

    def release(self) -> None:
        return


class _Writer:
    def __init__(self) -> None:
        self.wrote_frame = threading.Event()
        self.last_frame: _Frame | None = None
        self.settings: tuple[int, float, tuple[int, int]] | None = None

    def isOpened(self) -> bool:
        return True

    def write(self, frame: _Frame) -> None:
        self.last_frame = frame
        self.wrote_frame.set()

    def release(self) -> None:
        return


class _BarkRecorder(WaveRecorder):
    def _detect(self, wave_file: Path) -> str:
        return "Bark"

    def _record_loop(self) -> None:
        return


class TestMotionVideoRecorder(unittest.TestCase):
    def test_downmixes_stereo_for_audio_analysis(self) -> None:
        stereo_samples = np.array([[1000, 3000], [-2000, 0]], dtype=np.int16)

        self.assertEqual(
            WaveRecorder._downmix_to_mono(stereo_samples),
            np.array([2000, -1000], dtype=np.int16).tobytes(),
        )

    def test_preserves_stereo_samples_when_building_clip_audio(self) -> None:
        sample_rate = 16000
        stereo_audio = b"\x01\x00\x02\x00" * sample_rate
        recorder = MotionVideoRecorder(output_folder=Path("recordings"))
        recorder._audio_sample_rate = sample_rate
        recorder._audio_channels = 2
        with TemporaryDirectory() as temp_dir, TemporaryDirectory(
            dir=temp_dir
        ) as clip_temp:
            clip = _PendingClip(
                temporary_directory=clip_temp,
                video_path=Path(temp_dir, "video.mp4"),
                output_path=Path(temp_dir, "output.mp4"),
                started_at=100.0,
                duration=1.0,
                audio_packets=[
                    _AudioPacket(
                        data=stereo_audio,
                        sample_rate=sample_rate,
                        channels=2,
                        start_time=100.0,
                    )
                ],
            )

            self.assertEqual(recorder._make_pcm_audio(clip), stereo_audio)

    def test_bark_trigger_calls_video_recorder(self) -> None:
        bark_trigger = mock.Mock()
        with TemporaryDirectory() as temp_dir:
            session_folder = Path(temp_dir, "session")
            session_folder.mkdir()
            recorder = _BarkRecorder(
                sync=FakeSync(),
                output_folder=Path(temp_dir),
                video_trigger_callback=bark_trigger,
            )
            recorder._session_audio_folder = session_folder
            recorder._nn_frames = [b"\x00\x00" * 8000]

            recording = mock.Mock()
            with (
                mock.patch(
                    "bark_monitor.recorders.wave_recorder.Recording.read",
                    return_value=recording,
                ),
                mock.patch(
                    "bark_monitor.recorders.wave_recorder.SessionReport.add_detection"
                ),
            ):
                recorder._analyse_recording(Path(temp_dir, "bark.wav"))

        bark_trigger.assert_called_once_with()

    def test_audio_trigger_extends_recording_window(self) -> None:
        recorder = MotionVideoRecorder(
            output_folder=Path("recordings"),
            recording_seconds=10,
        )
        with mock.patch(
            "bark_monitor.video.time.monotonic",
            side_effect=[100.0, 101.0],
        ):
            recorder.trigger()
            recorder.trigger()

        self.assertEqual(recorder._record_until, 111.0)

    def test_rejects_invalid_motion_threshold(self) -> None:
        with self.assertRaises(ValueError):
            MotionVideoRecorder(
                output_folder=Path("recordings"),
                motion_threshold=256,
            )

    def test_motion_records_mp4_under_session_folder(self) -> None:
        capture = _Capture()
        writer = _Writer()
        output_paths: list[Path] = []
        muxed_outputs: list[Path] = []
        muxed_audio: list[tuple[int, int, bytes]] = []
        mux_complete = threading.Event()
        cv2_module = ModuleType("cv2")
        ffmpeg_module = ModuleType("imageio_ffmpeg")
        setattr(ffmpeg_module, "get_ffmpeg_exe", lambda: "/local/ffmpeg")

        def make_capture(camera_index: int) -> _Capture:
            assert camera_index == 0
            return capture

        def make_writer(
            filename: str,
            fourcc: int,
            fps: float,
            frame_size: tuple[int, int],
        ) -> _Writer:
            output_paths.append(Path(filename))
            writer.settings = (fourcc, fps, frame_size)
            return writer

        def cvt_color(frame: _Frame, conversion: int) -> int:
            assert conversion == 2
            return frame.value

        def gaussian_blur(frame: int, kernel: tuple[int, int], sigma: int) -> int:
            assert kernel == (21, 21)
            assert sigma == 0
            return frame

        def make_fourcc(*codec: str) -> int:
            assert codec == ("m", "p", "4", "v")
            return 0

        def threshold(
            difference: int,
            threshold_value: int,
            maximum_value: int,
            threshold_type: int,
        ) -> tuple[None, int]:
            assert threshold_value == 25
            assert maximum_value == 255
            assert threshold_type == 3
            return None, difference

        def dilate(image: int, kernel: None, iterations: int) -> int:
            assert kernel is None
            assert iterations == 2
            return image

        def find_contours(
            image: int,
            retrieval_mode: int,
            approximation_method: int,
        ) -> tuple[list[int], None]:
            assert retrieval_mode == 4
            assert approximation_method == 5
            return ([image] if image else []), None

        def contour_area(contour: int) -> float:
            return float(contour * 10000)

        for name, value in {
            "CAP_PROP_FPS": 1,
            "COLOR_BGR2GRAY": 2,
            "THRESH_BINARY": 3,
            "RETR_EXTERNAL": 4,
            "CHAIN_APPROX_SIMPLE": 5,
            "VideoCapture": make_capture,
            "VideoWriter_fourcc": make_fourcc,
            "VideoWriter": make_writer,
            "cvtColor": cvt_color,
            "GaussianBlur": gaussian_blur,
            "absdiff": lambda first, second: abs(first - second),
            "threshold": threshold,
            "dilate": dilate,
            "findContours": find_contours,
            "contourArea": contour_area,
        }.items():
            setattr(cv2_module, name, value)

        with TemporaryDirectory() as temp_dir:
            session_folder = Path(temp_dir, "07-11-2026_10-12-18-123456")
            recorder = MotionVideoRecorder(
                output_folder=Path(temp_dir),
                recording_seconds=1,
            )
            recorder.set_session_audio_folder(session_folder)
            recorder.add_audio_chunk(b"\x01\x00\x02\x00" * 16000, 16000, 2)

            def import_module(module_name: str) -> ModuleType:
                if module_name == "cv2":
                    return cv2_module
                if module_name == "imageio_ffmpeg":
                    return ffmpeg_module
                raise ModuleNotFoundError(module_name)

            def run_ffmpeg(arguments: list[str], **options: object) -> None:
                self.assertTrue(options["check"])
                audio_index = arguments.index("-i", arguments.index("-i") + 1) + 1
                with wave.open(arguments[audio_index], "rb") as audio_file:
                    muxed_audio.append(
                        (
                            audio_file.getframerate(),
                            audio_file.getnchannels(),
                            audio_file.readframes(50000),
                        )
                    )
                muxed_outputs.append(Path(arguments[-1]))
                mux_complete.set()

            with (
                mock.patch(
                    "bark_monitor.video.subprocess.run",
                    side_effect=run_ffmpeg,
                ),
                mock.patch(
                    "bark_monitor.video.importlib.import_module",
                    side_effect=import_module,
                ),
            ):
                recorder.start()
                self.assertTrue(writer.wrote_frame.wait(timeout=1))
                recorder.add_audio_chunk(b"\x01\x00\x02\x00" * 16000, 16000, 2)
                recorder.stop()

            self.assertTrue(mux_complete.is_set())
            self.assertEqual(len(output_paths), 1)
            self.assertEqual(capture.requested_fps, 20.0)
            self.assertIsNotNone(writer.last_frame)
            self.assertEqual(writer.settings, (0, 20.0, (10, 10)))
            self.assertEqual(output_paths[0].name, "video.mp4")
            self.assertEqual(muxed_audio[0][0], 16000)
            self.assertEqual(muxed_audio[0][1], 2)
            self.assertGreater(len(muxed_audio[0][2]), 0)
            self.assertEqual(muxed_outputs[0].suffix, ".mp4")
            self.assertEqual(muxed_outputs[0].parent, session_folder)


class TestStitchVideos(unittest.TestCase):
    def test_orders_clips_by_timestamp_and_overlays_start_times(self) -> None:
        cv2_module = ModuleType("cv2")
        for name, value in {
            "CAP_PROP_FPS": 1,
            "CAP_PROP_FRAME_WIDTH": 3,
            "CAP_PROP_FRAME_HEIGHT": 4,
            "FONT_HERSHEY_SIMPLEX": 5,
            "LINE_AA": 6,
            "FILLED": -1,
        }.items():
            setattr(cv2_module, name, value)

        class Frame:
            def copy(self) -> object:
                return self

        class Capture:
            def __init__(self) -> None:
                self.frames = iter([Frame(), None])

            def isOpened(self) -> bool:
                return True

            def get(self, property_id: int) -> float:
                return {1: 20.0, 3: 640.0, 4: 480.0}[property_id]

            def read(self) -> tuple[bool, object | None]:
                frame = next(self.frames)
                return frame is not None, frame

            def release(self) -> None:
                return

        written_frames: list[object] = []

        class Writer:
            def isOpened(self) -> bool:
                return True

            def write(self, frame: object) -> None:
                written_frames.append(frame)
                return

            def release(self) -> None:
                return

        capture_paths: list[str] = []
        overlay_calls: list[tuple[str, tuple[int, int, int], int]] = []
        background_calls: list[
            tuple[tuple[int, int], tuple[int, int], tuple[int, int, int], int]
        ] = []
        blend_calls: list[tuple[float, float]] = []

        def make_capture(path: str) -> Capture:
            capture_paths.append(path)
            return Capture()

        def put_text(
            frame: object,
            text: str,
            origin: tuple[int, int],
            font: int,
            font_scale: float,
            color: tuple[int, int, int],
            thickness: int,
            line_type: int,
        ) -> object:
            self.assertEqual(origin, (12, 28))
            self.assertEqual(font, 5)
            self.assertGreater(font_scale, 0)
            self.assertGreater(thickness, 0)
            self.assertEqual(line_type, 6)
            overlay_calls.append((text, color, thickness))
            return frame

        def get_text_size(
            text: str,
            font: int,
            font_scale: float,
            thickness: int,
        ) -> tuple[tuple[int, int], int]:
            self.assertTrue(text)
            self.assertEqual(font, 5)
            self.assertEqual(font_scale, 0.5)
            self.assertEqual(thickness, 2)
            return (200, 20), 5

        def rectangle(
            frame: object,
            top_left: tuple[int, int],
            bottom_right: tuple[int, int],
            color: tuple[int, int, int],
            thickness: int,
        ) -> object:
            background_calls.append((top_left, bottom_right, color, thickness))
            return frame

        def add_weighted(
            background: object,
            background_weight: float,
            frame: object,
            frame_weight: float,
            gamma: float,
        ) -> object:
            self.assertEqual(gamma, 0)
            blend_calls.append((background_weight, frame_weight))
            return frame

        def make_writer(
            filename: str,
            fourcc: int,
            fps: float,
            frame_size: tuple[int, int],
        ) -> Writer:
            self.assertTrue(filename.endswith(".mp4"))
            self.assertEqual(fourcc, 0)
            self.assertEqual(fps, 20.0)
            self.assertEqual(frame_size, (640, 480))
            return Writer()

        def make_fourcc(*codec: str) -> int:
            self.assertEqual(codec, ("m", "p", "4", "v"))
            return 0

        setattr(cv2_module, "VideoCapture", make_capture)
        setattr(cv2_module, "VideoWriter", make_writer)
        setattr(cv2_module, "VideoWriter_fourcc", make_fourcc)
        setattr(cv2_module, "getTextSize", get_text_size)
        setattr(cv2_module, "rectangle", rectangle)
        setattr(cv2_module, "addWeighted", add_weighted)
        setattr(cv2_module, "putText", put_text)
        ffmpeg_module = ModuleType("imageio_ffmpeg")
        setattr(ffmpeg_module, "get_ffmpeg_exe", lambda: "/local/ffmpeg")

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "later" / "video_07-11-2026_10-12-00-000000.mp4"
            second = root / "earlier" / "video_07-11-2026_10-10-00-000000.mp4"
            first.parent.mkdir()
            second.parent.mkdir()
            first.touch()
            second.touch()

            def import_module(module_name: str) -> ModuleType:
                return {"cv2": cv2_module, "imageio_ffmpeg": ffmpeg_module}[module_name]

            encoding_commands: list[list[str]] = []
            concat_commands: list[list[str]] = []
            progress_updates: list[tuple[int, int, float]] = []

            class Process:
                stdout = ["out_time_us=25000\n", "progress=continue\n"]

                def poll(self) -> int:
                    return 0

                def wait(self) -> int:
                    return 0

                def terminate(self) -> None:
                    return

                def kill(self) -> None:
                    return

            def start_ffmpeg(command: list[str], **options: object) -> Process:
                encoding_commands.append(command)
                self.assertEqual(options["stdout"], subprocess.PIPE)
                self.assertEqual(options["stderr"], subprocess.STDOUT)
                self.assertTrue(options["text"])
                return Process()

            def run_ffmpeg(command: list[str], **options: object) -> None:
                concat_commands.append(command)
                self.assertTrue(options["check"])
                Path(command[-1]).touch()

            with (
                mock.patch("bark_monitor.video._STITCH_BATCH_SIZE", 1),
                mock.patch("bark_monitor.video.subprocess.run", side_effect=run_ffmpeg),
                mock.patch(
                    "bark_monitor.video.subprocess.Popen", side_effect=start_ffmpeg
                ),
                mock.patch(
                    "bark_monitor.video.importlib.import_module",
                    side_effect=import_module,
                ),
            ):
                output = stitch_videos(
                    root,
                    progress_callback=lambda batch,
                    total,
                    fraction: progress_updates.append((batch, total, fraction)),
                )

            self.assertEqual(output, root / "stitched_video.mp4")
            self.assertEqual(capture_paths, [str(second), str(first)])
            self.assertEqual(len(written_frames), 2)
            self.assertEqual(
                [
                    [
                        command[index + 1]
                        for index, value in enumerate(command[:-1])
                        if value == "-i"
                    ][1]
                    for command in encoding_commands
                ],
                [str(second), str(first)],
            )
            self.assertEqual(len(encoding_commands), 2)
            self.assertEqual(len(concat_commands), 1)
            self.assertIn("-f", concat_commands[0])
            self.assertIn("concat", concat_commands[0])
            filters = encoding_commands[0][
                encoding_commands[0].index("-filter_complex") + 1
            ]
            self.assertIn("concat=n=1:v=1:a=1", filters)
            self.assertEqual(
                [batch for batch, _, _ in progress_updates],
                [1, 1, 2, 2],
            )
            self.assertEqual(
                [round(fraction, 1) for _, _, fraction in progress_updates],
                [0.5, 1.0, 0.5, 1.0],
            )
            self.assertEqual(
                overlay_calls,
                [
                    ("2026-11-07 10:10:00", (255, 255, 255), 2),
                    ("2026-11-07 10:12:00", (255, 255, 255), 2),
                ],
            )
            self.assertEqual(
                background_calls,
                [
                    ((8, 4), (216, 37), (0, 0, 0), -1),
                    ((8, 4), (216, 37), (0, 0, 0), -1),
                ],
            )
            self.assertEqual(blend_calls, [(0.6, 0.4), (0.6, 0.4)])
            self.assertTrue(output.is_file())

    def test_rejects_empty_input_folder(self) -> None:
        with TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "No recorded video clips"):
                stitch_videos(Path(temp_dir))

    def test_rejects_malformed_clip_timestamp(self) -> None:
        with TemporaryDirectory() as temp_dir:
            Path(temp_dir, "video_not-a-time.mp4").touch()
            with self.assertRaisesRegex(ValueError, "Unrecognized video clip"):
                stitch_videos(Path(temp_dir))


class TestVideoRecordCommand(unittest.TestCase):
    def test_removes_audio_when_no_video_clips_were_recorded(self) -> None:
        from bark_monitor.cli import video_record

        with TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)
            session_folder = output_folder / "session"

            class VideoRecorder:
                def __init__(self, **options: object) -> None:
                    return

                def set_session_audio_folder(self, folder: Path) -> None:
                    return

                def trigger(self) -> None:
                    return

                def add_audio_chunk(self, data: bytes, sample_rate: int) -> None:
                    return

                def start(self) -> None:
                    return

                def stop(self) -> None:
                    return

            class AudioRecorder:
                def __init__(self, **options: object) -> None:
                    self.running = False
                    self.session_started_callback = options[
                        "session_started_callback"
                    ]

                @property
                def session_audio_folder(self) -> Path:
                    return session_folder

                def record(self) -> None:
                    session_folder.mkdir()
                    self.session_started_callback(session_folder)
                    self.running = True

                def stop(self) -> None:
                    (session_folder / "Bark.wav").write_bytes(b"audio")
                    self.running = False

            with (
                mock.patch.object(
                    video_record.tyro,
                    "cli",
                    return_value=video_record.VideoParameters(
                        output_folder=output_folder
                    ),
                ),
                mock.patch.object(video_record, "MotionVideoRecorder", VideoRecorder),
                mock.patch.object(video_record, "YamnetLiteRecorder", AudioRecorder),
                mock.patch.object(video_record, "stitch_videos") as stitch,
                mock.patch.object(
                    video_record.time, "sleep", side_effect=KeyboardInterrupt
                ),
            ):
                video_record.main()

            stitch.assert_not_called()
            self.assertFalse((session_folder / "Bark.wav").exists())

    def test_stitches_only_after_report_and_recorders_finish(self) -> None:
        from bark_monitor.cli import video_record

        with TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)
            session_folder = output_folder / "session"
            order: list[str] = []

            class VideoRecorder:
                def __init__(self, **options: object) -> None:
                    self._session_folder: Path | None = None
                    self.assert_video_output(options)

                @staticmethod
                def assert_video_output(options: dict[str, object]) -> None:
                    if options.get("output_folder") != output_folder:
                        raise AssertionError("Unexpected video output folder")

                def set_session_audio_folder(self, folder: Path) -> None:
                    self._session_folder = folder

                def trigger(self) -> None:
                    return

                def add_audio_chunk(self, data: bytes, sample_rate: int) -> None:
                    if not data or sample_rate <= 0:
                        raise AssertionError("Invalid audio callback arguments")

                def start(self) -> None:
                    order.append("video-start")

                def stop(self) -> None:
                    if not (session_folder / "session_report.html").is_file():
                        raise AssertionError("Session report should be generated first")
                    order.append("video-stop")

            class AudioRecorder:
                def __init__(self, **options: object) -> None:
                    self.running = False
                    callback = options.get("session_started_callback")
                    if not callable(callback):
                        raise AssertionError("Session-folder callback is missing")
                    self._session_started_callback = callback

                @property
                def session_audio_folder(self) -> Path:
                    return session_folder

                def record(self) -> None:
                    session_folder.mkdir(parents=True)
                    self._session_started_callback(session_folder)
                    self.running = True
                    order.append("audio-start")

                def stop(self) -> None:
                    (session_folder / "session_report.html").write_text(
                        "<html></html>", encoding="utf-8"
                    )
                    (session_folder / "Bark 12-12-2026_18-00-00.wav").write_bytes(
                        b"audio"
                    )
                    (session_folder / "video_12-12-2026_18-00-00-000000.mp4").touch()
                    self.running = False
                    order.append("audio-stop")

            def stitch_after_report(folder: Path) -> None:
                self.assertEqual(folder, session_folder)
                self.assertTrue((folder / "session_report.html").is_file())
                self.assertTrue(
                    (folder / "Bark 12-12-2026_18-00-00.wav").is_file()
                )
                self.assertEqual(order[-1], "video-stop")
                order.append("stitch")

            with (
                mock.patch.object(
                    video_record.tyro,
                    "cli",
                    return_value=video_record.VideoParameters(
                        output_folder=output_folder
                    ),
                ),
                mock.patch.object(video_record, "MotionVideoRecorder", VideoRecorder),
                mock.patch.object(video_record, "YamnetLiteRecorder", AudioRecorder),
                mock.patch.object(
                    video_record,
                    "stitch_videos",
                    side_effect=stitch_after_report,
                ),
                mock.patch.object(
                    video_record.time, "sleep", side_effect=KeyboardInterrupt
                ),
            ):
                video_record.main()

            self.assertEqual(
                order,
                ["audio-start", "video-start", "audio-stop", "video-stop", "stitch"],
            )
            self.assertFalse(
                (session_folder / "Bark 12-12-2026_18-00-00.wav").exists()
            )
