# Bark Monitor

Bark Monitor locally detects dog-related sounds, saves audio recordings, and can
capture webcam video when motion or a bark is detected. Recordings and session
reports are stored on your machine.

## Features

- Analyze microphone audio with the bundled Lite YamNet model.
- Save audio snippets when dog-related sounds are detected.
- Optionally record webcam clips with microphone audio when motion or a bark
  triggers recording.
- Create a local HTML report for each session with sound and motion timelines.
- Run without cloud accounts or external services.

## Requirements

- Python 3.12 is recommended; Python 3.12, 3.13, and 3.14 are supported.
  TensorFlow does not currently provide wheels for Python 3.15.
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for creating
  an environment with a supported Python version.
- A microphone; a webcam is needed for video recording.
- PortAudio on Linux. On Debian or Ubuntu, install it with
  `sudo apt install libportaudio2`.

## Install

Open a terminal in the repository root. Install this checkout, not the
package-index release: use the local path `.` in the install command below,
not `uv pip install bark-monitor`.

### Windows (PowerShell)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[video]"
```

`uv` will download Python 3.12 if it is not already installed. If `.venv`
already exists with an unsupported Python version, recreate it with:

```powershell
uv venv --clear --python 3.12 .venv
```

This clears the existing virtual environment and its installed packages, but
does not remove project files.

### Linux and macOS

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[video]"
```

On Debian or Ubuntu, install PortAudio before running the application if it is
not already available:

```sh
sudo apt install libportaudio2
```

## Run local audio and video

The video command records microphone audio locally and uses the webcam for
motion detection. A video clip starts when motion or a bark is detected. Run
the command from the repository root.
Video clips retain up to two microphone input channels as stereo audio when
available; bark detection uses a mono downmix.

### Windows (PowerShell)

```powershell
.\.venv\Scripts\bark-monitor-video.exe --output-folder .\recordings
```

### Linux and macOS

```sh
.venv/bin/bark-monitor-video --output-folder ./recordings
```

Camera index `0` is used by default. Leave the program running to record; press
Ctrl+C to stop and finalize the audio, video, and session report. If clips were
recorded, they are automatically combined into `stitched_video.mp4`. This is
the local audio-and-video command. `bark-monitor` by itself records audio only
and does not open the webcam.

If the camera cannot be opened, check that the operating system allows this
application to access the webcam and close other applications using it. On
Windows, check **Settings > Privacy & security > Camera** and allow desktop
apps to access the camera. If you have multiple cameras, try a different camera
index as described below.

## Other recording options

### Audio only

To record without a webcam, use `bark-monitor` instead.
For a fresh audio-only environment, omit the video extra from the installation
command above and install with `-e .` instead of `-e ".[video]"`.

Windows (PowerShell):

```powershell
.\.venv\Scripts\bark-monitor.exe --local --output-folder .\recordings --config-folder .\config
```

Linux and macOS:

```sh
.venv/bin/bark-monitor --local --output-folder ./recordings --config-folder ./config
```

### Select a camera or change clip duration

For example, to use camera index `1` and record 20-second clips:

```powershell
.\.venv\Scripts\bark-monitor-video.exe --output-folder .\recordings --camera-index 1 --recording-seconds 20
```

On Linux and macOS:

```sh
.venv/bin/bark-monitor-video --output-folder ./recordings --camera-index 1 --recording-seconds 20
```

Use `bark-monitor-video --help` for the other camera and recording options.

### Stitch recorded video clips

Stitch clips from a session folder, or recursively from the recordings folder,
in chronological order. Each clip's start time is overlaid in the upper-left
corner, and its audio is preserved:

```sh
bark-monitor-stitch-video --input-folder ./recordings/07-11-2026
```

By default, the combined video is written as `stitched_video.mp4` inside the
input folder. Choose a different destination with `--output-file`:

```sh
bark-monitor-stitch-video --input-folder ./recordings \
  --output-file ./recordings/all-clips.mp4
```

Stitching re-encodes the video and may take time. To limit resource spikes, it
processes at most eight clips per batch and limits FFmpeg's worker threads.
Ensure there is enough free disk space for the result; temporary batch files are
removed when stitching finishes. The terminal reports batch progress while
encoding.

## Local files

Each run creates a timestamped session directory directly under `recordings/`.
Video clips (when enabled) and `session_report.html` are saved there. Detected
audio snippets are used while recording and removed after video processing
finishes. The report shows the session timeline, detected sounds, motion, and
activity durations. Overall recording state is stored in
`recordings/recording.json`.

The recordings remain in the output directory; back them up or remove them
according to your needs.

## Upstream attribution

This project is based on [Bark Monitor by Malcolm Mielle](https://codeberg.org/MalcolmMielle/bark_monitor).
This fork has been substantially customized, with an emphasis on local storage
and video detection and recording. The upstream project and its author are
credited here; this README describes this fork.

## Development

Run the test suite with:

```sh
python -m unittest discover -s tests
```

The project is licensed under the GNU Affero General Public License v3.0; see
[LICENSE.md](LICENSE.md).
