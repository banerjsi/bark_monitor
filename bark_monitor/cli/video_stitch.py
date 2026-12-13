import logging
from dataclasses import dataclass
from pathlib import Path

import tyro

from bark_monitor.video import stitch_videos


@dataclass(kw_only=True)
class StitchVideoParameters:
    input_folder: Path
    output_file: Path | None = None


def main() -> None:
    parameters = tyro.cli(StitchVideoParameters)
    logging.basicConfig(level=logging.INFO)
    output_file = stitch_videos(parameters.input_folder, parameters.output_file)
    logging.info("Saved stitched video to %s", output_file)


if __name__ == "__main__":
    main()
