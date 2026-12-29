# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Command line interface."""

import argparse
import sys
from pathlib import Path

from stem_fission.audio import load_audio, save_wav
from stem_fission.models import MODELS
from stem_fission.pipeline import QUALITY, StemSeparator


def _file_id(path: Path) -> tuple[int, int]:
    """Identifies a file across hard links and symbolic links."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="stem-fission",
        description="Separate songs into stems, written to OUTPUT_DIR/<song>/<stem>.wav.",
    )
    parser.add_argument("songs", nargs="+", type=Path, help="audio files to separate")
    parser.add_argument("--model", choices=MODELS, default="v1-Large", help="default: %(default)s")
    parser.add_argument("--stems", nargs="+", metavar="STEM", help="stems to write (default: all of the model's)")
    parser.add_argument("--quality", choices=QUALITY, help="default: medium for v1-Small, highest for the other models")
    parser.add_argument("--output-dir", type=Path, default=Path("separated"), help="default: %(default)s")
    parser.add_argument("--weights-dir", type=Path, help="where weights are read from and downloaded to")
    parser.add_argument("--device", help="PyTorch device (default: cuda if available, otherwise cpu)")
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp8", "nvfp4"),
        help="inference precision on CUDA (fp8: Triton FP8; nvfp4: hybrid FP8 attn + NVFP4 FFN)",
    )
    parser.add_argument("--compile", action="store_true", help="compile separator forward pass with torch.compile")
    parser.add_argument("--passes", type=int, help="override iterative refinement passes (e.g. 2 for ~1.9x faster v1-Large)")
    parser.add_argument("--fade", type=float, metavar="SECONDS", help="crossfade width for 8 s chunks (e.g. 2.0 sets hop=6 s)")
    parser.add_argument("--no-edge-pad", action="store_true", help="disable reflection edge padding (avoids padding-only chunks)")
    parser.add_argument(
        "--student-ckpt",
        action="append",
        metavar="STEM=PATH",
        help="load a distilled/pyramid separator checkpoint for STEM (repeatable; infers strides and passes)",
    )
    args = parser.parse_args()
    if len({song.stem for song in args.songs}) < len(args.songs):
        parser.error("songs must have distinct file names, ignoring extensions")
    for song in args.songs:
        if not song.is_file():
            parser.error(f"{song} is not a file")
        if song.stem in (".", ".."):
            parser.error(f"{song} needs a file name before the extension")

    inputs = {_file_id(song): song for song in args.songs}
    stems = args.stems or MODELS[args.model].stems
    for song in args.songs:
        for stem in stems:
            output = (args.output_dir / song.stem / f"{stem}.wav").resolve()
            if output.exists() and (source := inputs.get(_file_id(output))) is not None:
                parser.error(f"{source} would be overwritten by {output}")

    student_ckpts: dict[str, Path] = {}
    for entry in args.student_ckpt or ():
        if "=" not in entry:
            parser.error(f"--student-ckpt expects STEM=PATH, got {entry!r}")
        stem, raw_path = entry.split("=", 1)
        ckpt_path = Path(raw_path)
        if not ckpt_path.is_file():
            parser.error(f"student checkpoint {ckpt_path} is not a file")
        student_ckpts[stem] = ckpt_path

    separator = StemSeparator.from_pretrained(
        args.model,
        stems=args.stems,
        quality=args.quality,
        device=args.device,
        weights_dir=args.weights_dir,
        precision=args.precision,
        compile=args.compile,
        passes=args.passes,
        fade_seconds=args.fade,
        extend_edges=False if args.no_edge_pad else None,
        student_ckpts=student_ckpts or None,
    )
    if args.device is None and separator.device.type == "cpu":
        print("Using cpu (no CUDA device found); pass --device to use another accelerator.", file=sys.stderr)
    for song in args.songs:
        waveform, sample_rate = load_audio(song)
        directory = args.output_dir / song.stem
        directory.mkdir(parents=True, exist_ok=True)
        for stem, separated in separator.separate(waveform, sample_rate).items():
            path = directory / f"{stem}.wav"
            save_wav(path, separated, sample_rate)
            print(path)


if __name__ == "__main__":
    main()
