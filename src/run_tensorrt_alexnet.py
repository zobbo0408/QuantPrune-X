"""Build, run, evaluate, or benchmark a fixed-shape AlexNet TensorRT INT8 engine."""

import argparse
import json
from pathlib import Path
import tempfile

from PIL import Image
import torch
from torchvision import transforms

from data.cifar10 import MEAN, STD
from evaluation.tensorrt_accuracy import evaluate_alexnet
from evaluation.tensorrt_benchmark import benchmark_alexnet
from quantization.tensorrt_alexnet import ALEXNET_ENGINE, prepare_alexnet_for_engine
from quantization.tensorrt_engine import ARTIFACT_ROOT, build_engine, load_engine


def image_input(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        if image.size != (32, 32):
            raise ValueError("expected a 32x32 CIFAR-10 image")
        tensor = transforms.ToTensor()(image.convert("RGB"))
    return transforms.Normalize(MEAN, STD)(tensor).unsqueeze(0)


@torch.inference_mode()
def run(directory: Path, image: Path) -> dict:
    inputs = image_input(image)
    engine = load_engine(directory, spec=ALEXNET_ENGINE)
    logits = engine(inputs.cuda()).cpu()[0]
    return {"prediction": logits.argmax().item(), "logits": logits.tolist()}


def _save_json(path: Path, result: dict) -> None:
    contents = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        result_file = Path(temporary) / "result.json"
        result_file.write_text(contents, encoding="utf-8")
        # Publish the complete result without overwriting an existing file.
        path.hardlink_to(result_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build", help="calibrate, compile, and verify INT8 kernels"
    )
    build.add_argument("--checkpoint", type=Path, required=True)
    build.add_argument("--data-dir", type=Path, required=True)
    build.add_argument(
        "--output", type=Path, required=True, help="new directory under artifacts/tensorrt"
    )
    inference = commands.add_parser(
        "run", help="reload the engine and classify a 32x32 image"
    )
    inference.add_argument("--engine-dir", type=Path, required=True)
    inference.add_argument("--image", type=Path, required=True)
    inference.add_argument("--output", type=Path, required=True, help="new JSON result file")
    evaluation = commands.add_parser(
        "evaluate", help="compare TensorRT INT8 and PyTorch Q/DQ on CIFAR-10"
    )
    benchmark = commands.add_parser(
        "benchmark", help="measure TensorRT INT8 and PyTorch Q/DQ GPU inference"
    )
    for command in (evaluation, benchmark):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--engine-dir", type=Path, required=True)
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help="new JSON report file")
    benchmark.add_argument(
        "--accuracy-report", type=Path, help="evaluate report for the same checkpoint and engine"
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "build":
            build_engine(
                args.checkpoint,
                args.data_dir,
                args.output,
                spec=ALEXNET_ENGINE,
                prepare_model=prepare_alexnet_for_engine,
            )
        elif args.command == "run":
            result = run(args.engine_dir, args.image)
            _save_json(args.output, result)
        else:
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError(f"report already exists: {args.output}")
            if args.command == "benchmark":
                if ARTIFACT_ROOT.resolve() not in args.output.resolve().parents:
                    raise ValueError(f"benchmark output must be under {ARTIFACT_ROOT}")
                report = benchmark_alexnet(
                    args.checkpoint, args.engine_dir, args.data_dir,
                    accuracy_report=args.accuracy_report,
                )
            else:
                report = evaluate_alexnet(args.checkpoint, args.engine_dir, args.data_dir)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            _save_json(args.output, report)
    except (ImportError, OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
