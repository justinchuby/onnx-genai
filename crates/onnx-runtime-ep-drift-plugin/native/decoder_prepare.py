#!/usr/bin/env python3
"""Add intermediate ONNX value information without changing the decoder."""

import argparse
from pathlib import Path

import onnx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output == source or output.exists():
        parser.error("choose a new output path; the original ONNX file is retained")
    if output.parent != source.parent:
        parser.error("choose an output beside the source to preserve relative weight paths")

    model = onnx.load(source, load_external_data=False)
    annotated = onnx.shape_inference.infer_shapes(
        model, check_type=True, strict_mode=True, data_prop=True
    )
    if model.graph.node != annotated.graph.node or (
        model.graph.initializer != annotated.graph.initializer
    ):
        raise RuntimeError("shape inference changed decoder nodes or initializers")

    onnx.save(annotated, output)
    print(f"{output}: {len(annotated.graph.value_info)} intermediate annotations")


if __name__ == "__main__":
    main()
