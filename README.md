# PhotoSeed — Korean text and image generation experiments

A student-built research prototype exploring local image synthesis, image restoration, and typography-aware Korean text placement. Developed iteratively on a consumer Windows laptop, with AI coding assistance. This repository is a source and evidence snapshot, not a production model or a complete one-click installer.

## Evolution

- PhotoSeed 24: four fitted ridge-regression blocks with a Walsh-transform image representation. Training metadata records 10,000 photos, 50,030 captions and 1,610,612,736 stored coefficients (1,610,612,534 nonzero). These are regression coefficients, not the parameter count of a modern diffusion foundation model; more coefficients do not guarantee better visual quality.
- PhotoSeed 37: combines image/scene generation and explicit font rendering with perspective, curvature, lighting and surface analysis. Local mode uses fitted color and luminance estimates plus procedurally rendered shops; it is not a fully neural scene generator. Hybrid mode uses externally developed local diffusion models and separate text rendering.

| Local / procedural | Hybrid / external model |
| --- | --- |
| ![local](examples/37-local-procedural.png) | ![hybrid](examples/37-hybrid.png) |

Same three intended Korean shop-sign strings: 떡볶이, 순대, 튀김. These are historical generated examples, not independent quality evaluations.

## Recorded measurements

See [measurement notes](measurements/README.md) and underlying historical logs/JSON. These are internal experiments, not independently verified benchmark claims.

- PS24 / PS23: on 100 evaluation photos, mean coarse RGB squared error fell from 4358.60 to 4174.78 at 8×8 and from 5814.53 to 5384.78 at 64×64. PS24 had lower error in 78 and 95 of the 100 samples, respectively. This metric does not measure semantic relevance or perceptual fidelity.
- PS24 coefficient audit: counts a conservative lower bound for coefficients that can change at least one quantized channel for a given input. This is not a quality or speed comparison against external models.
- Surface fitting: five object classes, 31 training and 4 test examples per class; see raw internal MAE values.
- A historical Studio 37 unit-test log records 20 tests passing in 15.015 seconds. It is not a test of the standalone contents of this public snapshot.

## Source layout and limitations

- `work/studio24/`: selected training, inference, evaluation and text-rendering source.
- `work/studio37/`: later application, typography, scene, and geometry modules. The original build notes are included as historical information, not a guarantee that this subset builds alone.
- `measurements/`: preserved experiment results and model metadata.
- `examples/`: generated example images.

The original environment used Python, NumPy, OpenCV, Pillow, SciPy, ONNX Runtime and local model assets. Some source references additional workspace modules and external runtime dependencies absent from this snapshot. No private school documents, raw training photos, external model weights, executable binaries, caches, or API credentials are included. Dataset and third-party models have their own terms; no third-party weights or photos are redistributed here. Copyright and license terms for upstream assets remain with their respective authors. No new open-source license is assigned by this snapshot.

The author's role included choosing experiments and constraints, running training, reviewing outputs, identifying failures, and directing iteration. AI-assisted coding contributed to the implementation, model integration, debugging and measurement tooling.

## Known limitations

Text may be placed on the wrong face, reflections may be mistaken for geometry, and local generation quality is limited. The source snapshot requires additional dependencies and model files to reproduce full runs. Results must not be interpreted as a state-of-the-art comparison or a guarantee of OCR accuracy.
