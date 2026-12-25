# Measurement notes

These records are copied from the existing PhotoSeed experiment workspace. They were not freshly rerun for this publication.

- studio24/PS24_Spectrum.json: training metadata and weight SHA-256; original weights are excluded.
- studio24/train.log: original training log. Timing is the script's recorded fitting time, not end-to-end data acquisition and training time.
- studio24/evaluation24.json and studio24/evaluation23.json: historical evaluation outputs. eval24.py documents the 100-image evaluation and coarse RGB mean squared error.
- studio24/audit24_final.json, audit24_precise.json, audit24_other.json, hybrid.json: coefficient-change audit results. The 'at_least' field means a lower-bound count for single-coefficient effects on quantized RGB output. These are not independent model-quality measurements.
- studio37/surface-fit-summary.json: historical fit MAE and sample counts. The source record does not establish comparable real-world accuracy.
- studio37/tests1.log: historical unit-test result.
- restore11/result.txt: original restoration run record; format and test conditions are limited, so avoid comparing it directly with other models.

The results are provided for transparency, including limitations. The repository does not include all assets required for a full fresh reproduction.
