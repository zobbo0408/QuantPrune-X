# VGG16 analysis report

Generated CSV files are written to `data/`.

Expected final outputs:

- `ratio_sweep_summary.csv`
- `layer_mask_stats.csv`
- `prune_quant_overlap.csv`
- pilot and full layer-ablation CSV files
- combination-ablation CSV files
- `defense_ratio_sweep.csv`
- final `prediction_diagnostics.csv`
- final `activation_drift.csv`

After all experiments are complete, summarize validated results in
`FINAL_ANALYSIS.md`. Do not claim latency or storage improvements from Q-DQ;
the current quantization path materializes fake-quantized floating-point
weights rather than integer deployment kernels.
