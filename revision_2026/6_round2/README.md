# Round-2 revision code

| Folder | Contents | Paper |
|---|---|---|
| `heldout_split/` | `NB8_blocked_split_test.ipynb` (Colab, set `SPLIT` and `RUN`), `heldout_compare.py`, `match.py` | Sections 3.6, 4.1 |
| `statistics/` | `r2_analyses.py`, `match.py` | Sections 4.2, 4.4, 4.6, 4.10 |
| `host_timing/` | `laptop_timing.py`, `live_check.py` | Sections 3.6, 4.3 |
| `oil_ageing/` | `oil_ageing_capture.py`, `oil_ageing_analyze.py`, `oil_stats.py`, `oil_fig3.py` | Sections 3.6, 4.4; Table 5; Fig. 11 |
| `industrial_test/` | `NB9_bench_r2b.ipynb` (Colab), `industrial_analysis.py` | Sections 3.6, 4.10 |

Data: dataset folder `revision_round2/`. Python ≥ 3.10 with numpy, pandas, scipy; notebooks use `ultralytics==8.4.183`.

```
python heldout_split/heldout_compare.py <data>/revision_round2/heldout_runs
python statistics/r2_analyses.py --nb6 <supplementary-trial logs> --sup ../5_supplementary_trials --speed_cells ../6_figures/speed_cells_wilson.csv --cv <data>/revision_round2/cv_fold_predictions
python oil_ageing/oil_stats.py <data>/revision_round2/oil_ageing/oil_ageing_detections.csv
python oil_ageing/oil_fig3.py stain_02 Fig11.tiff 600 <data>/revision_round2/oil_ageing
python industrial_test/industrial_analysis.py <data>/revision_round2/industrial_test
```

Bootstrap intervals in `heldout_compare.py` may differ from the paper in the third decimal. Scripts were prepared with the assistance of Claude (Anthropic) and checked by the authors.
