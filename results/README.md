# Reading the results

## Fixed split

The [appearance](severity_baseline.csv) and [dilation](poor_dilation_baseline.csv) tables contain one row per backbone, sorted by validation macro-F1. The test sets contain 381 and 441 frames respectively. Each table uses the same 19 backbones. The two extra dilation runs, ViT-B/32 and DeiT-Small-Distilled, fall outside this comparison.

## Four-fold evaluation

| Task | Pooled predictions | Individual folds | Mean and standard deviation |
|---|---|---|---|
| Appearance | [Pooled](severity_pooled_metrics.csv) | [Folds](severity_per_fold_metrics.csv) | [Summary](severity_fold_mean_sd.csv) |
| Dilation | [Pooled](poor_dilation_pooled_metrics.csv) | [Folds](poor_dilation_per_fold_metrics.csv) | [Summary](poor_dilation_fold_mean_sd.csv) |

Select test rows for outer-fold performance. Pooled macro-F1 uses combined confusion counts. Averaging the four fold scores gives each fold equal weight and can produce a different value. Baseline and cross-validation scores use fractions.

[Paired counts](paired_counts.csv) aggregate the two models' decisions by task, fold, numbered group and reference class. Each row represents the number of frames with the given pair of decisions. Group numbers are local to a task. The Farabi flag selects appearance frames for the three-reference-class analysis. The CNN is EfficientNet-B1 for appearance and DenseNet-169 for dilation.

The [CPU script](../scripts/evaluate.py) samples groups with replacement within each outer fold, preserving paired decisions. It uses 10,000 replicates and seed 42 for appearance followed by dilation, resetting the seed for Farabi. Differences are Swin-Base minus CNN in percentage points. The intervals condition on the fitted checkpoints.

| Cohort | Manuscript 95% interval | Independent computation from counts |
|---|---:|---:|
| Farabi appearance | 1.33 to 4.79 | 1.35 to 4.78 |
| Multi-source appearance | 0.44 to 7.21 | 0.45 to 7.19 |
| Dilation | −0.22 to 1.97 | −0.22 to 1.97 |

All six point estimates agree to two decimal places. The original bootstrap draw sequence was unavailable. The recomputed interval endpoints differ by up to 0.02 percentage points at the displayed precision.

## Additional experiments

- [Source comparison](source_comparison.csv) reports fixed-split Swin-Small experiments. The farabi3 preset trains a three-class model and scores 87.81% macro-F1 on 329 frames. The main Farabi analysis uses 2,194 out-of-fold frames from four-class models.
- [Robustness summary](ablation_paper_table.csv), [class metrics](ablation_per_class_metrics.csv) and [paired intervals](ablation_paired_video_bootstrap_intervals.csv) compare the original input, padding removal, text masking and both modifications at inference. These tests quantify sensitivity to specific changes. They cannot establish which visual cues caused a prediction.
- [Efficiency](efficiency.csv) reports 19 models × two tasks × two precision modes on a Tesla T4 at 448 × 448 and batch size one. Each row covers three repeats of 300 timed iterations after 50 warm-up iterations per repeat. Timing repetitions reuse inputs. They do not represent independent clinical cases.

Columns ending in _pct use percentages. Columns ending in _pp use percentage points.
