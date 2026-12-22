# Training implementations

| Project | Entry point | Scope |
|---|---|---|
| [Universal_Severity_Comparisons](Universal_Severity_Comparisons/) | [Appearance benchmark](../notebooks/02_baselines/train_severity_baselines.ipynb) | Four-class training |
| [Universal_Poor_Dilation_Comparisons](Universal_Poor_Dilation_Comparisons/) | [Dilation benchmark](../notebooks/02_baselines/train_poor_dilation_baselines.ipynb) | Binary training and linked recording assignments |
| [Swin_Small_Comparisons](Swin_Small_Comparisons/) | [Source comparison](../notebooks/07_source_comparison/) | Training cohort and color correction experiments |

Each directory contains its own cataract_swin package, configs, requirements and tests. Run commands from the chosen project directory in a separate process to avoid importing another project's package. Keep these paths intact because the notebooks use them for sparse checkout and ZIP extraction.

The [four-fold notebooks](../notebooks/03_cross_validation/) embed their own SHA-256-checked trainer snapshots. The standalone baseline implementations are compatible source snapshots. Their identity to the exact historical training commits has not been established.
