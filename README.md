# Cataract appearance and pupil dilation from intraoperative images

[Dataset on Hugging Face](https://huggingface.co/datasets/Cataract-Difficulty/Cataract-Difficulty) · [Experiment guide](notebooks/) · [Results](results/) · [Training code](Codes/)

We study two visible features associated with cataract surgery difficulty. For **cataract appearance**, we classify low nuclear density, dense, mature and brunescent cataracts. For **pupil dilation**, we distinguish normal from poor dilation. Each prediction describes a single microscope frame. These experiments do not estimate surgical outcomes or overall case difficulty.

We compared 19 pretrained backbones on fixed, grouped splits. We then evaluated a CNN and a transformer selected by validation macro-F1 for each task using four outer folds. All frames from a partitioning group stayed together.

## Pooled out-of-fold macro-F1

| Evaluation | Frames | Groups | CNN | CNN score | Swin-Base | Difference |
|---|---:|---:|---|---:|---:|---:|
| Farabi appearance, three reference classes | 2,194 | 580 | EfficientNet-B1 | 85.50% | 88.55% | +3.05 pp |
| Multi-source appearance, four classes | 2,540 | 645 | EfficientNet-B1 | 85.89% | 89.21% | +3.32 pp |
| Pupil dilation, two classes | 3,081 | 679 | DenseNet-169 | 92.85% | 93.73% | +0.88 pp |

The Farabi analysis retains the four-class predictions. A brunescent prediction counts as an error on this subset. All brunescent reference frames in the full cohort came from public videos, so source and class are confounded. For dilation, the paired 95% interval includes zero. The measured difference does not establish a clear advantage.

## Verify the table on CPU

From the repository root in a fresh Python environment, run

```bash
python -m pip install -r requirements.txt
python scripts/evaluate.py
```

The [evaluation script](scripts/evaluate.py) uses grouped prediction counts. It requires no images, trained weights or network access after installation. See the [results guide](results/) for the bootstrap procedure and the distinction between pooled and fold-level scores.

## Run experiments

Start with the [notebook guide](notebooks/). The [appearance](results/severity_baseline.csv) and [dilation](results/poor_dilation_baseline.csv) benchmarks include validation and test metrics. Additional analyses cover Grad-CAM, t-SNE, source composition, masking, padding and inference speed.

The public dataset contains **2,539 appearance records and 3,080 dilation records**. One shared frame was withheld pending provenance confirmation. Public identifiers and file formats also differ from the original inputs. The archived training protocols check the original cohorts. A new run on the public subset is a separate experiment.

## Research context

Companion code for *Classification of Cataract Appearance and Pupil Dilation from Intraoperative Microscope Images*.

Yazdan Bayat · ARAS Laboratory · K. N. Toosi University of Technology

No software license has been assigned. Dataset, source video, model weight and third-party software terms apply separately.
