# Running the notebooks

Use a fresh Kaggle session per notebook. For training, use a CUDA-compatible PyTorch and TorchVision pair, select the available GPU IDs and install the chosen project's requirements under [Codes](../Codes/). Pretrained weights require a network connection or a populated model cache. Read the configuration cell before running the remaining cells. Use only trusted model archives.

| Workflow | Inputs and purpose |
|---|---|
| [01 · Data checks](01_data_checks/) | The dilation preflight takes LOCAL_ZIP and LOCAL_CSV or LOCAL_XLSX. Its exploratory split checks are separate from the paper's outer folds. The retrospective dataset audit requires saved baseline runs and original data paths in INPUTS. |
| [02 · Fixed splits](02_baselines/) | Set LOCAL_IMAGES and LOCAL_CSV for appearance or LOCAL_METADATA for dilation. Select one model for a trial run. Save the complete training ZIPs for later analysis. |
| [03 · Four-fold evaluation](03_cross_validation/) | Set LOCAL_IMAGES and LOCAL_METADATA. Use MODE="plan" to inspect assignments, "train" for fitting and "aggregate" for completed score archives. Keep the same plan across models. |
| [04 · Interpretation](04_interpretation/) | Set LOCAL_INPUT to the saved fixed-split model archives. Verify predictions before interpreting activation maps or feature embeddings. |
| [05 · Appearance robustness](05_robustness/) | Run image preparation with LOCAL_ARCHIVE_ZIP and LOCAL_DATASET_ZIP. Pass the prepared ZIP as LOCAL_IMAGE_ZIP and checkpoints via LOCAL_MODEL_ZIPS to inference. |
| [06 · Efficiency](06_efficiency/) | Configure LOCAL_ARCHIVE_DIRS or LOCAL_MODEL_ZIPS and any required LOCAL_DATASET_ZIPS. The reference hardware was a Tesla T4. |
| [07 · Source comparison](07_source_comparison/) | Set CATARACT_SEVERITY_IMAGES_ZIP and CATARACT_SEVERITY_CSV. The reported run used Swin-Small. ResNet50 is an optional additional run. |

## Source and input requirements

For 02 and 07, set SOURCE_ZIP to the absolute path of a ZIP with Codes/ directly at its root. The alternative Git checkout uses GIT_REF. Pin the published commit for an archival run. A GitHub download with an enclosing directory needs repacking for this ZIP loader.

The training workflows expect the original authorized image archives and metadata. The [public release](https://huggingface.co/datasets/Cataract-Difficulty/Cataract-Difficulty) uses remapped names and omits one shared frame. Preserve the cohort checks. For a public-subset study, generate new manifests and document the new membership and partitioning.

The dilation protocol links 21 pairs among 700 video identifiers, yielding 679 partitioning groups. These groups do not establish patient independence. The code includes pseudonymous recording assignments, linkage rules and ablation reference filenames and hashes for verification. Keep original images, generated panels, per-frame exports, credentials and model archives outside Git.
