# BrightWise-100M data sources and changes

The independent BrightWise run uses the [Simons architecture, training code and synthetic generators](https://github.com/Abel-ai-lab/Simons/tree/62d8a79dacca3db8f91c6c91ba786a9c6cc48782) by Abel AI Lab. See the included Apache-2.0 license and NOTICE for the upstream software.

## Simons-Pretrain

The [frozen selection](https://github.com/YimingWangMingle/Chaozhi-Brightwise-FM/blob/main/simons_files.json) includes training shards from 25 main and 29 covariate source directories in [abel-lab/Simons-Pretrain](https://huggingface.co/datasets/abel-lab/Simons-Pretrain/tree/19da009c79f88b5e5bc92f8efd34e55f276e007d). The folders include related collections and do not represent 54 independent domains. The original [dataset notices and attributions](https://huggingface.co/datasets/abel-lab/Simons-Pretrain/blob/19da009c79f88b5e5bc92f8efd34e55f276e007d/NOTICE.md) apply per source. Only the listed shards enter the sampler. No benchmark test files are imported. We have not independently established row-level disjointness across all datasets.

## Additional UCI sources

Each of the four original datasets is available through the [UCI Machine Learning Repository](https://archive.ics.uci.edu/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted selected columns into float32 multivariate Parquet records. All transformations below are by this project. The authors and UCI do not endorse this model.

| ID | Creators and original dataset | Processing and internal test split |
|---|---|---|
| 374 | Luis Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) | Drop rv1 and rv2. Reserve the last 4,032 ten-minute samples. Score Appliances. |
| 849 | A. Salam and A. El Hibaoui (2018), [Power Consumption of Tetouan City](https://doi.org/10.24432/C5B034) | Move the three zone power channels first. Reserve the last 4,032 ten-minute samples. Score those three channels. |
| 447 | Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze (2015), [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21) | Keep 7 channels at 100 Hz in independent 60-second cycles. Train on cycles 1–1,984 and score all 7 channels on cycles 1,985–2,205. |
| 322 | Jordi Fonollosa (2015), [Gas sensor array under dynamic gas mixtures](https://doi.org/10.24432/C5WP4C) | Keep the 16 sensor channels, exclude gas concentrations, average successive non-overlapping groups of 10 observations to nominal 10 Hz per experiment and discard incomplete groups. Reserve the final 10% of groups separately per experiment. |

The UCI datasets are used for historical observations only. Test data are stored outside the training roots. Internal holdouts measure performance later in the same observed systems. They cannot establish performance on unseen systems. For source code, configuration and reproducibility details, see the [project repository](https://github.com/YimingWangMingle/Chaozhi-Brightwise-FM).
