# BrightWise-100M upstream source

BrightWise-100M uses the Simons architecture and training implementation from [Abel AI Lab](https://github.com/Abel-ai-lab/Simons/tree/62d8a79dacca3db8f91c6c91ba786a9c6cc48782), pinned to commit `62d8a79dacca3db8f91c6c91ba786a9c6cc48782`.

The files under `vendor/simons/` are unmodified upstream source, training configurations, scripts, documentation, license and attribution notices. The BrightWise training configuration, data preparation, evaluation and launch code are maintained separately. See [LICENSE](vendor/simons/LICENSE) and [NOTICE](vendor/simons/NOTICE).

The training corpus includes selected public [Simons-Pretrain sources](https://huggingface.co/datasets/abel-lab/Simons-Pretrain/blob/19da009c79f88b5e5bc92f8efd34e55f276e007d/NOTICE.md) and additional public UCI time series. Each dataset retains its own license and attribution requirements. Raw data and checkpoints are excluded from this code repository.
