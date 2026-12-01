# COMP-664-Final — Answer-Order Bias in LLMs

Can a learned pairwise judge stay consistent when the two candidate answers
are swapped without losing agreement with human preferences? We compare
three judges built from the same base model (Qwen3.5-2B variant):

1. **Standard pairwise judge** — one ordering per pair.
2. **Swap-augmented pairwise judge** — both orders, label flipped (fix bias via
   *data augmentation*).
3. **Shared scorer** — scores each answer independently and compares; order
   invariance is enforced *architecturally*.

Training: **HelpSteer2** preference annotations. External eval: **LLMBar**
(Natural + Adversarial).

## Experiment Commands

Run these commands from the repository root. Install a PyTorch build compatible
with your GPU first, then install the remaining dependencies and prepare the data:

```bash
python -m pip install -r requirements.txt -r requirements-training.txt
python scripts/build_unified_dataset.py
```

Data is written to `data/unified/{train,validation,eval}.jsonl` by default;
`ORDERBIAS_UNIFIED_DIR` overrides that location. Training and checkpoint selection
use HelpSteer2 train/validation; LLMBar is reserved for external evaluation.

Train each condition in a separate, new output directory:

```bash
python scripts/train_judge.py --model-config configs/models/qwen35_08b.yaml --experiment-config configs/experiments/pairwise.yaml --device cuda:0 --output-dir outputs/standard
python scripts/train_judge.py --model-config configs/models/qwen35_08b.yaml --experiment-config configs/experiments/pairwise_swap.yaml --device cuda:0 --output-dir outputs/swap
python scripts/train_judge.py --model-config configs/models/qwen35_08b.yaml --experiment-config configs/experiments/shared_scorer.yaml --device cuda:0 --output-dir outputs/scorer
```

Use `qwen35_2b.yaml` for the larger backbone. Model/tokenizer assets download
automatically; add `--local-files-only` when they are already cached. Settings
merge as defaults → model YAML → experiment YAML → optional `--overrides run.yaml`.
The checked-in settings are starting configurations; exact settings for the
reported runs will be added separately. See [configuration details](configs/README.md).

The trainer uses a fixed optimizer-step budget, validates periodically, and
selects the checkpoint with the lowest validation NLL. Each run's `summary.json`
identifies its best checkpoint; `final/` holds the final-step checkpoint, and
`metrics.jsonl` records training and validation metrics. See the
[training guide](src/orderbias/training/README.md) for preprocessing, artifacts,
and checkpoint loading.

Once both-order prediction JSONLs for the standard and swap-augmented judges
are available, compute comparison metrics and plots with:

```bash
python scripts/compute_metrics.py --pred-dir data/predictions --hs2-val data/unified/validation.jsonl --out-dir results/metrics
```

This metrics script consumes existing predictions; it does not generate them
from checkpoints. Its module docstring describes the expected prediction files.

## On Longleaf
See `cluster/README.md`. In short: `source cluster/modules.sh` to set
cluster paths + modules, then run the same scripts.
