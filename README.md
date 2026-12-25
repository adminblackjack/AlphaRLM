# AlphaRLM: Aligning Language Models for Literature-Grounded Symbolic Factor Discovery

[Paper](https://arxiv.org/abs/2610.14959) · [PDF](https://arxiv.org/pdf/2610.14959) · [Quick start](#quick-start-on-cpu) · [Citation](#citation)

**AlphaRLM** trains language models to turn ideas from financial research into executable stock factors. It starts from a paper’s title and abstract, without requiring a seed factor.

Our method combines two ideas:

- **Literature-Guided Operator Assembly (LEGO).** The model translates a research hypothesis into a formula using a specified set of market variables and Qlib operators.
- **Reinforcement learning with market feedback.** DAPO rewards formulas that run on historical data and separate stocks by subsequent returns, even when the relationship between factor values and returns is non-monotonic.

The paper evaluates AlphaRLM on the CSI 300, CSI 1000 and S&P 500. This repository provides a reference implementation of prompt construction, Qlib rewards and DAPO training with [verl](https://github.com/verl-project/verl) and SGLang.

To respect copyright and data licensing terms, we do not redistribute the literature corpus or market data used in the paper. To protect proprietary trading strategies, we also exclude model weights, factor libraries and the code for combining factors and running backtests.

The demo uses fictional abstracts and synthetic market data so you can run the training workflow without access to the original datasets. It does not reproduce the returns reported in the paper.

## Quick start on CPU

Run from the repository root with Python 3.10 and Bash. The dry run previews the training command without GPUs, model weights or verl.

```bash
python3 -m pip install -r requirements.txt
python3 -B test_example.py
export RUN_DIR="$(mktemp -d)"
python3 -B prepare.py --output "$RUN_DIR"
DRY_RUN=1 bash run_dapo_8B.sh --smoke
```

This creates `train.parquet` (20 prompts), `valid.parquet` (4 prompts) and a synthetic Qlib provider in `$RUN_DIR/demo_market/`.

## Use your own data

### Papers

[prepare.py](prepare.py) uses a template adapted from the paper's “Alpha mining prompt”. It combines the [Qlib expression rules](qlib_rules.md) with a paper title and abstract. Supply one JSON object per line:

```json
{"title":"Volume shocks","abstract":"We examine whether a sudden increase in trading volume predicts next-day returns."}
```

Use at least 10 records for a full generation batch. The last 20% are held out for validation.

```bash
export RUN_DIR="$(mktemp -d)"
python3 -B prepare.py --input /path/to/papers.jsonl --output "$RUN_DIR"
```

### Market data

Custom papers still use synthetic data by default. To use your own prices, set `QLIB_PROVIDER` to the absolute path of a **training-only** Qlib provider accessible to all workers. It must contain:

- `calendars/day.txt` and `instruments/all.txt`, with at least one instrument covering the first 504 sessions.
- Daily open, high, low, close, volume and VWAP under `features/`.

## Train on four GPUs

The Qwen3-8B training scripts provide a single-node, four-GPU reference configuration. Some hyperparameters differ from those used in the paper's 8 × NVIDIA A100 experiments. See the [paper appendix](https://arxiv.org/html/2610.14959v3) for the original settings.

Install Ray, PyTorch, SGLang and verl in addition to the CPU dependencies. The launcher targets verl’s `0.8.0.dev` layout with `recipe/dapo/main_dapo.py` and `reward.custom_reward_function`.

PyQLib 0.9.6 uses Python `eval` to parse model output **before** validity checks. Isolate reward workers and restrict their access to the required inputs.

Keep `RUN_DIR` from the preparation step and set absolute paths to verl and the model:

```bash
export VERL_ROOT=/path/to/verl
MODEL_PATH=/path/to/Qwen3-8B bash run_dapo_8B.sh --smoke
```

`--smoke` requests one training step without saving checkpoints. For a full run, prepare the data in a persistent `RUN_DIR` outside the repository and omit `--smoke`. Keep logs and checkpoints private.

## Reward

[reward.py](reward.py) scores the last factor assignment in each response, for example:

```python
field = "Corr(Delta(Log($volume), 5), $close / $vwap, 20)"
```

- **FCV** is 1 for an executable factor that passes the historical validity checks. The scorer checks that adding 1, 5, 21 or 252 trading sessions leaves earlier values unchanged. Invalid expressions score zero.
- **TMB** measures return separation without assuming a monotonic relationship. Stocks are ranked by factor value each day and split into up to 100 quantile groups. Returns (`close[t+2] / close[t+1] − 1`) are pooled across dates within each group.

```text
TMB = 100 × (highest group mean return − lowest group mean return)
score = FCV + 4 × TMB
```

This example uses uncapped TMB. DAPO applies its length penalty separately.

## Qlib reward configurations

The [CSI 300](config/qlib_config_reward_csi300.yaml) and [S&P 500](config/qlib_config_reward_sp500.yaml) configurations use [CustomAlphaVrule](qlib_custom_class.py). The standalone training demo does not load these files.

To use either configuration, set `fields` to a list of Qlib expressions and adjust the instrument universe and dates to your provider. The handler names the factors `alpha0`, `alpha1`, … in input order and computes the forward return as `LABEL0`.

**For TMB, use raw forward returns (`LABEL0`) from the inference view (`DataHandlerLP.DK_I`).** The learning view (`DK_L`) applies `CSRankNorm` to the labels, replacing returns with normalized ranks. The YAMLs retain `learn_processors` only for compatibility with downstream learning workflows.

## Citation

If you use AlphaRLM in your research, please cite our paper:

```bibtex
@misc{huang2026alpharlm,
  title         = {{AlphaRLM}: Aligning Language Models for Literature-Grounded Symbolic Factor Discovery},
  author        = {Jie Huang and Yuecheng Hong and Yao Chen and Hao Zhong and Linfeng Xiao and
                   Xudong Liu and Qiang Ye and Hao Xia and Jianxuan Xin},
  year          = {2026},
  eprint        = {2610.14959},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2610.14959}
}
```

## License

This repository is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). We welcome noncommercial research, replication and educational use. For commercial licensing inquiries, including proprietary trading and commercial investment research, please contact the authors.
