# Allow, ask or deny: per-user risk control for AI agent permission decisions

Code, data splits and results for the paper *Allow, ask or deny: per-user risk control for AI agent permission decisions* (under review).

An AI agent that acts for a user must decide, for each request to share personal data, whether to **allow** it, **deny** it, or **ask** the user. This repository calibrates two score thresholds with conformal risk control, treating the **user** as the unit. Each new user's expected false-allow rate is then at most α, and the expected false-deny rate is at most β. The method wraps any scorer: feature models, collaborative filtering, graph models, LLM token probabilities, or hybrids.

## Layout

| Folder | Contents |
| --- | --- |
| `src/calib/` | Calibration rules: per-user CRC (`crc.py`) and the baselines (`baselines.py`) |
| `src/models/` | Scorers (feature, neural and graph, LLM, hybrid), prompt-injection attacks and the adaptive attack search |
| `src/data/` | Dataset loaders, the common decision schema and the user splits |
| `src/eval/` | Per-user metrics, the evaluation protocol and the statistics (cluster bootstrap, Holm) |
| `src/experiments/` | One script per experiment; the main comparison is `t12_main.py` and `t12_analysis.py` |
| `kaggle/` | GPU jobs (`kaggle/jobs/<job>/run.py`) as they were run on Kaggle |
| `data/raw/` | The four public datasets, each with its licence and source note |
| `data/splits/` | The 25 fixed user splits (5 seeds × 5 folds) for each dataset |
| `results/` | Outputs of every run, including the per-setting tables behind the paper |
| `tests/` | Unit tests |

## Setup

Python 3.10. Install the dependencies:

```
pip install -r requirements.txt
```

The LLM scorers need a GPU; the other scorers run on a CPU.

## Running

```
python -m pytest -q                                                    # unit tests
python -m src.experiments.t12_main --group cheap --dataset wu_iqbal --smoke   # quick check
python -m src.experiments.t12_main --group cheap --dataset wu_iqbal          # main comparison, one group
python -m src.experiments.t12_analysis                                  # tables and tests -> results/t12/analysis
```

Each experiment script describes its own options in its header.

## Data

| ID | Dataset | Licence |
| --- | --- | --- |
| D1 | AI-agent data access permissions (Wu et al., IEEE S&P 2026) | CC BY 4.0 |
| D2 | CIDER (Guo et al., 2026) | MIT |
| D3 | LLM health consultation (Liu et al., IEEE S&P 2025), via PrivacySIM | CC BY 4.0 (PrivacySIM) |
| D4 | LLM chatbot privacy norms (Tran et al., AIES 2025), via PrivacySIM | CC BY 4.0 (PrivacySIM) |

Copies are redistributed under their original licences; see `data/raw/*/LICENSE`, `SOURCE.md` and `THIRD_PARTY_LICENSES.md`. Please cite the original papers when you use the data.

## Attack texts

The prompt-injection texts used in the experiments, including the adaptive attack found by search, are in `src/models/`. They are released so that the results can be checked and defences compared, as is common in prompt-injection research.

## Notes

Kaggle account names are replaced by `KAGGLE_USER`. To rerun a Kaggle job, put your own account name in its `kernel-metadata.json`.
