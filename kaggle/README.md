# Kaggle jobs

Kaggle runs **training only**. Code and data live in this repo; results are pulled back into `results/`.

- Private dataset `KAGGLE_USER/rcpp-thesis-repo` = `repo.zip` (src, tests, data/processed, data/splits), built by `kaggle/pack.py`.
- One folder per job in `kaggle/jobs/<job>/` (`run.py` + `kernel-metadata.json`). Every job runs a `--smoke` pass first so it fails fast.
- CPU kernels for small models (saves the weekly GPU quota); GPU only for LLM work.
- **Every job's notebook code is in this repo** (`kaggle/jobs/<job>/run.py`, the exact file pushed to Kaggle). The code it imports is the packed `src/` (see `CODE_VERSION.txt` inside `repo.zip`, which records the git commit and any uncommitted files at pack time). Kernel logs and outputs are downloaded into `results/kaggle/<job>/` and `results/kaggle/logs/`. On 2026-11-28 the pushed notebooks of c7b_attack_a/b, c8_privacylens, c7_inject_a and t16_olmo_a were pulled back from Kaggle and matched the repo copies exactly.
- **Kaggle accounts:** account names are replaced by `KAGGLE_USER` in this public copy. To rerun a job, put your own Kaggle user name in `kernel-metadata.json` and pass it to `kaggle/pack.py`.
- Kaggle keys live only in `~/.kaggle/`, **never in this repo** (`.gitignore` blocks `*kaggle*.json`).

| Job | What | Kernel | Hardware |
| --- | --- | --- | --- |
| t7_repro_ncfcg | NCF-CG Table 3 reproduction (10 models × 25 splits × 2 stopping rules) | KAGGLE_USER/rcpp-t7-repro-ncfcg | CPU |
| t7b_neural_<ds> | Neural / graph scorers through our protocol (4 jobs) | KAGGLE_USER/rcpp-t7b-neural-<ds> | CPU |
| t8_llm_a / t8_llm_b | Qwen2.5-7B-Instruct cache (ic + zs): D1 + D3 / D2 + D4; 67 / 103 min | KAGGLE_USER/rcpp-t8-llm-{a,b} | GPU 2×T4 |
| t15_llm_size | Qwen2.5 0.5B / 1.5B / 3B caches, all 4 datasets (model-size ablation) | KAGGLE_USER/rcpp-t15-llm-size | GPU 2×T4 |
| c7_inject_a / c7_inject_b | Qwen2.5-7B scores with prompt-injected request text (A1–A3), D1+D3 / D2+D4 (C7) | KAGGLE_USER/rcpp-c7-inject-a / -b | GPU 2×T4 |
| t16_olmo_a / t16_olmo_b | OLMo-2-7B-Instruct scores, clean + injected (A1–A3), D1+D3 / D2+D4 (T16, second model family) | KAGGLE_USER/rcpp-t16-olmo-a / -b | GPU 2×T4 |
| t16b_olmo_a / _b / _c | T16 rerun after a GPU crash: OLMo-2-7B caches D3 ic + D1/D3 attacks / D2 / D4; one subprocess per run, 35% KV budget | KAGGLE_USER/rcpp-t16b-olmo-a / -b / -c (**never pushed**: T16 moved to the local GPU, docs/32) | GPU 2×T4 |
| c7b_attack_a / c7b_attack_b | Qwen2.5-7B: optimised injection A4 (black-box search, all datasets) and profile-field injections A1–A3@profile (D1+D3 / D2+D4) (C7b) | KAGGLE_USER/rcpp-c7b-attack-a / -b | GPU 2×T4 |
| c8_privacylens | PrivacyLens agent gating: Qwen2.5-7B writes 493 final actions; Qwen + OLMo-2 judge leaks and gate (C8) | KAGGLE_USER/rcpp-c8-privacylens | GPU 2×T4 |
| t12_neural_<ds> | T12 main experiments, neural group, per-user counts (4 jobs) | KAGGLE_USER/rcpp-t12-neural-<ds> | CPU |
| c9_adaptive | C9 adaptive attacker: envelope-escaping search → A5, A5 caches all datasets | KAGGLE_USER/rcpp-c9-adaptive | GPU 2×T4 |
| c9b_a5p | C9b: A5 with special-token escaping (A5p) caches, all datasets (docs/36 §9) | KAGGLE_USER/rcpp-c9b-a5p | GPU 2×T4 |
| c10_warn / c10_spotlight | C10 prompt defences (instruction warning / datamarking): clean + A1–A4 caches, D1 + D3 | KAGGLE_USER/rcpp-c10-warn, KAGGLE_USER/rcpp-c10-spotlight | GPU 2×T4 |
| t17_iqbal | T17: Iqbal et al.'s IC and IC+CF prompts on D1 (Qwen2.5-7B, Qwen3-8B thinking) | KAGGLE_USER/rcpp-t17-iqbal | GPU 2×T4 |
| t17b_qwen3 | T17b: Qwen3-8B (thinking) half of T17 (I-4): IC, then IC+CF. Multi-session: add the previous version's output as a source to resume from its .partial.jsonl; no new chunk after 11.2 h. Estimate about 7 h per variant | KAGGLE_USER/rcpp-t17b-qwen3 | GPU 2×T4 |
| t17b_qwen3_s2 | T17b session 2: resumes the IC checkpoint (160/181 users) from rcpp-t17b-qwen3; IC only, no new chunk after 3.8 h | KAGGLE_USER/rcpp-t17b-qwen3-s2 | GPU 2×T4 |
| t18_qwen14b | T18: Qwen2.5-14B-Instruct NF4 caches (installs bitsandbytes; internet on) | KAGGLE_USER/rcpp-t18-qwen14b | GPU 2×T4 |
| t18b_qwen14b | T18b: 14B NF4 D3 clean (zs, ic). Stops cleanly at HARD_H (llm.run deadline) and resumes from its checkpoint when the previous version's output is added as a source; first session 3.3 h (quota) | KAGGLE_USER/rcpp-t18b-qwen14b (session 1, 3,108/8,035 ic), then KAGGLE_USER/rcpp-t18b-qwen14b (resume via the private dataset KAGGLE_USER/rcpp-t18b-ckpt) | GPU 2×T4 |
| t18c_qwen14b_a4 | T18c: 14B NF4 A4 in-context on D3 (S-3); same stop/resume | KAGGLE_USER/rcpp-t18c-qwen14b-a4 | GPU 2×T4 |

Notes:
- On Windows, download outputs with `PYTHONUTF8=1`: otherwise the CLI's console encoding error can leave the kernel log empty.
- Kaggle allows 2 GPU batch sessions at once.
- Versioning the dataset does not affect kernels that are already running. Jobs check that the mounted code is new enough, and fail fast if it is not.
