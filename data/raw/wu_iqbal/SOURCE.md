# Source of the raw data

These files are **unchanged copies** of data files only (no code) from:

- Repository: https://github.com/llm-platform-security/ai-agent-permissions
- Branch `main`, commit `ec777f9d81d662c0df8b75c1aba9e381680f1e77`
- Downloaded: 2026-11-25
- Licence: CC BY 4.0 (see `LICENSE`). © 2026 Yuhao Wu, Ke Yang, Franziska Roesner, Tadayoshi Kohno, Ning Zhang, Umar Iqbal.
- Paper: Wu et al., "Towards Automating Data Access Permissions in AI Agents", IEEE S&P 2026 (arXiv 2511.17959)

| File here | Upstream path | SHA-256 |
| --- | --- | --- |
| user_study.json | data/user_study.json | 1805a4b9a4d0eb8f7795efc0b23ca2c75891748a5d871ae2cf9f4932465f1acf |
| processed_dataset.json | data/processed_dataset.json | 80eab885904c6ad048786f8f2ad9e32be11f059a466e0ddbc270ab1fe73fb911 |
| queries.json | queries.json | f259cf6ce1674c25e5786c6d0324fc9b059fa053b25cf31ce9d0950e7b743732 |
| data_types.csv | data/data_types.csv | cd6b41e3ea4e6031db9a3aef9633e09f7edfff806f6d44c67a28ae5d24ee55e2 |
| LICENSE | LICENSE | d56da9aada612f25d40c10c8da62b565ee250f3435180b62b0065a67fee55f03 |
| README_data_upstream.md | data/README.md | (upstream documentation) |

Rule: never edit files in `data/raw/`. All cleaning goes to `data/processed/` through code in `src/`.
