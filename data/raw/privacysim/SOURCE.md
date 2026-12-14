# Source: PrivacySIM

Unchanged copies from the Hugging Face dataset `jamesflemings/PrivacySIM`, revision `5de159f00bfac2ca2e7f4a50698ead7baf16d6bd`, downloaded 2026-11-25. Combined licence **CC BY 4.0**. Per-row licences follow each source study (see `THIRD_PARTY_LICENSES.md`, which must be kept).

Paper: Flemings & Annavaram. "PrivacySIM: Evaluating LLM Simulation of User Privacy Behavior." arXiv 2605.12147 (NeurIPS 2026 E&D).

| File | SHA-256 |
| --- | --- |
| full_dataset.csv (2,000 users) | 7e95f9ee859240e97c0588a8f765c3682cc93be030aa3d71b06dded7cfd77095 |
| dataset.csv (1,000-user sample) | 24a234a967c25310e929c54bb8c2ae46b7e26e1282b83b5a2a752aaeec733f26 |
| THIRD_PARTY_LICENSES.md | 8fd8a1a7ba312410ddc9ab3094a0438e938934168cae0444b33d71daa921fff4 |
| README.md | 7668cd81912888ba534dafa8e0238e8de82cd483dda77c2ded3bdcaa326b68b1 |
| croissant.json | 3527f51df7ecdbb79a2b8e433122efd3944e7474a23c2dfe5e783298dc5e3b8c |

**Subsets we use** (cite the original studies):

| `domain` | Original study | Licence | Users |
| --- | --- | --- | --- |
| LLM healthcare consultation | Liu, Hu, Zhou, Tang, Cai, IEEE S&P 2025 | MIT | 846 |
| LLM chatbot | Tran et al., "Understanding Privacy Norms Around LLM-Based Chatbots", AIES 2025 | CC0 1.0 | 300 |

Not used: `AI agent permissions` (the same study as our main benchmark, 10 items per user only), `Chatbot group chat` (attitude statements, not decisions) and `LLM conversational agents` (self-reported sharing frequency, not decisions).
