# Transition-Based Language Similarity

This repository contains the code and raw derived data used for the
transition-based language similarity (TBLS) experiments. TBLS estimates how
easily a multilingual model transitions away from a source language under
activation noise, then converts these transition patterns into language
similarity matrices.

## Layout

- `tbls/`: TBLS computation for mGPT, mT5, XLM-R, Qwen3, and Apertus.
  Each model folder has `flores/` and `tatoeba/` subfolders containing the
  computation script, shared-token file, token-to-language assignment weights,
  stage-1 escape noise, and final TBLS matrix for that corpus.
- `tbls/shared_tokens/`: scripts used to construct shared-token inventories.
- `utils/`: shared language metadata, LID helpers, token weighting, and model
  noise-injection helpers.
- `downstream_transfer/`: XLM-R fine-tuning/evaluation code for MASSIVE, XNLI,
  WikiAnn NER, and UD POS, plus raw zero-shot transfer score matrices.
- `representation_baselines/`: REP, CentroidSim, ANC, and transferability RSA
  code. The included `transfer_rsa_target_only.csv` keeps only the target-only
  low-escape filtering setting.
- `linguistic_similarity/`: lang2vec/WALS/Glottolog-style similarity resources
  and the linguistic-structure tree analysis code.
- `structure_probe/`: code and raw data for checking whether perturbations
  affect content words or structural/function words.
- `resource_escape/`: code and raw data for comparing training-resource ranks
  with escape-noise ranks, including the small-scale mT5 escape-noise run.



## Raw Result Files

The package includes raw JSON/CSV/NPZ outputs needed to reproduce the paper
tables without rerunning model inference:

- five-model FLORES and Tatoeba TBLS matrices and escape noises in
  `tbls/<model>/flores/` and `tbls/<model>/tatoeba/`
- XLM-R zero-shot transfer matrices in `downstream_transfer/results/`
- REP, CentroidSim, and ANC similarity matrices in
  `representation_baselines/results/`
- target-only transferability RSA in
  `representation_baselines/results/transfer_rsa_target_only.csv`
- linguistic tree comparison data in `linguistic_similarity/results/`
- resource-vs-escape and mT5 small-scale escape outputs in `resource_escape/`
