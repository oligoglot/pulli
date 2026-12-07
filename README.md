# Project Pulli (புள்ளி)

Code, benchmarks and per-item results for

> BalaSundaraRaman Lakshmanan. 2026. *Project Pulli: Grounding Edge-Scale Pan-Indic Transliteration with
> Classical Phonotactics and In-the-Wild Golden Diagnostics.* Global South AI Workshop at the 40th Conference
> on Neural Information Processing Systems (NeurIPS 2026), Sydney. Non-archival.

The camera-ready paper is in `paper/paper_b_pulli/camera_ready/main.pdf`. All results are reported there; apart
from model size and latency, this README does not restate them.

## Overview

Pulli (புள்ளி) is an edge-first phonetic transliteration and entity search engine, designed for smart TVs,
voice remotes and streaming devices. It converts Romanised input (Tanglish, Manglish and their equivalents)
into native script for eight Indian languages: Tamil, Malayalam, Telugu, Kannada, Hindi, Marathi, Bengali and
Gujarati. A lexical tier (a prefix trie with phonotactic and contextual disambiguation) answers known words and
titles in well under a millisecond; a compact neural model of about 11.3M parameters handles the rest, at
19.1 ms per word in the paper's latency measurement.

The name comes from the Tamil diacritic puḷḷi (புள்ளி), which marks a consonant with no following vowel.
Written over the first of two identical consonants, it gives the geminates and clusters that decide how a
stop is pronounced. Pulli's aim is transliteration search that is fast and predictable on small devices,
without calling a large, unconstrained language model.

## What is in this release

| Path | Contents |
| :-- | :-- |
| `src/pulli/` | Trie, phonetic lattice, phonotactic engine, morphology and contextual disambiguation |
| `src/pipeline/` | Scripts that build the lexicon resources from their sources |
| `pulli/` | The routed system that combines the lexical tier with the neural models |
| `models/` | Small lexical resources: tier-1 trie, bigram priors, ambiguity index (6 MB) |
| `benchmarks/` | Benchmark construction and evaluation scripts; the 5,000-item macro benchmark, the audited 216-item in-the-wild suite and the Aksharantar holdout, with per-item predictions and correctness |
| `scripts/` | Latency measurement, regression gate, training and export scripts |
| `tests/` | Unit and regression tests |

## What is not included, and why

- **Neural model code and weights.** The sequence-to-sequence models (A0 to A3) are defined and trained in the
  companion repository [oligoglot/valimeli](https://github.com/oligoglot/valimeli). Scripts that load them
  expect a checkout at `../valimeli` and PyTorch. The checkpoints are not part of this release.
- **Generated lexicons.** `data/lexicon/*.json.gz` are built by `src/pipeline/` from etymological dictionaries
  and transliteration corpora; the largest is about 140 MB. They are not redistributed. Without them, 24 of the
  25 tests pass; `test_golden_216_no_regressions` needs them.
- **Commercial API outputs.** The paper compares Pulli with Sarvam AI and Microsoft Azure transliteration. The
  collection scripts are included (they read `SARVAM_API_KEY` and `AZURE_TRANSLATOR_KEY`,
  `AZURE_TRANSLATOR_ENDPOINT` and `AZURE_TRANSLATOR_REGION` from the environment or a `.env` file), but
  the raw API responses are not. The per-item tables keep each system's correct/incorrect flag, so the
  accuracy comparisons and paired McNemar tests against both services can be recomputed.

## Quick start

```bash
pip install -r requirements.txt
PYTHONPATH=src:. python3 demo.py                      # lexical tier, no PyTorch needed
PYTHONPATH=src:. python3 -m unittest discover tests
```

## Data sources

Benchmark items are drawn from Aksharantar (Madhani et al., 2023; CC BY 4.0) and from Romanised text curated and
reviewed for the in-the-wild suite. Please cite the original datasets as well as this work.

## Licence

See `LICENSE`. In short: source code is under the PolyForm Noncommercial License 1.0.0; original benchmark
annotations are under CC BY-NC 4.0, and material derived from Aksharantar, Dakshina or Lingua Libre keeps its
upstream licence. Commercial rights are reserved; for commercial licensing, contact the author.

## Citation

```bibtex
@inproceedings{lakshmanan2026pulli,
  author    = {Lakshmanan, BalaSundaraRaman},
  title     = {Project {P}ulli: Grounding Edge-Scale Pan-Indic Transliteration with Classical Phonotactics
               and In-the-Wild Golden Diagnostics},
  booktitle = {Global South AI Workshop at the 40th Conference on Neural Information Processing Systems
               (NeurIPS 2026)},
  address   = {Sydney, Australia},
  year      = {2026},
  note      = {Non-archival}
}
```
