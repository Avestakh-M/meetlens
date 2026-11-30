# MeetLens

[![tests](https://github.com/Avestakh-M/meetlens/actions/workflows/tests.yml/badge.svg)](https://github.com/Avestakh-M/meetlens/actions)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Avestakh-M/meetlens/blob/main/notebooks/01_full_pipeline_colab.ipynb)

A six-layer speech pipeline for meetings, plus a big-data evaluation layer
(distributed runtime, Parquet storage, statistical analysis).

## Six layers (`meetlens/layers/`)
| Layer | Module | Role |
|---|---|---|
| L1 Preprocessing | `l1_preprocess.py` | 16 kHz mono decoding, Silero VAD, speech ratio |
| L2 ASR | `l2_asr.py` | faster-whisper (offline), word timestamps, ASR confidence |
| L3 Diarization | `l3_diarization.py` | pyannote 3.1, word→speaker assignment, DER |
| L4 Summarization | `l4_summarization.py` | multilingual mT5, map-reduce for long transcripts |
| L5 Explainability | `l5_explainability.py` | evidence trace (summary sentence → speaker/time/text), review flag |
| L6 Distributed runtime | `distributed.py` | Ray workers run L1+L2 over shards, write Parquet partitions |

`meetlens/pipeline.py` runs all layers on one meeting and records **per-layer latency**.

## Evaluation layer
`manifest.py` (corpus metadata → Parquet) → `distributed.py` (full-corpus run) → `analytics.py`:
corpus WER with speaker-level bootstrap CI, WER by duration/gender, error concentration across speakers,
top word errors, Spearman correlations, Amdahl fit (workers) and linear fit (data volume).

## Quick start (Colab)
Open the badge above → set **T4 GPU** → run the notebook top to bottom.

## Quick start (local)
```bash
pip install -e ".[speech]"
python -m meetlens manifest
python -m meetlens scaling --hours 1 --workers 1 2 4
python -m meetlens volume --workers 2 --hours-list 0.25 0.5 1 2
python -m meetlens full --workers 2
python -m meetlens analyze && python -m meetlens figures
HF_TOKEN=... python -m meetlens meeting --synthetic
HF_TOKEN=... python -m meetlens meeting --audio my.wav --language fa
pytest -q tests
```
Results land in `results/` (`json/`, `parquet/`, `figures/`); override the location with `MEETLENS_HOME`.

## Persistence and re-running
Every stage decides from the results already saved on disk (not from notebook memory):
`manifest` skips an existing manifest, `scaling`/`volume` skip finished (workers, hours) entries, `full` resumes from
the Parquet partitions already written. If you change the model or subset, old results are archived (`*.old1.json`) or
the run is refused instead of silently mixing experiments; use `--force` to redo a stage. Set `MEETLENS_RESULTS`
(results), `MEETLENS_CACHE` (dataset tarball) and `HF_HOME` (model downloads) to a persistent folder such as Google Drive.
Installing packages is the only step that must be repeated after a Colab runtime reset.

## Scope and limitations
Not implemented: streaming ASR, DiCoW/STNO masks, RAG-based summarization, bilingual normalization,
overlapping-speech handling, AMI and Persian benchmarks. The synthetic meeting (`--synthetic`) has no
overlapping speech, so its DER is optimistic. Scalability is measured on a single shared GPU; any projection
to larger volumes is a linear extrapolation from the fitted model.

## Troubleshooting
- `libcublas`/`libcudnn` error: `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`, then restart the runtime.
- GPU out of memory: use fewer workers.
- pyannote 401/403: accept the model terms on Hugging Face and set `HF_TOKEN`.

## License
MIT
