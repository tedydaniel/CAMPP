# CAMPP with EXAONE-Tabular

This repository runs the pretrained EXAONE-Tabular classifier on CPU and
packages predicted probabilities for the six CAMPP tasks. The submission
uses the MetaPhlAn4 taxonomic profiles for every task.

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
Python 3.12. From this repository, run:

```sh
uv sync --locked
```

`pyproject.toml` and `uv.lock` define the virtual environment, including the
CPU build of PyTorch. The first inference run downloads the classifier
checkpoint to `.cache/huggingface/hub` and verifies its SHA-256. You can
provide the same file locally with `--weights path/to/checkpoint.safetensors`.

Place the [official CAMPP task downloads](https://campp.yassourlab.com/tasks/)
in a sibling `data/` directory. Use one folder for each of `crc`, `ghs`,
`ibd`, `scz`, `dm90`, and `dm7`. Each folder should contain
`<task>_train.csv` and `<task>_test.csv`. The optional HUMAnN3 pathway
profiles use the same names with `_pathways` before `.csv`.

## Reproduce the submission

```sh
uv run --locked exaone --task crc scz --dataset taxonomic
uv run --locked exaone --task dm7 dm90 ibd --dataset taxonomic --features 32 --ensemble-count 1
uv run --locked exaone --task ghs --dataset taxonomic --features 8 --ensemble-count 1 --query-batch-limit 2048
uv run --locked python make_submission.py
```

The resulting `results/campp-exaone.zip` contains exactly six root-level
files named `crc.csv`, `ghs.csv`, `ibd.csv`, `scz.csv`, `dm90.csv`, and
`dm7.csv`. Each file has the header `sample_id,prediction`. The prediction
column holds the probability of class 1. The packager checks the recorded
train and test file hashes and requires one probability per test sample
in the original test order. The example ZIP was used to check the CSV
structure. The filenames and row counts follow the current submission
instructions and downloaded test files.

## Inference protocol

Each run uses every official training row as the labeled context for
`EXAONETabularClassifier.fit`. This call fits preprocessing and stores the
context. The pretrained model weights stay frozen. Sample, subject, and
study IDs are excluded from model inputs. Features are ranked by ANOVA
F score on `log1p(10000 * abundance)` from training rows only. EXAONE receives
the original values of the selected columns. Feature selection and fitting
finish before the test CSV is read.

All runs use CPU float32, four threads, seed 0, and deterministic PyTorch
algorithms. CRC and SCZ use 64 features and two ensemble members. DM7, DM90,
and IBD use 32 features and one member. GHS uses eight features and one
member to fit the CPU budget. Its query batch holds all 1,140 test rows,
so one prediction call can reuse the same context. The official test files
contain features only. ROC AUC requires the separate test ground truth.

Each task writes a probability CSV and a JSON report with input and
checkpoint hashes, selected features, software versions, and runtime
settings. Reports are under `results/official/<task>/taxonomic/`, with the
default CRC report under `results/official/taxonomic/`.

## Upstream references

The repository installs the [LG AI Research EXAONE-Tabular runtime at commit d149d0f](https://github.com/LGAI-Research/EXAONE-Tabular/tree/d149d0f0441053f0cf6b2b45f4b2067a81619cf9)
as a pinned Git dependency. The code downloads weights from the pinned
[EXAONE-Tabular checkpoint revision](https://huggingface.co/LG-AI-Research/EXAONE-Tabular/tree/cc9242c2aaec27ebe0aea5cf6016260bd4e976a3).
The runtime and checkpoint are governed by their upstream licenses.
See the [EXAONE model card and license](https://huggingface.co/LG-AI-Research/EXAONE-Tabular#license)
and the [CAMPP benchmark documentation](https://github.com/yassourlab/CAMPP-benchmark).
