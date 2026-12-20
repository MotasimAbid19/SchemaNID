<div align="center">

# SchemaNID

### A Schema-Aware Attention Architecture for Network Intrusion Detection

**Motasim Abid · Mahmudul Hasan · Muhammad Shafayat Oshman**

North South University, Dhaka, Bangladesh

*2026 IEEE International Conference on Communication, Networks and Satellite (COMNETSAT)*
*Manado, Indonesia, December 3–5, 2026*

[![tests](https://github.com/MotasimAbid19/SchemaNID/actions/workflows/tests.yml/badge.svg)](https://github.com/MotasimAbid19/SchemaNID/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![Release](https://img.shields.io/github/v/release/MotasimAbid19/SchemaNID)](https://github.com/MotasimAbid19/SchemaNID/releases)

[Paper (IEEE Xplore, coming soon)](#citation) · [Slides](assets/SchemaNID_COMNETSAT2026_slides.pdf) · [Results](#results) · [Citation](#citation)

</div>

---

## Abstract

Network intrusion datasets differ in their feature names, types, and number of
columns. These differences make it difficult to apply a model trained on one
dataset to another. We present SchemaNID, a schema-aware attention architecture
for flow-based intrusion detection. Each feature becomes a token that combines
its value, presence, type, network concept, and name identity. Two Transformer
layers learn relationships among the tokens, and masked mean pooling forms a
flow representation from the available features. We evaluate the model on four
public datasets using in-domain tests and 12 source-only cross-domain transfer
directions. Target records, labels, and fitted statistics are excluded from
training and model selection. SchemaNID reached an average in-domain Macro F1
of 0.9770, ranking second among five models. It achieved the highest Macro F1 in
the main cross-domain comparison at 0.3824, although tree models obtained higher
balanced accuracy and Matthews correlation coefficient. Removing feature-name
vectors increased cross-domain Macro F1 to 0.4066, while removing concept
embeddings reduced all three reported metrics. The results show that SchemaNID
can handle different feature schemas, but accurate transfer remains difficult.
A concept-level Integrated Gradients analysis showed that SchemaNID relied on
different feature groups across the four datasets.

## Highlights

- **One architecture for different schemas.** Every available feature becomes a
  token, so datasets with different feature names, types, and column counts are
  handled without dropping features or aligning columns by hand.
- **Strict source-only evaluation.** In the 12 cross-domain directions, no target
  records, labels, or fitted target statistics are used for training or model
  selection.
- **Competitive in-domain accuracy.** Mean Macro F1 of 0.9770, second of five
  models and 0.0010 below Concept XGBoost.
- **Highest cross-domain Macro F1.** 0.3824 across the 12 directions, ahead of
  the tree baselines and the TransTab-style model. The tree models reach higher
  balanced accuracy and MCC.
- **Ablation points to further gains.** Removing the feature-name vectors raised
  all three cross-domain metrics (see [Cross-domain ablation](#cross-domain-ablation)).

## Contents

- [Method](#method)
- [Installation](#installation)
- [Usage](#usage)
- [Datasets](#datasets)
- [Experimental protocol](#experimental-protocol)
- [Results](#results)
- [Scope and limitations](#scope-and-limitations)
- [Repository structure](#repository-structure)
- [Citation](#citation)
- [License](#license)

## Method

<p align="center">
  <img src="assets/schemanid_architecture.png" alt="SchemaNID architecture" width="900">
</p>

For each of up to 128 retained features, SchemaNID builds a 64-dimensional token
as the sum of four parts:

| Component | Content |
|---|---|
| Value | Fixed signed-log transform of the value, clipped to [-1, 1] |
| Presence and type | Presence indicator and numerical/categorical type indicators |
| Network concept | One of ten rule-based concepts (for example packet length or TCP flags), or unmapped |
| Name identity | Deterministic 16-bit SHA-256 fingerprint of the normalized feature name |

Two Transformer encoder layers with four attention heads model the
relationships between feature tokens. The feature-presence mask removes
unavailable features from both self-attention and mean pooling. Layer
normalization and a small GELU classification head produce one
benign/malicious logit per flow.

The name fingerprint gives each feature a stable identity. It does not encode
the meaning of the name.

## Installation

Python 3.10, 3.11, or 3.12 is recommended.

```bash
git clone https://github.com/MotasimAbid19/SchemaNID.git
cd SchemaNID
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` on Windows PowerShell,
`source .venv/bin/activate` on macOS or Linux), then install the package:

```bash
python -m pip install -e ".[test]"
```

To install directly from GitHub without cloning:

```bash
python -m pip install git+https://github.com/MotasimAbid19/SchemaNID.git
```

Check the installation:

```bash
python example.py      # forward pass on two different schemas
python -m pytest       # smoke tests (also run on GitHub Actions)
```

`example.py` is an architecture check, not a trained intrusion detector.

## Usage

### Forward pass

```python
import numpy as np
import torch

from schemanid import SchemaNID, build_registry

schemas = {
    "source": source_feature_names,
    "target": target_feature_names,
}
registry = build_registry(schemas, max_features=128)
values, present = registry.transform(source_dataframe, "source")

model = SchemaNID(registry)
output = model(
    torch.from_numpy(values),
    torch.from_numpy(present),
    torch.from_numpy(np.zeros(len(values), dtype=np.int64)),  # schema index
)
logits = output["logits"]
```

### Training

`train` takes `(values, present, labels, schema_ids)` arrays for the training and
validation sets. It returns the best checkpoint and its validation-selected
threshold.

```python
from schemanid import TrainingConfig, train

result = train(
    SchemaNID(registry),
    (train_values, train_present, train_labels, train_schema_ids),
    (val_values, val_present, val_labels, val_schema_ids),
    TrainingConfig(seed=101),
)
model, threshold = result["model"], result["threshold"]
```

`labels` is a 0/1 array (see `binary_labels`), and `schema_ids` holds the index
of each row's schema in the registry. Score a fitted model with
`predict_probabilities` and `binary_metrics` from `schemanid.evaluation`.

### Ablation variants

The variants in the paper's ablation are switched with constructor flags:

```python
SchemaNID(registry, use_name_fingerprints=False)    # without feature-name vectors
SchemaNID(registry, use_presence_type=False)        # without presence/type metadata
SchemaNID(registry, use_concept_embeddings=False)   # without concept embeddings
```

## Datasets

The paper uses four public datasets. They are not included in this repository.
Download them from the official providers and follow each provider's license and
citation requirements.

| Dataset | Source | Retained features | Development | Confirmation | Development attack rate |
|---|---|---:|---:|---:|---:|
| CIC-IDS2017 | [University of New Brunswick](https://www.unb.ca/cic/datasets/ids-2017.html) | 78 | 120,000 | 30,000 | 19.62% |
| CSE-CIC-IDS2018 | [University of New Brunswick](https://www.unb.ca/cic/datasets/ids-2018.html) | 82 | 120,000 | 30,000 | 17.14% |
| CICDDoS2019 | [University of New Brunswick](https://www.unb.ca/cic/datasets/ddos-2019.html) | 77 | 120,000 | 30,000 | 77.27% |
| UNSW-NB15 | [UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | 43 | 120,000 | 30,000 | 63.96% |

All attack categories are mapped to the malicious class (`1`), and benign or
normal traffic to `0`.

## Experimental protocol

### Preprocessing

- The caller supplies the feature names to keep. Labels and metadata columns
  must be left out (see the UNSW-NB15 note below).
- At most 128 flow features are retained.
- Non-finite values become missing values.
- Known protocol strings use fixed numerical codes.
- Finite values use `clip(sign(x) * log(1 + min(abs(x), 1e30)) / 20, -1, 1)`.
- Missing values are represented by zero values with a zero presence mask.
- Feature concepts are assigned by fixed name-matching rules, applied in the
  order listed in `CONCEPTS`; the first matching rule wins.
- Normalized feature names become deterministic 16-bit signed fingerprints.

No target-domain means, variances, quantiles, or imputation statistics are
fitted. In source-only cross-domain evaluation, the target schema is used to
build tokens, but target training records, labels, and fitted target statistics
are not used.

**UNSW-NB15 `id` column.** The reported UNSW-NB15 experiments kept the source
dataset's `id` column, which is why 43 features are listed above. `id` is a row
identifier, so a model could use it as a shortcut. The paper states this as a
limitation, and the Integrated Gradients analysis removed it. Keep `id` to match
the reported setting; drop it (42 features) to avoid the shortcut, which gives
results that differ from the tables below.

**Concept rules.** The name-matching rules are deliberately simple, so some
features fall into broader groups than their names suggest. For example, IAT,
header, and active/idle features of the CIC datasets match forward volume,
backward volume, or packet length first. In CIC-IDS2017 and CICDDoS2019,
`Average Packet Size` matches the TCP flag rule because "ack" appears inside
"packet". The timing, header, and activity concepts are therefore rarely used.
These rules are part of the reported results and are kept unchanged.

### Data partitions

For each dataset, 120,000 records form the development partition and 30,000
separate records form the locked confirmation partition. Deterministic
priority-based reservoir sampling uses seeds 9001, 9002, 9003, and 9004 for
CIC-IDS2017, CSE-CIC-IDS2018, CICDDoS2019, and UNSW-NB15. Each development
partition is split 80/20 (96,000 training and 24,000 validation records) with a
stratified split and seed 2026.

Training and model selection use only the development records. Stable
identifiers derived from the dataset, source file, and original row number were
used to verify that development and confirmation records did not overlap. The
experiment manifests stored the partition sizes, identifier checks, and
confirmation-label hashes, and the confirmation features and labels were kept
separate until the model and protocol were fixed.

`deterministic_partitions()` illustrates the sampling and the 80/20 split. In
the paper's runs, the confirmation records were also chosen to exclude records
used in earlier model-development experiments. The function does not apply that
exclusion, so it does not recreate the paper's exact partitions.

### Training configuration

All experiments use three random seeds (101, 202, 303). Each seed controls model
initialization, sampling, and the Python, NumPy, and PyTorch random generators.

| Setting | Value |
|---|---:|
| Model dimension | 64 |
| Transformer layers | 2 |
| Attention heads | 4 |
| Feed-forward dimension | 192 |
| Dropout | 0.10 |
| Batch size | 256 |
| Optimizer | AdamW |
| Learning rate | 0.0006 |
| Weight decay | 0.0001 |
| Gradient-norm clipping | 5.0 |
| Maximum epochs | 25 |
| Early-stopping patience | 5 epochs |
| Loss | Binary cross-entropy from logits |

Weighted random sampling addresses class imbalance. After each epoch, 181
thresholds from 0.05 to 0.95 are evaluated on validation data, and the
checkpoint and threshold with the highest validation Macro F1 are kept.
Confirmation labels never take part in this selection.

## Results

All values are on the locked confirmation records. CSV versions of the tables
are in [`results/`](results/).

### In-domain Macro F1

Mean ± standard deviation over three seeds. The overall mean weights the four
datasets equally.

| Model | CIC-IDS2017 | CSE-CIC-IDS2018 | CICDDoS2019 | UNSW-NB15 | Overall | Rank |
|---|---:|---:|---:|---:|---:|---:|
| Concept XGBoost | **0.9941 ± 0.0001** | 0.9786 ± 0.0002 | **0.9977 ± 0.0001** | **0.9418 ± 0.0007** | **0.9780** | 1 |
| **SchemaNID** | 0.9940 ± 0.0001 | 0.9770 ± 0.0005 | 0.9970 ± 0.0002 | 0.9400 ± 0.0003 | 0.9770 | 2 |
| Concept Random Forest | 0.9939 ± 0.0001 | 0.9769 ± 0.0006 | 0.9969 ± 0.0000 | 0.9384 ± 0.0003 | 0.9765 | 3 |
| Adapted FlowTransformer | 0.9921 ± 0.0014 | **0.9788 ± 0.0004** | 0.9956 ± 0.0002 | 0.9289 ± 0.0003 | 0.9738 | 4 |
| TreeHive-inspired | 0.9914 ± 0.0019 | 0.9637 ± 0.0053 | 0.9970 ± 0.0004 | 0.8949 ± 0.0033 | 0.9618 | 5 |

The differences are descriptive and do not establish statistical superiority.

### Source-only cross-domain transfer

Mean over the 12 directed source-to-target pairs and three seeds.

| Model | Macro F1 | Balanced accuracy | MCC |
|---|---:|---:|---:|
| **SchemaNID** | **0.3824** | 0.5044 | 0.0022 |
| Concept Random Forest | 0.3520 | 0.5123 | 0.0454 |
| Concept XGBoost | 0.3506 | **0.5169** | **0.0507** |
| TransTab-style | 0.3287 | 0.4710 | -0.0659 |

SchemaNID achieved the highest mean cross-domain Macro F1, while Concept XGBoost
achieved the highest balanced accuracy and MCC. Cross-domain transfer remains
difficult and direction-dependent for every compared model.

<p align="center">
  <img src="assets/schemanid_cross_domain_heatmap.png" alt="SchemaNID cross-domain Macro F1 per direction" width="600">
</p>

### Cross-domain ablation

| Variant | Macro F1 | Balanced accuracy | MCC |
|---|---:|---:|---:|
| Full SchemaNID | 0.3824 | 0.5044 | 0.0022 |
| Without feature-name vectors | **0.4066** | **0.5442** | **0.1022** |
| Without presence/type metadata | 0.3997 | 0.5291 | 0.0620 |
| Without concept embeddings | 0.3731 | 0.4801 | -0.0468 |

Removing the feature-name vectors gave the strongest result in this ablation,
and removing the concept embeddings reduced all three metrics. These are
numerical findings, not demonstrated causal or statistically significant
effects. The no-name variant was identified after the confirmation evaluation;
selecting it on development data and re-testing it on untouched records is
future work.

## Scope and limitations

- The task is binary detection; attack families are not predicted separately.
- The study uses four public datasets and three random seeds.
- The name fingerprint represents stable identity, not linguistic meaning.
- The FlowTransformer, TreeHive, and TransTab results come from adapted,
  inspired, or style-matched implementations, not exact reproductions of the
  original methods.
- The rule-based concepts are deliberately simple.
- Threshold policies differ between some comparators, so comparisons are
  reported descriptively.

**What this repository contains.** The SchemaNID model, preprocessing, training
loop, evaluation metrics, ablation switches, and the final result tables. It
does not contain the datasets, the baseline models, the Integrated Gradients
analysis, or the full experiment scripts, so the reported numbers cannot be
regenerated from this repository alone.

## Repository structure

```text
SchemaNID/
├── schemanid/
│   ├── model.py            # Schema-aware attention architecture and ablation flags
│   ├── preprocessing.py    # Values, masks, concepts, names, and types
│   ├── training.py         # Training and validation-based selection
│   └── evaluation.py       # Prediction and metrics
├── results/                # Final result tables (CSV)
├── assets/                 # Architecture figure, heatmap, conference slides (PDF)
├── tests/                  # Smoke tests
├── example.py              # Minimal forward-pass example
├── .github/workflows/      # GitHub Actions test run
├── pyproject.toml          # Package metadata
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Citation

If you use SchemaNID, please cite the paper:

```bibtex
@inproceedings{abid2026schemanid,
  title     = {{SchemaNID}: A Schema-Aware Attention Architecture for Network Intrusion Detection},
  author    = {Abid, Motasim and Hasan, Mahmudul and Oshman, Muhammad Shafayat},
  booktitle = {2026 IEEE International Conference on Communication, Networks and Satellite (COMNETSAT)},
  address   = {Manado, Indonesia},
  year      = {2026}
}
```

Page numbers and the DOI will be added when the paper appears in IEEE Xplore.
Citation metadata for this software is in [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The datasets remain under
the licenses of their providers.

For questions or problems, please open an
[issue](https://github.com/MotasimAbid19/SchemaNID/issues).
