# REx-GNN — code

Code, data and stored results for the paper *REx-GNN: From Graph Neural Network Explanations to Ontology-Grounded Rules for
Malware Detection*. Both datasets are included.

**Full reproduction steps: see `docs/REPRODUCE.md`. Where each table and figure comes from: see `docs/RESULTS_MAP.md`.**

## Requirements
Python 3.13 with the pinned versions of `requirements.txt` (`torch`, `torch_geometric`, `numpy`, `scipy`,
`scikit-learn`, `pandas`, `matplotlib`, `PyYAML`, `pytest`). CPU is enough.

```bash
pip install -r requirements.txt
```

The concept learners need `ontolearn==0.11.0` in a separate environment (Python 3.11 was used). The reasoner
checks need `owlready2` and Java (for HermiT). All stored results were computed on the CPU of a MacBook Air
(Apple M4, 10 cores, 16 GB of memory).

## Data layout
- `data/dataset_1000_v1_kg.pt` — MAECO-Lite knowledge graph (960 samples)
- `data/dataset_2_1000_typed_kg.pt` — PE Malware knowledge graph, every node typed by its ontology class
- `Maeco_lite/` — MAECO-Lite ontology (`.owl`) and label file (`_examples.json`)
- `PE_malware/` — PE Malware ontology (`.owl`) and label file (`_examples.json`)

The two `.pt` files are PyTorch Geometric `HeteroData` objects, loaded with `torch.load(path, weights_only=False)`.

## Pipeline (paper section in brackets)
```bash
unzip outputs.zip && unzip outputs_pe.zip                             # stored results, unpack once

python scripts/run_all.py --config config/default.yaml --mode quick   # first check: 1 seed x 2 folds, a few minutes

# MAECO-Lite
python scripts/run_all.py --config config/default.yaml    # Stages 1-5: baseline, LiteEx, rules, selection, REx-GNN  [Sec. 4, 6.1-6.6]
python scripts/gnnexplainer_tables.py                     # GNNExplainer: fidelity and rules                         [Sec. 6.3, 6.4]
python scripts/pgexplainer_logits_summary.py              # PGExplainer: fidelity and rules                          [Sec. 6.3, 6.4]
python scripts/concept_learner_tables.py                  # OCEL, CELOE, EvoLearner on the same folds                [Sec. 6.2]
python scripts/check_rules_owl.py                         # stable rules as ontology classes, HermiT                 [Sec. 6.5]
python scripts/make_fidelity_figure.py fidelity_cost.pdf  # Fig. 2
python scripts/make_rule_curves.py outputs/coverage_curves_trained.json rule_selection_curves.pdf   # Fig. 3

# PE Malware
python scripts/pe_encoder_tables.py                       # encoder comparison                                       [Sec. 6.1]
python scripts/pe_tables.py                               # fidelity and the complete pipeline                       [Sec. 6.3, 7]
python scripts/pe_twins.py                                # test samples identical to a training sample              [Sec. 7]
```
The two archives contain all results, so after unpacking these commands finish quickly: a fold-run whose result file
exists is not trained again, and the tables are rebuilt from the stored files.

To train everything again from scratch, delete the stored runs in `outputs/runs/`, `outputs_pe/runs/` and
`outputs/baselines/`, then follow `docs/REPRODUCE.md`. It lists every command in order, including the explainer
baselines and the concept learners, which are run one fold at a time.

## Modules
- `rexgnn/data.py` — loading, inverse edges, index maps.
- `rexgnn/models.py` — the GNN with the encoders R-GCN, RGAT, GCN and GraphSAGE, and the explainer heads.
- `rexgnn/train.py` — fold trainer for the baseline and REx-GNN, early stopping, metrics.
- `rexgnn/explain.py` — training of the explainer heads, explanation extraction, fidelity@k.
- `rexgnn/rules.py` — rule mining, pruning, pool, firing, Top-K / Greedy / Beam selection, RSR, rule activation.
- `rexgnn/cv.py` — the splits and the per-fold pipeline, one function per stage.
- `rexgnn/stats.py`, `rexgnn/plots.py`, `rexgnn/report.py` — paired comparisons, figures, tables and axioms.
- `config/default.yaml`, `config/pe_malware.yaml` — every hyperparameter, path and seed; both use the same hyperparameters.

## Result files included
`outputs.zip` (MAECO-Lite) and `outputs_pe.zip` (PE Malware) unpack to `outputs/` and `outputs_pe/`, which hold the folds (`splits.json`), every fold-run with its
test predictions (`runs/`), the explainer baselines and concept learners (`outputs/baselines/`,
`outputs/concept_learners/`), and the summary files behind each table. All results are over 3 seeds x 5 folds =
15 fold-runs.

## Tests
```bash
python -m pytest tests -q
```
The tests need the unpacked results. They check the folds, the absence of label leakage, bit-identical repeated runs, the explainer, the rule selection
and the stored values. The full suite takes about 20 minutes.
