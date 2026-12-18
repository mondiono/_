# Reproducing the results

All commands run from the repository root. Unpack the stored results first:

```bash
unzip outputs.zip && unzip outputs_pe.zip
```

Run the blocks in the order given: the MAECO-Lite pipeline first, since the explainer baselines, the reasoner
check and the PE Malware comparison read its fold-runs.

Runs are resumable: a fold-run whose result file exists is skipped. To recompute, delete the corresponding files in
`outputs/runs/`, `outputs_pe/runs/` or `outputs/baselines/`.

MAECO-Lite pipeline (Stages 1–5 and all summary files in `outputs/`):

```bash
python scripts/run_all.py --config config/default.yaml
python scripts/paired_tests.py
```

GNNExplainer and PGExplainer on MAECO-Lite (one PyTorch thread per process; `<seed>` is 0–2, `<fold>` is 1–5):

```bash
python scripts/gnnexplainer_fidelity.py --job <seed>_<fold>      # GNNExplainer fidelity@k and scores, per fold-run
python scripts/gnnexplainer_rules.py <seed>_<fold>               # rules from the GNNExplainer scores, per fold-run
python scripts/gnnexplainer_tables.py                            # GNNExplainer tables
sh scripts/pgexplainer_launch.sh 5 subgraph                      # PGExplainer, 15 fold-runs, 5 at a time
python scripts/pgexplainer_summary.py
sh scripts/pgexplainer_logits_launch.sh 5                        # PGExplainer ranked by its logits
python scripts/pgexplainer_logits_summary.py
python scripts/gnnexplainer_timing.py                            # heads and GNNExplainer, nothing else running
python scripts/pgexplainer_checks.py timing                      # explanation cost with PGExplainer, nothing else running
```

Concept learners and reasoner check on MAECO-Lite (ontology in `Maeco_lite/`; the concept learners run in the
separate environment, see Requirements in `README.md`):

```bash
python scripts/map_samples_to_owl.py                                      # outputs/graph_to_owl.json
python scripts/concept_learners.py --jobs celoe:0:1 ocel:0:1 evo:0:1      # jobs are algorithm:seed:fold, 300 s each
python scripts/concept_learner_tables.py
python scripts/check_rules_owl.py                                         # outputs/owl_rule_check.json
```

OCEL and CELOE run once per fold (seed 0); EvoLearner runs for 3 seeds × 5 folds and is not repeatable under its
time limit. `python scripts/concept_learners.py --runtime 20 --out-dir <folder> --jobs celoe:0:1` is a short run that
leaves the stored results untouched.

PE Malware (in this order):

```bash
python scripts/build_pe_typed_graph.py   # typed graph from the ontology, sample order from outputs_pe/sample_mapping.json; stops if data/dataset_2_1000_typed_kg.pt exists
python scripts/pe_twins.py               # outputs_pe/twins.json (both datasets)
python scripts/maeco_no_twin_metrics.py  # outputs/no_twin_metrics.json (MAECO-Lite metrics without twins; needs the MAECO-Lite fold-runs)
python scripts/run_all.py --config config/pe_malware.yaml --mode full --encoders rgcn --workers 5 --no-report            # Stages 1-5, R-GCN
python scripts/run_all.py --config config/pe_malware.yaml --mode full --encoders rgat gcn sage --workers 5 --no-report   # Stage 1, other encoders
python scripts/check_rules_owl_pe.py     # stable rules as ontology classes, HermiT
python scripts/pe_posthoc.py --workers 5 # metrics with and without twins, untrained-head fidelity, samples without actions
python scripts/pe_tables.py              # tables of the full pipeline
python scripts/pe_encoder_tables.py      # tables of the encoder comparison
```

A short run for a first check (1 seed × 2 folds, 20 epochs, written to `outputs_quick/`):

```bash
python scripts/run_all.py --config config/default.yaml --mode quick
```

## Options

- `explainer.run_untrained_ablation` (default `false`): also mine rules from the untrained explainer heads and train
  REx-GNN on them. The stored runs include this ablation; it is reported only when the flag is on.
- `sensitivity.lambdas`: the λ grid of Stage 5. λ is never selected from it; the method uses `rex.lambda_rule` =
  `rex.lambda_expl` = 0.05.
- `model.fast_rgcn`, `model.fast_rgat` (default `true`): exact CPU re-implementations of PyTorch Geometric's
  `RGCNConv` and `RGATConv`; `tests/test_equivalence.py` checks them against PyTorch Geometric (outputs and gradients
  within 1e-5). Set either flag to `false` to use the plain layers.
- `rex.vectorised_rules: false` uses the per-sample loop for the soft rule matrix.
