"""REx-GNN: leakage-free rule-guided explainable GNN for malware detection.

Modules, in pipeline order:
    config   - load the YAML config and apply quick/full mode
    data     - load a knowledge graph, add reverse edges, build index maps
    models   - one GNN class with four encoders + explainer heads
    train    - fold trainer (baseline and REx-GNN), early stopping on val CE
    explain  - post-hoc explainer heads, explanation extraction, fidelity
    rules    - rule mining, pruning, pool, firing, Top-K/Greedy/Beam, RSR
    cv       - splits and the per-fold pipeline (Stages 1-4)
    stats    - paired statistics and the corrected t-test
    plots    - every figure
    report   - tables + report.md
"""
