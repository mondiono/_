"""All numbers of the PE Malware report, computed from the stored fold-run files (nothing is fitted here).

Reads outputs_pe/runs (pipeline, sensitivity), outputs_pe/posthoc (subset metrics), outputs_pe/twins.json,
outputs_pe/owl_rule_check.json, and, read-only, the Maeco-Lite runs in outputs/.
Writes outputs_pe/report_tables.json and the CSV tables listed in the report.

Every test metric is given on three sets of test samples: all, no_twin (no sample with identical facts in the
training or validation part of the fold) and with_twin. Statistics are the ones of rexgnn.stats: mean and
population std over the 15 fold-runs, paired differences with the Nadeau-Bengio corrected t-test
(n_te/n_tr = 1/4, also on the subsets, where the true ratio is smaller, so the test is not made easier).

Usage: python scripts/pe_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rexgnn.config import load_config  # noqa: E402
from rexgnn.cv import read_json  # noqa: E402
from rexgnn.report import (METRICS, curve_table, load_pipelines, load_sensitivity, quality_table, rex_comparisons,
                           rex_frame, selected_rules_rows, sensitivity_reproduction, stability_table)  # noqa: E402
from rexgnn.stats import mean_std, paired_stats  # noqa: E402

OUT = ROOT / "outputs_pe"
SETS = ("all", "no_twin", "with_twin")
STRATS = ("beam", "greedy", "topk")
QUALITY = ("precision", "malware_coverage", "benign_trigger_rate")


def ms(values) -> list:
    m, s = mean_std(values)
    return [m, s, int(sum(v is not None for v in values))]


def paired(a, b) -> dict:
    """paired_stats on the fold-runs where both values exist."""
    keep = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(keep) < 2:
        return {"n": len(keep)}
    return paired_stats([x for x, _ in keep], [y for _, y in keep])


def conservative(a, b) -> dict:
    """Same comparison on the 5 seed-averaged folds (runs are ordered seed, fold): plain paired t-test."""
    from scipy import stats as st
    a, b = np.array(a, dtype=float).reshape(3, 5).mean(0), np.array(b, dtype=float).reshape(3, 5).mean(0)
    d = b - a
    if np.allclose(d, 0):
        return {"mean_diff": 0.0, "p": 1.0}
    return {"mean_diff": float(d.mean()), "p": float(st.ttest_rel(b, a).pvalue)}


def main() -> None:
    cfg = load_config(ROOT / "config" / "pe_malware.yaml")
    pipes = load_pipelines(cfg["out_dir"])
    runs = [(r["seed"], r["fold"]) for r in pipes]
    assert len(runs) == 15 and runs == sorted(runs)
    post = [read_json(OUT / "posthoc" / f"PE_s{s}_f{f}.json") for s, f in runs]
    T: dict = {"runs": runs, "n_runs": len(runs)}

    # ------------------------------------------------------------------ sizes of the test sets
    T["set_sizes"] = {name: {"per_fold": [post[i]["n"][name] for i in range(5)],
                             "malware_per_fold": [post[i]["n_malware"][name] for i in range(5)]} for name in SETS}
    T["reproduction_checks"] = {k: sum(p["reproduction_checks"][k] for p in post) for k in post[0]["reproduction_checks"]}

    # ------------------------------------------------------------------ baseline on the three sets of test samples
    splits = read_json(OUT / "splits.json")["PE"]
    twins = read_json(OUT / "twins.json")["PE"]["levels"]["type"]["folds"]
    test_idx = {f: next(p for p in pipes if p["fold"] == f)["test_idx"] for f in range(1, 6)}
    for f in range(1, 6):
        assert test_idx[f] == next(s for s in splits if s["fold"] == f)["test"]
    no_twin = {t["fold"]: set(t["test_without_twin"]) for t in twins}

    base = {}
    for name in SETS:
        typed = [p["classification"][name]["baseline"] for p in post]
        base[name] = {"typed": {m: ms([t[m] for t in typed]) for m in METRICS}}
    base["best_epoch"] = {"typed": float(np.mean([r["baseline"]["best_epoch"] for r in pipes]))}
    T["baseline"] = base

    # ------------------------------------------------------------------ REx-GNN vs baseline
    rex_df = rex_frame(pipes)
    comps = rex_comparisons(rex_df)
    assert all(abs(comps[("baseline", "beam_trained")][m]["mean_diff"] -
                   paired([p["classification"]["all"]["baseline"][m] for p in post],
                          [p["classification"]["all"]["beam_trained"][m] for p in post])["mean_diff"]) < 1e-12 for m in METRICS)
    rex = {}
    for name in SETS:
        d = {}
        for model in ("baseline", "greedy_trained", "beam_trained"):
            d[model] = {m: ms([p["classification"][name][model][m] for p in post]) for m in METRICS}
        for v in ("greedy_trained", "beam_trained"):
            d[f"{v}_vs_baseline"] = {m: paired([p["classification"][name]["baseline"][m] for p in post],
                                               [p["classification"][name][v][m] for p in post]) for m in METRICS}
            for kind in ("global_rsr", "weighted_rsr"):
                a = [p["rsr"][name][v]["baseline"][kind] for p in post]
                b = [p["rsr"][name][v]["rex"][kind] for p in post]
                d[f"{v}_{kind}"] = {"baseline": ms(a), "rex": ms(b), "paired": paired(a, b)}
            d[f"{v}_total_fires"] = float(np.mean([p["rsr"][name][v]["rex"]["total_fires"] for p in post]))
        d["beam_vs_greedy"] = {m: paired([p["classification"][name]["greedy_trained"][m] for p in post],
                                         [p["classification"][name]["beam_trained"][m] for p in post]) for m in METRICS}
        d["conservative_beam_vs_baseline"] = {m: conservative([p["classification"][name]["baseline"][m] for p in post],
                                                              [p["classification"][name]["beam_trained"][m] for p in post])
                                              for m in ("accuracy", "f1")}
        rex[name] = d
    rex["best_epoch"] = {v: float(rex_df[rex_df.variant == v].best_epoch.mean()) for v in ("baseline", "greedy_trained", "beam_trained")}
    T["rex"] = rex
    rex_df.to_csv(OUT / "rex_results_per_fold_run.csv", index=False)

    # ------------------------------------------------------------------ fidelity
    fid = {}
    for name in SETS:
        d = {}
        for k in ("1", "3", "5"):
            vals = {h: [p["fidelity"][name][k][h] for p in post] for h in ("trained", "untrained", "random")}
            d[k] = {h: ms(v) for h, v in vals.items()}
            d[k]["trained_vs_random"] = paired(vals["random"], vals["trained"])
            d[k]["trained_vs_untrained"] = paired(vals["untrained"], vals["trained"])
            d[k]["untrained_vs_random"] = paired(vals["random"], vals["untrained"])
            d[k]["conservative_trained_vs_random"] = conservative(vals["random"], vals["trained"])
        fid[name] = d
    hist = [r["explainer"]["history"] for r in pipes]
    fid["head_training"] = {"kl_first": float(np.mean([h[0]["kl"] for h in hist])), "kl_last": float(np.mean([h[-1]["kl"] for h in hist])),
                            "mean_mask_last": float(np.mean([h[-1]["mean_mask"] for h in hist])),
                            "mean_mask_last_per_run": [h[-1]["mean_mask"] for h in hist],
                            "predictions_unchanged": sum(r["explainer"]["predictions_unchanged"] for r in pipes),
                            "only_heads_changed": sum(r["explainer"]["only_heads_changed"] for r in pipes)}
    T["fidelity"] = fid

    # ------------------------------------------------------------------ explanation budget
    ex = [p["explanation"] for p in post]
    kept = {r: sum(e["kept_sample_edges"][r] for e in ex) for r in ex[0]["kept_sample_edges"]}
    avail = {r: sum(e["available_sample_edges"][r] for e in ex) for r in ex[0]["available_sample_edges"]}
    T["explanation"] = {"over_budget_per_run": [e["test_samples_over_budget"] for e in ex],
                        "ties_at_cut_per_run": [e["test_ties_at_budget_cut"] for e in ex],
                        "kept": kept, "available": avail,
                        "kept_share": {r: kept[r] / avail[r] for r in kept},
                        "share_of_kept": {r: kept[r] / sum(kept.values()) for r in kept}}

    # ------------------------------------------------------------------ rules
    qual = quality_table(pipes, "trained")
    rules = {"mined": ms([r["rules"]["trained"]["n_mined"] for r in pipes]),
             "after_pruning": ms([r["rules"]["trained"]["n_after_pruning"] for r in pipes]),
             "pool": ms([r["rules"]["trained"]["pool_size"] for r in pipes]),
             "pool_per_run": [r["rules"]["trained"]["pool_size"] for r in pipes],
             "n_rules": {s: {"mean": qual[s]["n_rules"][0], "list": qual[s]["n_rules_list"]} for s in STRATS}}
    for name in SETS + ("train",):
        rules[name] = {s: {m: ms([p["quality"][name][s][m] for p in post]) for m in QUALITY} for s in STRATS}
        rules[name]["fired"] = {s: float(np.mean([p["quality"][name][s]["fired"] for p in post])) for s in STRATS}
    for name in SETS:
        rules[name]["beam_vs_topk_precision"] = paired([p["quality"][name]["topk"]["precision"] for p in post],
                                                       [p["quality"][name]["beam"]["precision"] for p in post])
        rules[name]["beam_vs_greedy_precision"] = paired([p["quality"][name]["greedy"]["precision"] for p in post],
                                                         [p["quality"][name]["beam"]["precision"] for p in post])
    curves = curve_table(pipes, "trained")
    rules["curve_beam"] = curves["beam"]
    # pool rules: length, kinds of conditions, test precision of single pool rules
    pool_rows = []
    for r in pipes:
        for p in r["rules"]["trained"]["pool"]:
            pool_rows.append({"seed": r["seed"], "fold": r["fold"], "rule": " AND ".join(p["pattern"]), "length": p["length"],
                              "support": p["support"], "confidence": p["confidence"], "fidelity": p["fidelity"],
                              "train_fired": p["train_fired"], "train_fired_malware": p["train_fired_malware"],
                              "test_fired": p["test_fired"], "test_fired_malware": p["test_fired_malware"]})
    pool_df = pd.DataFrame(pool_rows)
    pool_df.to_csv(OUT / "rule_pool_test_stats.csv", index=False)
    rules["pool_stats"] = {"mean_length": float(pool_df.length.mean()),
                           "mean_explanation_confidence": float(pool_df.confidence.mean()),
                           "structural_train_precision": float(pool_df.train_fired_malware.sum() / pool_df.train_fired.sum()),
                           "structural_test_precision": float(pool_df.test_fired_malware.sum() / pool_df.test_fired.sum()),
                           "mean_train_fired": float(pool_df.train_fired.mean()), "mean_support": float(pool_df.support.mean())}
    sel = pd.DataFrame(selected_rules_rows(pipes, ["trained"]))
    sel.to_csv(OUT / "selected_rules.csv", index=False)
    sel_stats = {}
    for s in STRATS:
        d = sel[sel.strategy == s]
        conds = [c for rule in d.rule for c in rule.split(" AND ")]
        rel_counts = pd.Series([c.split("(")[0] for c in conds]).value_counts().to_dict()
        sel_stats[s] = {"rules": int(len(d)), "distinct": int(d.rule.nunique()), "mean_length": float(d.length.mean()),
                        "mean_support": float(d.support.mean()), "mean_train_fired": float(d.train_fired.mean()),
                        "ratio_train_fired_to_support": float(d.train_fired.sum() / d.support.sum()),
                        "conditions_by_relation": rel_counts,
                        "pooled_test_precision": float(d.test_fired_malware.sum() / d.test_fired.sum()),
                        "rules_below_0.8_test_precision": int((d.test_precision.dropna() < 0.8).sum()),
                        "rules_with_test_fires": int(d.test_precision.notna().sum())}
    rules["selected_stats"] = sel_stats
    stab = stability_table(sel, "trained", cfg["rules"]["stable_min_runs"], len(pipes))
    stab.to_csv(OUT / "rule_stability_trained.csv", index=False)
    rules["stability"] = {s: {"distinct": int((stab.strategy == s).sum()), "stable": int(((stab.strategy == s) & stab.stable).sum()),
                              "max_selected": int(stab[stab.strategy == s].times_selected.max()),
                              "selected_once": int(((stab.strategy == s) & (stab.times_selected == 1)).sum())} for s in STRATS}
    # overlap of rule sets between fold-runs of the same fold (different seeds) and of different folds
    def jaccard(a, b):
        return len(a & b) / len(a | b) if a | b else 1.0
    sets = {(r["seed"], r["fold"]): {tuple(r["rules"]["trained"]["pool"][i]["pattern"]) for i in r["rules"]["trained"]["selected"]["beam"]} for r in pipes}
    same_fold = [jaccard(sets[a], sets[b]) for a in sets for b in sets if a < b and a[1] == b[1]]
    diff_fold = [jaccard(sets[a], sets[b]) for a in sets for b in sets if a < b and a[1] != b[1]]
    rules["beam_set_overlap"] = {"same_fold_other_seed": float(np.mean(same_fold)), "different_fold": float(np.mean(diff_fold))}
    def stable_folds(sel_df, stab_df):
        """For every stable Beam rule: in how many different outer folds it was selected."""
        b = sel_df[sel_df.strategy == "beam"]
        names = stab_df[(stab_df.strategy == "beam") & stab_df.stable].rule
        return {r: int(b[b.rule == r].fold.nunique()) for r in names}
    rules["stable_beam_folds"] = stable_folds(sel, stab)
    # reference: single conditions on the same test sets (descriptive; the conditions were picked after looking at
    # all labels, so this is not a result of the protocol)
    from rexgnn.config import resolve
    from rexgnn.data import load_graph
    from rexgnn.rules import build_condition_matches, rule_set_quality
    g = load_graph("PE", str(resolve(cfg["datasets"]["PE"]["path"])))
    ref_conds = ["has_section_feature(HighEntropy)", "has_section_feature(WriteExecuteSection)",
                 "has_file_feature(MultipleExecutableSections)"]
    m = build_condition_matches(g, ref_conds, cfg["explanation"])
    ref = {}
    for cnd in ref_conds:
        col = m.present[m.index(cnd)][:, None]
        ref[cnd] = {}
        for name in SETS:
            rows_ = []
            for fold in range(1, 6):
                idx = np.array(test_idx[fold])
                keep = np.ones(len(idx), bool) if name == "all" else np.array([(i in no_twin[fold]) == (name == "no_twin") for i in idx])
                rows_.append(rule_set_quality(col, [0], g.labels, idx[keep]))
            ref[cnd][name] = {q: ms([r_[q] for r_ in rows_]) for q in QUALITY}
    rules["single_condition_reference"] = ref
    T["rules"] = rules

    # ------------------------------------------------------------------ actions
    act = [p["actions"] for p in post]
    def agg(split, st, tag, key):
        vals = [a[f"coverage_{split}"][st][tag][key] for a in act]
        return ms(vals)
    T["actions"] = {
        "per_run": [{"seed": s, "fold": f, "train": a["train_samples"], "train_without_actions": a["train_without_actions"],
                     "train_without_actions_malware": a["train_without_actions_malware"],
                     "train_without_actions_benign": a["train_without_actions_benign"],
                     "test_without_actions": a["test_without_actions"],
                     "test_without_actions_malware": a["test_without_actions_malware"],
                     **{f"{st}_{split}_{tag}_{key}": a[f"coverage_{split}"][st][tag][key]
                        for st in STRATS for split in ("train", "test") for tag in ("with_actions", "without_actions")
                        for key in ("malware", "malware_covered", "malware_coverage", "benign", "benign_triggered", "benign_trigger_rate")},
                     **{f"{st}_rules_with_action_condition": a["selected_rules"][st]["rules_with_action_condition"] for st in STRATS},
                     **{f"{st}_rules": a["selected_rules"][st]["rules"] for st in STRATS},
                     "baseline_acc_with_actions": a["baseline_accuracy_test"]["with_actions"],
                     "baseline_acc_without_actions": a["baseline_accuracy_test"]["without_actions"]}
                    for (s, f), a in zip(runs, act)],
        "summary": {st: {split: {tag: {key: agg(split, st, tag, key) for key in ("malware_coverage", "benign_trigger_rate")}
                                 for tag in ("with_actions", "without_actions")} for split in ("train", "test")} for st in STRATS},
        "rules_with_action_condition": {st: [float(np.mean([a["selected_rules"][st]["rules_with_action_condition"] for a in act])),
                                             float(np.mean([a["selected_rules"][st]["rules"] for a in act])),
                                             float(np.mean([a["selected_rules"][st]["rules_with_only_action_conditions"] for a in act]))] for st in STRATS},
        "baseline_accuracy": {tag: ms([a["baseline_accuracy_test"][tag] for a in act]) for tag in ("with_actions", "without_actions")},
        "coverage_diff_test": {st: paired([a["coverage_test"][st]["without_actions"]["malware_coverage"] for a in act],
                                          [a["coverage_test"][st]["with_actions"]["malware_coverage"] for a in act]) for st in STRATS},
    }
    pd.DataFrame(T["actions"]["per_run"]).to_csv(OUT / "actions_per_fold_run.csv", index=False)

    # ------------------------------------------------------------------ sensitivity
    sens_df = load_sensitivity(cfg["out_dir"])
    sens_df.to_csv(OUT / "sensitivity_lambda.csv", index=False)
    lambdas = [str(l) for l in cfg["sensitivity"]["lambdas"]]
    sens = {"reproduction": sensitivity_reproduction(sens_df, rex_df, cfg["rex"]["lambda_rule"]),
            "best_epoch": {str(l): float(g.best_epoch.mean()) for l, g in sens_df.groupby("lambda")}}
    for name in SETS:
        d = {}
        for lam in lambdas:
            rows = [p["sensitivity"][name][lam] for p in post]
            d[lam] = {m: ms([r[m] for r in rows]) for m in METRICS}
            for kind in ("global_rsr", "weighted_rsr"):
                d[lam][kind] = ms([r["rsr"][kind] for r in rows])
            if lam != lambdas[0]:
                ref = [p["sensitivity"][name][lambdas[0]] for p in post]
                d[lam]["paired"] = {m: paired([r[m] for r in ref], [r[m] for r in rows]) for m in METRICS}
                d[lam]["paired"]["global_rsr"] = paired([r["rsr"]["global_rsr"] for r in ref], [r["rsr"]["global_rsr"] for r in rows])
        sens[name] = d
    T["sensitivity"] = sens

    # ------------------------------------------------------------------ Maeco-Lite reference values (read-only)
    d1 = load_pipelines(str(ROOT / "outputs"))
    d1 = [r for r in d1 if r["dataset"] == "D1"]
    q1 = quality_table(d1, "trained")
    sel1 = pd.DataFrame(selected_rules_rows(d1, ["trained"]))
    stab1 = stability_table(sel1, "trained", cfg["rules"]["stable_min_runs"], len(d1))
    T["maeco_lite"] = {
        "baseline_accuracy": ms([r["baseline"]["accuracy"] for r in d1]),
        "fidelity": {k: {h: ms([r["fidelity"][k][h] for r in d1]) for h in ("trained", "untrained", "random")} for k in ("1", "3", "5")},
        "quality_test": {s: {m: list(q1[s][("test", m)]) for m in QUALITY} for s in STRATS},
        "quality_train": {s: {m: list(q1[s][("train", m)]) for m in QUALITY} for s in STRATS},
        "stability": {s: {"distinct": int((stab1.strategy == s).sum()), "stable": int(((stab1.strategy == s) & stab1.stable).sum()),
                          "max_selected": int(stab1[stab1.strategy == s].times_selected.max())} for s in STRATS},
        "pool": ms([r["rules"]["trained"]["pool_size"] for r in d1]),
        "stable_beam_folds": stable_folds(sel1, stab1),
        "mean_mask_last": float(np.mean([r["explainer"]["history"][-1]["mean_mask"] for r in d1])),
    }

    # ------------------------------------------------------------------ run time
    T["compute"] = {"pipeline_seconds_sum": float(sum(r["seconds"] for r in pipes)),
                    "sensitivity_train_seconds_sum": float(sens_df.train_seconds.sum()),
                    "posthoc_seconds_sum": float(sum(p["seconds"] for p in post))}
    json.dump(T, open(OUT / "report_tables.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("written", OUT / "report_tables.json")


if __name__ == "__main__":
    main()
