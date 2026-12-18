"""Figure (PGExplainer ranked by its mask logits, outputs/baselines/pgexplainer_logits/): explanation fidelity@k (a) and fidelity@1 against explanation cost (b).
Values: mean and population std over the 15 fold-runs (outputs/baselines/pgexplainer*/summary, pipeline runs);
time: seconds per fold-run to train and explain all samples, one process (outputs/baselines/pgexplainer/timing.json);
dotted line in (b): random ranking."""
import sys
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "pdf.fonttype": 42})
K = np.array([1, 3, 5])
D = {  # name: (mean@1,3,5), (std@1,3,5), time_s or None, style
    "LiteEx (ours)": ([0.680, 0.766, 0.826], [0.066, 0.054, 0.055], 30, ("#2a52a0", "-", "o")),
    "PGExplainer":    ([0.641, 0.736, 0.788], [0.102, 0.092, 0.071], 444, ("#2e8b57", "-.", "D")),
    "GNNExplainer":   ([0.799, 0.959, 0.992], [0.058, 0.015, 0.007], 1339, ("#7b3294", "--", "s")),
    "Random":         ([0.576, 0.685, 0.762], [0.040, 0.035, 0.039], None, ("#8c8c8c", ":", "x")),
}
fig, (a, b) = plt.subplots(1, 2, figsize=(345.6 / 72, 122 / 72), gridspec_kw={"width_ratios": [1.25, 1]})
offs = np.linspace(-0.15, 0.15, len(D))
for (name, (m, s, t, (c, ls, mk))), dx in zip(D.items(), offs):
    a.errorbar(K + dx, m, yerr=s, color=c, ls=ls, marker=mk, ms=3.2, lw=1.1, elinewidth=0.6, capsize=1.5, label=name)
a.set_xticks(K); a.set_xlim(0.4, 5.6); a.set_ylim(0.45, 1.02)
a.set_xlabel("Edges kept per sample $k$"); a.set_ylabel("Fidelity@$k$")
a.text(0.03, 0.96, "(a)", transform=a.transAxes, va="top")
h, l = a.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=len(D), frameon=False, handlelength=2.2, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
for name, (m, s, t, (c, ls, mk)) in D.items():
    if t is None:
        continue
    b.errorbar([t], [m[0]], yerr=[s[0]], color=c, marker=mk, ms=4.5, elinewidth=0.6, capsize=1.5)
    b.annotate(name.replace(" (ours)", "\n(ours)"), (t, m[0]), textcoords="offset points",
               xytext=(-7, 3) if name == "GNNExplainer" else (6, -3), ha="right" if name == "GNNExplainer" else "left", fontsize=6.5)
b.axhline(D["Random"][0][0], color="#8c8c8c", ls=":", lw=0.9)
b.set_xscale("log"); b.set_xlim(12, 4000); b.set_ylim(0.45, 1.02)
b.set_xlabel("Time per fold-run (s, log scale)"); b.set_ylabel("Fidelity@1")
b.text(0.03, 0.96, "(b)", transform=b.transAxes, va="top")
fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0, 1, 0.86))
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "fidelity_cost.pdf")
