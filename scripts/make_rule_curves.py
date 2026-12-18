import json, sys
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42})
d = json.load(open(sys.argv[1]))
K = np.arange(1, 11)
style = {"topk": ("Top-$K$", "#8c8c8c", ":", "^"), "greedy": ("Greedy", "#d2691e", "--", "s"),
         "beam": ("Beam search", "#2a52a0", "-", "o")}
fig, axes = plt.subplots(1, 2, figsize=(345.6/72, 120/72))
for ax, meas, lab, tag in [(axes[0], "malware_coverage", "Malware coverage", "(a)"),
                           (axes[1], "benign_trigger_rate", "Benign trigger rate", "(b)")]:
    for s in ["topk", "greedy", "beam"]:
        name, c, ls, mk = style[s]
        m = np.array(d[s]["test"][meas]["mean"]); sd = np.array(d[s]["test"][meas]["std"])
        ax.fill_between(K, m - sd, m + sd, color=c, alpha=0.15, lw=0)
        ax.plot(K, m, color=c, ls=ls, marker=mk, ms=3.5, lw=1.2, label=name)
    ax.axvline(6, color="0.3", ls=(0, (3, 2)), lw=0.6)
    ax.set_xticks(K); ax.set_xlim(0.6, 10.4)
    ax.set_xlabel("Number of selected rules $K$"); ax.set_ylabel(lab)
    ax.text(0.03, 0.95, tag, transform=ax.transAxes, va="top")
axes[0].set_ylim(0, 1.0); axes[1].set_ylim(0, 0.30)
axes[0].legend(loc="lower right", frameon=False)
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(sys.argv[2])
