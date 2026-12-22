"""Figures for test_framework.html. Setting: new reward, kill, cond (E3), distance threat.
Run from experiments/qwi_toy:  python report/make_figs.py"""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from common import formula_threat, spearman

OUT = "report"
BLUE, RED, GRAY, ORANGE = "#2a6fbb", "#c0392b", "#777777", "#d9822b"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25})
d = np.load("data/scored_synth_formula.npz")
types, pid, probe = d["types"], d["pair_id"], d["probe_t"]
dist = np.linalg.norm(d["xyz"][..., :2], axis=-1)
runs = [f"runs/stage1_formula/E3_s{s}" for s in range(3)]
P = [np.load(r + "/preds.npz") for r in runs]
T = P[0]["p"].shape[1]

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}", dpi=150); plt.close(fig)

# 1. threat and per-step rewards
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
x = np.linspace(0, 2500, 400)
ax[0].plot(x, formula_threat(np.c_[x, 0*x, 0*x]), color=RED, lw=2.2)
ax[0].axvline(800, color=GRAY, ls="--", lw=1); ax[0].text(830, .9, "800 m: p = 0.5", color=GRAY)
ax[0].set(xlabel="distance to protected centre (m)", ylabel="threat p", title="Distance to threat")
i = np.where(types == "inbound")[0][0]
pi = d["p"][i]; t = np.arange(T)
ax[1].plot(t, pi, color=RED, lw=2.2); ax[1].set(xlabel="step t (s)", ylabel="p", title="p along one inbound flight")
ax[2].plot(t, -pi, color=RED, lw=2.2, label="r(s,0) = -p   (no jam)")
ax[2].plot(t, -(1-pi), color=BLUE, lw=2.2, label="r(s,1) = -(1-p)   (jam)")
ax[2].set(xlabel="step t (s)", ylabel="reward", title="Rewards on the same flight"); ax[2].set_ylim(-1.05, .35); ax[2].legend(loc="upper center")
save(fig, "fig_threat_reward.png")

# 2. convergence, 3 seeds
M = [list(csv.DictReader(open(r + "/metrics.csv"))) for r in runs]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, k, title in zip(ax, ["lam_mean", "gap_mean_abs", "mae_W"],
        ["Mean of learned index", "Mean |Q(s,1) - Q(s,0)| at learned index", "Mean |learned index - exact W|"]):
    for s, m in enumerate(M):
        a.plot([int(r["step"]) for r in m], [float(r[k]) for r in m], color=[BLUE, ORANGE, GRAY][s], lw=1.6, label=f"seed {s}")
    a.set(xlabel="training step", title=title)
    if k != "lam_mean": a.set_ylim(bottom=0)
ax[0].legend(); save(fig, "fig_convergence.png")

# 3. learned vs exact on held-out trajectories
q = P[0]; fig, ax = plt.subplots(figsize=(6, 5.2))
rng = np.random.default_rng(0); n = q["lam"].size; sel = rng.choice(n, min(n, 6000), replace=False)
sc = ax.scatter(q["W_exact"].ravel()[sel], q["lam"].ravel()[sel], c=q["p"].ravel()[sel], s=7, cmap="viridis", alpha=.7)
lim = [min(q["W_exact"].min(), q["lam"].min())-.05, max(q["W_exact"].max(), q["lam"].max())+.05]
ax.plot(lim, lim, "k--", lw=1); ax.set(xlim=lim, ylim=lim, xlabel="exact W", ylabel="learned index", title="Held-out states, seed 0")
fig.colorbar(sc, label="threat p"); save(fig, "fig_vs_exact.png")

# 4. one held-out A/B pair
te = list(q["test_ids"])
cands = [j for j in np.unique(pid[pid >= 0]) if all(k in te for k in np.where(pid == j)[0])
         and 15 < probe[np.where(pid == j)[0][0]] < 120]
j = cands[0]
a_, b_ = [np.where((pid == j) & (types == n))[0][0] for n in ("pair_A_inbound", "pair_B_turnaway")]
k = int(probe[a_]); fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for tid, c, n in ((a_, RED, "A: flies in"), (b_, BLUE, "B: turns away")):
    r = te.index(tid); xy = d["xyz"][tid]
    ax[0].plot(xy[:, 0], xy[:, 1], color=c, lw=2, label=n, ls="-" if tid == a_ else "--")
    ax[1].plot(q["p"][r], color=c, lw=2, label=n, ls="-" if tid == a_ else "--")
    ax[2].plot(q["lam"][r], color=c, lw=2, label=f"{n} (learned)"); ax[2].plot(q["W_exact"][r], color=c, lw=1.3, ls=":", label=f"{n} (exact)")
ax[0].plot(0, 0, "k+", ms=12); ax[0].set_aspect("equal"); ax[0].set(xlim=(-2500, 2500), ylim=(-2500, 2500), title="Path", xlabel="x (m)", ylabel="y (m)")
ax[1].set(title="Threat p", xlabel="step t (s)"); ax[2].set(title="Whittle index", xlabel="step t (s)")
for a in ax[1:]: a.axvline(k, color=GRAY, ls="--", lw=1)
ax[0].legend(fontsize=9); ax[2].legend(fontsize=9); save(fig, "fig_pair.png")

# 5. D(s, lam)
fig, ax = plt.subplots(figsize=(6, 4.6)); D, g = q["D_grid"], q["lam_grid"]
W8 = q["W_exact"][:8]; flat = [np.unravel_index(np.abs(W8 - w).argmin(), W8.shape) for w in np.linspace(max(-.3, W8.min()), W8.max(), 5)]
for (m, tt), c in zip(flat, plt.cm.viridis(np.linspace(0, .85, 5))):
    ax.plot(g, D[:, m, tt], color=c, lw=2, label=f"exact W = {round(float(W8[m, tt]), 2) + 0.0:.2f}"); ax.axvline(W8[m, tt], color=c, lw=.9, ls=":")
ax.axhline(0, color="k", lw=1); ax.set(xlabel="subsidy λ", ylabel="Q(s,1;λ) - Q(s,0;λ)", title="Zero crossing = Whittle index", ylim=(-6, 2.2)); ax.legend(fontsize=9)
save(fig, "fig_indexability.png")

# numbers quoted in the page
for s, (z, m) in enumerate(zip(P, M)):
    e = np.abs(z["lam"] - z["W_exact"]); mid = np.arange(T) < T - 20
    print(s, "last", {k: m[-1][k] for k in ("lam_mean", "gap_mean_abs", "mae_W", "near_p_acc", "spearman_W")},
          "MAE excl last20 %.4f last20 %.4f" % (e[:, mid].mean(), e[:, ~mid].mean()),
          "mono %.4f" % (np.diff(z["D_grid"], axis=0) < 0).mean(),
          "D slope sign viol states %.4f" % ((np.diff(z["D_grid"], axis=0) >= 0).any(0)).mean(),
          {k: round(v["threat_mean"], 1) for k, v in json.load(open(runs[s] + "/summary.json"))["multi_uav_threat"].items()})
r1, r2 = te.index(a_), te.index(b_)
print("pair", j, "turn", k)
for tt in (k-5, k-1, k, k+1, k+2, k+3, k+5, k+10, k+20):
    print(tt, "p", q["p"][r1, tt].round(3), q["p"][r2, tt].round(3), "lam", q["lam"][r1, tt].round(3), q["lam"][r2, tt].round(3), "W", q["W_exact"][r1, tt].round(3), q["W_exact"][r2, tt].round(3))
for n_, r in (("A", r1), ("B", r2)):
    print(n_, "peak p", q["p"][r].argmax(), "lam", q["lam"][r].argmax(), "W", q["W_exact"][r].argmax())

# checks over ALL held-out pairs and D-curves, every seed
allr = []
for s, z in enumerate(P):
    te = list(z["test_ids"]); lead, before, after5, nx = [], [], [], 0
    for j in np.unique(pid[pid >= 0]):
        a_, b_ = [np.where((pid == j) & (types == n))[0][0] for n in ("pair_A_inbound", "pair_B_turnaway")]
        k = int(probe[a_])
        if a_ not in te or k < 0 or k + 5 >= T: continue
        ra, rb = te.index(a_), te.index(b_); L = z["lam"]
        before.append(np.abs(L[ra, :k+1] - L[rb, :k+1]).max())
        after5.append(L[ra, k+5] - L[rb, k+5]); lead.append(int(z["p"][rb].argmax()) - int(L[rb].argmax()))
    sg = z["D_grid"] > 0; cross = (sg[1:] != sg[:-1]).sum(0)
    print("seed", s, "pairs", len(lead), "max diff up to turn %.3g" % max(before), "A-B 5 steps later: min %.3f mean %.3f" % (min(after5), np.mean(after5)),
          "B lead (p peak - lam peak): min %d mean %.1f max %d" % (min(lead), np.mean(lead), max(lead)),
          "D curves with exactly one crossing %.4f, zero %.4f" % ((cross == 1).mean(), (cross == 0).mean()))
