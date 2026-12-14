"""Reference intervals and separate convergence of the two bounds (Section 2.6): writes jce_reference.json
and figures/Fig10.pdf. Run after step_example.py, jce_contact.py and jce_brackets.py (about 1 min).

Reference: the P2 pair of bounds2d_p2.py, on a mesh graded toward the singular corner (step conductor) and on
level 5 of sequence G (contact). It is a guaranteed interval, computed independently of the P1 bounds and much
narrower than them. The error of each P1 bound is measured against its midpoint.
"""
import json
import os
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bounds2d import grid_mesh, graded
from bounds2d_p2 import enclosure_p2
import tlm_contact as tc

out = {}

# 1. step conductor: P2 pair on a mesh graded toward the re-entrant corner (1, 1)
xs = np.concatenate([graded(0.0, 1.0, 0.05, 1e-5, 1.1)[:-1], graded(1.0, 2.0, 1e-5, 0.05, 1.1)])
nodes, tris = grid_mesh(xs, xs, lambda xc, zc: (xc < 1) or (zc < 1))
x, z = nodes[:, 0], nodes[:, 1]
e = 1e-12
sets = (np.where(x < e)[0], np.where(x > 2 - e)[0], np.where(z < e)[0],
        np.where(((z > 2 - e) & (x <= 1 + e)) | ((np.abs(x - 1) < e) & (z >= 1 - e)) | ((np.abs(z - 1) < e) & (x >= 1 - e)))[0])
lo, up = enclosure_p2(nodes, tris, np.ones(len(tris)), *sets)
ref = 0.5 * (lo + up)
rows = []
for r in json.load(open("jce_step.json")):
    rows.append(dict(n=r["n"], nodes=r["nodes"], err_lo=100 * (ref - r["R_lo"]) / ref, err_up=100 * (r["R_up"] - ref) / ref,
                     eta=100 * r["eta"]))
out["step"] = dict(ref_lo=lo, ref_up=up, ref_nodes=len(nodes), ref_eta=100 * (up - lo) / up, rows=rows)
print("step reference [%.10f, %.10f], %d vertices" % (lo, up, len(nodes)))

# 2. contact, rho_c = 1e-8 ohm cm2: P2 pair on level 5 of sequence G
t, Rsh, delta, L, g, rho_c = 50e-9, 100.0, 1e-9, 10e-6, 5e-6, 1e-12
nodes, tris, _, _ = tc.build(t, delta, L, g, 5, "graded")
x, z = nodes[:, 0], nodes[:, 1]
sig = np.where(z[tris].mean(axis=1) < t, 1.0 / (Rsh * t), delta / rho_c)
e, top = 1e-9 * t, t + delta
A = np.where((z > top - e) & (x <= L + e))[0]
B = np.where(x > L + g - e)[0]
N1 = np.where((x < e) | (z < e))[0]
N2 = np.where(((np.abs(x - L) < e) & (z >= t - e)) | ((np.abs(z - t) < e) & (x >= L - e)))[0]
lo, up = enclosure_p2(nodes, tris, sig, A, B, N1, N2)
lo, up = (lo - Rsh * g) * 1e6, (up - Rsh * g) * 1e6
ref = 0.5 * (lo + up)
d = json.load(open("jce_contact.json"))
out["contact"] = dict(ref_lo=lo, ref_up=up, ref_nodes=len(nodes), ref_eta=100 * (up - lo) / up)
for fam in ("graded", "edge"):
    rows = [dict(level=r["level"], nodes=r["nodes"], err_lo=100 * (ref - r["Rc_lo"]) / ref,
                 err_up=100 * (r["Rc_up"] - ref) / ref, eta=r["eta"]) for r in d[fam]]
    P = np.array([(r["nodes"], r["err_lo"], r["err_up"]) for r in rows])
    slope = [float(np.polyfit(np.log(P[2:, 0]), np.log(P[2:, k]), 1)[0]) for k in (1, 2)]
    out["contact"][fam] = dict(rows=rows, slope_lo=slope[0], slope_up=slope[1])
print("contact reference [%.7f, %.7f] ohm um, %d vertices" % (lo, up, len(nodes)))

# 3. three-dimensional stack: no reference; three-point extrapolation of each bound (an estimate, not a bound)
b = json.load(open("jce_brackets.json"))
out["stack"] = {}
for key in ("stack", "stack_conductive"):
    n = np.array([o["nx"] for o in b[key]], float)
    est = {}
    for bk in ("Rlo", "Rhi"):
        R = np.array([o[bk] for o in b[key]])
        f = lambda p: (R[1] - R[0]) / (R[2] - R[1]) - (n[0] ** -p - n[1] ** -p) / (n[1] ** -p - n[2] ** -p)
        p = brentq(f, 0.05, 5.0)
        a = (R[1] - R[2]) / (n[1] ** -p - n[2] ** -p)
        Rinf = R[2] - a * n[2] ** -p
        est[bk] = dict(rate=p, R_extrap=Rinf, err_last=100 * abs(R[2] - Rinf) / Rinf)
    out["stack"][key] = est
    print(key, est)

json.dump(out, open("jce_reference.json", "w"), indent=1)

# Fig. 10: error of each bound and width of the interval
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                     "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42})
MM = 1 / 25.4
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 2.5))
series = [(axs[0], out["step"]["rows"], "(a) step conductor, uniform meshes"),
          (axs[1], out["contact"]["graded"]["rows"], r"(b) contact, $\rho_c=10^{-8}~\Omega\,$cm$^2$, sequence G")]
for ax, rows, title in series:
    N = [r["nodes"] for r in rows]
    ax.loglog(N, [r["eta"] for r in rows], "k-o", ms=3, label=r"width $\eta$")
    ax.loglog(N, [r["err_lo"] for r in rows], "-s", ms=3, color="tab:blue", label=r"error of $R_{\mathrm{lo}}$")
    ax.loglog(N, [r["err_up"] for r in rows], "--^", ms=3, color="tab:red", label=r"error of $R_{\mathrm{up}}$")
    ax.set_xlabel("nodes"); ax.set_title(title, fontsize=8); ax.grid(alpha=0.3, which="both")
ax = axs[1]
rows = out["contact"]["edge"]["rows"]
ax.loglog([r["nodes"] for r in rows], [r["eta"] for r in rows], "k:", lw=0.9, label=r"$\eta$, sequence E")
axs[0].set_ylabel("relative value (%)")
axs[1].legend(loc="lower left")
fig.tight_layout(pad=0.4)
os.makedirs("figures", exist_ok=True)
for ext in ("pdf", "eps"):
    fig.savefig(f"figures/Fig10.{ext}")
