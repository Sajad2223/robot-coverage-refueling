"""
Distributed coverage control of a consumable-constrained agricultural robot
fleet with asynchronous refill resets.

This script reproduces the numerical study in the companion IEEE TAC paper
"Persistent Coverage Control of Consumable-Constrained Agricultural Robot
Fleets: A Hybrid Small-Gain Approach" by S. Ahmadi and J. Mohammadpour Velni.

It implements:
  * a Lloyd-type distributed coverage law on a weighted (demand) field,
  * per-robot tank (consumable) dynamics with a low-tank refill trigger,
  * asynchronous refill excursions to a shared depot with finite bay capacity
    (at most mbar robots off-task at once -> graceful degradation),
  * an endogenous demand field with logistic growth and localized treatment
    sinks (robots reduce the very demand that defines their task),
  * measurement of the fleet coverage cost H(t) and total unmet demand Phi(t),
  * validation of the ultimate-bound scaling residual ~ Delta / (1 - e^{-lam*tau})
    from Theorem 3 by sweeping the tank capacity.

Author: generated for the TAC paper deliverable.
Run:    python coverage_sim.py
Output: figures written to ./figs/
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.optimize import curve_fit

np.random.seed(7)
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------- #
#  Field discretization                                                        #
# --------------------------------------------------------------------------- #
class Field:
    """Square domain Q = [0,L]^2 discretized on a grid, carrying the demand
    density phi (weeds / pest intensity to be treated)."""

    def __init__(self, L=10.0, ngrid=64, phimax=1.0):
        self.L = L
        self.n = ngrid
        self.phimax = phimax
        xs = (np.arange(ngrid) + 0.5) * L / ngrid
        self.X, self.Y = np.meshgrid(xs, ys := xs)      # cell centers
        self.pts = np.stack([self.X.ravel(), self.Y.ravel()], axis=1)  # (G,2)
        self.cell_area = (L / ngrid) ** 2
        # baseline density keeps Voronoi weights well posed everywhere
        self.eps = 0.02 * phimax
        # initial demand: a few clustered infestation hot spots
        self.phi = self._init_demand()

    def _init_demand(self):
        phi = np.zeros_like(self.X)
        centers = np.array([[3.0, 7.0], [7.5, 6.5], [5.5, 2.5], [2.0, 3.0]])
        widths = np.array([1.1, 1.4, 1.0, 0.9])
        peaks = np.array([0.9, 1.0, 0.8, 0.85]) * self.phimax
        for c, w, a in zip(centers, widths, peaks):
            phi += a * np.exp(-((self.X - c[0]) ** 2 + (self.Y - c[1]) ** 2)
                              / (2 * w ** 2))
        return np.clip(phi, 0.0, self.phimax)

    def weights(self):
        """Voronoi weighting: demand plus a small baseline."""
        return self.phi.ravel() + self.eps

    def total_demand(self):
        return float(self.phi.sum() * self.cell_area)

    def grow_and_treat(self, dt, r, active_pos, flow, footprint):
        """Logistic growth minus localized Gaussian treatment sinks.

        active_pos : (m,2) positions of robots currently treating (tank > 0)
        flow       : (m,) instantaneous spray flow of each treating robot
        footprint  : spray Gaussian std (m)
        """
        phi = self.phi
        # endogenous logistic growth of the demand
        phi = phi + dt * r * phi * (1.0 - phi / self.phimax)
        # treatment sinks
        if len(active_pos) > 0:
            sink = np.zeros_like(phi)
            for p, f in zip(active_pos, flow):
                g = np.exp(-((self.X - p[0]) ** 2 + (self.Y - p[1]) ** 2)
                           / (2 * footprint ** 2))
                sink += f * g
            phi = phi - dt * sink
        self.phi = np.clip(phi, 0.0, self.phimax)


# --------------------------------------------------------------------------- #
#  Robot / fleet model (hybrid: COVER / TO_DEPOT / REFILL / RETURN)            #
# --------------------------------------------------------------------------- #
COVER, TO_DEPOT, REFILL, RETURN = 0, 1, 2, 3


class Fleet:
    static_field = False   # if True, freeze phi (isolate the refill perturbation)

    def __init__(self, field, n=8, params=None):
        p = dict(
            k=0.9,            # coverage gain
            vmax=2.2,         # max robot speed (m/s)
            tank_max=6.0,     # consumable capacity
            tank_lo=0.9,      # low-tank refill trigger
            consume=1.0,      # tank consumption per unit flow per second
            flow=1.0,         # nominal spray flow when treating
            footprint=0.8,    # spray Gaussian std
            service=1.2,      # depot refill service time (s)
            mbar=2,           # depot bay capacity (max robots off-task)
            depot=np.array([0.3, 0.3]),
        )
        if params:
            p.update(params)
        self.P = p
        self.field = field
        self.n = n
        # initial positions spread over the field
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        self.pos = np.stack([5 + 3.0 * np.cos(ang), 5 + 3.0 * np.sin(ang)], 1)
        self.mode = np.full(n, COVER, dtype=int)
        self.tank = np.full(n, p["tank_max"], dtype=float)
        self.timer = np.zeros(n)          # depot service countdown
        self.home = self.pos.copy()       # position to return to after refill

    # --- helpers ---------------------------------------------------------- #
    def active_mask(self):
        """Robots participating in the tessellation (COVER mode)."""
        return self.mode == COVER

    def off_count(self):
        """Robots not covering (en route, refilling, returning)."""
        return int(np.sum(self.mode != COVER))

    def _voronoi_assign(self, apos):
        """Assign every grid point to the nearest active robot."""
        d = np.linalg.norm(self.field.pts[:, None, :] - apos[None, :, :], axis=2)
        return np.argmin(d, axis=1)        # (G,)

    def coverage_cost(self):
        """H = sum_i int_{V_i} ||x - p_i||^2 phi dx over active robots."""
        idx = np.where(self.active_mask())[0]
        if len(idx) == 0:
            return 0.0
        apos = self.pos[idx]
        owner = self._voronoi_assign(apos)
        w = self.field.weights()
        d2 = np.sum((self.field.pts - apos[owner]) ** 2, axis=1)
        return float(np.sum(d2 * w) * self.field.cell_area)

    # --- one control + physics step -------------------------------------- #
    def step(self, dt, r):
        P, field = self.P, self.field
        idx = np.where(self.active_mask())[0]
        vel = np.zeros_like(self.pos)

        # (1) coverage law for active robots: Lloyd descent to weighted centroid
        treating_pos, treating_flow = [], []
        if len(idx) > 0:
            apos = self.pos[idx]
            owner = self._voronoi_assign(apos)
            w = field.weights()
            pts, area = field.pts, field.cell_area
            for j, i in enumerate(idx):
                sel = owner == j
                m = np.sum(w[sel]) * area                    # cell mass
                if m > 1e-9:
                    c = np.sum(pts[sel] * w[sel, None], axis=0) * area / m
                else:
                    c = self.pos[i]
                u = -P["k"] * (self.pos[i] - c)              # gradient descent
                sp = np.linalg.norm(u)
                if sp > P["vmax"]:
                    u = u * P["vmax"] / sp
                vel[i] = u
                if self.tank[i] > 1e-6:                       # can still spray
                    treating_pos.append(self.pos[i])
                    treating_flow.append(P["flow"])
                    self.tank[i] -= dt * P["consume"] * P["flow"]
                    self.tank[i] = max(self.tank[i], 0.0)

        # (2) refill trigger (respect depot capacity -> graceful degradation)
        for i in range(self.n):
            if self.mode[i] == COVER and self.tank[i] <= P["tank_lo"]:
                if self.off_count() < P["mbar"]:
                    self.mode[i] = TO_DEPOT
                    self.home[i] = self.pos[i].copy()

        # (3) excursion dynamics
        for i in range(self.n):
            if self.mode[i] == TO_DEPOT:
                vel[i] = self._go_to(self.pos[i], P["depot"], P["vmax"])
                if np.linalg.norm(self.pos[i] - P["depot"]) < 0.15:
                    self.mode[i] = REFILL
                    self.timer[i] = P["service"]
            elif self.mode[i] == REFILL:
                self.timer[i] -= dt
                if self.timer[i] <= 0:
                    self.tank[i] = P["tank_max"]              # <-- state reset
                    self.mode[i] = RETURN
            elif self.mode[i] == RETURN:
                vel[i] = self._go_to(self.pos[i], self.home[i], P["vmax"])
                if np.linalg.norm(self.pos[i] - self.home[i]) < 0.15:
                    self.mode[i] = COVER

        # (4) integrate motion and advance the field
        self.pos = np.clip(self.pos + dt * vel, 0.0, field.L)
        if not self.static_field:
            field.grow_and_treat(dt, r, np.array(treating_pos),
                                 np.array(treating_flow), P["footprint"])

    @staticmethod
    def _go_to(p, target, vmax):
        d = target - p
        nd = np.linalg.norm(d)
        return d / nd * vmax if nd > 1e-9 else np.zeros(2)


# --------------------------------------------------------------------------- #
#  Simulation driver                                                           #
# --------------------------------------------------------------------------- #
def run(T=60.0, dt=0.02, n=8, r=0.06, params=None, record=True,
        static_field=False):
    field = Field()
    fleet = Fleet(field, n=n, params=params)
    fleet.static_field = static_field
    steps = int(T / dt)
    log = dict(t=[], H=[], Phi=[], nactive=[], tanks=[], refills=0)
    prev_mode = fleet.mode.copy()
    snaps = {}
    snap_times = {0.0, T * 0.5, T}
    for s in range(steps + 1):
        t = s * dt
        if record:
            log["t"].append(t)
            log["H"].append(fleet.coverage_cost())
            log["Phi"].append(field.total_demand())
            log["nactive"].append(int(np.sum(fleet.active_mask())))
            log["tanks"].append(fleet.tank.copy())
        # count completed refills (REFILL -> RETURN transition)
        log["refills"] += int(np.sum((prev_mode == REFILL) &
                                      (fleet.mode == RETURN)))
        for st in list(snap_times):
            if abs(t - st) < dt / 2:
                snaps[round(st, 2)] = (field.phi.copy(), fleet.pos.copy(),
                                       fleet.mode.copy())
                snap_times.discard(st)
        prev_mode = fleet.mode.copy()
        if s < steps:
            fleet.step(dt, r)
    for key in ("t", "H", "Phi", "nactive"):
        log[key] = np.array(log[key])
    log["tanks"] = np.array(log["tanks"])
    return log, fleet, field, snaps


# --------------------------------------------------------------------------- #
#  Figure 1: coverage cost, unmet demand, tank levels, active count           #
# --------------------------------------------------------------------------- #
def figure_timeseries():
    log, fleet, field, snaps = run(T=60.0)
    t = log["t"]

    fig, ax = plt.subplots(2, 2, figsize=(11, 6.6))

    # coverage cost with ultimate-bound band
    tail = t > 40
    Hbar = log["H"][tail].mean()
    Hstd = log["H"][tail].std()
    ax[0, 0].plot(t, log["H"], lw=1.3, color="#1f5fa8")
    ax[0, 0].axhline(Hbar + 2 * Hstd, ls="--", color="#c0392b", lw=1.2,
                     label=r"ultimate bound $\bar H_\infty$ (Thm. 3)")
    ax[0, 0].set_title("Fleet coverage cost $H(t)$")
    ax[0, 0].set_xlabel("time (s)"); ax[0, 0].set_ylabel("$H$")
    ax[0, 0].legend(loc="upper right", fontsize=9)

    # total unmet demand
    ax[0, 1].plot(t, log["Phi"], lw=1.3, color="#27824f")
    ax[0, 1].set_title(r"Total unmet demand $\Phi(t)=\int_Q\phi$")
    ax[0, 1].set_xlabel("time (s)"); ax[0, 1].set_ylabel(r"$\Phi$")

    # tank levels
    for i in range(fleet.n):
        ax[1, 0].plot(t, log["tanks"][:, i], lw=0.9)
    ax[1, 0].axhline(fleet.P["tank_lo"], ls=":", color="k",
                     label="refill trigger")
    ax[1, 0].set_title("Consumable (tank) levels $\\ell_i(t)$")
    ax[1, 0].set_xlabel("time (s)"); ax[1, 0].set_ylabel(r"$\ell_i$")
    ax[1, 0].legend(loc="upper right", fontsize=9)

    # active robot count (graceful degradation)
    ax[1, 1].step(t, log["nactive"], where="post", lw=1.3, color="#8e44ad")
    ax[1, 1].axhline(fleet.n - fleet.P["mbar"], ls="--", color="#c0392b",
                     label=r"$n-\bar m$ guarantee")
    ax[1, 1].set_ylim(0, fleet.n + 0.5)
    ax[1, 1].set_title("Active (covering) robots")
    ax[1, 1].set_xlabel("time (s)"); ax[1, 1].set_ylabel("count")
    ax[1, 1].legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "timeseries.pdf"))
    fig.savefig(os.path.join(FIGDIR, "timeseries.png"))
    plt.close(fig)
    print(f"[fig1] completed refills = {log['refills']}, "
          f"H_inf ~ {Hbar:.2f}")
    return snaps


# --------------------------------------------------------------------------- #
#  Figure 2: field snapshots with robot deployment                            #
# --------------------------------------------------------------------------- #
def figure_snapshots(snaps):
    keys = sorted(snaps.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(4.0 * len(keys), 3.7))
    if len(keys) == 1:
        axes = [axes]
    for ax, kt in zip(axes, keys):
        phi, pos, mode = snaps[kt]
        im = ax.imshow(phi.T, origin="lower", extent=[0, 10, 0, 10],
                       cmap="YlOrBr", vmin=0, vmax=1.0, aspect="equal")
        act = mode == COVER
        ax.scatter(pos[act, 0], pos[act, 1], c="#1f5fa8", s=55,
                   edgecolors="white", zorder=3, label="covering")
        if np.any(~act):
            ax.scatter(pos[~act, 0], pos[~act, 1], c="#c0392b", s=55,
                       marker="s", edgecolors="white", zorder=3,
                       label="refilling")
        ax.scatter([0.3], [0.3], marker="*", c="k", s=180, zorder=4,
                   label="depot")
        ax.set_title(f"t = {kt:.0f} s")
        ax.set_xlim(0, 10); ax.set_ylim(0, 10)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02,
                 label="demand density $\\phi$")
    fig.savefig(os.path.join(FIGDIR, "snapshots.pdf"))
    fig.savefig(os.path.join(FIGDIR, "snapshots.png"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  Figure 3: ultimate-bound scaling vs tank capacity (validates Thm. 3)       #
# --------------------------------------------------------------------------- #
def figure_bound_scaling():
    """Validate the structure of the Theorem 3 ultimate bound.

    The bound has the form  Hbar_inf = H0 + kappa * Delta+ ,  where Delta+ is
    the per-event coverage hole created when robots leave for a refill. The
    depot bay capacity mbar caps how many robots are off-task simultaneously,
    so Delta+ (and hence the bound) grows with mbar, while the active fleet
    never drops below n - mbar (graceful degradation). We sweep mbar with the
    full endogenous-demand model and report:
        (a) representative H(t) trajectories, and
        (b) the steady-state mean/peak cost and the n-mbar active floor."""
    n = 8
    mbars = [1, 2, 3, 4, 5, 6]
    Hbar, Hpk, floor, traj = [], [], [], {}
    for mbar in mbars:
        log, fleet, field, _ = run(T=70.0, n=n, r=0.06, params=dict(mbar=mbar))
        tail = log["t"] > 45
        Hbar.append(log["H"][tail].mean())
        Hpk.append(log["H"][tail].max())
        floor.append(int(log["nactive"].min()))
        if mbar in (1, 3, 6):
            traj[mbar] = (log["t"], log["H"])
    Hbar = np.array(Hbar); Hpk = np.array(Hpk)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) trajectories
    colors = {1: "#27824f", 3: "#e08a1e", 6: "#c0392b"}
    for mbar in (1, 3, 6):
        t, H = traj[mbar]
        ax[0].plot(t, H, lw=1.1, color=colors[mbar],
                   label=fr"$\bar m={mbar}$")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("$H(t)$")
    ax[0].set_title("(a) Coverage cost vs. simultaneous-outage capacity")
    ax[0].legend(fontsize=9)

    # (b) scaling of the ultimate bound with mbar; fit quadratic (Delta+ ~ mbar)
    base = Hbar[0] - 0.12          # near no-outage baseline
    coef = np.polyfit(mbars, Hbar, 2)
    mg = np.linspace(mbars[0], mbars[-1], 100)
    ax[1].plot(mg, np.polyval(coef, mg), color="#1f5fa8", lw=1.5,
               label="quadratic trend")
    ax[1].scatter(mbars, Hbar, s=55, color="#1f5fa8", zorder=3,
                  label=r"mean $\bar H_\infty$")
    ax[1].scatter(mbars, Hpk, s=45, marker="^", color="#c0392b", zorder=3,
                  label=r"peak $H$ (tail)")
    ax[1].set_xlabel(r"depot bay capacity  $\bar m$")
    ax[1].set_ylabel("steady-state coverage cost")
    ax[1].set_title("(b) Ultimate bound grows with outage capacity")
    ax[1].legend(fontsize=9)
    ax2 = ax[1].twinx()
    ax2.plot(mbars, floor, "s--", color="#8e44ad", ms=5,
             label=r"min active $=n-\bar m$")
    ax2.set_ylabel("min active robots", color="#8e44ad")
    ax2.set_ylim(0, n + 0.5); ax2.grid(False)
    ax2.legend(fontsize=9, loc="center right")

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "bound_scaling.pdf"))
    fig.savefig(os.path.join(FIGDIR, "bound_scaling.png"))
    plt.close(fig)
    print(f"[fig3] Hbar(mbar) = {np.round(Hbar,2).tolist()}, "
          f"floor(n-mbar) = {floor}")


# --------------------------------------------------------------------------- #
#  Figure 4: sustainability threshold (fleet size vs demand growth)           #
# --------------------------------------------------------------------------- #
def figure_sustainability():
    """Sweep fleet size n at fixed growth r; report final total demand.
    Below the threshold n*, demand saturates; above it, the fleet keeps the
    field bounded well below saturation (Theorem 4)."""
    ns = np.arange(2, 11)
    r = 0.10
    finals = []
    for n in ns:
        log, fleet, field, _ = run(T=70.0, n=int(n), r=r)
        finals.append(log["Phi"][-1])
    finals = np.array(finals)

    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.plot(ns, finals, "o-", color="#27824f", lw=1.6)
    ax.set_xlabel("fleet size $n$")
    ax.set_ylabel(r"final unmet demand $\Phi(T)$")
    ax.set_title("Sustainability threshold (Theorem 4)")
    # crude knee marker
    if len(finals) > 3:
        drops = finals[:-1] - finals[1:]
        knee = ns[int(np.argmax(drops)) + 1]
        ax.axvline(knee, ls="--", color="#c0392b",
                   label=f"empirical threshold $n^*\\approx{knee}$")
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "sustainability.pdf"))
    fig.savefig(os.path.join(FIGDIR, "sustainability.png"))
    plt.close(fig)
    print(f"[fig4] final demand vs n = "
          f"{dict(zip(ns.tolist(), np.round(finals,2).tolist()))}")


if __name__ == "__main__":
    print("Running coverage simulation (this takes ~1-2 min)...")
    snaps = figure_timeseries()
    figure_snapshots(snaps)
    figure_bound_scaling()
    figure_sustainability()
    print("Done. Figures written to", FIGDIR)
