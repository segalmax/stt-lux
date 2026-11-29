#!/usr/bin/env python3
"""
World Cup 2026 — bookies-grounded EV correct-score picks + heatmaps.
Date: 2026-07-02 (Asia/Jerusalem). 48h window (matches KO 2026-07-02..2026-07-04 IDT).
Source: bet365 odds via kickoff.co.uk correct-score + 1X2 markets.
Stage: Round of 32  -> direction=2, exact=5.
EV(scoreline) = direction*P(class) + (exact-direction)*P(exact)
             = 2*P(class) + 3*P(exact)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = os.path.dirname(os.path.abspath(__file__))
STAGE_DIR, STAGE_EX = 2, 5  # Round of 32

# ---- Match data: bet365 (kickoff.co.uk) --------------------------------------
# team order = (home, away). odds = decimal. cs = list of (home_goals, away_goals, odds)
MATCHES = [
    {
        "home": "Spain", "away": "Austria", "ko": "Thu 22:00 IDT",
        "x2": {"H": 1.30, "D": 5.25, "A": 10.00},
        "cs": [(2,0,6.00),(1,0,6.50),(3,0,8.50),(2,1,9.00),(1,1,10.00),(3,1,13.00),
               (0,0,12.00),(4,0,15.00),(0,1,21.00),(4,1,21.00),(2,2,26.00),(1,2,29.00),
               (5,0,29.00),(3,2,34.00),(5,1,41.00)],
    },
    {
        "home": "Portugal", "away": "Croatia", "ko": "Fri 02:00 IDT",
        "x2": {"H": 1.73, "D": 3.60, "A": 5.00},
        "cs": [(1,0,7.00),(1,1,7.00),(2,0,8.50),(2,1,9.00),(0,0,9.50),(0,1,13.00),
               (3,0,15.00),(3,1,15.00),(1,2,17.00),(2,2,17.00),(0,2,26.00),(3,2,29.00),
               (4,0,29.00),(4,1,34.00),(1,3,41.00)],
    },
    {
        "home": "Switzerland", "away": "Algeria", "ko": "Fri 06:00 IDT",
        "x2": {"H": 2.00, "D": 3.20, "A": 4.20},
        "cs": [(1,0,7.00),(1,1,6.50),(2,0,9.50),(2,1,9.50),(0,0,8.00),(0,1,11.00),
               (1,2,15.00),(3,0,19.00),(3,1,19.00),(2,2,17.00),(0,2,21.00),(3,2,34.00),
               (1,3,41.00),(4,0,41.00),(4,1,41.00)],
    },
    {
        "home": "Australia", "away": "Egypt", "ko": "Fri 21:00 IDT",
        "x2": {"H": 2.40, "D": 1.88, "A": 2.45},
        "cs": [(0,1,5.00),(1,1,5.00),(0,0,4.50),(1,0,7.00),(0,2,10.00),(1,2,10.00),
               (2,1,14.00),(2,0,16.00),(2,2,20.00),(0,3,25.00),(1,3,25.00),(3,1,40.00),
               (3,0,40.00),(2,3,40.00),(3,2,50.00)],
    },
    {
        "home": "Argentina", "away": "Cape Verde", "ko": "Sat 01:00 IDT",
        "x2": {"H": 1.167, "D": 7.50, "A": 15.00},   # 1/6, 13/2, 14/1
        "cs": [(2,0,4.50),(3,0,6.00),(1,0,5.50),(4,0,8.50),(2,1,12.00),(3,1,13.00),
               (1,1,15.00),(0,0,13.00),(5,0,17.00),(4,1,21.00),(0,1,29.00),(5,1,34.00),
               (6,0,34.00),(2,2,41.00),(3,2,41.00)],
    },
    {
        "home": "Colombia", "away": "Ghana", "ko": "Sat 04:30 IDT",
        "x2": {"H": 1.50, "D": 4.00, "A": 7.50},
        "cs": [(1,0,5.50),(2,0,6.50),(1,1,8.00),(2,1,9.50),(0,0,8.00),(3,0,10.00),
               (0,1,15.00),(3,1,15.00),(4,0,21.00),(1,2,23.00),(2,2,23.00),(4,1,29.00),
               (0,2,41.00),(3,2,41.00),(5,0,41.00)],
    },
]


def devig_1x2(x2):
    imp = {k: 1.0 / v for k, v in x2.items()}
    s = sum(imp.values())
    return {k: v / s for k, v in imp.items()}


def cls_of(hg, ag):
    return "H" if hg > ag else ("A" if ag > hg else "D")


def price_match(m):
    p1x2 = devig_1x2(m["x2"])
    # bucket correct-scores by class, de-vig within class to sum to class prob
    buckets = {"H": [], "D": [], "A": []}
    for hg, ag, od in m["cs"]:
        buckets[cls_of(hg, ag)].append((hg, ag, 1.0 / od))
    scores = {}  # (hg,ag) -> P(exact)
    for c, items in buckets.items():
        tot = sum(x[2] for x in items)
        if tot == 0:
            continue
        for hg, ag, imp in items:
            scores[(hg, ag)] = imp / tot * p1x2[c]
    # favorite by win prob
    fav_is_home = p1x2["H"] >= p1x2["A"]
    fav = m["home"] if fav_is_home else m["away"]
    dog = m["away"] if fav_is_home else m["home"]
    fav_cls = "H" if fav_is_home else "A"
    # EV per scoreline
    ev = {}
    for (hg, ag), pex in scores.items():
        c = cls_of(hg, ag)
        ev[(hg, ag)] = STAGE_DIR * p1x2[c] + (STAGE_EX - STAGE_DIR) * pex
    return {
        "p1x2": p1x2, "scores": scores, "ev": ev,
        "fav": fav, "dog": dog, "fav_is_home": fav_is_home, "fav_cls": fav_cls,
        **m,
    }


def fav_dog_goals(hg, ag, fav_is_home):
    # returns (fav_goals, dog_goals)
    return (hg, ag) if fav_is_home else (ag, hg)


def render_heatmap(r):
    N = 6  # 0..5
    ev_grid = np.full((N, N), np.nan)   # rows = fav goals (y), cols = dog goals (x)
    pex_grid = np.full((N, N), np.nan)
    for (hg, ag), evv in r["ev"].items():
        fg, dg = fav_dog_goals(hg, ag, r["fav_is_home"])
        if fg < N and dg < N:
            ev_grid[fg, dg] = evv
            pex_grid[fg, dg] = r["scores"][(hg, ag)]

    # best cell (highest EV)
    best = max(r["ev"].items(), key=lambda kv: kv[1])
    (bhg, bag), bev = best
    bfg, bdg = fav_dog_goals(bhg, bag, r["fav_is_home"])

    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    masked = np.ma.masked_invalid(ev_grid)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad("#f2f2f2")
    vmax = np.nanmax(ev_grid)
    im = ax.imshow(masked, cmap=cmap, origin="lower", vmin=0, vmax=vmax, aspect="equal")

    for fg in range(N):
        for dg in range(N):
            e = ev_grid[fg, dg]
            if np.isnan(e):
                ax.text(dg, fg, "—", ha="center", va="center", color="#bbb", fontsize=9)
                continue
            frac = e / vmax if vmax else 0
            col = "white" if frac > 0.62 else "#1a1a1a"
            ax.text(dg, fg, f"{e:.2f}", ha="center", va="center",
                    color=col, fontsize=13, fontweight="bold")
            ax.text(dg, fg + 0.30, f"{pex_grid[fg,dg]*100:.1f}%", ha="center",
                    va="center", color=col, fontsize=7.5)

    # blue box on best cell
    ax.add_patch(Rectangle((bdg - 0.5, bfg - 0.5), 1, 1, fill=False,
                           edgecolor="#0050ff", lw=3.2, zorder=5))
    # dotted draw diagonal
    for d in range(N):
        ax.add_patch(Rectangle((d - 0.5, d - 0.5), 1, 1, fill=False,
                               edgecolor="#333", lw=1.4, ls=(0, (2, 2)), zorder=4))

    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xlabel(f"{r['dog']} goals (underdog)", fontsize=11)
    ax.set_ylabel(f"{r['fav']} goals (favorite)", fontsize=11)
    ax.set_xticks(np.arange(-0.5, N, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)

    # title uses favorite-oriented scoreline (fav-dog)
    ax.set_title(f"{r['fav']} v {r['dog']} — best: {r['fav']} {bfg}-{bdg} (EV {bev:.2f})",
                 fontsize=13, fontweight="bold", pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("EV (points)", fontsize=10)
    fig.text(0.5, 0.008, f"KO {r['ko']}  •  bet365 via kickoff.co.uk  •  Round of 32 "
             f"(dir {STAGE_DIR}/exact {STAGE_EX})  •  big#=EV  small#=P(exact)",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fname = os.path.join(OUT, f"{r['fav'].lower().replace(' ','-')}-v-"
                              f"{r['dog'].lower().replace(' ','-')}.png")
    fig.savefig(fname, dpi=135, bbox_inches="tight")
    plt.close(fig)
    return fname, (bfg, bdg, bev)


def ranked(r, n=6):
    rows = sorted(r["ev"].items(), key=lambda kv: kv[1], reverse=True)[:n]
    out = []
    for (hg, ag), evv in rows:
        out.append((f"{r['home']} {hg}-{ag}", r["scores"][(hg, ag)], evv))
    return out


def best_draw(r):
    draws = {k: v for k, v in r["ev"].items() if k[0] == k[1]}
    (hg, ag), evv = max(draws.items(), key=lambda kv: kv[1])
    return f"{hg}-{ag}", r["scores"][(hg, ag)], evv


def fav_scoreline(r, bfg, bdg):
    # oriented home-away label for the best pick
    hg, ag = (bfg, bdg) if r["fav_is_home"] else (bdg, bfg)
    return f"{r['home']} {hg}-{ag}"


summary = []
print("=" * 78)
for m in MATCHES:
    r = price_match(m)
    fname, (bfg, bdg, bev) = render_heatmap(r)
    p = r["p1x2"]
    print(f"\n### {r['home']} v {r['away']}  ({r['ko']})   [fav: {r['fav']}]")
    print(f"de-vig 1X2: {r['home']} {p['H']*100:.1f}%  Draw {p['D']*100:.1f}%  "
          f"{r['away']} {p['A']*100:.1f}%")
    csum = sum(r['scores'].values())
    print(f"correct-score coverage (listed): {csum*100:.1f}% "
          f"(tail 'any other score' omitted — de-vigged within class)")
    print("Top 6 by EV:  scoreline | P(exact) | EV")
    for label, pex, evv in ranked(r):
        print(f"   {label:<18} {pex*100:5.1f}%   {evv:.3f}")
    bd_label, bd_pex, bd_ev = best_draw(r)
    bestpick = fav_scoreline(r, bfg, bdg)
    print(f"  ► BEST PICK: {bestpick}  (EV {bev:.3f})")
    print(f"  ► best DRAW: {bd_label}  (P {bd_pex*100:.1f}%, EV {bd_ev:.3f})")
    print(f"  img: {os.path.basename(fname)}")
    summary.append({
        "match": f"{r['home']} v {r['away']}", "ko": r["ko"], "fav": r["fav"],
        "pick": bestpick, "ev": bev, "draw": bd_label, "draw_ev": bd_ev,
    })

print("\n" + "=" * 78)
print("SUMMARY — best pick per match")
print(f"{'Match':<26}{'KO':<14}{'Best pick':<20}{'EV':>6}   best-draw")
for s in summary:
    print(f"{s['match']:<26}{s['ko']:<14}{s['pick']:<20}{s['ev']:>6.2f}   "
          f"{s['draw']} (EV {s['draw_ev']:.2f})")
