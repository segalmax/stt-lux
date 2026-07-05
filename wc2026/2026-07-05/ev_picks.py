#!/usr/bin/env python3
"""WC2026 bookies-grounded EV picks — 48h window from 2026-07-05 07:04 IDT.

Upcoming Round-of-16 matches in the next 48h (kickoffs in IDT; BST+2 / ET+7):
   1. Brazil v Norway      23:00 IDT Sun Jul 5  (21:00 BST / 4pm ET)
   2. Mexico v England     03:00 IDT Mon Jul 6  (01:00 BST / 8pm ET Jul 5)
   3. Portugal v Spain     22:00 IDT Mon Jul 6  (20:00 BST / 3pm ET)
   4. USA v Belgium        03:00 IDT Tue Jul 7  (01:00 BST / 8pm ET Jul 6)

All Round of 16: direction 2 pts, exact 5 pts -> EV = 2*P(class) + 3*P(exact).
bet365 odds via kickoff.co.uk. Tue Jul 7 games (Argentina v Egypt 19:00 IDT,
Switzerland v Colombia 23:00 IDT) fall outside the 48h window -> excluded.

Caveat: bet365 correct-score list from the page is partial (~15 lines, no
"any other score" bucket); de-vigged WITHIN each outcome class from the
scorelines actually listed.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUTDIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# MATCH DATA — correct-score dicts are (home_goals, away_goals): decimal odds
# ---------------------------------------------------------------------------
MATCHES = [
    {
        "home": "Brazil", "away": "Norway", "stage": "r16",
        "ko": "23:00 IDT Sun Jul 5",
        "x12": {"home": 1.80, "draw": 3.60, "away": 4.50},
        "cs": {
            (1,1):7.00, (2,1):9.00, (1,0):9.00, (2,0):10.00,
            (1,2):15.00, (0,1):15.00, (3,1):15.00, (2,2):13.00,
            (0,0):12.00, (3,0):15.00, (0,2):26.00, (3,2):23.00,
            (4,1):29.00, (4,0):29.00, (1,3):34.00,
        },
    },
    {
        "home": "Mexico", "away": "England", "stage": "r16",
        "ko": "03:00 IDT Mon Jul 6",
        "x12": {"home": 2.10, "draw": 2.20, "away": 1.40},
        "cs": {
            (1,1):5.50, (0,1):6.00, (1,0):7.50, (0,0):6.50,
            (1,2):9.00, (0,2):10.00, (2,1):12.00, (2,0):14.00,
            (2,2):18.00, (1,3):22.00, (0,3):22.00, (3,1):28.00,
            (3,0):40.00, (2,3):40.00, (3,2):40.00,
        },
    },
    {
        "home": "Portugal", "away": "Spain", "stage": "r16",
        "ko": "22:00 IDT Mon Jul 6",
        "x12": {"home": 3.00, "draw": 2.60, "away": 1.91},
        "cs": {
            (1,1):6.00, (0,1):7.50, (1,2):8.00, (0,2):9.00,
            (1,0):12.00, (2,1):14.00, (1,3):14.00, (0,0):11.00,
            (2,2):14.00, (0,3):16.00, (2,0):22.00, (2,3):25.00,
            (1,4):33.00, (3,1):33.00, (0,4):33.00,
        },
    },
    {
        "home": "USA", "away": "Belgium", "stage": "r16",
        "ko": "03:00 IDT Tue Jul 7",
        "x12": {"home": 2.63, "draw": 3.40, "away": 2.63},  # pick'em; USA (home) taken as fav on tie
        "cs": {
            (1,1):6.50, (1,2):11.00, (2,1):11.00, (0,1):11.00,
            (1,0):11.00, (2,2):12.00, (0,2):15.00, (2,0):15.00,
            (0,0):12.00, (1,3):21.00, (3,1):21.00, (2,3):26.00,
            (3,2):26.00, (0,3):29.00, (3,0):29.00,
        },
    },
]

STAGE_PTS = {  # (direction, exact)
    "group": (1, 3), "r32": (2, 5), "r16": (2, 5),
    "qf": (4, 8), "sf": (5, 10), "third": (5, 10), "final": (8, 15),
}

def slug(s):
    return s.lower().replace(" ", "_")

def process(m):
    o = m["x12"]
    imp = np.array([1/o["home"], 1/o["draw"], 1/o["away"]])
    P_HOME, P_DRAW, P_AWAY = imp / imp.sum()

    home_imp, draw_imp, away_imp = {}, {}, {}
    for (hg, ag), od in m["cs"].items():
        ip = 1.0 / od
        if hg > ag:   home_imp[(hg, ag)] = ip
        elif hg == ag: draw_imp[(hg, ag)] = ip
        else:          away_imp[(hg, ag)] = ip

    def norm(d, target):
        s = sum(d.values())
        return {k: v / s * target for k, v in d.items()} if s > 0 else {}

    p_exact = {}
    p_exact.update(norm(home_imp, P_HOME))
    p_exact.update(norm(draw_imp, P_DRAW))
    p_exact.update(norm(away_imp, P_AWAY))

    if P_HOME >= P_AWAY:
        fav, dog = m["home"], m["away"]
        p_favwin, p_dogwin = P_HOME, P_AWAY
        fav_is_home = True
    else:
        fav, dog = m["away"], m["home"]
        p_favwin, p_dogwin = P_AWAY, P_HOME
        fav_is_home = False

    dir_pts, exact_pts = STAGE_PTS[m["stage"]]

    def cls_prob(hg, ag):
        if hg > ag:  return P_HOME
        if hg == ag: return P_DRAW
        return P_AWAY

    rows = []
    for (hg, ag), pe in p_exact.items():
        ev = dir_pts * cls_prob(hg, ag) + (exact_pts - dir_pts) * pe
        rows.append(((hg, ag), pe, ev))
    rows.sort(key=lambda r: -r[2])

    def fav_dog(hg, ag):
        return (hg, ag) if fav_is_home else (ag, hg)

    return dict(m=m, P_HOME=P_HOME, P_DRAW=P_DRAW, P_AWAY=P_AWAY,
                fav=fav, dog=dog, p_favwin=p_favwin, p_dogwin=p_dogwin,
                fav_is_home=fav_is_home, fav_dog=fav_dog, rows=rows,
                dir_pts=dir_pts, exact_pts=exact_pts)

def heatmap(r):
    m, rows, fav_dog = r["m"], r["rows"], r["fav_dog"]
    fav, dog = r["fav"], r["dog"]
    best = rows[0]
    N = 6
    ev_grid = np.full((N, N), np.nan)
    pe_grid = np.zeros((N, N))
    for (hg, ag), pe, ev in rows:
        fg, dg = fav_dog(hg, ag)
        if 0 <= fg < N and 0 <= dg < N:
            ev_grid[fg, dg] = ev
            pe_grid[fg, dg] = pe
    ev_plot = np.nan_to_num(ev_grid, nan=0.0)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(ev_plot, origin="lower", cmap="YlOrRd", aspect="equal")
    for fg in range(N):
        for dg in range(N):
            ev = ev_grid[fg, dg]
            if not np.isnan(ev):
                ax.text(dg, fg + 0.16, f"{ev:.2f}", ha="center", va="center",
                        fontsize=12, fontweight="bold", color="black")
                ax.text(dg, fg - 0.24, f"{pe_grid[fg, dg]*100:.1f}%", ha="center",
                        va="center", fontsize=8, color="black")
            else:
                ax.text(dg, fg, "·", ha="center", va="center", fontsize=10, color="gray")

    bfg, bdg = fav_dog(*best[0])
    ax.add_patch(Rectangle((bdg - 0.5, bfg - 0.5), 1, 1, fill=False, edgecolor="blue", lw=3))
    for k in range(N):  # draw diagonal dotted
        ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False,
                               edgecolor="black", lw=1.2, linestyle=":"))
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xlabel(f"{dog} goals", fontsize=11)
    ax.set_ylabel(f"{fav} goals", fontsize=11)
    ax.set_title(f"{fav} v {dog} — best: {fav} {bfg}-{bdg} (EV {best[2]:.2f})\n"
                 f"{m['stage'].upper()} · bet365 de-vigged · KO {m['ko']}", fontsize=12)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("EV (points)")
    fig.tight_layout()
    fname = f"{slug(fav)}_v_{slug(dog)}_heatmap.png"
    fig.savefig(os.path.join(OUTDIR, fname), dpi=140)
    plt.close(fig)
    return fname

def main():
    md = ["# WC2026 EV picks — 2026-07-05 (IDT, 48h window)\n",
          "4 upcoming Round-of-16 matches in the next 48h (kickoffs Sun Jul 5 23:00 IDT "
          "→ Tue Jul 7 03:00 IDT). bet365 odds via kickoff.co.uk, de-vigged.\n",
          "**Scoring (R16):** direction 2 pts, exact 5 pts → EV = 2·P(class) + 3·P(exact).\n",
          "**Caveat:** bet365 correct-score list is partial (~15 lines, no 'any other score' "
          "bucket); de-vigged WITHIN each outcome class from scorelines listed.\n"]
    summary = []
    print(f"{'MATCH':<24}{'KO IDT':<22}{'BEST PICK':<20}{'EV':>6}")
    for m in MATCHES:
        r = process(m)
        rows = r["rows"]
        fav, dog = r["fav"], r["dog"]
        best = rows[0]
        bfg, bdg = r["fav_dog"](*best[0])
        draws = [x for x in rows if x[0][0] == x[0][1]]
        best_draw = max(draws, key=lambda x: x[2]) if draws else None
        fname = heatmap(r)

        label = f"{m['home']} v {m['away']}"
        pick = f"{fav} {bfg}-{bdg}"
        print(f"{label:<24}{m['ko']:<22}{pick:<20}{best[2]:>6.3f}")

        summary.append((label, m["ko"], pick, best[2], best_draw, fav, dog))

        md.append(f"## {label} — {m['stage'].upper()} · KO {m['ko']}\n")
        md.append(f"De-vigged 1X2: {m['home']} **{r['P_HOME']*100:.1f}%** · "
                  f"Draw **{r['P_DRAW']*100:.1f}%** · {m['away']} **{r['P_AWAY']*100:.1f}%**. "
                  f"Favorite: **{fav}** (win {r['p_favwin']*100:.1f}%).\n")
        md.append("| Scoreline (fav-dog) | P(exact) | EV |")
        md.append("|---|---|---|")
        for (hg, ag), pe, ev in rows[:6]:
            fg, dg = r["fav_dog"](hg, ag)
            md.append(f"| {fav} {fg}-{dg} | {pe*100:.2f}% | {ev:.3f} |")
        md.append("")
        md.append(f"**Best pick:** {fav} {bfg}-{bdg} — EV {best[2]:.3f} "
                  f"(P {best[1]*100:.2f}%)  ")
        if best_draw:
            md.append(f"**Best draw (contrast):** {best_draw[0][0]}-{best_draw[0][1]} — "
                      f"EV {best_draw[2]:.3f} (P {best_draw[1]*100:.2f}%)  ")
        md.append(f"![heatmap]({fname})\n")

    md.append("## Summary across all matches\n")
    md.append("| Match | KO IDT | Best pick | EV | Best draw |")
    md.append("|---|---|---|---|---|")
    for label, ko, pick, ev, bd, fav, dog in summary:
        bdtxt = f"{bd[0][0]}-{bd[0][1]} (EV {bd[2]:.2f})" if bd else "—"
        md.append(f"| {label} | {ko} | {pick} | {ev:.3f} | {bdtxt} |")
    md.append("")
    with open(os.path.join(OUTDIR, "summary.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\nSaved summary.md and heatmaps to", OUTDIR)

if __name__ == "__main__":
    main()
