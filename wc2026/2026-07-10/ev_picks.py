#!/usr/bin/env python3
"""World Cup 2026 bookies-grounded EV picks + heatmaps.

Source: current bet365 1X2 + correct-score odds from kickoff.co.uk.
De-vig 1X2 -> P(class). De-vig correct-score WITHIN each outcome class so each
class sums to its 1X2 prob. EV = dir_pts*P(class) + (exact_pts-dir_pts)*P(exact).
Quarter-final scoring: direction 4, exact 8.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DATE = "2026-07-10"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
DIR_PTS, EXACT_PTS = 4, 8  # quarter-final

# Each match: home/away, 1X2 odds, correct-score list (home_goals, away_goals, odds)
MATCHES = [
    {
        "home": "Spain", "away": "Belgium", "ko": "Fri 10 Jul, 22:00 IDT",
        "odds": {"home": 1.60, "draw": 3.90, "away": 5.50},
        "cs": [(1,0,8.00),(2,0,8.00),(1,1,7.50),(2,1,9.00),(3,0,13.00),(3,1,13.00),
               (0,0,12.00),(0,1,17.00),(1,2,19.00),(2,2,17.00),(4,0,23.00),(4,1,26.00),
               (3,2,26.00),(0,2,34.00),(1,3,41.00)],
    },
    {
        "home": "Norway", "away": "England", "ko": "Sat 12 Jul, 00:00 IDT",
        "odds": {"home": 4.20, "draw": 3.70, "away": 1.85},
        "cs": [(1,1,7.00),(1,2,9.00),(0,1,9.00),(0,2,10.00),(2,1,15.00),(1,0,15.00),
               (1,3,15.00),(2,2,13.00),(0,0,13.00),(0,3,17.00),(2,0,23.00),(2,3,23.00),
               (1,4,29.00),(3,1,34.00),(0,4,34.00)],
    },
    {
        "home": "Argentina", "away": "Switzerland", "ko": "Sun 12 Jul, 04:00 IDT",
        "odds": {"home": 1.70, "draw": 3.50, "away": 5.50},
        "cs": [(1,0,6.00),(2,0,7.50),(1,1,7.00),(2,1,9.50),(0,0,8.00),(0,1,13.00),
               (3,0,13.00),(3,1,17.00),(1,2,19.00),(2,2,21.00),(0,2,29.00),(4,0,29.00),
               (4,1,34.00),(3,2,34.00),(1,3,51.00)],
    },
]


def devig_1x2(o):
    imp = {k: 1.0 / v for k, v in o.items()}
    s = sum(imp.values())
    return {k: v / s for k, v in imp.items()}


def cls_of(hg, ag):
    return "home" if hg > ag else ("away" if ag > hg else "draw")


def devig_cs(cs, p1x2):
    """Return dict[(hg,ag)] -> P(exact), normalized within class to the 1X2 prob."""
    by_cls = {"home": [], "draw": [], "away": []}
    for hg, ag, od in cs:
        by_cls[cls_of(hg, ag)].append((hg, ag, 1.0 / od))
    out = {}
    for cl, items in by_cls.items():
        s = sum(imp for _, _, imp in items)
        if s == 0:
            continue
        for hg, ag, imp in items:
            out[(hg, ag)] = imp / s * p1x2[cl]
    return out


def analyze(m):
    p1x2 = devig_1x2(m["odds"])
    pexact = devig_cs(m["cs"], p1x2)
    # favorite by win prob
    if p1x2["home"] >= p1x2["away"]:
        fav, dog, fav_side = m["home"], m["away"], "home"
        p_fav, p_dog = p1x2["home"], p1x2["away"]
    else:
        fav, dog, fav_side = m["away"], m["home"], "away"
        p_fav, p_dog = p1x2["away"], p1x2["home"]

    def fav_dog_goals(hg, ag):
        return (hg, ag) if fav_side == "home" else (ag, hg)

    def p_exact_favdog(fg, dg):
        hg, ag = (fg, dg) if fav_side == "home" else (dg, fg)
        return pexact.get((hg, ag), 0.0)

    # class prob for a fav/dog scoreline
    def p_class(fg, dg):
        if fg > dg:
            return p_fav
        if dg > fg:
            return p_dog
        return p1x2["draw"]

    N = 6
    ev = np.zeros((N, N))
    pe = np.zeros((N, N))
    for fg in range(N):
        for dg in range(N):
            pex = p_exact_favdog(fg, dg)
            e = DIR_PTS * p_class(fg, dg) + (EXACT_PTS - DIR_PTS) * pex
            ev[fg, dg] = e
            pe[fg, dg] = pex

    # rank all scorelines by EV
    ranked = []
    for fg in range(N):
        for dg in range(N):
            ranked.append((fg, dg, ev[fg, dg], pe[fg, dg]))
    ranked.sort(key=lambda r: r[2], reverse=True)

    best = ranked[0]
    best_draw = max([r for r in ranked if r[0] == r[1]], key=lambda r: r[2])

    return {
        "m": m, "p1x2": p1x2, "fav": fav, "dog": dog, "fav_side": fav_side,
        "ev": ev, "pe": pe, "ranked": ranked, "best": best, "best_draw": best_draw,
        "p_fav": p_fav, "p_dog": p_dog,
    }


def heatmap(a, path):
    m, ev, pe = a["m"], a["ev"], a["pe"]
    fav, dog = a["fav"], a["dog"]
    N = ev.shape[0]
    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    im = ax.imshow(ev, origin="lower", cmap="YlOrRd", aspect="equal")
    for fg in range(N):
        for dg in range(N):
            ax.text(dg, fg + 0.16, f"{ev[fg,dg]:.2f}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color="black")
            ax.text(dg, fg - 0.22, f"{pe[fg,dg]*100:.1f}%", ha="center", va="center",
                    fontsize=7.5, color="#333333")
    # draw diagonal dotted outline
    for i in range(N):
        ax.add_patch(Rectangle((i-0.5, i-0.5), 1, 1, fill=False,
                     edgecolor="#1f4e79", linestyle=":", linewidth=1.4))
    # blue box on best cell
    bfg, bdg = a["best"][0], a["best"][1]
    ax.add_patch(Rectangle((bdg-0.5, bfg-0.5), 1, 1, fill=False,
                 edgecolor="blue", linewidth=3))
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xlabel(f"{dog} goals (underdog)", fontsize=11)
    ax.set_ylabel(f"{fav} goals (favorite)", fontsize=11)
    ax.set_title(f"{fav} v {dog} — best: {fav} {bfg}-{bdg} (EV {ev[bfg,bdg]:.2f})",
                 fontsize=13, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("EV (points)")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    summary = []
    for m in MATCHES:
        a = analyze(m)
        slug = f"{m['home']}-{m['away']}".lower().replace(" ", "-")
        path = os.path.join(OUTDIR, f"heatmap-{slug}.png")
        heatmap(a, path)
        fav, dog = a["fav"], a["dog"]
        p = a["p1x2"]
        print("=" * 64)
        print(f"{m['home']} v {m['away']}  ({m['ko']})  [QF]")
        print(f"  de-vig 1X2: {m['home']} {p['home']*100:.1f}% | "
              f"Draw {p['draw']*100:.1f}% | {m['away']} {p['away']*100:.1f}%")
        print(f"  favorite: {fav} ({a['p_fav']*100:.1f}%)   underdog: {dog}")
        print(f"  Top 6 scorelines by EV (fav {fav} - dog {dog}):")
        print(f"    {'scoreline':<16}{'P(exact)':>10}{'EV':>8}")
        for fg, dg, e, pe in a["ranked"][:6]:
            print(f"    {fav+' '+str(fg)+'-'+str(dg)+' '+dog:<16}"
                  f"{pe*100:>9.1f}%{e:>8.2f}")
        b = a["best"]; bd = a["best_draw"]
        print(f"  BEST PICK : {fav} {b[0]}-{b[1]} {dog}  "
              f"(EV {b[2]:.2f}, P {b[3]*100:.1f}%)")
        print(f"  BEST DRAW : {b[0] if False else bd[0]}-{bd[1]}  "
              f"(EV {bd[2]:.2f}, P {bd[3]*100:.1f}%)")
        summary.append({
            "match": f"{m['home']} v {m['away']}", "ko": m["ko"],
            "fav": fav, "dog": dog,
            "pick": f"{fav} {b[0]}-{b[1]}", "ev": b[2], "pexact": b[3],
            "draw": f"{bd[0]}-{bd[1]}", "draw_ev": bd[2],
        })
    print("\n" + "=" * 64)
    print("SUMMARY — best pick per match")
    print(f"{'match':<26}{'KO (IDT)':<20}{'pick':<16}{'EV':>6}")
    for s in summary:
        print(f"{s['match']:<26}{s['ko']:<20}{s['pick']:<16}{s['ev']:>6.2f}")
    print("\nCaveat: correct-score list from bet365 page omits a small 'any other "
          "score' tail; de-vigged within each class from the ~15 listed scorelines.")


if __name__ == "__main__":
    main()
