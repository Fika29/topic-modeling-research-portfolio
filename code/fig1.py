"""Fig.1 research framework: research stages with the KDD process framed explicitly.
Every arrow has one meaning: horizontal arrows = order inside a stage, vertical arrows = next stage
(two parallel arrows only where the LDA and BERTopic branches run separately)."""
from pathlib import Path
OUTDIR = Path(__file__).resolve().parent / "../results/figures_manuscript"
OUTDIR.mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8})
W = 6.5
GAP = 0.30                       # vertical space between stages (room for a visible arrow)
STAGES = [("1", "Data\nselection", 0.50), ("2", "Data\nacquisition", 0.66), ("3", "Data\npreprocessing", 1.42),
          ("4", "Data\ntransformation", 0.62), ("5", "Topic modeling\n(data mining)", 0.80),
          ("6", "Analysis and\ninterpretation", 0.98)]
TOP_H, CONC_H = 0.46, 0.40
H = 0.06 + TOP_H + 0.34 + 0.52 + sum(h for *_, h in STAGES) + GAP * (len(STAGES) - 1) + 0.12 + 0.30 + CONC_H + 0.06

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

GREY_E, GREY_F, STAGE_F = "#555555", "#f4f4f4", "#fbfbfb"
LDA_E, LDA_F = "#257de0", "#e3effc"
BT_E, BT_F = "#f47230", "#fdebdf"
COM_E, COM_F = "#777777", "#ffffff"
INK = "#222222"


def rbox(x, y, w, h, fc, ec, lw=0.8, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=lw, zorder=z))


def text_box(x, y, w, h, title, body, fc, ec, z=3):
    rbox(x, y, w, h, fc, ec, z=z)
    if title:
        ax.text(x + w / 2, y + h - 0.06, title, ha="center", va="top", fontsize=8, fontweight="bold", zorder=z + 1)
        ax.text(x + w / 2, y + (h - 0.20) / 2, body, ha="center", va="center", fontsize=8, linespacing=1.2, zorder=z + 1)
    else:
        ax.text(x + w / 2, y + h / 2, body, ha="center", va="center", fontsize=8, linespacing=1.2, zorder=z + 1)


def arrow(p, q, z=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK,
                                 shrinkA=0, shrinkB=0, zorder=z))


def line(xs, ys, z=6):
    ax.plot(xs, ys, color=INK, lw=0.9, zorder=z, solid_capstyle="butt")


# ── research stages before KDD ──────────────────────────────────────────
top_y = H - 0.06 - TOP_H
text_box(0.10, top_y, 2.55, TOP_H, None, "Problem identification\nand formulation", GREY_F, GREY_E)
text_box(3.85, top_y, 2.55, TOP_H, None, "Literature review", GREY_F, GREY_E)
arrow((2.65, top_y + TOP_H / 2), (3.85, top_y + TOP_H / 2))

# ── KDD stages ──────────────────────────────────────────────────────────
FX, FW = 0.05, 6.40
FTOP = top_y - 0.34
LX, LW = 0.15, 1.18
CX, CW = 1.40, 4.95
PAD, GW = 0.07, 0.30          # padding inside a stage, gap between sub-boxes (room for horizontal arrows)
pos, y = {}, FTOP - 0.52
for num, name, h in STAGES:
    y0 = y - h
    rbox(LX, y0, 6.20, h, STAGE_F, GREY_E, lw=0.9, z=1)
    ax.text(LX + LW / 2, y0 + h / 2, f"{num}. {name}", ha="center", va="center", fontsize=8.5,
            fontweight="bold", linespacing=1.15, zorder=4)
    ax.plot([LX + LW, LX + LW], [y0 + 0.05, y0 + h - 0.05], color="#bbbbbb", lw=0.6, zorder=2)
    pos[num] = (y0, h)
    y = y0 - GAP
FY = pos["6"][0] - 0.12
ax.add_patch(Rectangle((FX, FY), FW, FTOP - FY, fc="none", ec="#333333", lw=1.3, ls=(0, (5, 2)), zorder=0))
ax.text(FX + 0.10, FTOP - 0.09, "Knowledge Discovery in Databases (KDD) process", ha="left", va="top",
        fontsize=9, fontweight="bold")


def row(num, items, sequential=True, y_top=None, h_override=None):
    """place n sub-boxes side by side inside a stage; return their centres"""
    y0, h = pos[num]
    if y_top is not None:
        y0, h = y_top - h_override, h_override
    n = len(items)
    w = (CW - 2 * PAD - GW * (n - 1)) / n
    xs = []
    for i, (title, body, fc, ec) in enumerate(items):
        x = CX + PAD + i * (w + GW)
        text_box(x, y0 + PAD, w, h - 2 * PAD, title, body, fc, ec)
        xs.append((x, w))
    if sequential:
        yc = y0 + h / 2
        for (x1, w1), (x2, _) in zip(xs, xs[1:]):
            arrow((x1 + w1, yc), (x2, yc))
    return [x + w / 2 for x, w in xs], y0 + PAD, y0 + h - PAD


# stage 1 and 2: sequential sub-steps
c1, b1, t1 = row("1", [(None, "Google Scholar profiles of the 21\nInformation Systems faculty members", COM_F, COM_E),
                       (None, "Attributes: title, authors, venue, year,\ncitations; publication years 2010–2026", COM_F, COM_E)])
c2, b2, t2 = row("2", [(None, "SerpAPI author engine\n(≤ 100 records per profile)\n1,420 records", COM_F, COM_E),
                       (None, "Semantic Scholar abstracts\n(title similarity ≥ 0.85)\n43 documents (3.9%)", COM_F, COM_E),
                       (None, "Machine translation\nof titles and abstracts\ninto English", COM_F, COM_E)])

# stage 3: dataset construction (common) then two branches
y0, h = pos["3"]
dc_h = 0.50
dc_y = y0 + h - PAD - dc_h
text_box(CX + PAD, dc_y, CW - 2 * PAD, dc_h, "Dataset construction",
         "exact (−245) and normalized-title (−13) duplicates, years < 2010 (−33),\n"
         "non-publication records (−19) → 1,110 documents", COM_F, COM_E)
lane_gap = 0.26
lane_h = h - 2 * PAD - dc_h - lane_gap
lw_ = (CW - 2 * PAD - GW) / 2
XL = CX + PAD + lw_ / 2
XB = CX + PAD + lw_ + GW + lw_ / 2
text_box(CX + PAD, y0 + PAD, lw_, lane_h, "LDA branch",
         "lowercasing, digit/punctuation removal,\nNLTK + academic stopwords, WordNet lemmas", LDA_F, LDA_E)
text_box(CX + PAD + lw_ + GW, y0 + PAD, lw_, lane_h, "BERTopic branch",
         "minimal cleaning (URLs, e-mails),\nword order kept; 1,109 documents", BT_F, BT_E)
arrow((XL, dc_y), (XL, y0 + PAD + lane_h))
arrow((XB, dc_y), (XB, y0 + PAD + lane_h))

# stages 4 and 5: two independent branches (no arrow between the two boxes)
row("4", [("LDA branch", "unigram bag of words; dictionary filter\n(≥ 3 documents, ≤ 50%): 970 terms", LDA_F, LDA_E),
          ("BERTopic branch", "SBERT embeddings (all-MiniLM-L6-v2,\n384 dimensions) → UMAP (5 dimensions)", BT_F, BT_E)],
    sequential=False)
row("5", [("LDA branch", "online variational Bayes;\nK = 2–15 × 10 seeds;\nK* = 3 (K = 4 alternative)", LDA_F, LDA_E),
          ("BERTopic branch", "HDBSCAN (min_cluster_size = 36) →\nc-TF-IDF (uni- and bigrams) →\noutlier reassignment; 10 seeds", BT_F, BT_E)],
    sequential=False)
c6, b6, t6 = row("6", [("Evaluation", "shared-reference Cᵥ, NPMI,\nTD, perplexity, silhouette,\nARI/NMI; significance tests;\nablation; expert rating", COM_F, COM_E),
                       ("Temporal analysis", "topic labeling; annual shares;\nMann–Kendall, Sen’s slope,\nOLS; explicit lifecycle rules", COM_F, COM_E),
                       ("Roadmap", "differentiated\nrecommendations\nper topic", COM_F, COM_E)])

# ── vertical arrows between stages: exactly one route per transition ─────
XC = CX + CW / 2
lit_x = 3.85 + 2.55 / 2
# literature review -> first step of stage 1 (orthogonal route below the frame title)
yr = FTOP - 0.40
line([lit_x, lit_x], [top_y, yr]); line([c1[0], lit_x], [yr, yr])
arrow((c1[0], yr), (c1[0], t1))
# stage 1 (last step) -> stage 2 (first step)
ym12 = (pos["1"][0] + pos["2"][0] + pos["2"][1]) / 2
line([c1[-1], c1[-1]], [b1, ym12]); line([c2[0], c1[-1]], [ym12, ym12])
arrow((c2[0], ym12), (c2[0], t2))
# stage 2 (last step) -> dataset construction (straight down)
arrow((c2[-1], b2), (c2[-1], dc_y + dc_h))
for a, b in [("3", "4"), ("4", "5")]:                                       # branch-wise
    arrow((XL, pos[a][0] + PAD), (XL, pos[b][0] + pos[b][1] - PAD))
    arrow((XB, pos[a][0] + PAD), (XB, pos[b][0] + pos[b][1] - PAD))
# stage 5 -> stage 6: both branches merge into Evaluation
y5 = pos["5"][0] + PAD
y6 = pos["6"][0] + pos["6"][1] - PAD
ym = (pos["5"][0] + pos["6"][0] + pos["6"][1]) / 2
line([XL, XL], [y5, ym]); line([XB, XB], [y5, ym]); line([c6[0], XB], [ym, ym])
arrow((c6[0], ym), (c6[0], y6))

# ── after KDD ───────────────────────────────────────────────────────────
conc_w = 2.6
conc_x = 6.35 - conc_w                      # right-aligned so the roadmap arrow drops straight into it
text_box(conc_x, 0.06, conc_w, CONC_H, None, "Conclusion and recommendations", GREY_F, GREY_E)
arrow((c6[-1], b6), (c6[-1], 0.06 + CONC_H))   # roadmap -> conclusion

fig.savefig(str(OUTDIR / "fig1_framework.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved", round(H, 2))
