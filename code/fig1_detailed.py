"""Supplementary Fig. S1: very detailed research framework (replication-level), same reading rules as Fig.1:
horizontal arrows = order inside a block, vertical arrows = next step/stage; LDA (blue) and BERTopic (orange)
branches run in parallel from preprocessing to topic modeling."""
from pathlib import Path
OUTDIR = Path(__file__).resolve().parent / "../results/figures_manuscript"
OUTDIR.mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8})
W = 6.5
LH = 0.128                      # line height (in) at 8 pt
INK = "#222222"
GREY_E, GREY_F, STAGE_F = "#555555", "#f4f4f4", "#fbfbfb"
LDA_E, LDA_F = "#257de0", "#e3effc"
BT_E, BT_F = "#f47230", "#fdebdf"
COM_E, COM_F = "#777777", "#ffffff"
SHAPES = []                     # deferred drawing: (kind, args)


def bh(text, title=False):
    return text.count("\n") * LH + LH + 0.09 + (0.15 if title else 0)


def rbox(x, y, w, h, fc, ec, lw=0.8, z=1):
    SHAPES.append(("box", (x, y, w, h, fc, ec, lw, z)))


def label(x, y, s, **kw):
    SHAPES.append(("text", (x, y, s, kw)))


def step(x, y_top, w, num, text, ec, fc="#ffffff"):
    """step box anchored at its top edge; returns bottom y"""
    h = bh(text)
    rbox(x, y_top - h, w, h, fc, ec, lw=0.8, z=3)
    label(x + 0.06, y_top - 0.045, num, ha="left", va="top", fontsize=8, fontweight="bold", zorder=5)
    label(x + 0.06 + 0.32, y_top - 0.045, text, ha="left", va="top", fontsize=8, linespacing=1.18, zorder=5)
    return y_top - h


def arrow(p, q):
    SHAPES.append(("arrow", (p, q)))


def line(xs, ys):
    SHAPES.append(("line", (xs, ys)))


def vchain(x, y_top, w, steps, ec):
    """vertical chain of steps; returns (bottom y, list of (top,bottom))"""
    y, spans = y_top, []
    for i, (num, txt) in enumerate(steps):
        b = step(x, y, w, num, txt, ec)
        spans.append((y, b))
        if i < len(steps) - 1:
            arrow((x + w / 2, b), (x + w / 2, b - 0.12))
            y = b - 0.12
        else:
            y = b
    return y, spans


def chain_height(steps):
    return sum(bh(t) for _, t in steps) + 0.12 * (len(steps) - 1)


def hchain(x, y_top, w_total, steps, ec, gap=0.26):
    """horizontal chain of equally wide steps (heights equalized); returns (bottom y, boxes)"""
    n = len(steps)
    w = (w_total - gap * (n - 1)) / n
    h = max(bh(t) for _, t in steps)
    boxes = []
    for i, (num, txt) in enumerate(steps):
        bx = x + i * (w + gap)
        rbox(bx, y_top - h, w, h, "#ffffff", ec, lw=0.8, z=3)
        label(bx + 0.06, y_top - 0.045, num, ha="left", va="top", fontsize=8, fontweight="bold", zorder=5)
        label(bx + 0.36, y_top - 0.045, txt, ha="left", va="top", fontsize=8, linespacing=1.18, zorder=5)
        boxes.append((bx, w))
        if i:
            arrow((bx - gap, y_top - h / 2), (bx, y_top - h / 2))
    return y_top - h, boxes


def container(x, y_top, w, h, title, fc, ec, z=2):
    rbox(x, y_top - h, w, h, fc, ec, lw=0.9, z=z)
    label(x + w / 2, y_top - 0.05, title, ha="center", va="top", fontsize=8.5, fontweight="bold", zorder=4)


# ── content ─────────────────────────────────────────────────────────────
S1 = [("1.1", "Population: Google\nScholar profiles of the\n21 faculty members of\nthe IS Study Program"),
      ("1.2", "Attributes: title,\nauthors, venue, year,\ncitation count"),
      ("1.3", "Period: 2010–2026;\nundated records kept\nfor modeling")]
S2 = [("2.1", "SerpAPI author engine\n(hl = en, num = 100)\n→ 1,420 records;\n5 profiles capped"),
      ("2.2", "Semantic Scholar title\nsearch; similarity\nratio ≥ 0.85 → 43\nabstracts"),
      ("2.3", "Google Translate\n(auto → en): titles and\nabstracts (≤ 4,000\ncharacters); cached")]
S3C = [("S1", "Exact duplicate\ntitles: −245\n→ 1,175"),
       ("S2", "Normalized-title\nduplicates: −13\n→ 1,162"),
       ("S3", "Year < 2010:\n−33\n→ 1,129"),
       ("S4", "Non-publications\n(manual): −19\n→ 1,110")]
S3L = [("3.1a", "Unicode NFKD, ASCII folding,\nlowercasing"),
       ("3.2a", "remove URLs, e-mails, digits,\npunctuation"),
       ("3.3a", "NLTK tokenization; drop tokens\nshorter than 3 characters"),
       ("3.4a", "remove 179 NLTK stopwords + 13\ngeneric academic terms"),
       ("3.5a", "WordNet lemmatization\n(median 10 tokens per document)")]
S3B = [("3.1b", "Unicode NFKD, ASCII folding\n(case and word order kept)"),
       ("3.2b", "remove URLs and e-mails; keep\nletters, digits and . , -"),
       ("3.3b", "drop documents ≤ 5 characters\n→ 1,109 documents")]
S4L = [("4.1a", "gensim Dictionary; filter_extremes\n(no_below = 3, no_above = 0.5)\n→ 970 terms"),
       ("4.2a", "doc2bow unigram counts; 6 empty\ndocuments → reported unassigned")]
S4B = [("4.1b", "SBERT all-MiniLM-L6-v2: 384-d\nembeddings (≤ 256 word pieces)"),
       ("4.2b", "UMAP: n_neighbors = 15, 5 dims,\nmin_dist = 0, cosine, seed")]
S5L = [("5.1a", "online VB; α, η = auto; passes 20;\niterations 50; chunksize 2,000"),
       ("5.2a", "K = 2–15 × 10 seeds; rule: highest\nmean $C_V$ for K ≥ 3 → K* = 3"),
       ("5.3a", "final K = 3 (and K = 4) × 10 seeds;\ndominant topic = argmax $\\theta_d$")]
S5B = [("5.1b", "HDBSCAN: min_cluster_size = 36,\nmin_samples = 3, euclidean, eom"),
       ("5.2b", "CountVectorizer (1, 2), min_df = 2;\nc-TF-IDF: BM25 + √tf damping"),
       ("5.3b", "reduce_outliers (c-tf-idf) →\nupdate_topics; 10 seeds; top 10")]
S6E = [("6.1", "reference corpus:\nlowercase, no digits or\npunctuation, lemmas"),
       ("6.2", "topic words: lemmas,\nphrases split, 10\nunique unigrams"),
       ("6.3", "$C_V$, NPMI, TD,\nperplexity, silhouette,\nARI/NMI"),
       ("6.4", "Wilcoxon, Mann–\nWhitney, Cliff’s δ,\nHolm; jackknife CI"),
       ("6.5", "matched K; outlier\neffect; 7 ablations;\nmin_cluster_size"),
       ("6.6", "expert rating: 13\nblinded topics,\n3 criteria,\nKrippendorff’s α")]
S6T = [("6.7", "topic labels from top\nwords and\nrepresentative titles"),
       ("6.8", "annual shares\n$s_{k,t} = n_{k,t}\\,/\\,n_t$\n(2010–2025 only)"),
       ("6.9", "Mann–Kendall + Sen\n(2010–2025); OLS\n2010–2025, 2021–2025"),
       ("6.10", "lifecycle rules\n(±0.002; ≥ 15 docs)\n+ 4 sensitivity rules")]
S6R = [("6.11", "evidence per topic:\nsize, shares, slopes,\nphase, agreement"),
       ("6.12", "recommendation and\nresearch direction\nper topic")]

# ── layout (top-down) ────────────────────────────────────────────────────
PADX, HDR, GAP = 0.08, 0.26, 0.30
FX, FW = 0.05, 6.40
SX, SW = 0.12, 6.26                       # stage containers
IX, IW = SX + PADX, SW - 2 * PADX          # inner width
y = 100.0                                  # provisional coordinates, shifted at the end
top_h = 0.42
rbox(0.10, y - top_h, 2.55, top_h, GREY_F, GREY_E, z=3)
label(0.10 + 1.275, y - top_h / 2, "Problem identification\nand formulation", ha="center", va="center", fontsize=8, zorder=5)
rbox(3.85, y - top_h, 2.55, top_h, GREY_F, GREY_E, z=3)
label(3.85 + 1.275, y - top_h / 2, "Literature review", ha="center", va="center", fontsize=8, zorder=5)
arrow((2.65, y - top_h / 2), (3.85, y - top_h / 2))
lit_bottom = y - top_h
FTOP = y - top_h - 0.30
y = FTOP - 0.50                            # room for the frame title and the entry route

stage_boxes = {}


def stage(num, name, inner_h):
    global y
    h = HDR + inner_h + PADX
    container(SX, y, SW, h, f"{num}. {name}", STAGE_F, GREY_E, z=1)
    top = y - HDR
    stage_boxes[num] = (y - h, y)
    y = y - h - GAP
    return top


# stage 1
t = stage("1", "Data selection", max(bh(s) for _, s in S1))
b1, bx1 = hchain(IX, t, IW, S1, COM_E)
# stage 2
t = stage("2", "Data acquisition", max(bh(s) for _, s in S2))
t2 = t
b2, bx2 = hchain(IX, t, IW, S2, COM_E)
# stage 3
dc_inner = max(bh(s) for _, s in S3C)
lane_inner = max(chain_height(S3L), chain_height(S3B))
dc_h = HDR + dc_inner + PADX
lane_h = HDR + lane_inner + PADX
t = stage("3", "Data preprocessing", dc_h + 0.30 + lane_h)
t3 = t
container(IX, t, IW, dc_h, "Dataset construction", COM_F, COM_E, z=2)
bdc, bx3 = hchain(IX + PADX, t - HDR, IW - 2 * PADX, S3C, COM_E)
LW_ = (IW - 0.30) / 2
XL, XB = IX, IX + LW_ + 0.30
lt = t - dc_h - 0.30
container(XL, lt, LW_, lane_h, "LDA branch", LDA_F, LDA_E)
container(XB, lt, LW_, lane_h, "BERTopic branch", BT_F, BT_E)
vchain(XL + PADX, lt - HDR, LW_ - 2 * PADX, S3L, LDA_E)
vchain(XB + PADX, lt - HDR, LW_ - 2 * PADX, S3B, BT_E)
arrow((XL + LW_ / 2, t - dc_h), (XL + LW_ / 2, lt))
arrow((XB + LW_ / 2, t - dc_h), (XB + LW_ / 2, lt))
lane3_bottom = lt - lane_h
SPLIT_Y = stage_boxes["3"][0] - GAP / 2
# stages 4 and 5 (two branches)
lanes_bottom = {}
for num, name, SL, SB in [("4", "Data transformation", S4L, S4B), ("5", "Topic modeling (data mining)", S5L, S5B)]:
    inner = HDR + max(chain_height(SL), chain_height(SB)) + PADX
    t = stage(num, name, inner)
    container(XL, t, LW_, inner, "LDA branch", LDA_F, LDA_E)
    container(XB, t, LW_, inner, "BERTopic branch", BT_F, BT_E)
    vchain(XL + PADX, t - HDR, LW_ - 2 * PADX, SL, LDA_E)
    vchain(XB + PADX, t - HDR, LW_ - 2 * PADX, SB, BT_E)
    lanes_bottom[num] = (t, t - inner)
# branch arrows 3 -> 4 -> 5
prev_bottom = lane3_bottom
for num in ["4", "5"]:
    top, bot = lanes_bottom[num]
    for xx in (XL, XB):
        arrow((xx + LW_ / 2, prev_bottom), (xx + LW_ / 2, top))
    prev_bottom = bot
# stage 6: three column containers
CG = 0.26
CWc = (IW - 2 * CG) / 3
inner6 = HDR + max(chain_height(S6E), chain_height(S6T), chain_height(S6R)) + PADX
t = stage("6", "Analysis and interpretation", inner6)
cols = []
for i, (title, steps) in enumerate([("Evaluation", S6E), ("Temporal analysis", S6T), ("Roadmap", S6R)]):
    cx = IX + i * (CWc + CG)
    container(cx, t, CWc, inner6, title, COM_F, COM_E)
    vchain(cx + PADX, t - HDR, CWc - 2 * PADX, steps, GREY_E)
    cols.append(cx)
    if i:
        arrow((cx - CG, t - inner6 / 2), (cx, t - inner6 / 2))
t6, b6 = t, t - inner6
# merge 5 -> evaluation
top6 = t6
mid = (prev_bottom + top6) / 2
line([XL + LW_ / 2, XL + LW_ / 2], [prev_bottom, mid])
line([XB + LW_ / 2, XB + LW_ / 2], [prev_bottom, mid])
ev_x = cols[0] + CWc / 2
line([ev_x, XB + LW_ / 2], [mid, mid])
arrow((ev_x, mid), (ev_x, top6))
# frame
FY = stage_boxes["6"][0] - 0.12
SHAPES.insert(0, ("frame", (FX, FY, FW, FTOP - FY)))
label(FX + 0.10, FTOP - 0.09, "Knowledge Discovery in Databases (KDD) process", ha="left", va="top",
      fontsize=9, fontweight="bold", zorder=5)
# inter-stage routes: last step -> first step
lit_x = 3.85 + 1.275
yr = FTOP - 0.38
first1 = bx1[0][0] + bx1[0][1] / 2
line([lit_x, lit_x], [lit_bottom, yr]); line([first1, lit_x], [yr, yr])
arrow((first1, yr), (first1, stage_boxes["1"][1] - HDR))
last1 = bx1[-1][0] + bx1[-1][1] / 2
first2 = bx2[0][0] + bx2[0][1] / 2
ym = (stage_boxes["1"][0] + stage_boxes["2"][1]) / 2
line([last1, last1], [b1, ym]); line([first2, last1], [ym, ym])
arrow((first2, ym), (first2, t2))
last2 = bx2[-1][0] + bx2[-1][1] / 2
first3 = bx3[0][0] + bx3[0][1] / 2
ym = (stage_boxes["2"][0] + stage_boxes["3"][1]) / 2
line([last2, last2], [b2, ym]); line([first3, last2], [ym, ym])
arrow((first3, ym), (first3, t3 - HDR))
# conclusion
conc_h, conc_w = 0.40, 2.6
conc_top = FY - 0.30
rx = cols[2] + CWc / 2
conc_x = min(6.35 - conc_w, rx - conc_w / 2)
rbox(conc_x, conc_top - conc_h, conc_w, conc_h, GREY_F, GREY_E, z=3)
label(conc_x + conc_w / 2, conc_top - conc_h / 2, "Conclusion and recommendations", ha="center", va="center", fontsize=8, zorder=5)
arrow((rx, b6 + PADX * 0 + 0.0 if False else stage_boxes["6"][0] + 0.0), (rx, conc_top))
# roadmap column bottom -> conclusion (start at column container bottom)
SHAPES.pop()
arrow((rx, b6), (rx, conc_top))
bottom = conc_top - conc_h - 0.06

# ── render with shifted coordinates ─────────────────────────────────────
H = 100.0 + 0.06 - bottom
off = -bottom
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
for kind, a in SHAPES:
    if kind == "box":
        x, yy, w, h, fc, ec, lw, z = a
        ax.add_patch(FancyBboxPatch((x, yy + off), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=fc, ec=ec, lw=lw, zorder=z))
    elif kind == "text":
        x, yy, s, kw = a
        ax.text(x, yy + off, s, **kw)
    elif kind == "arrow":
        (x1, y1), (x2, y2) = a
        ax.add_patch(FancyArrowPatch((x1, y1 + off), (x2, y2 + off), arrowstyle="-|>", mutation_scale=8,
                                     lw=0.85, color=INK, shrinkA=0, shrinkB=0, zorder=6))
    elif kind == "line":
        xs, ys = a
        ax.plot(xs, [v + off for v in ys], color=INK, lw=0.85, zorder=6, solid_capstyle="butt")
    elif kind == "frame":
        x, yy, w, h = a
        ax.add_patch(Rectangle((x, yy + off), w, h, fc="none", ec="#333333", lw=1.3, ls=(0, (5, 2)), zorder=0))
fig.savefig(str(OUTDIR / "figS1_framework_detailed.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(str(OUTDIR / "figS1_framework_detailed.pdf"), bbox_inches="tight", pad_inches=0.02)
print("saved", round(H, 2))
from PIL import Image
im = Image.open(str(OUTDIR / "figS1_framework_detailed.png"))
# bbox_inches='tight' crops: find pixel row of SPLIT_Y via the ratio of the saved height
py = int(round((1 - (SPLIT_Y + off) / H) * im.size[1]))
im.crop((0, 0, im.size[0], py)).save(str(OUTDIR / "figS1a_stages1-3.png"), dpi=(300, 300))
im.crop((0, py, im.size[0], im.size[1])).save(str(OUTDIR / "figS1b_stages4-6.png"), dpi=(300, 300))
print("split at", py, "of", im.size[1])
