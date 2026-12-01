import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from matplotlib.patches import FancyBboxPatch
f = pd.read_csv("./results/cohort_flow.csv", index_col=0).iloc[:, 0]
fig, ax = plt.subplots(figsize=(7.5, 7)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 12)
def box(x, y, w, h, text, fc="#f4f4f4"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="black", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)
def arrow(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1))
box(2.5, 10.4, 6, 1.2, f"Enrolled and randomly allocated to opioid\n(3 ICUs, February 2024–December 2025)\nn = {f['enrolled']}")
arrow(5.5, 10.4, 5.5, 9.2)
box(2.5, 8.0, 6, 1.2, f"Daily CAM-ICU / RASS record available\nn = {f['enrolled']}")
arrow(5.5, 8.0, 5.5, 6.9); arrow(5.5, 7.45, 9.0, 7.45)
box(9.05, 6.5, 2.85, 1.9, f"Excluded: no assessable\nCAM-ICU day (RASS −4/−5\non every recorded day)\nn = {f['never_assessable_excluded']} (ICU death {f['never_assessable_died_icu']})", fc="#fdecea")
box(2.5, 5.6, 6, 1.3, f"Analysis cohort\nn = {f['analysed']}")
ax.plot([5.5, 5.5], [5.6, 4.9], color="k", lw=1); ax.plot([2.25, 8.75], [4.9, 4.9], color="k", lw=1)
box(0.8, 2.6, 2.9, 1.9, f"ICU delirium\n(≥1 CAM-ICU-positive day)\nn = {f['delirium']}\n({100*f['delirium']/f['analysed']:.1f}%)", fc="#e8f0fb")
box(4.05, 2.6, 2.9, 1.9, f"Prolonged delirium\n(≥3 CAM-ICU-positive days)\nn = {f['prolonged']}\n({100*f['prolonged']/f['analysed']:.1f}%)", fc="#e8f0fb")
box(7.3, 2.6, 2.9, 1.9, f"Delirium treated with\nantipsychotics\nn = {f['pharm']}\n({100*f['pharm']/f['analysed']:.1f}%)", fc="#e8f0fb")
for x in (2.25, 5.5, 8.75): arrow(x, 4.9, x, 4.55)
ax.text(5.5, 1.6, "Modeling: 10 × repeated stratified 5-fold cross-validation (all centers pooled)\nand leave-one-hospital-out validation; Design A (full-stay exposures) and Design B (day 0–1 exposures)",
        ha="center", va="center", fontsize=8, style="italic")
plt.tight_layout(); plt.savefig("./figures/FigS1_flow.png", dpi=600); print("ok")
