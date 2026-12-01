"""Stitch SHAP beeswarm panels into Fig 5 (Design B) / Fig S2 (Design A) and export all figures as LZW TIFF."""
from PIL import Image, ImageDraw, ImageFont
import os, shutil
FIG = "./figures"; OUT = "./outputs/figures"; SUB = "outputs/KJA_submission"
os.makedirs(OUT, exist_ok=True); os.makedirs(SUB, exist_ok=True)
GAP, TOP = 80, 120
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 120)
except Exception:
    font = ImageFont.load_default()

def stitch(design, out):
    panels = [Image.open(f"{FIG}/shap_beeswarm_{design}_{o}.png").convert("RGB") for o in ("delirium", "prolonged", "pharm")]
    w = sum(p.width for p in panels) + GAP * 2; h = max(p.height for p in panels) + TOP
    canvas = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(canvas); x = 0
    for lab, p in zip("ABC", panels):
        canvas.paste(p, (x, TOP)); d.text((x + 20, 10), lab, fill="black", font=font); x += p.width + GAP
    canvas.save(out, dpi=(600, 600)); print("stitched", out, canvas.size)

stitch("B", f"{FIG}/Fig5_SHAP_designB.png")
stitch("A", f"{FIG}/FigS2_SHAP_designA.png")

MAP = {"Figure_1": "Fig1_center_heterogeneity", "Figure_2": "Fig2_ROC", "Figure_3": "Fig3_calibration_DCA", "Figure_4": "Fig4_LOHO",
       "Figure_5": "Fig5_SHAP_designB", "Figure_S1": "FigS1_flow", "Figure_S2": "FigS2_SHAP_designA", "Graphical_Abstract": "Graphical_Abstract"}
for dst, src in MAP.items():
    im = Image.open(f"{FIG}/{src}.png").convert("RGB")
    im.save(f"{OUT}/{dst}.png", dpi=(600, 600)); im.save(f"{OUT}/{dst}.tiff", dpi=(600, 600), compression="tiff_lzw")
    if dst.startswith("Figure_") and "S" not in dst:
        shutil.copy(f"{OUT}/{dst}.tiff", f"{SUB}/{dst}.tiff")
    if dst.startswith("Figure_S"):
        shutil.copy(f"{OUT}/{dst}.tiff", f"{SUB}/Supplementary_{dst}.tiff")
print("tiff export done")
