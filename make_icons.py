"""Generate Posture Coach app icons: the jade accuracy ring (the app's
signature) over the ink ground, with a minimal centred figure."""
from PIL import Image, ImageDraw
import math, os

BG   = (16, 19, 15)
JADE = (127, 184, 143)
INK0 = (232, 228, 217)

def make(size):
    S = size * 4  # supersample for crisp edges
    img = Image.new("RGB", (S, S), BG)
    d = ImageDraw.Draw(img)

    cx = cy = S / 2
    r = S * 0.34
    w = int(S * 0.045)

    # faint full track
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(44, 52, 42), width=w)
    # jade arc ~ 78% "aligned", opening from the top (rotated like the live ring)
    d.arc([cx - r, cy - r, cx + r, cy + r], start=-90, end=-90 + 360 * 0.78,
          fill=JADE, width=w)

    # minimal standing figure: head + spine + grounded stance
    hr = S * 0.045
    head_y = cy - S * 0.135
    d.ellipse([cx - hr, head_y - hr, cx + hr, head_y + hr], fill=INK0)
    lw = int(S * 0.026)
    spine_top = head_y + hr + S * 0.012
    hips_y = cy + S * 0.085
    d.line([cx, spine_top, cx, hips_y], fill=INK0, width=lw)              # spine
    d.line([cx, cy - S * 0.03, cx - S * 0.085, cy + S * 0.02], fill=INK0, width=lw)  # arm
    d.line([cx, cy - S * 0.03, cx + S * 0.085, cy + S * 0.02], fill=INK0, width=lw)  # arm
    d.line([cx, hips_y, cx - S * 0.06, cy + S * 0.17], fill=INK0, width=lw)          # leg
    d.line([cx, hips_y, cx + S * 0.06, cy + S * 0.17], fill=INK0, width=lw)          # leg

    return img.resize((size, size), Image.LANCZOS)

os.makedirs("assets", exist_ok=True)
for s in (180, 192, 512):
    make(s).save(f"assets/icon-{s}.png")
    print("wrote assets/icon-%d.png" % s)
