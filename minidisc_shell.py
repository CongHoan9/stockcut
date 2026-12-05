import cv2, numpy as np
from PIL import Image

SRC = "1200x1200-000000-81-0-0.webp"
OUT = "minidisc_shell.png"

# Thông số hình học đo từ ảnh (Hough circle + đo biên)
DISC_C = (630.75, 599.25)   # tâm giếng đĩa
DISC_R = 477.0              # bán kính giếng đĩa (gồm khe đen quanh đĩa)
SHUTTER = (62, 454, 476, 745)  # x0, y0, x1, y1 nắp trượt kim loại
SHUTTER_RADIUS = 14         # bo góc phải của nắp trượt
S = 4                       # supersample để khử răng cưa
FILTER_BLACK_RESIDUE = False  # True: đục thủng cả lỗ vít/khe đen (mép nhựa tối bị rỗ)

rgb = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.float32)
H, W = rgb.shape[:2]
mx = rgb.max(axis=2)
m8 = mx.astype(np.uint8)

def aa(draw):
    big = np.zeros((H * S, W * S), np.uint8)
    draw(big)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

# 1. Silhouette vỏ hộp (convex hull)
obj = (m8 > 45).astype(np.uint8)
obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(obj, 8)
obj = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
low = (cv2.GaussianBlur(m8, (0, 0), 2.0) > 16).astype(np.uint8)
low = cv2.morphologyEx(low, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
n2, lab2, st2, _ = cv2.connectedComponentsWithStats(low, 8)
low = (lab2 == 1 + np.argmax(st2[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
x0, y0, bw, bh = cv2.boundingRect(cv2.findNonZero(obj))
clip = np.zeros_like(low); clip[y0-3:y0+bh+3, x0-3:x0+bw+3] = 1
hull = cv2.convexHull(cv2.findNonZero(np.maximum(obj, low * clip)))
shell = aa(lambda b: cv2.fillPoly(b, [(hull.astype(np.float32) * S + S / 2).astype(np.int32)], 255, cv2.LINE_AA))
shell = cv2.erode((shell * 255).astype(np.uint8), np.ones((2, 2), np.uint8)).astype(np.float32) / 255.0

# 2. Giếng đĩa (khoét bỏ)
disc = aa(lambda b: cv2.circle(b, (int(DISC_C[0] * S + S / 2), int(DISC_C[1] * S + S / 2)),
                               int(DISC_R * S), 255, -1, cv2.LINE_AA))

# 3. Nắp trượt kim loại (giữ lại, đè lên đĩa)
def draw_shutter(b):
    x0, y0, x1, y1 = [v * S for v in SHUTTER]
    r = SHUTTER_RADIUS * S
    cv2.rectangle(b, (x0, y0), (x1 - r, y1), 255, -1)
    cv2.rectangle(b, (x0, y0 + r), (x1, y1 - r), 255, -1)
    cv2.circle(b, (x1 - r, y0 + r), r, 255, -1, cv2.LINE_AA)
    cv2.circle(b, (x1 - r, y1 - r), r, 255, -1, cv2.LINE_AA)
shutter = aa(draw_shutter)

alpha = np.maximum(shell * (1.0 - disc), shutter * shell)

# Lọc đen còn sót trong vỏ (lỗ vít, khe đen quanh giếng, viền đen mép ngoài):
# đen thuần -> trong suốt, xám nhựa trở lên -> đục hoàn toàn
BLACK_LO, BLACK_HI = 12.0, 45.0
t = np.clip((cv2.GaussianBlur(mx, (0, 0), 0.8) - BLACK_LO) / (BLACK_HI - BLACK_LO), 0, 1)
if FILTER_BLACK_RESIDUE:
    alpha *= t * t * (3 - 2 * t)

# 4. Màu: vùng đục giữ nguyên; mép bán phần thì khử phần đen trộn vào
a3 = alpha[..., None]
color = rgb.copy()
edge = (alpha > 0.02) & (alpha < 0.98) & (shell < 0.98)
color[edge] = np.clip(rgb[edge] / alpha[edge][:, None], 0, 255)
color[alpha <= 0.0] = 0

out = np.dstack([color, alpha * 255.0 + 0.5]).astype(np.uint8)
Image.fromarray(out, "RGBA").save(OUT, optimize=True)
print("saved", OUT, "transparent%", round((out[..., 3] == 0).mean() * 100, 2))
