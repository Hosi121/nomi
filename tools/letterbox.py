"""Reference RGB-to-CHW bilinear resize used by the detector checks."""
import numpy as np


def letterbox(rgb, side):
    h, w = rgb.shape[:2]
    long = max(h, w)
    nw, nh = [max(1, (d * side + long // 2) // long) for d in (w, h)]
    left, top = (side - nw) // 2, (side - nh) // 2

    def grid(src, dst):
        pos = ((np.arange(dst, dtype=np.float32) + .5) * np.float32(src / dst) - .5).clip(0, src - 1)
        low = pos.astype(int)
        return low, (low + 1).clip(max=src - 1), (pos - low).astype(np.float32)

    y0, y1, dy = grid(h, nh)
    x0, x1, dx = grid(w, nw)
    dx = dx[None, :, None]
    dy = dy[:, None, None]
    upper = rgb[y0[:, None], x0] * (1 - dx) + rgb[y0[:, None], x1] * dx
    lower = rgb[y1[:, None], x0] * (1 - dx) + rgb[y1[:, None], x1] * dx
    canvas = np.full((side, side, 3), 114, np.float32)
    canvas[top:top + nh, left:left + nw] = upper * (1 - dy) + lower * dy
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None] / 255), (w, h, nw, nh, left, top)
