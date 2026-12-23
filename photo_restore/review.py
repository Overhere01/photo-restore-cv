"""Window for checking and correcting the mask before anything is repaired."""
import cv2
import numpy as np

from photo_restore.core import METHODS, detect, find_faces, mask_pct, overlay, restore

TITLE = "photo-restore"
SLIDERS = {"threshold": 255, "kernel_size": 51, "dilate_px": 10, "inpaint_radius": 20, "brush": 50}
VIEWS = ("mask", "restored", "original")
HELP = "drag: paint   e: switch between add and erase   v: view   m: method   + - 0: zoom   r: reset edits   s: save   q: skip"


class Review:
    def __init__(self, img, cfg):
        self.img, self.cfg = img, dict(cfg)
        self.brush, self.view, self.zoom = 6, "mask", 1
        self.centre = (img.shape[1] // 2, img.shape[0] // 2)
        self.cursor = self.centre
        self.last = None
        self.erasing = False
        # Edits are kept apart from the detected mask so moving a slider does not lose them.
        self.edits = np.zeros(img.shape[:2], np.int8)  # 1 added, -1 erased
        self.scale = min(1.0, 1400 / img.shape[1], 750 / img.shape[0])
        self.faces, self.face_count = find_faces(img)
        self.redetect()

    def redetect(self):
        self.auto = detect(self.img, self.cfg)
        self.auto[self.faces > 0] = 0  # brush strokes still count here, so real damage on a face can be repaired
        self.refresh()

    def refresh(self):
        self.mask = np.where(self.edits == 0, self.auto, (self.edits > 0) * 255).astype(np.uint8)
        self.restored = None

    def set(self, name, value):
        if name == "brush":
            self.brush = max(1, value)
            return
        if name == "kernel_size":
            value = max(3, value | 1)
        elif name != "dilate_px":
            value = max(1, value)
        self.cfg[name] = value
        if name == "inpaint_radius":
            self.restored = None
        else:
            self.redetect()

    def window(self):
        """Return x, y, width and height of the visible part of the photo."""
        h, w = self.img.shape[:2]
        vw, vh = max(1, w // self.zoom), max(1, h // self.zoom)
        x = min(max(self.centre[0] - vw // 2, 0), w - vw)
        y = min(max(self.centre[1] - vh // 2, 0), h - vh)
        return x, y, vw, vh

    def canvas_size(self):
        h, w = self.img.shape[:2]
        return max(1, round(w * self.scale)), max(1, round(h * self.scale))

    def on_mouse(self, event, cx, cy, flags, _=None):
        x, y, vw, vh = self.window()
        cw, ch = self.canvas_size()
        point = (x + cx * vw // cw, y + cy * vh // ch)
        self.cursor = (min(max(point[0], 0), self.img.shape[1] - 1), min(max(point[1], 0), self.img.shape[0] - 1))
        left = -1 if self.erasing else 1  # the right button always erases, but dragging it is awkward on a trackpad
        value = left if flags & cv2.EVENT_FLAG_LBUTTON else -1 if flags & cv2.EVENT_FLAG_RBUTTON else 0
        if event == cv2.EVENT_LBUTTONDOWN:
            value = left
        elif event == cv2.EVENT_RBUTTONDOWN:
            value = -1
        elif event != cv2.EVENT_MOUSEMOVE or not value:
            self.last = None
            return
        stroke = np.zeros(self.mask.shape, np.uint8)
        cv2.line(stroke, self.last or point, point, 255, self.brush)
        self.edits[stroke > 0] = value
        self.last = point
        self.refresh()

    def on_key(self, key):
        if key == "v":
            self.view = VIEWS[(VIEWS.index(self.view) + 1) % len(VIEWS)]
        elif key == "e":
            self.erasing = not self.erasing
        elif key == "m":
            names = list(METHODS)
            self.cfg["method"] = names[1 - names.index(self.cfg["method"])]
            self.restored = None
        elif key in "+=-":
            self.zoom = max(1, self.zoom // 2) if key == "-" else min(16, self.zoom * 2)
            self.centre = self.cursor
        elif key == "0":
            self.zoom = 1
        elif key == "r":
            self.edits[:] = 0
            self.refresh()

    def render(self):
        if self.view == "mask":
            shown = overlay(self.img, self.mask)
        elif self.view == "original":
            shown = self.img
        else:
            if self.restored is None:
                self.restored = restore(self.img, self.mask, self.cfg)
            shown = self.restored
        x, y, vw, vh = self.window()
        how = cv2.INTER_NEAREST if self.zoom * self.scale > 1 else cv2.INTER_AREA
        canvas = cv2.resize(shown[y:y + vh, x:x + vw], self.canvas_size(), interpolation=how)
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        pct = mask_pct(self.mask)
        status = f"{self.view} | brush: {'ERASE' if self.erasing else 'add'} | {self.cfg['method']} | zoom {self.zoom}x | mask {pct:.1f}% | faces protected: {self.face_count}"
        if pct > self.cfg["max_mask_pct"]:
            status += "  TOO MUCH SELECTED? Raise the threshold or erase"
        width = max(canvas.shape[1], 900)
        canvas = cv2.copyMakeBorder(canvas, 0, 56, 0, width - canvas.shape[1], cv2.BORDER_CONSTANT)
        for i, text in enumerate((status, HELP)):
            cv2.putText(canvas, text, (8, canvas.shape[0] - 34 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return canvas


def review(img, cfg):
    """Return (mask, settings) once the user saves, or None if they skip the photo."""
    state = Review(img, cfg)
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    for name, top in SLIDERS.items():
        start = state.brush if name == "brush" else state.cfg[name]
        cv2.createTrackbar(name, TITLE, min(start, top), top, lambda value, name=name: state.set(name, value))
    cv2.setMouseCallback(TITLE, state.on_mouse)
    try:
        while True:
            cv2.imshow(TITLE, state.render())
            code = cv2.waitKey(30) & 0xFF
            if code == ord("s"):
                return state.mask, state.cfg
            if code in (ord("q"), 27) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if code != 255:
                state.on_key(chr(code))
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
