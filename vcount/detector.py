"""YOLOv8n-face detector: boxes, scores and 5 landmarks (eyes, nose, mouth corners)."""
import math
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

REG_MAX = 16
STRIDES = (8, 16, 32)


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2] float, source-frame pixels
    score: float
    kps: np.ndarray  # (5, 2): left eye, right eye, nose, left mouth, right mouth (image left/right)

    @property
    def size(self):
        return min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])


class Detector:
    def __init__(self, model_or_session, input_size, conf, nms_iou=0.45):
        if input_size % 32:
            raise ValueError("det_input_size must be a multiple of 32")
        if isinstance(model_or_session, ort.InferenceSession):
            self.session = model_or_session
            self.model_path = None
        else:
            self.model_path = model_or_session
            self.session = ort.InferenceSession(str(model_or_session), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = input_size
        self.conf = conf
        self.nms_iou = nms_iou
        if 0.0 < conf < 1.0:
            self._logit_conf = -math.log(1.0 / conf - 1.0)
        elif conf <= 0.0:
            self._logit_conf = -math.inf
        else:
            self._logit_conf = math.inf
        self._reg_range = np.arange(REG_MAX, dtype=np.float32)
        self._blob = np.full((1, 3, input_size, input_size), 114.0 / 255.0, dtype=np.float32)
        self._last_shape = None
        # The exported network has a fixed det_input_size x det_input_size input, so the anchor grids are
        # fixed too and are built once here.
        self.anchors = {}
        for s in STRIDES:
            n = input_size // s
            ys, xs = np.mgrid[0:n, 0:n]
            self.anchors[s] = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) + 0.5

    def _prepare_resized(self, frame):
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        # INTER_AREA averages every source pixel; plain bilinear skips most of them at a 4x shrink and
        # aliases fine detail, which costs the detector its smallest faces.
        resized = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        return resized, scale, h, w

    def _run_resized(self, resized, scale, h, w):
        rh, rw = resized.shape[:2]
        if self._last_shape != (rh, rw):
            self._blob.fill(114.0 / 255.0)
            self._last_shape = (rh, rw)
        # Convert only the active resized region; padding stays at 114/255 in all channels.
        self._blob[:, :, :rh, :rw] = cv2.dnn.blobFromImage(resized, 1 / 255.0, swapRB=True)
        outputs = self.session.run(None, {self.input_name: self._blob})

        boxes, scores, kpss = [], [], []
        for out in outputs:
            stride = self.size // out.shape[2]
            p = out[0].reshape(out.shape[1], -1).T  # (cells, 64 + 1 + 15)
            logits = p[:, 4 * REG_MAX]
            keep = logits >= self._logit_conf
            if not keep.any():
                continue
            p = p[keep]
            score = 1.0 / (1.0 + np.exp(-logits[keep]))
            anchor = self.anchors[stride][keep]
            dfl = p[:, : 4 * REG_MAX].reshape(-1, 4, REG_MAX)
            dfl = np.exp(dfl - dfl.max(axis=2, keepdims=True))
            dist = (dfl / dfl.sum(axis=2, keepdims=True)) @ self._reg_range
            box = np.concatenate([anchor - dist[:, :2], anchor + dist[:, 2:]], axis=1) * stride
            kps = p[:, 4 * REG_MAX + 1 :].reshape(-1, 5, 3)[:, :, :2]
            kps = (kps * 2.0 + (anchor[:, None, :] - 0.5)) * stride
            boxes.append(box)
            scores.append(score)
            kpss.append(kps)
        if not boxes:
            return []

        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        if len(boxes) == 1:
            return [Detection(boxes[0], float(scores[0]), kpss[0])]
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh, scores, self.conf, self.nms_iou)
        return [Detection(boxes[i], float(scores[i]), kpss[i]) for i in np.asarray(idx).ravel()]

    def detect(self, frame):
        resized, scale, h, w = self._prepare_resized(frame)
        return self._run_resized(resized, scale, h, w)

    def detect_mirrored(self, frame, allow_mirror=True):
        """Run detection, and optionally fall back to horizontally flipped resized frame if empty."""
        resized, scale, h, w = self._prepare_resized(frame)
        dets = self._run_resized(resized, scale, h, w)
        if dets or not allow_mirror:
            return dets
        flipped = cv2.flip(resized, 1)
        mdets = self._run_resized(flipped, scale, h, w)
        if not mdets:
            return []
        for d in mdets:
            x1, y1, x2, y2 = d.bbox
            d.bbox = np.array([w - x2, y1, w - x1, y2], np.float32)
            d.kps = d.kps[[1, 0, 2, 4, 3]].copy()
            d.kps[:, 0] = w - d.kps[:, 0]
        return mdets
