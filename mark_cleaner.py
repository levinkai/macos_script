#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mark Cleaner - a small PySide6 + LaMa desktop inpainting tool.

The LaMa ONNX model is downloaded beside this script after user confirmation.
Use only on images you own or are authorized to edit.
"""
from __future__ import annotations

import argparse
import os
import ssl
import sys
import tempfile
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QPlainTextEdit,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

APP_NAME = "Mark Cleaner"
MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
MODEL_FILENAME = "lama_fp32.onnx"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = SCRIPT_DIR / MODEL_FILENAME
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MODEL_INPUT_SIZE = 512


def qimage_from_rgb(array: np.ndarray) -> QImage:
    """Create a detached QImage from an RGB uint8 ndarray."""
    contiguous = np.ascontiguousarray(array, dtype=np.uint8)
    height, width, _ = contiguous.shape
    return QImage(
        contiguous.data,
        width,
        height,
        int(contiguous.strides[0]),
        QImage.Format.Format_RGB888,
    ).copy()


def qimage_from_mask(mask: np.ndarray) -> QImage:
    """Create a translucent red overlay from a grayscale mask."""
    h, w = mask.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    overlay[..., 0] = 255
    overlay[..., 1] = 54
    overlay[..., 2] = 54
    overlay[..., 3] = np.where(mask > 0, 112, 0).astype(np.uint8)
    overlay = np.ascontiguousarray(overlay)
    return QImage(
        overlay.data,
        w,
        h,
        int(overlay.strides[0]),
        QImage.Format.Format_RGBA8888,
    ).copy()


def model_is_valid(path: Path) -> bool:
    """Return whether a plausible LaMa ONNX model already exists."""
    try:
        return path.is_file() and path.stat().st_size >= 80 * 1024 * 1024
    except OSError:
        return False


def download_model_file(model_path: Path, progress_callback=None) -> None:
    """Download the model with normal TLS verification and an atomic final rename."""
    model_path = model_path.expanduser().resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_suffix(model_path.suffix + ".download")
    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "MarkCleaner/1.1"},
    )

    # The python.org macOS framework build may not automatically use the
    # macOS Keychain certificates. certifi supplies a maintained CA bundle.
    try:
        import certifi
    except ImportError as exc:
        raise RuntimeError(
            "缺少 certifi 证书包。请先执行：python -m pip install -r requirements.txt"
        ) from exc
    ssl_context = ssl.create_default_context(cafile=certifi.where())

    try:
        with urllib.request.urlopen(request, timeout=60, context=ssl_context) as response:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            with temp_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback:
                        percent = int(downloaded * 100 / total) if total else 0
                        progress_callback(
                            f"正在下载 LaMa 模型：{downloaded / 1024**2:.1f} MB"
                            + (f" / {total / 1024**2:.1f} MB" if total else ""),
                            min(99, percent),
                        )
        if temp_path.stat().st_size < 80 * 1024 * 1024:
            raise RuntimeError(
                "模型文件下载不完整（小于 80 MB）。请检查网络后重新下载。"
            )
        os.replace(temp_path, model_path)
        if progress_callback:
            progress_callback("模型下载完成。", 100)
    except urllib.error.URLError as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(reason):
            raise RuntimeError(
                "HTTPS 证书验证失败。程序已使用 certifi 证书库；请升级 certifi 并检查系统日期、网络代理或 HTTPS 拦截软件。"
            ) from exc
        raise RuntimeError(f"连接模型下载服务器失败：{reason}") from exc
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def show_error_dialog(
    parent: QWidget, title: str, summary: str, details: str = ""
) -> None:
    """Show long diagnostics in a screen-bounded, scrollable dialog."""
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setSizeGripEnabled(True)

    screen = parent.screen() or QApplication.primaryScreen()
    available = screen.availableGeometry() if screen else None
    screen_width = available.width() if available else 1280
    screen_height = available.height() if available else 800
    width = min(900, max(320, screen_width - 32))
    height = min(680, max(240, screen_height - 48))

    layout = QVBoxLayout(dialog)
    heading = QLabel(summary)
    heading.setWordWrap(True)
    layout.addWidget(heading)

    if details:
        detail_label = QLabel("详细错误信息（可滚动、复制）：")
        layout.addWidget(detail_label)
        detail_view = QPlainTextEdit()
        detail_view.setReadOnly(True)
        detail_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        detail_view.setPlainText(details)
        layout.addWidget(detail_view, 1)
    else:
        layout.addStretch(1)

    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    if details:
        copy_button = buttons.addButton(
            "复制错误信息", QDialogButtonBox.ButtonRole.ActionRole
        )
        copy_button.clicked.connect(
            lambda: QApplication.clipboard().setText(f"{summary}\n\n{details}")
        )
    buttons.button(QDialogButtonBox.StandardButton.Close).clicked.connect(dialog.accept)
    layout.addWidget(buttons)

    dialog.resize(width, height)
    if available:
        dialog.move(
            available.x() + max(0, (available.width() - width) // 2),
            available.y() + max(0, (available.height() - height) // 2),
        )
    dialog.exec()


class ImageCanvas(QWidget):
    """Image viewer with brush and rectangular mask editing."""

    mask_changed = Signal(object)

    def __init__(self, editable: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.editable = editable
        self.setMinimumSize(320, 280)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._image: Optional[np.ndarray] = None
        self._mask: Optional[np.ndarray] = None
        self._image_q: Optional[QImage] = None
        self._mask_q: Optional[QImage] = None
        self._mode = "brush"
        self._brush_size = 28
        self._drawing = False
        self._start: Optional[QPoint] = None
        self._last: Optional[QPoint] = None
        self._rect_preview: Optional[QRectF] = None
        self._before_stroke: Optional[np.ndarray] = None

    def set_content(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
        self._image = image
        self._image_q = qimage_from_rgb(image)
        if mask is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        self._mask = mask
        self._mask_q = qimage_from_mask(mask)
        self._drawing = False
        self._rect_preview = None
        self.update()

    def set_mask(self, mask: np.ndarray) -> None:
        self._mask = mask
        self._mask_q = qimage_from_mask(mask)
        self.update()

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self.setCursor(
            Qt.CursorShape.CrossCursor if mode == "brush" else Qt.CursorShape.CrossCursor
        )

    def set_brush_size(self, size: int) -> None:
        self._brush_size = max(1, size)

    def _target_rect(self) -> QRectF:
        if self._image_q is None:
            return QRectF()
        iw = self._image_q.width()
        ih = self._image_q.height()
        if iw <= 0 or ih <= 0:
            return QRectF()
        scale = min(self.width() / iw, self.height() / ih)
        w = iw * scale
        h = ih * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_image_point(self, position: QPointF) -> Optional[QPoint]:
        if self._image is None:
            return None
        rect = self._target_rect()
        if not rect.contains(position):
            return None
        h, w = self._image.shape[:2]
        x = int((position.x() - rect.left()) * w / rect.width())
        y = int((position.y() - rect.top()) * h / rect.height())
        return QPoint(max(0, min(w - 1, x)), max(0, min(h - 1, y)))

    def _paint_brush_segment(self, start: QPoint, end: QPoint) -> None:
        if self._mask is None:
            return
        mask_image = Image.fromarray(self._mask, mode="L")
        draw = ImageDraw.Draw(mask_image)
        width = max(1, self._brush_size)
        draw.line(
            (start.x(), start.y(), end.x(), end.y()),
            fill=255,
            width=width,
        )
        radius = width / 2
        for point in (start, end):
            draw.ellipse(
                (
                    point.x() - radius,
                    point.y() - radius,
                    point.x() + radius,
                    point.y() + radius,
                ),
                fill=255,
            )
        self._mask = np.asarray(mask_image, dtype=np.uint8).copy()
        self._mask_q = qimage_from_mask(self._mask)
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self.editable or event.button() != Qt.MouseButton.LeftButton:
            return
        point = self._to_image_point(event.position())
        if point is None or self._mask is None:
            return
        self._drawing = True
        self._start = point
        self._last = point
        self._before_stroke = self._mask.copy()
        if self._mode == "brush":
            self._paint_brush_segment(point, point)
        else:
            self._rect_preview = QRectF(QPointF(point), QPointF(point))
            self.update()
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self.editable or not self._drawing:
            return
        point = self._to_image_point(event.position())
        if point is None:
            return
        if self._mode == "brush" and self._last is not None:
            self._paint_brush_segment(self._last, point)
            self._last = point
        elif self._start is not None:
            self._rect_preview = QRectF(QPointF(self._start), QPointF(point)).normalized()
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self.editable or event.button() != Qt.MouseButton.LeftButton or not self._drawing:
            return
        point = self._to_image_point(event.position())
        if self._mode == "rect" and point is not None and self._start is not None and self._mask is not None:
            x0, x1 = sorted((self._start.x(), point.x()))
            y0, y1 = sorted((self._start.y(), point.y()))
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                mask_image = Image.fromarray(self._mask, mode="L")
                ImageDraw.Draw(mask_image).rectangle((x0, y0, x1, y1), fill=255)
                self._mask = np.asarray(mask_image, dtype=np.uint8).copy()
                self._mask_q = qimage_from_mask(self._mask)
        self._drawing = False
        self._rect_preview = None
        self._start = None
        self._last = None
        self._before_stroke = None
        self.update()
        if self._mask is not None:
            self.mask_changed.emit(self._mask.copy())
        event.accept()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#202124"))
        if self._image_q is None:
            painter.setPen(QColor("#b9bdc5"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "打开图片开始编辑")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        target = self._target_rect()
        painter.drawImage(target, self._image_q)
        if self.editable and self._mask_q is not None:
            painter.drawImage(target, self._mask_q)
        if self._rect_preview is not None and self._image is not None:
            h, w = self._image.shape[:2]
            scale_x = target.width() / w
            scale_y = target.height() / h
            rect = self._rect_preview
            view_rect = QRectF(
                target.left() + rect.left() * scale_x,
                target.top() + rect.top() * scale_y,
                rect.width() * scale_x,
                rect.height() * scale_y,
            )
            painter.setPen(QPen(QColor("#35d0ff"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(view_rect)


class LamaInpainter:
    """ONNX Runtime wrapper for the fixed 512x512 LaMa model."""

    def __init__(self, model_path: Optional[Path]) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "缺少 onnxruntime。请先执行：python -m pip install -r requirements.txt"
            ) from exc

        self.ort = ort
        self.model_path = Path(model_path).expanduser() if model_path else DEFAULT_MODEL_PATH
        if not model_is_valid(self.model_path):
            raise FileNotFoundError(
                f"没有找到有效的 LaMa 模型：{self.model_path}\n请先点击程序中的「下载模型」。"
            )
        self.session = self._create_session()
        inputs = self.session.get_inputs()
        if len(inputs) < 2:
            raise RuntimeError("模型输入数量不符合预期：需要 image 和 mask 两个输入。")
        by_name = {item.name.lower(): item.name for item in inputs}
        self.image_input = by_name.get("image", inputs[0].name)
        self.mask_input = by_name.get("mask", inputs[1].name)
        self.output_name = self.session.get_outputs()[0].name

    def _create_session(self):
        ort = self.ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = max(2, min(8, os.cpu_count() or 4))
        available = ort.get_available_providers()
        providers = []
        if "CoreMLExecutionProvider" in available:
            providers.append(("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}))
        if "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")
        if not providers:
            providers = available
        try:
            return ort.InferenceSession(str(self.model_path), sess_options=options, providers=providers)
        except Exception:
            # CoreML support varies by runtime/model build; CPU remains the reliable fallback.
            return ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )

    @staticmethod
    def _context_crop(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int, int, int, int, int]:
        h, w = mask.shape
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            raise ValueError("遮罩为空。")
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        box_w = max(1, x1 - x0)
        box_h = max(1, y1 - y0)
        # Leave surrounding context for the model. The selected object remains near the center.
        side = max(256, int(max(box_w, box_h) * 2.4))
        side = min(side, max(w, h) * 2)
        center_x = (x0 + x1) // 2
        center_y = (y0 + y1) // 2
        left = center_x - side // 2
        top = center_y - side // 2
        right = left + side
        bottom = top + side

        pad_left = max(0, -left)
        pad_top = max(0, -top)
        pad_right = max(0, right - w)
        pad_bottom = max(0, bottom - h)
        if any((pad_left, pad_top, pad_right, pad_bottom)):
            pad_mode = "reflect" if h > 1 and w > 1 else "edge"
            padded_image = np.pad(
                image,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode=pad_mode,
            )
            padded_mask = np.pad(
                mask,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=0,
            )
        else:
            padded_image = image
            padded_mask = mask
        crop_left = left + pad_left
        crop_top = top + pad_top
        crop_image = padded_image[crop_top : crop_top + side, crop_left : crop_left + side]
        crop_mask = padded_mask[crop_top : crop_top + side, crop_left : crop_left + side]
        # Coordinates of the non-padded part inside the square crop and original image.
        valid_x0 = max(0, -left)
        valid_y0 = max(0, -top)
        valid_x1 = min(side, w - left)
        valid_y1 = min(side, h - top)
        image_x0 = max(0, left)
        image_y0 = max(0, top)
        image_x1 = min(w, right)
        image_y1 = min(h, bottom)
        return (
            crop_image,
            crop_mask,
            valid_x0,
            valid_y0,
            valid_x1,
            valid_y1,
            image_x0,
            image_y0,
        )

    def inpaint(self, image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if image_rgb.dtype != np.uint8:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)
        if not np.any(mask):
            return image_rgb.copy()

        crop, crop_mask, vx0, vy0, vx1, vy1, ix0, iy0 = self._context_crop(image_rgb, mask)
        image_512 = Image.fromarray(crop, mode="RGB").resize(
            (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.Resampling.LANCZOS
        )
        mask_512 = Image.fromarray(crop_mask, mode="L").resize(
            (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.Resampling.NEAREST
        )
        # Slightly expand the mask in model space to avoid leaving a thin watermark fringe.
        mask_512 = mask_512.filter(ImageFilter.MaxFilter(3))
        image_array = np.asarray(image_512, dtype=np.float32) / 255.0
        mask_array = np.asarray(mask_512, dtype=np.float32) / 255.0
        image_tensor = np.transpose(image_array, (2, 0, 1))[None, ...].astype(np.float32)
        mask_tensor = mask_array[None, None, ...].astype(np.float32)

        prediction = self.session.run(
            [self.output_name],
            {self.image_input: image_tensor, self.mask_input: mask_tensor},
        )[0]
        prediction = np.asarray(prediction, dtype=np.float32)
        if prediction.ndim != 4 or prediction.shape[1] != 3:
            raise RuntimeError(f"模型输出形状异常：{prediction.shape}")
        prediction = prediction[0].transpose(1, 2, 0)
        if float(np.nanmax(prediction)) <= 1.5:
            prediction = prediction * 255.0
        prediction = np.nan_to_num(prediction, nan=0.0, posinf=255.0, neginf=0.0)
        prediction = np.clip(prediction, 0, 255).astype(np.uint8)
        filled_crop = np.asarray(
            Image.fromarray(prediction, mode="RGB").resize(
                (crop.shape[1], crop.shape[0]), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )

        # Feather only the mask boundary; keep all unselected image content unchanged.
        blend_mask = Image.fromarray(crop_mask, mode="L").filter(ImageFilter.MaxFilter(5))
        blend_mask = blend_mask.filter(ImageFilter.GaussianBlur(radius=1.6))
        alpha = np.asarray(blend_mask, dtype=np.float32)[..., None] / 255.0
        result = image_rgb.copy()
        src = result[iy0 : iy0 + (vy1 - vy0), ix0 : ix0 + (vx1 - vx0)].astype(np.float32)
        dst = filled_crop[vy0:vy1, vx0:vx1].astype(np.float32)
        a = alpha[vy0:vy1, vx0:vx1]
        result[iy0 : iy0 + (vy1 - vy0), ix0 : ix0 + (vx1 - vx0)] = np.clip(
            src * (1.0 - a) + dst * a, 0, 255
        ).astype(np.uint8)
        return result


class InpaintWorker(QThread):
    completed = Signal(int, object, object, str)
    progress = Signal(str, int)

    def __init__(
        self,
        version: int,
        image: np.ndarray,
        mask: np.ndarray,
        engine: Optional[LamaInpainter],
        model_path: Optional[Path],
    ) -> None:
        super().__init__()
        self.version = version
        self.image = image.copy()
        self.mask = mask.copy()
        self.engine = engine
        self.model_path = model_path

    def run(self) -> None:
        try:
            self.progress.emit("正在加载 LaMa 模型并初始化推理引擎…", 0)
            engine = self.engine or LamaInpainter(self.model_path)
            self.progress.emit("正在修复选定区域…", 0)
            result = engine.inpaint(self.image, self.mask)
            self.completed.emit(self.version, result, engine, "")
        except Exception:
            self.completed.emit(self.version, None, self.engine, traceback.format_exc())


class ModelDownloadWorker(QThread):
    completed = Signal(str)
    failed = Signal(str, str)
    progress = Signal(str, int)

    def __init__(self, model_path: Path) -> None:
        super().__init__()
        self.model_path = model_path

    def run(self) -> None:
        try:
            download_model_file(
                self.model_path,
                progress_callback=lambda message, value: self.progress.emit(message, value),
            )
            self.completed.emit(str(self.model_path))
        except Exception as exc:
            self.failed.emit(str(exc), traceback.format_exc())


class MarkCleanerWindow(QMainWindow):
    def __init__(self, model_path: Optional[Path] = None) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1420, 900)
        self.setMinimumSize(980, 650)

        self.model_path = Path(model_path).expanduser() if model_path else DEFAULT_MODEL_PATH
        self.engine: Optional[LamaInpainter] = None
        self.worker: Optional[InpaintWorker] = None
        self.model_download_worker: Optional[ModelDownloadWorker] = None
        self.preview_version = 0
        self.preview_pending = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self._start_preview)

        self.current_path: Optional[Path] = None
        self.directory_images: list[Path] = []
        self.directory_index = -1
        self.source_rgb: Optional[np.ndarray] = None
        self.source_alpha: Optional[np.ndarray] = None
        self.preview_rgb: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self.image_exif: Optional[bytes] = None
        self.image_icc: Optional[bytes] = None
        self.undo_stack: list[np.ndarray] = []
        self.redo_stack: list[np.ndarray] = []
        self._dirty = False

        self._build_ui()
        self._build_shortcuts()
        self._update_actions()
        QTimer.singleShot(0, self._check_model_on_startup)

    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 8)
        root.setSpacing(8)

        toolbar = QHBoxLayout()
        self.btn_open = QPushButton("打开图片")
        self.btn_folder = QPushButton("打开目录")
        self.btn_prev = QPushButton("上一张")
        self.btn_next = QPushButton("下一张")
        self.btn_model = QPushButton("选择模型…")
        self.btn_download_model = QPushButton("下载模型")
        for button in (
            self.btn_open, self.btn_folder, self.btn_prev, self.btn_next,
            self.btn_download_model, self.btn_model,
        ):
            toolbar.addWidget(button)
        toolbar.addSpacing(10)
        toolbar.addWidget(QLabel("工具"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("画笔涂抹", "brush")
        self.mode_combo.addItem("矩形选区", "rect")
        self.mode_combo.setMaximumWidth(120)
        toolbar.addWidget(self.mode_combo)
        toolbar.addWidget(QLabel("画笔大小"))
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(2, 300)
        self.brush_spin.setValue(28)
        self.brush_spin.setSuffix(" px")
        self.brush_spin.setMaximumWidth(90)
        toolbar.addWidget(self.brush_spin)
        toolbar.addStretch(1)
        root.addLayout(toolbar)

        editbar = QHBoxLayout()
        self.btn_undo = QPushButton("撤销")
        self.btn_redo = QPushButton("重做")
        self.btn_clear = QPushButton("清空选区")
        self.btn_reprocess = QPushButton("开始修复")
        for button in (self.btn_undo, self.btn_redo, self.btn_clear, self.btn_reprocess):
            editbar.addWidget(button)
        editbar.addStretch(1)
        editbar.addWidget(QLabel("左侧标记需要去除的部分，然后点击「开始修复」查看效果。"))
        root.addLayout(editbar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_group = QGroupBox("原图 / 遮罩")
        left_layout = QVBoxLayout(left_group)
        self.edit_canvas = ImageCanvas(editable=True)
        left_layout.addWidget(self.edit_canvas)
        right_group = QGroupBox("修复预览")
        right_layout = QVBoxLayout(right_group)
        self.preview_canvas = ImageCanvas(editable=False)
        right_layout.addWidget(self.preview_canvas)
        splitter.addWidget(left_group)
        splitter.addWidget(right_group)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.status_label = QLabel("打开一张图片，使用画笔或矩形选定水印区域。")
        self.status_label.setMinimumWidth(250)
        footer.addWidget(self.status_label, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setMaximumWidth(210)
        self.progress.setVisible(False)
        footer.addWidget(self.progress)
        self.btn_save = QPushButton("保存（覆盖当前图片）")
        self.btn_cancel = QPushButton("取消本次修复")
        self.btn_save_as = QPushButton("另存为…")
        self.btn_save.setEnabled(False)
        self.btn_save_as.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        footer.addWidget(self.btn_save)
        footer.addWidget(self.btn_cancel)
        footer.addWidget(self.btn_save_as)
        root.addLayout(footer)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage(f"模型默认位置：{self.model_path}")

        self.btn_open.clicked.connect(self.open_image_dialog)
        self.btn_folder.clicked.connect(self.open_folder_dialog)
        self.btn_prev.clicked.connect(lambda: self.navigate(-1))
        self.btn_next.clicked.connect(lambda: self.navigate(1))
        self.btn_model.clicked.connect(self.choose_model)
        self.btn_download_model.clicked.connect(self.start_model_download)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.brush_spin.valueChanged.connect(self.edit_canvas.set_brush_size)
        self.edit_canvas.mask_changed.connect(self._on_mask_changed)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_clear.clicked.connect(self.clear_mask)
        self.btn_reprocess.clicked.connect(self.request_preview)
        self.btn_save.clicked.connect(self.save_current)
        self.btn_cancel.clicked.connect(self.cancel_edit)
        self.btn_save_as.clicked.connect(self.save_as)

    def _build_shortcuts(self) -> None:
        actions = [
            ("打开图片", "Ctrl+O", self.open_image_dialog),
            ("打开目录", "Ctrl+Shift+O", self.open_folder_dialog),
            ("保存", "Ctrl+S", self.save_current),
            ("取消修复", "Esc", self.cancel_edit),
            ("上一张", "[", lambda: self.navigate(-1)),
            ("下一张", "]", lambda: self.navigate(1)),
        ]
        for label, shortcut, callback in actions:
            action = QAction(label, self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(callback)
            self.addAction(action)

    def _mode_changed(self) -> None:
        self.edit_canvas.set_mode(str(self.mode_combo.currentData()))

    def _update_actions(self) -> None:
        has_image = self.source_rgb is not None
        has_mask = self.mask is not None and bool(np.any(self.mask))
        model_ready = model_is_valid(self.model_path)
        worker_busy = self.worker is not None and self.worker.isRunning()
        download_busy = (
            self.model_download_worker is not None
            and self.model_download_worker.isRunning()
        )
        self.btn_open.setEnabled(not worker_busy)
        self.btn_folder.setEnabled(not worker_busy)
        self.btn_model.setEnabled(not worker_busy and not download_busy)
        self.edit_canvas.setEnabled(not worker_busy)
        self.btn_prev.setEnabled(
            not worker_busy
            and len(self.directory_images) > 1
            and self.directory_index > 0
        )
        self.btn_next.setEnabled(
            not worker_busy
            and len(self.directory_images) > 1
            and 0 <= self.directory_index < len(self.directory_images) - 1
        )
        self.btn_undo.setEnabled(bool(self.undo_stack) and not worker_busy)
        self.btn_redo.setEnabled(bool(self.redo_stack) and not worker_busy)
        self.btn_clear.setEnabled(has_mask and not worker_busy)
        self.btn_reprocess.setEnabled(
            has_image and has_mask and model_ready and not worker_busy and not download_busy
        )
        self.btn_reprocess.setText(
            "重新修复" if has_mask and self.preview_rgb is not None else "开始修复"
        )
        has_result = has_image and has_mask and self.preview_rgb is not None
        self.btn_save.setEnabled(has_result and not worker_busy)
        self.btn_save_as.setEnabled(has_result and not worker_busy)
        self.btn_cancel.setEnabled(has_mask and not worker_busy)
        self.btn_download_model.setEnabled(not download_busy and not worker_busy)
        self.btn_download_model.setText("重新下载模型" if model_ready else "下载模型")

    def _on_mask_changed(self, new_mask: np.ndarray) -> None:
        if self.mask is None:
            return
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > 40:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self.mask = new_mask
        self._dirty = bool(np.any(self.mask))
        self.preview_rgb = None
        self.preview_version += 1  # Invalidate any in-flight result for an older mask.
        self.preview_pending = False
        self.preview_timer.stop()
        if self.source_rgb is not None:
            self.preview_canvas.set_content(self.source_rgb)
        self._update_actions()
        if model_is_valid(self.model_path):
            self.status_label.setText("选区已更新。确认遮罩后，点击「开始修复」。")
        else:
            self.status_label.setText("选区已更新；尚未下载模型，请先点击「下载模型」。")

    def request_preview(self) -> None:
        """Start inpainting only after the user explicitly clicks the repair button."""
        if self.source_rgb is None or self.mask is None or not np.any(self.mask):
            return
        if not model_is_valid(self.model_path):
            QMessageBox.information(
                self, "需要 LaMa 模型",
                f"未找到模型文件：\n{self.model_path}\n\n请先点击「下载模型」。",
            )
            return
        if self.worker is not None and self.worker.isRunning():
            return
        self.preview_version += 1
        self.preview_pending = False
        self._start_preview()

    def _start_preview(self) -> None:
        if self.source_rgb is None or self.mask is None or not np.any(self.mask):
            return
        if self.worker is not None and self.worker.isRunning():
            return
        self.preview_pending = False
        version = self.preview_version
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status_label.setText("正在启动修复引擎…")
        self._update_actions()
        self.worker = InpaintWorker(
            version=version,
            image=self.source_rgb,
            mask=self.mask,
            engine=self.engine,
            model_path=self.model_path,
        )
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.completed.connect(self._on_worker_completed)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()
        self._update_actions()

    def _on_worker_progress(self, message: str, value: int) -> None:
        self.status_label.setText(message)
        if value > 0:
            self.progress.setValue(value)

    def _on_worker_completed(self, version: int, result, engine, error: str) -> None:
        if engine is not None:
            self.engine = engine
        if version != self.preview_version:
            return
        if error:
            self.status_label.setText("修复失败。")
            show_error_dialog(
                self,
                "修复失败",
                "执行图像修复时发生错误。详细信息已放入可滚动区域，不会超出屏幕。",
                error,
            )
            return
        self.preview_rgb = result
        self.preview_canvas.set_content(result)
        self.status_label.setText("修复预览已完成。检查效果后可保存、取消或另存为。")
        self.progress.setValue(100)
        self._update_actions()

    def _on_worker_finished(self) -> None:
        self.progress.setVisible(False)
        self.worker = None
        self._update_actions()
        if self.preview_pending:
            QTimer.singleShot(0, self._start_preview)

    def _check_model_on_startup(self) -> None:
        if model_is_valid(self.model_path):
            self.status_label.setText(f"LaMa 模型已就绪：{self.model_path}")
            self._update_actions()
            return

        message = QMessageBox(self)
        message.setIcon(QMessageBox.Icon.Warning)
        message.setWindowTitle("尚未下载 LaMa 模型")
        message.setText("当前没有可用的 LaMa ONNX 模型。")
        message.setInformativeText(
            "模型约 200 MB，首次使用需要下载。\n\n"
            f"默认保存位置：\n{self.model_path}\n\n是否现在下载？"
        )
        download_button = message.addButton(
            "立即下载", QMessageBox.ButtonRole.AcceptRole
        )
        message.addButton("稍后下载", QMessageBox.ButtonRole.RejectRole)
        message.setDefaultButton(download_button)
        message.exec()
        if message.clickedButton() is download_button:
            self.start_model_download()
        else:
            self.status_label.setText("尚未下载模型。绘制选区后，请先点击「下载模型」。")
        self._update_actions()

    def start_model_download(self) -> None:
        if self.model_download_worker is not None and self.model_download_worker.isRunning():
            return
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "正在修复", "当前修复结束后再下载或更换模型。")
            return
        if model_is_valid(self.model_path):
            answer = QMessageBox.question(
                self, "重新下载模型",
                f"模型已经存在：\n{self.model_path}\n\n是否重新下载并覆盖？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        self.engine = None
        self.progress.setVisible(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_label.setText(f"准备下载 LaMa 模型到：{self.model_path}")
        self.model_download_worker = ModelDownloadWorker(self.model_path)
        self.model_download_worker.progress.connect(self._on_worker_progress)
        self.model_download_worker.completed.connect(self._on_model_download_completed)
        self.model_download_worker.failed.connect(self._on_model_download_failed)
        self.model_download_worker.finished.connect(self._on_model_download_finished)
        self.model_download_worker.start()
        self._update_actions()

    def _on_model_download_completed(self, path: str) -> None:
        self.engine = None
        self.progress.setValue(100)
        self.status_label.setText(f"模型下载完成：{path}")
        QMessageBox.information(
            self, "模型下载完成",
            f"LaMa 模型已下载并保存：\n{path}\n\n现在可以选择图片、标记区域并点击「开始修复」。",
        )

    def _on_model_download_failed(self, summary: str, details: str) -> None:
        self.status_label.setText("模型下载失败。可检查网络后重新点击「下载模型」。")
        show_error_dialog(
            self,
            "模型下载失败",
            summary or "下载 LaMa 模型时发生错误。",
            details,
        )

    def _on_model_download_finished(self) -> None:
        self.progress.setVisible(False)
        self.model_download_worker = None
        self._update_actions()

    def open_image_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            str(Path.home()),
            "图片文件 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if path:
            self.load_image(Path(path))

    def open_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择图片目录", str(Path.home()))
        if not folder:
            return
        paths = sorted(
            (p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name.casefold(),
        )
        if not paths:
            QMessageBox.information(self, "没有图片", "所选目录中没有可识别的图片文件。")
            return
        self.directory_images = paths
        self.directory_index = 0
        self.load_image(paths[0], skip_prompt=True)

    def _confirm_discard(self) -> bool:
        if not self._dirty:
            return True
        answer = QMessageBox.question(
            self,
            "放弃当前修复？",
            "当前图片有尚未保存的修复结果。切换图片将放弃这些修改，是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def load_image(self, path: Path, skip_prompt: bool = False) -> None:
        path = path.expanduser().resolve()
        if not skip_prompt and not self._confirm_discard():
            return
        try:
            with Image.open(path) as opened:
                opened.seek(0)
                transposed = ImageOps.exif_transpose(opened)
                exif = opened.getexif()
                # The pixels are physically rotated by exif_transpose; remove the old
                # orientation tag so viewers do not rotate the saved image a second time.
                if 274 in exif:
                    del exif[274]
                exif_bytes = exif.tobytes() if exif else opened.info.get("exif")
                icc = opened.info.get("icc_profile")
                if "A" in transposed.getbands():
                    rgba = transposed.convert("RGBA")
                    rgba_array = np.asarray(rgba, dtype=np.uint8)
                    rgb = rgba_array[..., :3].copy()
                    alpha = rgba_array[..., 3].copy()
                else:
                    rgb = np.asarray(transposed.convert("RGB"), dtype=np.uint8).copy()
                    alpha = None
                if rgb.shape[0] * rgb.shape[1] > 120_000_000:
                    raise ValueError("图片超过 1.2 亿像素，当前版本为避免内存不足暂不载入。")
            self.current_path = path
            self.source_rgb = rgb
            self.source_alpha = alpha
            self.preview_rgb = rgb.copy()
            self.image_exif = exif_bytes
            self.image_icc = icc
            self.mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            self.undo_stack.clear()
            self.redo_stack.clear()
            self._dirty = False
            self.preview_version += 1
            self.preview_pending = False
            self.preview_timer.stop()
            self.edit_canvas.set_content(self.source_rgb, self.mask)
            self.preview_canvas.set_content(self.source_rgb)
            self.status_label.setText(f"{path.name}  |  {rgb.shape[1]} × {rgb.shape[0]}")
            self.setWindowTitle(f"{APP_NAME} — {path.name}")
            self._refresh_directory_position(path)
            self._update_actions()
        except Exception as exc:
            QMessageBox.critical(self, "无法打开图片", f"{path}\n\n{exc}")

    def _refresh_directory_position(self, path: Path) -> None:
        parent = path.parent
        paths = sorted(
            (p for p in parent.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name.casefold(),
        )
        self.directory_images = paths
        try:
            self.directory_index = paths.index(path)
        except ValueError:
            self.directory_index = -1

    def navigate(self, offset: int) -> None:
        if not self.directory_images:
            return
        new_index = self.directory_index + offset
        if not (0 <= new_index < len(self.directory_images)):
            return
        if not self._confirm_discard():
            return
        self.directory_index = new_index
        self.load_image(self.directory_images[new_index], skip_prompt=True)

    def choose_model(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "模型正在使用", "当前修复任务结束后再切换模型。")
            return
        if self.model_download_worker is not None and self.model_download_worker.isRunning():
            QMessageBox.information(self, "模型正在下载", "下载结束后再切换模型。")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 LaMa ONNX 模型",
            str(Path.home()),
            "ONNX 模型 (*.onnx)",
        )
        if not path:
            return
        selected_path = Path(path)
        if not model_is_valid(selected_path):
            QMessageBox.warning(
                self, "模型文件无效",
                "所选文件不存在或文件大小异常（模型文件应大于 80 MB）。",
            )
            return
        self.model_path = selected_path
        self.engine = None
        self.status_label.setText(f"已指定模型：{self.model_path}")
        self._update_actions()

    def _push_undo(self) -> None:
        if self.mask is None:
            return
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > 40:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self) -> None:
        if not self.undo_stack or self.mask is None:
            return
        self.redo_stack.append(self.mask.copy())
        self.mask = self.undo_stack.pop()
        self._apply_mask_state()

    def redo(self) -> None:
        if not self.redo_stack or self.mask is None:
            return
        self.undo_stack.append(self.mask.copy())
        self.mask = self.redo_stack.pop()
        self._apply_mask_state()

    def _apply_mask_state(self) -> None:
        if self.source_rgb is None or self.mask is None:
            return
        self._dirty = bool(np.any(self.mask))
        self.edit_canvas.set_mask(self.mask)
        self.preview_rgb = None
        self.preview_canvas.set_content(self.source_rgb)
        self.preview_version += 1
        self.preview_pending = False
        self.preview_timer.stop()
        self._update_actions()
        if self._dirty:
            self.status_label.setText("选区已更新。确认遮罩后，点击「开始修复」。")
        else:
            self.preview_rgb = self.source_rgb.copy()
            self.preview_canvas.set_content(self.source_rgb)
            self.status_label.setText("选区已清空。")

    def clear_mask(self) -> None:
        if self.mask is None or not np.any(self.mask):
            return
        self._push_undo()
        self.mask = np.zeros_like(self.mask)
        self._apply_mask_state()

    def cancel_edit(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        if self.source_rgb is None or self.mask is None:
            return
        self.preview_version += 1
        self.preview_pending = False
        self.preview_timer.stop()
        self.mask = np.zeros_like(self.mask)
        self.preview_rgb = self.source_rgb.copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._dirty = False
        self.edit_canvas.set_content(self.source_rgb, self.mask)
        self.preview_canvas.set_content(self.source_rgb)
        self.status_label.setText("已取消本次修复，原图未更改。")
        self._update_actions()

    def _make_output_image(self, rgb: np.ndarray) -> Image.Image:
        if self.source_alpha is not None:
            rgba = np.dstack((rgb, self.source_alpha)).astype(np.uint8)
            return Image.fromarray(rgba, mode="RGBA")
        return Image.fromarray(rgb, mode="RGB")

    def _atomic_save(self, target: Path, rgb: np.ndarray) -> None:
        target = target.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = target.suffix.lower()
        formats = {
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".webp": "WEBP",
            ".bmp": "BMP",
            ".tif": "TIFF",
            ".tiff": "TIFF",
        }
        image_format = formats.get(suffix)
        if image_format is None:
            raise ValueError(f"不支持的输出格式：{suffix}")
        image = self._make_output_image(rgb)
        save_options = {}
        if image_format == "JPEG":
            image = image.convert("RGB")
            save_options.update(quality=95, subsampling=0, optimize=True)
        elif image_format == "PNG":
            save_options.update(compress_level=6)
        elif image_format == "WEBP":
            save_options.update(quality=95, method=6)
        if self.image_exif and image_format in {"JPEG", "WEBP", "TIFF"}:
            save_options["exif"] = self.image_exif
        if self.image_icc:
            save_options["icc_profile"] = self.image_icc

        temp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{target.stem}_",
                suffix=target.suffix,
                dir=target.parent,
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
            image.save(temp_path, format=image_format, **save_options)
            os.replace(temp_path, target)
        except Exception:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise

    def save_current(self) -> None:
        if self.current_path is None or self.preview_rgb is None:
            return
        if not self._dirty:
            return
        # answer = QMessageBox.question(
        #     self,
        #     "覆盖原图",
        #     f"将修复结果覆盖保存到：\n{self.current_path}\n\n此操作不可自动撤销。是否继续？",
        #     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        #     QMessageBox.StandardButton.No,
        # )
        # if answer != QMessageBox.StandardButton.Yes:
        #     return
        self._save_and_commit(self.current_path)

    def save_as(self) -> None:
        if self.current_path is None or self.preview_rgb is None:
            return
        default_name = self.current_path.with_name(
            f"{self.current_path.stem}_修复后{self.current_path.suffix}"
        )
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "修复结果另存为",
            str(default_name),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;WebP (*.webp);;TIFF (*.tif *.tiff);;BMP (*.bmp)",
        )
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            suffix_map = {
                "PNG (*.png)": ".png",
                "JPEG (*.jpg *.jpeg)": ".jpg",
                "WebP (*.webp)": ".webp",
                "TIFF (*.tif *.tiff)": ".tif",
                "BMP (*.bmp)": ".bmp",
            }
            target = target.with_suffix(suffix_map.get(selected_filter, ".png"))
        if target.exists():
            answer = QMessageBox.question(
                self,
                "确认覆盖",
                f"文件已存在：\n{target}\n\n是否覆盖？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._save_and_commit(target)

    def _save_and_commit(self, target: Path) -> None:
        if self.preview_rgb is None:
            return
        try:
            self._atomic_save(target, self.preview_rgb)
            saved_rgb = self.preview_rgb.copy()
            self.current_path = target.resolve()
            self.source_rgb = saved_rgb
            if target.suffix.lower() in {".jpg", ".jpeg"}:
                self.source_alpha = None
            self.preview_rgb = saved_rgb.copy()
            self.mask = np.zeros(saved_rgb.shape[:2], dtype=np.uint8)
            self.undo_stack.clear()
            self.redo_stack.clear()
            self._dirty = False
            self.preview_version += 1
            self.edit_canvas.set_content(self.source_rgb, self.mask)
            self.preview_canvas.set_content(self.source_rgb)
            self._refresh_directory_position(self.current_path)
            self.setWindowTitle(f"{APP_NAME} — {self.current_path.name}")
            self.status_label.setText(f"已保存：{self.current_path}")
            self._update_actions()
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", f"{target}\n\n{exc}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self._confirm_discard():
            event.ignore()
            return
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(
                self,
                "正在修复",
                "当前修复任务尚未结束，请等预览完成后再退出。",
            )
            event.ignore()
            return
        if self.model_download_worker is not None and self.model_download_worker.isRunning():
            QMessageBox.information(
                self, "正在下载模型", "模型下载尚未结束，请下载完成后再退出。"
            )
            event.ignore()
            return
        event.accept()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PySide6 + LaMa image inpainting tool")
    parser.add_argument("image", nargs="?", help="可选：启动时直接打开的图片路径")
    parser.add_argument("--model", type=Path, help="可选：指定本地 lama_fp32.onnx 模型")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    window = MarkCleanerWindow(model_path=args.model)
    window.show()
    if args.image:
        QTimer.singleShot(150, lambda: window.load_image(Path(args.image), skip_prompt=True))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
