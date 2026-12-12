import sys
import os
import numpy as np
import h5py
import time
import json
import re
from html import escape as html_escape
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QPushButton,
    QFileDialog,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QSlider,
    QGridLayout,
    QCheckBox,
    QRubberBand,
    QSpinBox,
    QDoubleSpinBox,
    QMessageBox,
    QDialog,
    QDialogButtonBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QTextBrowser,
    QLineEdit,
    QScrollArea,
    QSplitter,
    QFrame,
    QSizePolicy,
)

from PySide6.QtCore import Qt, QPoint, QRect, QSize, QSettings
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D
from matplotlib.widgets import RectangleSelector
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon as MplPolygon
from scipy.ndimage import shift as ndi_shift, sobel as ndi_sobel, gaussian_filter, zoom as ndi_zoom
from skimage.registration import phase_cross_correlation
from skimage.draw import line as pixel_line
from PIL import Image

import numpy as np


__version__ = "0.1.6"


AXIS_KINDS = (
    ("unknown", "Unknown / not confirmed"),
    ("stv", "Start voltage (V)"),
    ("kinetic_energy", "Electron kinetic energy (eV)"),
    ("photon_energy", "Photon energy (eV)"),
    ("frame", "Frame number"),
)
AXIS_LABELS = dict(AXIS_KINDS)
AXIS_UNITS = {"unknown": "", "stv": "V", "kinetic_energy": "eV",
              "photon_energy": "eV", "frame": ""}


def _axis_text(value):
    """Decode NeXus string attributes safely (bytes, scalars and arrays)."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip("\x00 ")
    if isinstance(value, np.ndarray):
        return _axis_text(value.item()) if value.size == 1 else ", ".join(
            _axis_text(v) for v in value.reshape(-1))
    return str(value).strip()


def inspect_scan_axis_metadata(h5file, axis_path, image_path):
    """Read axis meaning *suggestions*, never invent a verified physical scale.

    This is also used for older viewer HDF5 files, where 'energy' or
    'axis_is_energy' by themselves are not sufficient proof of photon energy.
    """
    result = {
        "axis_path": axis_path, "image_path": image_path,
        "source_axis_path": axis_path, "source_image_path": image_path,
        "alias": "", "long_name": "", "original_units": "",
        "suggested_type": "unknown", "saved_type": "unknown",
        "saved_verified": False, "is_generated_frame": False,
    }
    # h5py traversal supplies relative paths without '/', while its Dataset.name
    # is absolute. Normalize to the actual exact source paths.
    obj = h5file.get(axis_path) if axis_path else None
    img_obj = h5file.get(image_path) if image_path else None
    if img_obj is not None:
        result["image_path"] = img_obj.name
        result["source_image_path"] = img_obj.name
    if obj is None or not isinstance(obj, h5py.Dataset):
        result.update(suggested_type="frame", is_generated_frame=True)
        return result
    result["axis_path"] = obj.name
    result["source_axis_path"] = obj.name
    for name in ("alias", "long_name", "units"):
        out_key = "original_units" if name == "units" else name
        result[out_key] = _axis_text(obj.attrs.get(name, ""))

    saved = h5file.get("/entry1/xpeem")
    if saved is not None and saved.get("data") is not None:
        s_type = _axis_text(saved.attrs.get("axis_type", "unknown"))
        if s_type in AXIS_LABELS:
            result["saved_type"] = s_type
        result["saved_verified"] = (
            bool(saved.attrs.get("axis_verified", False))
            and result["saved_type"] != "unknown"
        )
        result["source_axis_path"] = _axis_text(
            saved.attrs.get("axis_source_path", axis_path)) or axis_path
        result["source_image_path"] = _axis_text(
            saved.attrs.get("image_source_path", image_path)) or image_path
        result["alias"] = _axis_text(saved.attrs.get("axis_original_alias", result["alias"]))
        result["long_name"] = _axis_text(saved.attrs.get("axis_original_long_name", result["long_name"]))
        result["original_units"] = _axis_text(
            saved.attrs.get("axis_original_units", result["original_units"]))

    alias = result["alias"].lower().strip()
    long_name = result["long_name"].lower().strip()
    path_low = result["axis_path"].lower()
    identifying = " ".join((alias, long_name, path_low))
    if result["saved_type"] != "unknown":
        guess = result["saved_type"]
    elif alias == "stv" or "startvoltage" in identifying or "start voltage" in identifying:
        guess = "stv"
    elif any(token in identifying for token in (
        "kinetic_energy", "kineticenergy", "kinetic energy", "electronkinetic")):
        guess = "kinetic_energy"
    elif (alias in {"hv", "photon_energy", "photonenergy"}
          or "photon_energy" in identifying or "photonenergy" in identifying
          or path_low.endswith("/energy") or path_low.endswith("/energy_axis")):
        guess = "photon_energy"
    elif path_low.endswith("/frame"):
        guess = "frame"
    else:
        guess = "unknown"
    result["suggested_type"] = guess
    return result


def nominal_binding_energy_from_stv(stv_values, photon_energy_eV):
    """Return *nominal* BE = hν - STV (numeric 1 eV per V convention).

    This is a user-selected DISPLAY transformation, not an XPS calibration.
    Depending on analyzer/electrostatic settings, STV may not equal electron
    kinetic energy. No work-function, bias or spectrometer offset is applied.
    """
    hv = float(photon_energy_eV)
    if not np.isfinite(hv) or hv <= 0:
        raise ValueError("Photon energy must be a positive finite number in eV.")
    stv = np.asarray(stv_values, dtype=np.float64)
    if stv.ndim != 1 or not stv.size or not np.all(np.isfinite(stv)):
        raise ValueError("STV coordinates must be a finite nonempty 1-D array.")
    return hv - stv


def minmax_normalized_spectrum(values):
    """Display a spectrum in [0, 1] using its own finite minimum and maximum.

    The return value is (display_array, (minimum, maximum)) or
    (unchanged_array, None) when there are no finite intensity values.
    For a constant finite spectrum the display is zero (no spectral
    variation), rather than dividing by zero. Missing values are retained.
    This never modifies the caller's original intensity array.
    """
    raw = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(raw)
    if not np.any(finite_mask):
        return raw.copy(), None
    lo = float(np.min(raw[finite_mask]))
    hi = float(np.max(raw[finite_mask]))
    display = raw.copy()
    if hi == lo:
        display[finite_mask] = 0.0
    else:
        display[finite_mask] = (raw[finite_mask] - lo) / (hi - lo)
        # Limit only floating-point roundoff; not the source data.
        display[finite_mask] = np.clip(display[finite_mask], 0.0, 1.0)
    return display, (lo, hi)


def translated_polygon_vertices(vertices, dx, dy, image_shape):
    """Translate polygon by integral pixels, rejecting out-of-image vertices."""
    coords = np.asarray(vertices, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3:
        raise ValueError("An ROI needs at least three (x, y) polygon vertices.")
    if not np.all(np.isfinite(coords)):
        raise ValueError("ROI coordinates must be finite.")
    ny, nx = map(int, image_shape)
    delta = np.asarray([int(dx), int(dy)], dtype=np.int64)
    shifted = coords + delta
    if np.any(shifted[:, 0] < 0) or np.any(shifted[:, 0] > nx - 1) or np.any(shifted[:, 1] < 0) or np.any(shifted[:, 1] > ny - 1):
        raise ValueError("Copied ROI would extend beyond the image; move it inside the frame.")
    return shifted


def write_two_column_spectrum(path, axis, spectrum, metadata=None, include_metadata=True):
    """Write *unchanged* plotted x/y values as two whitespace-separated columns.

    17 significant digits round-trip a float64 axis and spectrum. Metadata are
    comment-only, so ``np.loadtxt(path, comments='#')`` reads exactly N by 2.
    """
    x = np.asarray(axis)
    y = np.asarray(spectrum)
    if x.ndim != 1 or y.ndim != 1 or not x.size or x.size != y.size:
        raise ValueError("Export requires two nonempty 1-D arrays of the same length.")
    if not np.issubdtype(x.dtype, np.number) or not np.issubdtype(y.dtype, np.number):
        raise ValueError("Spectrum columns must be numeric.")

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        if include_metadata:
            handle.write("# XPEEM Viewer spectrum export\n")
            for key, value in (metadata or {}).items():
                if value is None or (isinstance(value, str) and not value):
                    continue
                if isinstance(value, (list, tuple, np.ndarray, dict)):
                    value = json.dumps(np.asarray(value).tolist() if isinstance(value, np.ndarray)
                                       else value, ensure_ascii=False)
                clean = " ".join(str(value).splitlines()).strip()
                handle.write(f"# {key}: {clean}\n")
        np.savetxt(handle, np.column_stack((x, y)), fmt="%.17g", delimiter=" ")




def rotated_view_points(points, angle_deg, shape, inverse=False):
    """Map native pixel coordinates <-> rotated image-view coordinates.

    Positive angles correspond to counterclockwise rotation on origin='lower'
    image axes. The center is the middle of the *pixel centers*, not a corner.
    No pixel values are interpolated or modified by this mapping.
    """
    coords = np.asarray(points, dtype=np.float64)
    if coords.shape[-1] != 2 or not np.isfinite(coords).all():
        raise ValueError("Coordinates must be finite (x, y) pairs.")
    ny, nx = map(int, shape[-2:])
    if ny <= 0 or nx <= 0:
        raise ValueError("Invalid image dimensions.")
    theta = np.deg2rad(float(angle_deg) * (-1 if inverse else 1))
    if not np.isfinite(theta):
        raise ValueError("Rotation angle must be finite.")
    c, s = np.cos(theta), np.sin(theta)
    center = np.array([(nx-1)/2.0, (ny-1)/2.0], dtype=np.float64)
    delta = coords - center
    return np.stack((c*delta[..., 0] - s*delta[..., 1],
                     s*delta[..., 0] + c*delta[..., 1]), axis=-1) + center


def sum_native_frames(data, first, last):
    """Inclusive sum over frames, with explicit per-pixel coverage.

    NaNs/infinities do not contribute. A spatial pixel without any finite frame
    stays NaN, rather than misleadingly being displayed as zero. Each frame is
    visited separately to avoid a large temporary rotated/float64 data cube.
    """
    stack = np.asarray(data)
    if stack.ndim != 3:
        raise ValueError("Expected an XPEEM stack with shape (frames, y, x).")
    first, last = int(first), int(last)
    if first < 0 or last < first or last >= stack.shape[0]:
        raise ValueError("Invalid inclusive frame range.")
    summed = np.zeros(stack.shape[1:], dtype=np.float64)
    count = np.zeros(stack.shape[1:], dtype=np.int32)
    for k in range(first, last+1):
        frame = np.asarray(stack[k], dtype=np.float64)
        valid = np.isfinite(frame)
        np.add(summed, frame, out=summed, where=valid)
        count += valid.astype(np.int32)
    summed[count == 0] = np.nan
    return summed, count


def summed_line_pixel_profile(summed, start, end, frame_counts=None):
    """Sample a one-pixel-wide Bresenham path; never average along the line.

    Return projected distances along the ideal A–B segment, intensities and
    native pixel coordinates. Bresenham pixel centers may deviate slightly
    from the geometric line but are *never* interpolated or averaged.
    """
    image = np.asarray(summed)
    if image.ndim != 2:
        raise ValueError("Expected a 2-D summed image.")
    x0, y0 = (int(round(float(v))) for v in start)
    x1, y1 = (int(round(float(v))) for v in end)
    ny, nx = image.shape
    if not (0 <= x0 < nx and 0 <= x1 < nx and
            0 <= y0 < ny and 0 <= y1 < ny):
        raise ValueError("Line endpoints must lie inside the original image.")
    rr, cc = pixel_line(y0, x0, y1, x1)
    segment_length = float(np.hypot(x1-x0, y1-y0))
    if segment_length:
        distance = ((cc-x0)*(x1-x0) + (rr-y0)*(y1-y0)) / segment_length
    else:
        distance = np.zeros(len(cc), dtype=np.float64)
    values = np.asarray(image[rr, cc], dtype=np.float64).copy()
    count = (np.asarray(frame_counts[rr, cc], dtype=np.int32).copy()
             if frame_counts is not None else None)
    return distance, values, cc, rr, count


class HDF5Viewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"XPEEM Viewer v{__version__}")
        self.setGeometry(80, 60, 1500, 900)
        self.setMinimumSize(1100, 700)

        self.settings = QSettings("Synchrotron SOLEIL", "XPEEM Viewer")
        self.last_directory = self.settings.value("last_directory", ".")

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QHBoxLayout(self.central_widget)
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setSpacing(0)

        # Resizable two-column workspace.  The left panel scrolls independently;
        # the image and spectra remain large and visible on the right.
        self.main_splitter = QSplitter(Qt.Horizontal, self.central_widget)
        self.main_splitter.setChildrenCollapsible(False)
        self.layout.addWidget(self.main_splitter)

        self.controls_scroll = QScrollArea()
        self.controls_scroll.setObjectName("XPEEMControlsScroll")
        self.controls_scroll.setFrameShape(QFrame.NoFrame)
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.controls_scroll.setMinimumWidth(380)
        self.controls_panel = QWidget()
        self.controls_panel.setObjectName("XPEEMControlsPanel")
        self.controls_column = QVBoxLayout(self.controls_panel)
        self.controls_column.setContentsMargins(7, 5, 10, 7)
        self.controls_column.setSpacing(7)
        self.controls_scroll.setWidget(self.controls_panel)
        self.main_splitter.addWidget(self.controls_scroll)

        self.plot_panel = QWidget()
        self.plot_panel.setMinimumWidth(550)
        self.plot_column = QVBoxLayout(self.plot_panel)
        self.plot_column.setContentsMargins(6, 4, 6, 4)
        self.plot_column.setSpacing(5)
        self.main_splitter.addWidget(self.plot_panel)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)

        # Source and processing messages appear inside the scrollable left column.
        self.metadata_label = QLabel("No file loaded")
        self.metadata_label.setWordWrap(True)
        self.metadata_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.metadata_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # Top-left acquisition / processing status should be easy to spot.
        status_font = self.metadata_label.font()
        status_font.setBold(True)
        self.metadata_label.setFont(status_font)
        self.image_label = QLabel(self)
        self.controls_column.addWidget(self.metadata_label)

        # Keep the existing button definitions and callbacks, changing only
        # their container and order to match the requested interface.
        self.controls_layout = QVBoxLayout()
        self.controls_layout.setSpacing(8)

        # 1. File / export
        self.file_group = QGroupBox("File && Export")
        file_layout = QGridLayout(self.file_group)

        self.load_button = QPushButton("Load HDF5 / NXS")
        self.load_button.clicked.connect(self.load_file)
        file_layout.addWidget(self.load_button, 0, 0)

        self.load_tiff_button = QPushButton("Load TIFF Image / Stack")
        self.load_tiff_button.clicked.connect(self.load_tiff)
        file_layout.addWidget(self.load_tiff_button, 0, 1)

        self.save_tiff_button = QPushButton("Save Current TIFF")
        self.save_tiff_button.clicked.connect(self.save_current_tiff)
        self.save_tiff_button.setEnabled(False)
        file_layout.addWidget(self.save_tiff_button, 1, 0)


        self.sum_stack_button = QPushButton("Sum Stack → TIFF")
        self.sum_stack_button.clicked.connect(self.sum_stack_and_save_tiff)
        self.sum_stack_button.setEnabled(False)
        file_layout.addWidget(self.sum_stack_button, 1, 1)

        self.save_axis_button = QPushButton("Save NXdata HDF5")
        self.save_axis_button.clicked.connect(self.save_for_axis)
        self.save_axis_button.setEnabled(False)
        file_layout.addWidget(self.save_axis_button, 2, 0)

        self.save_processed_button = QPushButton("Save Processed Stack (HDF5)")
        self.save_processed_button.clicked.connect(self.save_processed_stack_hdf5)
        self.save_processed_button.setEnabled(False)
        file_layout.addWidget(self.save_processed_button, 2, 1)

        self.axis_button = QPushButton("Identify / Edit Scan Axis")
        self.axis_button.clicked.connect(self.edit_scan_axis)
        self.axis_button.setEnabled(False)
        file_layout.addWidget(self.axis_button, 3, 0, 1, 2)

        # 2. Image preparation / registration
        self.image_group = QGroupBox("Image Processing && Registration")
        image_layout = QGridLayout(self.image_group)

        self.crop_button = QPushButton("Crop ROI")
        self.crop_button.clicked.connect(self.enable_crop_mode)
        image_layout.addWidget(self.crop_button, 0, 0)

        self.drift_button = QPushButton("Drift Correction")
        self.drift_button.clicked.connect(self.open_drift_dialog)
        self.drift_button.setEnabled(False)
        image_layout.addWidget(self.drift_button, 0, 1)

        self.remove_norm_button = QPushButton("Normalize by TIFF")
        self.remove_norm_button.clicked.connect(self.remove_norm)
        image_layout.addWidget(self.remove_norm_button, 1, 0, 1, 2)

        rotation_controls = QHBoxLayout()
        rotation_controls.addWidget(QLabel("View rotation (° CCW):"))
        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setDecimals(2)
        self.rotation_spin.setSingleStep(1.0)
        self.rotation_spin.setValue(0.0)
        self.rotation_spin.setToolTip(
            "Rotate only the visible image and ROI outlines. Original pixel "
            "values and HDF5 stack remain unchanged. Positive = CCW in "
            "the displayed image. Applied to each frame and the sum preview.")
        self.rotation_spin.valueChanged.connect(self._rotation_changed)
        rotation_controls.addWidget(self.rotation_spin)
        for text, delta in (("−90°", -90.0), ("+90°", 90.0)):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, d=delta:
                                   self._nudge_rotation(d))
            rotation_controls.addWidget(button)
        reset_rotation_button = QPushButton("Reset angle")
        reset_rotation_button.clicked.connect(lambda: self.rotation_spin.setValue(0.0))
        rotation_controls.addWidget(reset_rotation_button)
        image_layout.addLayout(rotation_controls, 2, 0, 1, 2)

        self.line_profile_button = QPushButton("Summed-Intensity Line Profile")
        self.line_profile_button.setToolTip(
            "Sum a selected inclusive frame range, draw A–B on the rotated "
            "image view, and sample one original pixel per spatial position. "
            "A separate window shows and exports the profile.")
        self.line_profile_button.clicked.connect(self.open_line_profile_dialog)
        image_layout.addWidget(self.line_profile_button, 3, 0, 1, 2)

        # 3. ROI / spectroscopy
        self.spectroscopy_group = QGroupBox("ROI && Spectroscopy")
        spectroscopy_layout = QGridLayout(self.spectroscopy_group)

        self.roi_button = QPushButton("Select Polygon ROI Spectrum")
        self.roi_button.setCheckable(True)
        self.roi_button.clicked.connect(self.toggle_roi_selector)
        spectroscopy_layout.addWidget(self.roi_button, 0, 0)

        self.mean_button = QPushButton("Circular-Area Mean Spectrum")
        self.mean_button.clicked.connect(self.show_mean_spectrum)
        spectroscopy_layout.addWidget(self.mean_button, 0, 1)

        self.i0_button = QPushButton("I₀ Normalize Stack")
        self.i0_button.clicked.connect(self.start_i0_normalization)
        spectroscopy_layout.addWidget(self.i0_button, 1, 0, 1, 2)

        self.save_spectrum_button = QPushButton("Export Plotted Spectrum")
        self.save_spectrum_button.clicked.connect(self.save_roi_spectrum)
        spectroscopy_layout.addWidget(self.save_spectrum_button, 2, 0, 1, 2)

        # Store reusable completed polygon ROIs, separate from temporary picking.
        self.roi_manager_combo = QComboBox()
        self.roi_manager_combo.setToolTip(
            "Previously completed polygon ROIs in this image. Select one to reuse "
            "with identical vertices or duplicate and translate it by whole pixels.")
        spectroscopy_layout.addWidget(QLabel("Reuse polygon ROI:"), 3, 0)
        spectroscopy_layout.addWidget(self.roi_manager_combo, 3, 1)
        self.reuse_roi_button = QPushButton("Replot same ROI")
        self.reuse_roi_button.clicked.connect(self.replot_saved_roi)
        self.reuse_roi_button.setEnabled(False)
        spectroscopy_layout.addWidget(self.reuse_roi_button, 4, 0)
        self.duplicate_roi_button = QPushButton("Duplicate && Move ROI")
        self.duplicate_roi_button.clicked.connect(self.begin_duplicate_roi_move)
        self.duplicate_roi_button.setEnabled(False)
        spectroscopy_layout.addWidget(self.duplicate_roi_button, 4, 1)
        # Context-aware action: cancel an unfinished copy, or undo the last
        # completed polygon ROI (outline + corresponding plotted spectrum).
        self.cancel_roi_move_button = QPushButton("Undo last ROI")
        self.cancel_roi_move_button.setToolTip(
            "During ROI movement: cancel the unfinished copy. After placement: "
            "remove the most recently added polygon ROI and its plotted spectrum. "
            "This never reverses data processing such as I0 normalization.")
        self.cancel_roi_move_button.clicked.connect(self._cancel_or_undo_last_roi)
        self.cancel_roi_move_button.setEnabled(False)
        spectroscopy_layout.addWidget(self.cancel_roi_move_button, 5, 0, 1, 2)

        # Clear only ROI templates/outlines, without affecting plotted spectra,
        # or start a fresh comparison with the same loaded image stack.
        self.clear_roi_manager_button = QPushButton("Clear ROI Manager")
        self.clear_roi_manager_button.setToolTip(
            "Remove all saved polygon ROIs and their outlines from the image. "
            "Keep existing plotted spectra and the loaded data unchanged.")
        self.clear_roi_manager_button.clicked.connect(self.clear_roi_manager)
        spectroscopy_layout.addWidget(self.clear_roi_manager_button, 6, 0)

        self.reset_plots_rois_button = QPushButton("Reset Plots + ROIs")
        self.reset_plots_rois_button.setToolTip(
            "Clear all plotted spectra, spectrum-export records, cursor markers "
            "and polygon ROI outlines. Keep the current loaded stack and "
            "processing state unchanged.")
        self.reset_plots_rois_button.clicked.connect(self.reset_plots_and_rois)
        spectroscopy_layout.addWidget(self.reset_plots_rois_button, 6, 1)

        # 4. XMCD workflow
        self.xmcd_group = QGroupBox("XMCD")
        xmcd_layout = QVBoxLayout(self.xmcd_group)

        self.align_xmcd_button = QPushButton("Align CL/CR → Save Stack")
        self.align_xmcd_button.clicked.connect(self.align_cl_cr_and_save_stack)
        xmcd_layout.addWidget(self.align_xmcd_button)

        self.xmcd_button = QPushButton("XMCD Analysis")
        self.xmcd_button.clicked.connect(self.run_xmcd_analysis)
        xmcd_layout.addWidget(self.xmcd_button)

        # 5. Application
        self.application_group = QGroupBox("Application")
        application_layout = QVBoxLayout(self.application_group)

        self.help_button = QPushButton("Processing Help")
        self.help_button.clicked.connect(self.show_processing_help)
        application_layout.addWidget(self.help_button)

        self.about_button = QPushButton("About XPEEM Viewer")
        self.about_button.clicked.connect(self.show_about_xpeem_viewer)
        application_layout.addWidget(self.about_button)

        # Provide an ordinary Help menu as well as a visible sidebar button.
        # On macOS Qt normally presents the menu in the system menu bar.
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction("Processing Help", self.show_processing_help)
        help_menu.addAction("About XPEEM Viewer", self.show_about_xpeem_viewer)

        self.exit_button = QPushButton("Exit")
        self.exit_button.clicked.connect(self.close)
        application_layout.addWidget(self.exit_button)
        application_layout.addStretch()

        # Scrollable left control column, in the order shown in the sketch.
        self.controls_layout.addWidget(self.file_group)
        self.controls_layout.addWidget(self.xmcd_group)
        self.controls_layout.addWidget(self.image_group)
        self.controls_layout.addWidget(self.spectroscopy_group)
        self.controls_layout.addWidget(self.application_group)
        # Only the group titles become bolder; internal buttons retain their
        # standard Qt styling and weights. Visible borders aid section scanning.
        for group in (
            self.file_group, self.xmcd_group, self.image_group,
            self.spectroscopy_group, self.application_group,
        ):
            group.setStyleSheet(
                "QGroupBox { font-weight: 700; border: 1px solid palette(mid); "
                "border-radius: 5px; margin-top: 1.2em; padding-top: 3px; }"
                "QGroupBox::title { subcontrol-origin: margin; left: 9px; "
                "padding: 0 5px; }"
            )
        self.controls_column.addLayout(self.controls_layout)
        self.controls_column.addStretch(1)
        self.credit_label = QLabel(
            "Scientific development: Sufal Swaraj\n"
            "HERMES · Synchrotron SOLEIL"
        )
        self.credit_label.setObjectName("XPEEMDevelopmentCredit")
        self.credit_label.setWordWrap(True)
        self.credit_label.setAlignment(Qt.AlignCenter)
        self.credit_label.setStyleSheet("font-size: 10px; color: palette(mid);")
        self.controls_column.addWidget(self.credit_label)

        # File identification remains visible as part of the left column.
        self.file_label = QLabel("File: None")
        self.file_label.setWordWrap(True)
        self.file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        file_font = self.file_label.font()
        file_font.setBold(True)
        self.file_label.setFont(file_font)
        self.controls_column.insertWidget(1, self.file_label)
        self.axis_status_label = QLabel("Scan axis: no file loaded")
        self.axis_status_label.setWordWrap(True)
        self.axis_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        axis_font = self.axis_status_label.font()
        axis_font.setBold(True)
        self.axis_status_label.setFont(axis_font)
        self.controls_column.insertWidget(2, self.axis_status_label)

        # The right-hand plot area is not in the scroll view.
        self.add_plot_checkbox = QCheckBox("Add Plot (keep existing spectra)")
        self.add_plot_checkbox.setChecked(False)
        self.add_plot_checkbox.setToolTip(
            "Checked: add the next spectrum to the existing plot. "
            "Unchecked: clear the spectrum panel before plotting."
        )
        plot_header = QHBoxLayout()
        plot_header.addWidget(self.add_plot_checkbox)
        self.normalize_spectrum_checkbox = QCheckBox("Normalize each 0–1")
        self.normalize_spectrum_checkbox.setToolTip(
            "Display only: each curve uses (I − I_min)/(I_max − I_min), "
            "so its finite minimum is 0 and maximum is 1. Constant curves "
            "are shown at 0. Spectral exports retain RAW intensities.")
        self.normalize_spectrum_checkbox.toggled.connect(self._apply_spectrum_axis_display)
        plot_header.addWidget(self.normalize_spectrum_checkbox)
        self.crosshair_checkbox = QCheckBox("Crosshair")
        self.crosshair_checkbox.setChecked(True)
        self.crosshair_checkbox.toggled.connect(self._crosshair_toggled)
        plot_header.addWidget(self.crosshair_checkbox)
        plot_header.addStretch(1)
        self.save_spectrum_figure_button = QPushButton("Save spectrum figure")
        self.save_spectrum_figure_button.setToolTip(
            "Save the lower spectrum plot as PNG/PDF/SVG. "
            "The upper image plot is saved using its Matplotlib toolbar.")
        self.save_spectrum_figure_button.clicked.connect(self.save_spectrum_figure)
        plot_header.addWidget(self.save_spectrum_figure_button)
        # Put the plot controls immediately above the spectrum canvas,
        # rather than above the XPEEM image.

        # Distinct canvases permit navigation controls between image and spectra,
        # matching the sketch and avoiding a side-by-side squeeze.
        self.canvas = FigureCanvas(Figure(figsize=(9, 5), constrained_layout=True))
        self.ax_image = self.canvas.figure.add_subplot(111)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(210)
        self.nav_toolbar = NavigationToolbar(self.canvas, self)
        self.plot_column.addWidget(self.nav_toolbar)
        self.plot_column.addWidget(self.canvas, stretch=3)

        self.spectrum_canvas = FigureCanvas(
            Figure(figsize=(9, 3.2), constrained_layout=True)
        )
        self.ax_spectrum = self.spectrum_canvas.figure.add_subplot(111)
        self.spectrum_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.spectrum_canvas.setMinimumHeight(160)

        # Only the frame/scan-axis slider is needed for routine XPEEM viewing.
        # The former X/Y cross-section sliders have been removed from the GUI.
        self.slider_layout = QGridLayout()
        self.energy_slider = QSlider(Qt.Horizontal)
        self.energy_slider.setMinimum(0)
        self.energy_slider.valueChanged.connect(self.update_image)
        self.slider_layout.addWidget(QLabel("Slice:"), 0, 0)
        self.slider_layout.addWidget(self.energy_slider, 0, 1)
        self.plot_column.addLayout(self.slider_layout)

        display = QHBoxLayout()
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(-100, 100)
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(-100, 100)
        self.display_auto = QCheckBox("Robust auto (1–99%)")
        self.display_auto.setChecked(True)
        self.display_lock = QCheckBox("Lock display range")
        self._display_range = None
        self._display_artist = None
        reset = QPushButton("Reset display")
        reset.clicked.connect(self._reset_display)
        for label, slider in (("Brightness", self.brightness_slider), ("Contrast", self.contrast_slider)):
            display.addWidget(QLabel(label))
            display.addWidget(slider, 1)
            slider.valueChanged.connect(self._apply_display)
        display.addWidget(self.display_auto)
        display.addWidget(self.display_lock)
        display.addWidget(reset)
        self.display_auto.toggled.connect(self._display_mode_changed)
        self.display_lock.toggled.connect(self._display_mode_changed)
        self.plot_column.addLayout(display)
        self.plot_column.addLayout(plot_header)
        self.plot_column.addWidget(self.spectrum_canvas, stretch=2)

        # Optional DISPLAY-ONLY transform, kept directly below the spectrum x axis.
        # The underlying stack and scan-axis values remain unchanged.
        self.spectrum_x_controls = QHBoxLayout()
        self.spectrum_x_controls.setSpacing(6)
        self.spectrum_x_controls.addWidget(QLabel("Spectrum X axis:"))
        self.spectrum_axis_combo = QComboBox()
        self.spectrum_axis_combo.addItem("Original scan axis", "original")
        self.spectrum_axis_combo.addItem("Nominal BE = hν − STV", "nominal_be")
        self.spectrum_axis_combo.setToolTip(
            "Only for operator-verified STV scans. Nominal BE is hν − STV, "
            "not a calibrated binding-energy scale. The displayed spectra "
            "and exports can use this derived coordinate; HDF5 retains STV."
        )
        self.spectrum_axis_combo.setEnabled(False)
        self.spectrum_axis_combo.currentIndexChanged.connect(self._spectrum_axis_control_changed)
        self.spectrum_x_controls.addWidget(self.spectrum_axis_combo)
        self.spectrum_x_controls.addWidget(QLabel("hν (eV):"))
        self.spectrum_hv_edit = QLineEdit()
        self.spectrum_hv_edit.setFixedWidth(85)
        self.spectrum_hv_edit.setPlaceholderText("e.g. 200")
        self.spectrum_hv_edit.setToolTip(
            "Enter the measured photon energy in eV. One value is applied "
            "to all plotted STV traces; verify they share the same photon energy."
        )
        self.spectrum_hv_edit.setEnabled(False)
        self.spectrum_hv_edit.editingFinished.connect(self._spectrum_photon_energy_edited)
        self.spectrum_x_controls.addWidget(self.spectrum_hv_edit)
        self.spectrum_x_controls.addStretch(1)
        self.spectrum_x_controls.addWidget(QLabel("Uncalibrated"))
        self.plot_column.addLayout(self.spectrum_x_controls)
        self.cursor_readout_label = QLabel("Cursor: move the pointer over a spectrum to read values")
        self.cursor_readout_label.setWordWrap(True)
        self.cursor_readout_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.plot_column.addWidget(self.cursor_readout_label)
        self.cursor_line = None
        self.cursor_markers = []
        self.spectrum_canvas.mpl_connect("motion_notify_event", self._on_spectrum_motion)
        self.spectrum_canvas.mpl_connect("figure_leave_event", self._hide_spectrum_cursor)

        # Use the divider to adjust the control/plot ratio interactively.
        # Avoid storing this in QSettings until the user validates the layout.
        self.main_splitter.setSizes([460, 1040])
        self.workspace_layout_version = "controls-left/image-above-spectrum"

        # --- Other initializations ---
        self.crop_mode = False
        self.crop_rect = None
        self.rubber_band = QRubberBand(QRubberBand.Rectangle, self.image_label)
        self.origin = QPoint()

        self.data = None
        self.original_data = None
        self.pre_drift_data = None
        self.drift_shifts = None
        self.drift_reference_idx = None
        self.drift_algorithm = None
        self.drift_details = {}
        self.last_normalized_image = None
        self.xmcd_image = None
        self.aligned_cl_cr_stack = None
        self.cl_cr_shift = None
        self.energy = None
        self.axis_is_energy = False  # Legacy flag; new code uses explicit axis_type.
        self.axis_type = "unknown"
        self.axis_units = ""
        self.axis_verified = False
        self.axis_values_original = None
        self.axis_hdf5_path = ""
        self.image_hdf5_path = ""
        self.axis_metadata = {}
        self.slice_type = "energy"
        self.roi_selector = None
        self.polygon_vertices = []
        self.polygon_line = None
        self.polygon_patch = None
        self.polygon_cid = None
        self.polygon_mode = None
        self.pending_polygon_color = None
        self.saved_roi_overlays = []
        self.saved_roi_artists = []
        self.roi_copy_state = None
        self.roi_copy_cids = []
        self.roi_copy_artist = None
        self.i0_spectrum = None
        self.i0_vertices = None
        self.i0_normalization_mode = None
        self.current_color_index = 0
        # Every plotted spectrum retains its own original numeric values and
        # data/ROI provenance. This prevents exporting the wrong Add Plot trace.
        self.spectrum_records = []
        self.current_spectrum_record = None
        self.processing_history = []
        self.spectrum_export_fields = {}
        self.spectrum_hv_eV = None
        self.view_rotation_deg = 0.0
        self.line_profile_dialog = None
        self.line_profile_select_cid = None
        self.line_profile_pending_point = None
        self.line_profile_overlays = []
        self.line_profile_records = []
        self.line_profile_sum = None
        self.line_profile_counts = None
        self.line_profile_canvas = None
        self.line_profile_ax = None
        self.line_profile_image_canvas = None
        self.line_profile_image_ax = None
        self.line_profile_image_artist = None
        self.line_profile_pending_artist = None
        self.line_profile_range_first = None
        self.line_profile_range_last = None
        self.line_profile_combo = None
        self.line_profile_draw_button = None
        self.color_cycle = [
            "red",
            "blue",
            "green",
            "magenta",
            "orange",
            "cyan",
            "black",
        ]

    def _discover_hdf5_stack(self, h5file):
        """Discover the most plausible 3-D image stack and a matching 1-D axis."""
        if "entry1/xpeem/data" in h5file:
            group = h5file["entry1/xpeem"]
            ds = group["data"]
            if ds.ndim != 3 or not np.issubdtype(ds.dtype, np.number):
                raise ValueError("Invalid XPEEM image stack.")
            data = ds[()]
            axis_name = next((name for name in ("scan_axis", "frame", "energy")
                              if name in group), None)
            if axis_name is not None:
                axis = np.asarray(group[axis_name][()]).reshape(-1)
                if axis.size != data.shape[0]:
                    raise ValueError("Saved XPEEM axis length does not match the stack.")
                is_energy = bool(group.attrs.get("axis_is_energy", axis_name == "energy"))
            else:
                axis = np.arange(data.shape[0], dtype=float)
                is_energy = False
            return data, axis, ds.name, group[axis_name].name if axis_name is not None else "Frame number", is_energy
        datasets = []
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                datasets.append((name, obj))
        h5file.visititems(visitor)

        candidates = []
        for path, ds in datasets:
            if ds.ndim != 3 or not np.issubdtype(ds.dtype, np.number):
                continue
            shape = tuple(ds.shape)
            # XPEEM images should have two substantial spatial dimensions.
            dims_sorted = sorted(shape, reverse=True)
            if dims_sorted[1] < 32:
                continue
            score = 0
            low = path.lower()
            if low.endswith('/data') or '/data_' in low: score += 6
            if 'image' in low: score += 5
            if 'xpeem' in low: score += 5
            if 'scan_data' in low: score += 3
            if 'detector' in low: score += 2
            # Prefer stacks with one dimension much smaller than image dimensions.
            if min(shape) <= 500: score += 2
            candidates.append([score, path, ds, None, None])

        if not candidates:
            found = '\n'.join(f"  {p}: shape={d.shape}" for p, d in datasets if d.ndim >= 2)
            raise ValueError("No plausible 3-D image stack was found.\nDatasets inspected:\n" + found[:5000])

        # Match scan-coordinate candidates, but do not infer their physical meaning
        # from their dataset names. 'actuator_1_1' often carries STV, not hν.
        axis_words = ('energy', 'actuator_1_1', 'photon', 'stv', 'kinetic')
        for c in candidates:
            _, data_path, ds, _, _ = c
            best_axis = None
            best_axis_score = -1
            best_axis_dim = None
            for axis_path, axis_ds in datasets:
                if axis_ds.ndim != 1 or not np.issubdtype(axis_ds.dtype, np.number):
                    continue
                for dim, n in enumerate(ds.shape):
                    if axis_ds.shape[0] != n:
                        continue
                    alow = axis_path.lower()
                    ascore = 0
                    # Do not accept unrelated sensors/timestamps simply because
                    # they have the right length; a recognized scan-coordinate
                    # path or explicit axis/primary attribute is required.
                    if not (any(w in alow for w in axis_words) or
                            bool(axis_ds.attrs.get("primary", 0)) or
                            bool(axis_ds.attrs.get("axis", 0))):
                        continue
                    ascore += 10
                    if bool(axis_ds.attrs.get("primary", 0)):
                        ascore += 3
                    # Prefer an energy axis in the same parent/group as image data.
                    if axis_path.rsplit('/', 1)[0] == data_path.rsplit('/', 1)[0]:
                        ascore += 5
                    if 'sample_x' in alow or 'sample_y' in alow:
                        ascore -= 8
                    if ascore > best_axis_score:
                        best_axis_score, best_axis, best_axis_dim = ascore, axis_path, dim
            if best_axis is not None:
                c[0] += max(best_axis_score, 0)
                c[3], c[4] = best_axis, best_axis_dim

        candidates.sort(key=lambda x: x[0], reverse=True)
        best = candidates[0]

        # If several candidates are equally plausible, let the user choose explicitly.
        tied = [c for c in candidates if c[0] == best[0]]
        if len(tied) > 1:
            chooser = QDialog(self)
            chooser.setWindowTitle("Choose XPEEM image dataset")
            form = QFormLayout(chooser)
            combo = QComboBox()
            for c in tied:
                combo.addItem(f"{c[1]}   shape={tuple(c[2].shape)}", c[1])
            form.addRow("Several image stacks were found:", combo)
            bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            form.addRow(bb); bb.accepted.connect(chooser.accept); bb.rejected.connect(chooser.reject)
            if chooser.exec() != QDialog.Accepted:
                raise RuntimeError("Dataset selection cancelled.")
            chosen = combo.currentData()
            best = next(c for c in tied if c[1] == chosen)

        _, data_path, ds, axis_path, axis_dim = best
        data = np.asarray(ds[()])
        if axis_path is not None:
            energy = np.asarray(h5file[axis_path][()]).squeeze()
            if axis_dim != 0:
                data = np.moveaxis(data, axis_dim, 0)
            axis_is_energy = False  # Explicit axis semantics require confirmation.
        else:
            # Without an identified scan axis, use ordinal frame index.
            axis_dim = int(np.argmin(data.shape))
            if axis_dim != 0:
                data = np.moveaxis(data, axis_dim, 0)
            energy = np.arange(data.shape[0], dtype=float)
            axis_path = "Frame number (no explicit energy axis identified)"
            axis_is_energy = False

        return data, energy, data_path, axis_path, axis_is_energy

    def show_about_xpeem_viewer(self):
        """Show transparent scientific attribution without claiming sole code authorship."""
        dialog = QDialog(self)
        dialog.setWindowTitle("About XPEEM Viewer")
        dialog.setMinimumWidth(475)
        dialog.setModal(True)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(12)

        heading = QLabel("XPEEM Viewer")
        heading.setAlignment(Qt.AlignCenter)
        heading_font = heading.font()
        heading_font.setPointSize(max(heading_font.pointSize() + 6, 16))
        heading_font.setBold(True)
        heading.setFont(heading_font)
        layout.addWidget(heading)

        version_label = QLabel(f"Version {__version__}")
        version_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(version_label)

        description = QLabel(
            "An open-source workbench for visualization, processing and "
            "analysis of X-ray PhotoEmission Electron Microscopy (XPEEM) data."
        )
        description.setWordWrap(True)
        description.setAlignment(Qt.AlignCenter)
        layout.addWidget(description)

        attribution = QLabel(
            "<b>Concept, scientific development and project coordination</b><br>"
            "<b>Sufal Swaraj</b><br>"
            "HERMES Beamline · Synchrotron SOLEIL, France"
        )
        attribution.setTextFormat(Qt.RichText)
        attribution.setWordWrap(True)
        attribution.setAlignment(Qt.AlignCenter)
        layout.addWidget(attribution)

        process_label = QLabel(
            "Developed through scientist-directed, AI-assisted coding and "
            "iterative testing with experimental XPEEM datasets. "
            "Designed as a practical, accessible tool for beamline users."
        )
        process_label.setWordWrap(True)
        process_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(process_label)

        link = QLabel(
            '<a href="https://github.com/ml-for-spectro/XPEEM-Viewer">'
            'GitHub repository and source code</a>'
        )
        link.setTextFormat(Qt.RichText)
        link.setOpenExternalLinks(True)
        link.setAlignment(Qt.AlignCenter)
        layout.addWidget(link)

        license_label = QLabel("BSD 3-Clause License · © 2026 Sufal Swaraj")
        license_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(license_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=dialog)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def show_processing_help(self):
        """Show practical processing guidance for the main XPEEM workflows."""
        dialog = QDialog(self)
        dialog.setWindowTitle("XPEEM Viewer — Processing Help")
        dialog.resize(900, 720)

        layout = QVBoxLayout(dialog)
        browser = QTextBrowser(dialog)
        browser.setOpenExternalLinks(False)
        browser.setHtml("""
        <h1>XPEEM Viewer — Processing Guide</h1>
        <p>This guide describes the intended order of operations in the GUI.
        Keep the original files unchanged and save processed stacks under new names.</p>

        <h2>1. XMCD workflow</h2>
        <ol>
          <li><b>Drift-correct the CL stack.</b> Load the CL HDF5/NXS stack and use
          <i>Drift Correction</i>. Inspect the calculated X/Y shift curves before accepting.</li>
          <li><b>Drift-correct the CR stack</b> in the same way.</li>
          <li><b>Drift-correct the normalization stack</b> using the same care.</li>
          <li>With the corrected normalization stack loaded, choose
          <b>Sum Stack → TIFF</b>. Save the resulting 32-bit TIFF.</li>
          <li>Reload the corrected CL stack and choose <b>Normalize by TIFF</b>.
          Select the summed normalization TIFF. Repeat for the corrected CR stack.</li>
          <li>Save or retain the normalized CL and CR results as required.</li>
          <li>For CL/CR registration, use <b>Align CL/CR → Save Stack</b>.
          This aligns CR to CL and saves a two-frame floating-point TIFF
          (frame 0 = CL; frame 1 = aligned CR).</li>
          <li>Use <b>XMCD Analysis</b> either with that aligned two-frame TIFF or
          with separate CL and CR TIFF images. XMCD is calculated as
          <b>(CL − CR)/(CL + CR)</b>.</li>
        </ol>
        <p><b>Important:</b> CL and CR should be normalized consistently before calculating
        XMCD. Registration should be checked visually because residual spatial misalignment
        can generate strong edge artefacts in an XMCD image.</p>

        <h2>2. Drift correction</h2>
        <p>The viewer provides two independent translation-only registration algorithms so
        their results can be compared without changing the rest of the processing workflow.</p>

        <h3>Algorithm A — Phase cross-correlation (current method)</h3>
        <p>This uses <b>scikit-image phase_cross_correlation</b> with subpixel Fourier
        upsampling. Three reference strategies are available:</p>
        <p><b>Fixed reference:</b> every frame is registered directly to the selected
        reference frame. This avoids accumulated errors and is useful when image contrast
        remains sufficiently similar throughout the stack.</p>
        <p><b>Sequential:</b> neighbouring frames are registered and the shifts accumulated.
        This is useful when contrast evolves gradually, but small registration errors can accumulate.</p>
        <p><b>Rolling reference:</b> nearby already-aligned frames form a median reference.
        A window of 5 is a useful starting point for noisy stacks with gradual contrast changes.</p>

        <h3>Algorithm B — Igor/SPELEEM-style FFT correlation</h3>
        <p>This reproduces the workflow used by the legacy Igor Pro XPEEM analysis procedure:
        the selected ROI (or full image) is mean-subtracted, optionally edge/sharpen filtered,
        multiplied by a sine window, optionally interpolated to 2×/4×/6×/8× sampling, and
        registered by the peak of an FFT cross-correlation.</p>
        <p>Alignment starts from the selected reference slice and proceeds outward in both
        directions. After each newly aligned frame, the reference is updated as the
        <b>progressive mean of already aligned images</b>. Each frame is iteratively refined
        (up to 8 registrations), and the complete procedure is run for a second refinement pass.
        Fractional shifts are finally applied to the original full-resolution images by
        interpolation.</p>
        <p><b>Main difference:</b> Algorithm A estimates subpixel translations directly using
        phase correlation and offers fixed/sequential/rolling references. Algorithm B uses
        ordinary FFT cross-correlation on an interpolated, windowed image and a progressively
        averaged reference, closely following the older Igor/SPELEEM workflow.</p>

        <h3>Registration signal</h3>
        <ul>
          <li><b>Intensity:</b> use when contrast is stable between frames.</li>
          <li><b>Sobel edges:</b> a useful starting choice when XPEEM intensity or spectral
          contrast changes while structural edges remain stable.</li>
          <li><b>High-pass:</b> emphasizes fine spatial structure and suppresses slowly varying background.</li>
          <li><b>Gradient X / Y:</b> useful when the most stable features have a preferred direction.</li>
        </ul>
        <p><b>ROI registration:</b> choose <i>Select ROI on current image</i> when a stable
        feature is available. Zoom first if necessary; starting drift ROI mode automatically
        turns off the toolbar Zoom/Pan tool. The ROI is used only to calculate the translation;
        the resulting shift is applied to the complete image.</p>
        <p>A subpixel upsample value of <b>20</b> is a reasonable default. Always inspect the
        shift curves and the corrected stack before accepting the result.</p>

        <h2>Scan-axis identification (XPS and NEXAFS)</h2>
        <p>When opening a raw NeXus/HDF5 stack with a scan coordinate, the
        <b>Identify Scan Axis</b> dialog shows the source axis path, alias,
        long name and units. It suggests STV, electron kinetic energy, photon
        energy or frame number only when the metadata supports that suggestion.
        The operator must explicitly click <b>Confirm axis</b>; alternatively,
        <b>Keep unverified</b> labels spectra as an unverified scan coordinate.</p>
        <p>The <b>Identify / Edit Scan Axis</b> button lets you correct this
        interpretation later without modifying numerical values. Saved processed
        HDF5 stacks preserve the verified axis type, units, and original path;
        those values are restored on loading.</p>
        <p><b>Important:</b> STV in volts must not be relabeled as photon energy,
        kinetic energy or binding energy without the necessary instrument
        metadata and calibration. This viewer does not perform any automatic
        STV-to-binding-energy conversion.</p>

        <h2>3. Normalization</h2>
        <p><b>Normalize by TIFF</b> divides every image in the loaded stack by the selected
        TIFF normalization image. Use a normalization TIFF derived from the appropriate
        normalization acquisition and processed consistently with the data.</p>
        <p>Pixels where the normalization image is zero are excluded (NaN) rather than divided by zero.</p>

        <h2>4. ROI spectroscopy</h2>
        <p><b>Add Plot (keep existing spectra)</b>: leave this unchecked to replace the
        spectrum currently shown in the right panel. Check it when you want to overlay
        successive ROI, mean or I₀ spectra for direct comparison.</p>
        <p>Click <b>Select Polygon ROI Spectrum</b>. Left-click successive points around the material/region of interest and <b>double-click the final point</b> to close the polygon.
        The GUI averages all pixels inside the polygon through the complete stack and plots the resulting spectrum. Click <b>Select Polygon ROI Spectrum</b> again to leave ROI mode and remove the polygon; the plotted spectrum remains.</p>
        <p><b>Circular-Area Mean Spectrum</b> averages the central circular image area
        (972 pixel diameter). <b>Export Plotted Spectrum</b> opens a dialog to
        choose any currently plotted ROI, I₀ or circular-area spectrum (including
        earlier traces retained by Add Plot). Enter a region name and, optionally,
        the measurement, photon energy, lateral device bias, specimen bias and
        illumination conditions. Leave values blank if not known.</p>
        <p>Exports are <b>two whitespace-separated numeric columns</b> using the
        original plotted values, with optional #-comment metadata recording the
        source dataset, confirmed axis meaning, ROI pixel count and polygon
        vertices/geometry, and processing carried out in this session. Uncheck
        the metadata checkbox for a minimal two-column file. A file can be read
        with <code>np.loadtxt(filename, comments='#')</code>. Experimental
        conditions entered manually are not instrument-verified.</p>
        <p><b>Nominal binding-energy display:</b> for an explicitly verified
        start-voltage (STV) scan, enter the photon energy beside the spectrum plot
        and choose <i>Nominal BE = hν − STV</i>. This recalculates only plotted
        x-coordinates, not measured data or saved HDF5 axes. It is not a calibrated
        binding-energy scale; no analyzer offset, work function or bias correction
        is included. Two-column spectrum export records the chosen coordinate,
        conversion formula, photon energy and original STV provenance.</p>

        <h2>5. I₀ normalization for NEXAFS</h2>
        <p>Use <b>I₀ Normalize Stack</b> when the image contains a clean reference/background
        region without the material of interest. Left-click points around that background region
        and <b>double-click the final point</b> to close the arbitrary polygon.</p>
        <p>The program calculates one background value per frame,
        <b>I₀(E)</b>, by averaging all pixels inside the polygon. The I₀ spectrum is displayed
        before the stack is modified. You can then choose:</p>
        <ul>
          <li><b>Transmission I/I₀</b></li>
          <li><b>Optical Density −ln(I/I₀)</b></li>
          <li><b>Cancel</b> to keep the extracted I₀ spectrum without modifying the stack.</li>
        </ul>
        <p>When the processed stack is saved as HDF5, the I₀ spectrum, polygon vertices and
        selected normalization mode are stored in the processing metadata.</p>

        <h2>New in v0.1.4: spectral comparison and reusable ROIs</h2>
        <p><b>Normalize each 0–1</b> uses independent min–max normalization:
        (I − I_min)/(I_max − I_min). Each nonconstant trace spans 0 to 1.
        Constant traces are shown at 0. This changes only the plot; spectrum
        text exports retain RAW intensities and include normalization metadata.</p>
        <p><b>Crosshair</b> follows the mouse on the spectrum. For each visible ROI,
        the colored readout shows the nearest acquired coordinate and value.</p>
        <p><b>Replot same ROI</b> extracts a fresh trace using exactly the stored polygon.
        <b>Duplicate &amp; Move ROI</b> creates a dashed preview: drag inside the
        polygon, then release to finalize a whole-pixel translation. The pixel
        count is checked to prevent accidental geometry changes. <b>Cancel ROI move</b>
        discards an unfinished preview; <b>Undo last ROI</b> removes the most recently
        added polygon together with its matching plotted spectrum after placement.
        <b>Clear ROI Manager</b> removes all saved polygon templates and outlines
        while keeping plotted curves. <b>Reset Plots + ROIs</b> clears the graph,
        exportable spectra and polygon outlines while keeping the current image stack
        and all image processing untouched. Add Plot is enabled automatically when
        duplicating to retain previous traces.</p>
        <p>After completing a polygon, the Select Polygon ROI Spectrum button now
        resets automatically; one click starts the next polygon.</p>

        <h2>6. Zoom and navigation</h2>
        <p>Use the Matplotlib toolbar above the images. The magnifying-glass tool zooms into
        a rectangle, Pan moves around a zoomed image, and Home restores the complete view.
        ROI and drift-selection modes automatically disable Pan/Zoom so mouse dragging can
        be used for rectangle selection.</p>

        <h2>7. Loading TIFF images</h2>
        <p><b>Load TIFF Image / Stack</b> opens either a single grayscale TIFF or a
        multi-page grayscale TIFF stack. A single image is treated as a one-frame stack.
        Multi-page TIFFs can be browsed and processed like other image stacks. Because a
        generic TIFF normally contains no photon-energy metadata, its first axis is shown
        as <b>Frame number</b>, not energy.</p>

        <h2>Display brightness and contrast</h2>
        <p>Brightness and contrast change only the displayed grayscale limits, not the data.
        Robust auto uses the finite 1st–99th percentiles; disable it for full-range scaling.
        Lock display range keeps the base limits fixed across frames. Reset display restores
        neutral sliders. Loading or normalizing a stack refreshes the base limits.</p>
        <h2>8. Saving processed data</h2>
        <p><b>Save Processed Stack (HDF5)</b> is the preferred HDF5 export after operations
        such as drift correction or normalization because it preserves native numeric precision and floating-point data
        and NaN values. <b>Save Current TIFF</b> saves the currently displayed image, while
        <b>Sum Stack → TIFF</b> sums all frames of the current processed stack.</p>

        <h2>Suggested drift starting points for energy-dependent XPEEM</h2>
        <p><b>Phase correlation:</b> Rolling reference + ROI + Sobel edges + rolling window 5
        + subpixel 20 is a useful starting configuration when spectral contrast changes significantly.</p>
        <p><b>Igor/SPELEEM FFT:</b> ROI + Intensity or Find edges + 4× interpolation is a useful
        starting point. Use the same reference slice when comparing the two algorithms, and inspect
        both the corrected images and X/Y shift curves before accepting either result.</p>
        """)

        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        buttons.clicked.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.exec()

    def _reset_loaded_state(self):
        if getattr(self, "line_profile_dialog", None) is not None:
            self.line_profile_dialog.close()
        self.view_rotation_deg = 0.0
        self.rotation_spin.blockSignals(True)
        self.rotation_spin.setValue(0.0)
        self.rotation_spin.blockSignals(False)
        self._display_range = None
        self.drift_algorithm = None
        self.drift_details = {}
        self.i0_spectrum = None
        self.i0_vertices = None
        self.i0_normalization_mode = None
        self.last_normalized_image = None
        self.xmcd_image = None
        self.aligned_cl_cr_stack = None
        self.cl_cr_shift = None
        self.processing_history = []
        self.spectrum_export_fields = {}
        self.current_spectrum_record = None
        self._cancel_roi_move(silent=True)
        self.roi_button.setChecked(False)
        # Existing plot artists may remain when Add Plot is checked; their
        # associated spectrum records retain the provenance of the old source.
        self._clear_polygon_roi()
        self._clear_saved_roi_overlays()

    def load_tiff(self):
        """Load a single TIFF image or a multi-page TIFF stack."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load TIFF Image / Stack", self.last_directory,
            "TIFF Images (*.tif *.tiff);;All Files (*)"
        )
        if not file_path:
            return

        try:
            img = Image.open(file_path)
            frames = []
            frame_index = 0
            while True:
                try:
                    img.seek(frame_index)
                    frames.append(np.asarray(img, dtype=np.float32).copy())
                    frame_index += 1
                except EOFError:
                    break

            if not frames:
                raise ValueError("No readable image frames were found in the TIFF.")

            shape0 = frames[0].shape
            if len(shape0) != 2:
                raise ValueError(
                    "Only grayscale 2-D TIFF images/stacks are supported. "
                    f"Found frame shape {shape0}."
                )
            if any(frame.shape != shape0 for frame in frames):
                raise ValueError("All TIFF frames must have the same dimensions.")

            # Keep the internal representation consistently (frames, y, x).
            self.data = np.stack(frames, axis=0).astype(np.float32, copy=False)
            self.energy = np.arange(self.data.shape[0], dtype=float)
            self.axis_is_energy = False
            self.slice_type = "energy"
            self.current_file = file_path
            self.filename = file_path
            self.original_data = self.data.copy()
            self._reset_loaded_state()
            self.last_directory = os.path.dirname(file_path)
            self.settings.setValue("last_directory", self.last_directory)

            # Reset state inherited from a previously loaded dataset.
            self.drift_shifts = None
            self.drift_reference_idx = None
            self.pre_drift_data = None
            self.current_spectrum = None
            if self.roi_selector:
                try:
                    self.roi_selector.set_active(False)
                    self.roi_selector.disconnect_events()
                except Exception:
                    pass
                self.roi_selector = None
            self.roi_button.setChecked(False)

            n = self.data.shape[0]
            self.energy_slider.blockSignals(True)
            try:
                self.energy_slider.setRange(0, n - 1)
                self.energy_slider.setValue(0)
            finally:
                self.energy_slider.blockSignals(False)
            self.save_tiff_button.setEnabled(True)
            self.sum_stack_button.setEnabled(True)
            self.save_axis_button.setEnabled(True)
            self.save_processed_button.setEnabled(True)
            self.drift_button.setEnabled(n > 1)

            self._set_axis_context({
                "axis_path": "TIFF frame index", "source_axis_path": "TIFF frame index",
                "source_image_path": "TIFF image frames", "suggested_type": "frame",
                "is_generated_frame": True,
            }, "frame", True)
            self._reset_spectrum_axis_view()
            self.metadata_label.setText(
                f"Loaded TIFF: {os.path.basename(file_path)}\n"
                f"Shape: {self.data.shape}\n"
                f"{'Single image' if n == 1 else f'{n} frames'}"
            )
            self.update_image()

        except Exception as exc:
            QMessageBox.critical(
                self, "TIFF load error",
                f"Could not load the TIFF image/stack:\n{exc}"
            )

    def _reset_spectrum_axis_view(self):
        """On a new file, force raw coordinates and require a new explicit hν."""
        self.spectrum_axis_combo.blockSignals(True)
        self.spectrum_axis_combo.setCurrentIndex(0)
        self.spectrum_axis_combo.blockSignals(False)
        self.spectrum_hv_edit.blockSignals(True)
        self.spectrum_hv_edit.clear()
        self.spectrum_hv_edit.blockSignals(False)
        self.spectrum_hv_eV = None
        self._update_spectrum_axis_controls()
        self._apply_spectrum_axis_display()

    def _update_spectrum_axis_controls(self):
        """Only permit conversion when the active scan is verified as STV."""
        allowed = bool(self.data is not None and
                       self.axis_verified and self.axis_type == "stv")
        self.spectrum_axis_combo.setEnabled(allowed)
        self.spectrum_hv_edit.setEnabled(allowed)
        if not allowed and self.spectrum_axis_combo.currentData() != "original":
            self.spectrum_axis_combo.blockSignals(True)
            self.spectrum_axis_combo.setCurrentIndex(0)
            self.spectrum_axis_combo.blockSignals(False)
            self._apply_spectrum_axis_display()

    def _spectrum_axis_control_changed(self, *_):
        """Change only the plotted x coordinates, never the acquired scan axis."""
        if self.spectrum_axis_combo.currentData() == "nominal_be":
            if not (self.axis_type == "stv" and self.axis_verified):
                QMessageBox.warning(
                    self, "STV axis required",
                    "Identify the scanned axis as start voltage (V) first. "
                    "Nominal binding energy is not available for other scan types."
                )
                self._return_to_original_spectrum_axis()
                return
            if any(r["axis_type"] != "stv" or not r["axis_verified"]
                   for r in self._visible_spectrum_records()):
                QMessageBox.warning(
                    self, "Incompatible plotted traces",
                    "The plot contains traces with a different or unverified scan axis. "
                    "Clear the other traces before selecting nominal BE."
                )
                self._return_to_original_spectrum_axis()
                return
            hv = self._parse_spectrum_hv()
            if hv is None:
                self._return_to_original_spectrum_axis()
                self.spectrum_hv_edit.setFocus()
                QMessageBox.information(
                    self, "Photon energy required",
                    "Enter a positive photon energy (for example 200 eV), "
                    "then select nominal BE again."
                )
                return
            self.spectrum_hv_eV = hv
        self._apply_spectrum_axis_display()

    def _return_to_original_spectrum_axis(self):
        self.spectrum_axis_combo.blockSignals(True)
        self.spectrum_axis_combo.setCurrentIndex(0)
        self.spectrum_axis_combo.blockSignals(False)
        self._apply_spectrum_axis_display()

    def _parse_spectrum_hv(self):
        text = self.spectrum_hv_edit.text().strip().replace(",", ".")
        if not text:
            return None
        try:
            hv = float(text)
            return hv if np.isfinite(hv) and hv > 0 else None
        except ValueError:
            return None

    def _spectrum_photon_energy_edited(self):
        hv = self._parse_spectrum_hv()
        if self.spectrum_axis_combo.currentData() == "nominal_be":
            if hv is None:
                QMessageBox.warning(
                    self, "Invalid photon energy",
                    "Photon energy must be a positive finite number. "
                    "The previous value is retained."
                )
                self.spectrum_hv_edit.blockSignals(True)
                self.spectrum_hv_edit.setText(
                    "" if self.spectrum_hv_eV is None else format(self.spectrum_hv_eV, ".12g"))
                self.spectrum_hv_edit.blockSignals(False)
                return
            self.spectrum_hv_eV = hv
            self._apply_spectrum_axis_display()

    def _apply_spectrum_axis_display(self, *_):
        """Update axes and display-only normalization from preserved raw traces."""
        self._clear_cursor_artists()
        title = self.ax_spectrum.get_title()
        is_scan_spectrum = (title.startswith("Spectrum from ROI") or
                            title.startswith("I₀ Spectrum") or
                            title.startswith("Mean Spectrum"))
        if not is_scan_spectrum:
            return  # Drift plots, XMCD histograms etc. must not be relabeled.
        records = self._visible_spectrum_records()
        derived = self.spectrum_axis_combo.currentData() == "nominal_be"
        if derived and (self.spectrum_hv_eV is None or any(
                r["axis_type"] != "stv" or not r["axis_verified"] for r in records)):
            self._return_to_original_spectrum_axis()
            return
        for record in records:
            raw = np.asarray(record.get("x_raw", record["x"]), dtype=np.float64)
            if derived:
                shown = nominal_binding_energy_from_stv(raw, self.spectrum_hv_eV)
                record["display_axis_type"] = "nominal_binding_energy"
                record["display_axis_units"] = "eV"
                record["display_hv_eV"] = self.spectrum_hv_eV
                record["display_formula"] = "Nominal_BE_eV = hv_eV - STV_V (uncalibrated)"
            else:
                shown = raw.copy()
                record["display_axis_type"] = record["axis_type"]
                record["display_axis_units"] = record["axis_units"]
                record["display_hv_eV"] = None
                record["display_formula"] = None
            record["x"] = shown.copy()
            record["line"].set_xdata(shown)
            if self.normalize_spectrum_checkbox.isChecked():
                display_y, extrema = minmax_normalized_spectrum(record["y"])
            else:
                display_y, extrema = np.asarray(record["y"], dtype=np.float64).copy(), None
            record["display_intensity_normalized"] = extrema is not None
            record["display_normalization_min"] = extrema[0] if extrema is not None else None
            record["display_normalization_max"] = extrema[1] if extrema is not None else None
            record["line"].set_ydata(display_y)
        self.ax_spectrum.set_ylabel(
            "Min–max normalized intensity (0–1)"
            if self.normalize_spectrum_checkbox.isChecked() else "Intensity"
        )
        self.ax_spectrum.set_xlabel(
            "Nominal binding energy (eV) — hν − STV (uncalibrated)"
            if derived else self._axis_label()
        )
        if records:
            self.ax_spectrum.relim()
            self.ax_spectrum.autoscale(enable=True, axis="y")
            self.ax_spectrum.autoscale_view()
            if self.normalize_spectrum_checkbox.isChecked():
                # Do not let Matplotlib's default 5% padding extend past 0–1.
                self.ax_spectrum.set_ylim(0.0, 1.0)
        # Conventional XPS BE plots run from larger BE (left) to smaller (right).
        if bool(self.ax_spectrum.xaxis_inverted()) != bool(derived):
            self.ax_spectrum.invert_xaxis()
        self.spectrum_canvas.draw_idle()

    def _axis_label(self):
        if not self.axis_verified:
            return "Scan coordinate (unverified)"
        return AXIS_LABELS.get(self.axis_type, "Scan coordinate (unverified)")

    def _axis_status(self):
        if self.axis_type == "frame" and self.axis_verified:
            return "Scan axis: Frame number"
        state = "verified" if self.axis_verified else "UNVERIFIED"
        return (f"Scan axis: {self._axis_label()} [{state}] | "
                f"Original source: {self.axis_hdf5_path}")

    def _set_axis_context(self, axis_info, axis_type, verified):
        self.axis_metadata = dict(axis_info)
        self.axis_type = axis_type if axis_type in AXIS_LABELS and verified else "unknown"
        self.axis_verified = bool(verified and self.axis_type != "unknown")
        self.axis_units = AXIS_UNITS[self.axis_type] if self.axis_verified else ""
        self.axis_hdf5_path = axis_info.get("source_axis_path", "")
        self.image_hdf5_path = axis_info.get("source_image_path", "")
        self.axis_values_original = None if self.energy is None else np.asarray(self.energy).copy()
        self.axis_is_energy = self.axis_verified and self.axis_type in (
            "photon_energy", "kinetic_energy")
        self.axis_status_label.setText(self._axis_status())
        self.axis_button.setEnabled(self.data is not None)

    def _ask_scan_axis(self, axis_info, values, initial_type=None, edit=False):
        """Return (axis_type, verified), or None if the user cancels."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Identify Scan Axis" if not edit else "Edit Scan Axis")
        layout = QVBoxLayout(dialog)
        note = QLabel(
            "Identify the actual scan coordinate. Values are preserved exactly: "
            "no STV-to-binding-energy conversion or shift is applied."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        for title, value in (
            ("Axis dataset", axis_info.get("axis_path", "unknown")),
            ("Original source axis", axis_info.get("source_axis_path", "unknown")),
            ("HDF5 alias", axis_info.get("alias", "") or "not present"),
            ("HDF5 long name", axis_info.get("long_name", "") or "not present"),
            ("HDF5 units", axis_info.get("original_units", "") or "not present"),
        ):
            value_label = QLabel(str(value))
            value_label.setWordWrap(True)
            value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            form.addRow(title + ":", value_label)
        if values is not None and len(values):
            form.addRow("Axis range:", QLabel(
                f"{np.asarray(values)[0]:.6g} to {np.asarray(values)[-1]:.6g} "
                f"({len(values)} frames)"))
        combo = QComboBox(dialog)
        for key, name in AXIS_KINDS:
            combo.addItem(name, key)
        proposed = initial_type if initial_type in AXIS_LABELS else axis_info.get(
            "suggested_type", "unknown")
        index = combo.findData(proposed)
        combo.setCurrentIndex(max(0, index))
        form.addRow("Physical axis:", combo)
        layout.addLayout(form)
        caution = QLabel(
            "Suggested choice is based on metadata only. It is not confirmed "
            "until you select 'Confirm axis'. Choose 'Keep unverified' "
            "if you cannot establish the meaning."
        )
        caution.setWordWrap(True)
        layout.addWidget(caution)
        buttons = QDialogButtonBox(dialog)
        confirm_button = buttons.addButton("Confirm axis", QDialogButtonBox.AcceptRole)
        unknown_button = buttons.addButton("Keep unverified", QDialogButtonBox.ActionRole)
        cancel_button = buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        layout.addWidget(buttons)
        dialog.choice = None

        def choose(button):
            if button is confirm_button:
                chosen = combo.currentData()
                if chosen == "unknown":
                    QMessageBox.information(dialog, "Axis not specified",
                                            "Choose a physical axis or click Keep unverified.")
                    return
                dialog.choice = chosen, True
                dialog.accept()
            elif button is unknown_button:
                dialog.choice = "unknown", False
                dialog.accept()
            elif button is cancel_button:
                dialog.reject()
        buttons.clicked.connect(choose)
        return dialog.choice if dialog.exec() == QDialog.Accepted else None

    def edit_scan_axis(self):
        """Allow correction of the operator's interpretation without editing data."""
        if self.data is None or self.energy is None:
            return
        context = self.axis_metadata or {"axis_path": self.axis_hdf5_path,
                                         "source_axis_path": self.axis_hdf5_path}
        choice = self._ask_scan_axis(context, self.energy, self.axis_type, edit=True)
        if choice is None:
            return
        self._set_axis_context(context, *choice)
        # Operator changed the interpretation of the current dataset, not its values.
        for record in getattr(self, "spectrum_records", []):
            if (record["source_file_fullpath"] == (getattr(self, "filename", "") or "")
                    and record["source_image_dataset"] == self.image_hdf5_path):
                record["axis_type"] = self.axis_type
                record["axis_units"] = self.axis_units
                record["axis_verified"] = self.axis_verified
                record["axis_path"] = self.axis_metadata.get("axis_path", "unknown")
                record["axis_source_path"] = self.axis_hdf5_path
        self._update_spectrum_axis_controls()
        self._refresh_axis_labels()
        self.metadata_label.setText(self._axis_status())

    def _refresh_axis_labels(self):
        """Relabel existing traces in place without recalculating the spectra."""
        if self.data is None:
            return
        title = self.ax_spectrum.get_title()
        is_scan_spectrum = (title.startswith("Spectrum from ROI") or
                            title.startswith("I₀ Spectrum") or
                            title.startswith("Mean Spectrum"))
        if self.ax_spectrum.lines and is_scan_spectrum:
            self._apply_spectrum_axis_display()
        self.spectrum_canvas.draw_idle()
        if self.slice_type == "energy":
            self.update_image()
        else:
            self.canvas.draw_idle()

    def load_file(self):
        """Load images and require an explicit interpretation of scan coordinates."""
        start_dir = self.last_directory if hasattr(self, "last_directory") else "."
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open HDF5 File", start_dir, "HDF5 Files (*.h5 *.hdf5 *.nxs)"
        )
        if not file_path:
            return

        try:
            with h5py.File(file_path, "r") as f:
                data, values, dataset_path, axis_path, _legacy_energy = self._discover_hdf5_stack(f)
                data = np.asarray(data)
                values = np.asarray(values).reshape(-1)
                if data.ndim != 3:
                    raise ValueError(f"Expected a 3D stack (frames, y, x), found {data.shape}.")
                if values.size != data.shape[0]:
                    raise ValueError(
                        f"Scan axis has {values.size} points but stack has {data.shape[0]} frames.")
                axis_info = inspect_scan_axis_metadata(f, axis_path, dataset_path)
                axis_path = axis_info["axis_path"]
                dataset_path = axis_info["image_path"]

            # A saved *verified* axis can be restored without asking again.
            if axis_info["saved_verified"]:
                choice = (axis_info["saved_type"], True)
            elif axis_info["is_generated_frame"]:
                # No coordinate dataset: use the ordinal frame number only.
                choice = ("frame", True)
            else:
                choice = self._ask_scan_axis(axis_info, values)
                if choice is None:
                    return  # Do not replace the previous stack when cancelled.

            self.data = data
            self.energy = values  # Legacy numeric name, physical meaning is axis_type.
            self.filename = file_path
            self.file_label.setText(f"File: {os.path.basename(file_path)}")
            self.last_directory = os.path.dirname(file_path)
            self.settings.setValue("last_directory", self.last_directory)
            self._reset_loaded_state()
            self._set_axis_context(axis_info, *choice)
            self._reset_spectrum_axis_view()
            self.original_data = self.data.copy()
            self.pre_drift_data = None
            self.drift_shifts = None
            self.drift_reference_idx = None
            self.current_spectrum = None
            self.drift_button.setEnabled(self.data.shape[0] > 1)
            for button in (self.save_axis_button, self.save_tiff_button,
                           self.sum_stack_button, self.save_processed_button):
                button.setEnabled(True)

            info_range = (f"{self.energy[0]:.6g}–{self.energy[-1]:.6g} "
                          f"{self.axis_units}".rstrip())
            self.metadata_label.setText(
                f"File loaded: {file_path}\n"
                f"Image dataset: {dataset_path}\n"
                f"Scan-axis dataset: {axis_path}\n"
                f"Original source axis: {self.axis_hdf5_path}\n"
                f"{self._axis_status()}\n"
                f"Shape: {self.data.shape}; scan range: {info_range}"
            )

        except Exception as exc:
            QMessageBox.critical(self, "HDF5 loading error", str(exc))
            return

        self.energy_slider.blockSignals(True)
        try:
            self.energy_slider.setRange(0, self.data.shape[0] - 1)
            self.energy_slider.setValue(self.data.shape[0] // 2)
        finally:
            self.energy_slider.blockSignals(False)
        if not self.add_plot_checkbox.isChecked():
            self.ax_spectrum.clear()
            self.spectrum_canvas.draw()
        self.update_image()

    def _registration_image(self, image, preprocessing="Intensity"):
        """Prepare intensity/edge/high-pass representations for phase correlation."""
        arr = np.asarray(image, dtype=np.float32)
        finite = np.isfinite(arr)
        if not np.any(finite):
            raise ValueError("Registration image contains no finite pixels.")
        fill = float(np.nanmedian(arr))
        arr = np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)

        if preprocessing == "Sobel edges":
            gx = ndi_sobel(arr, axis=1, mode="reflect")
            gy = ndi_sobel(arr, axis=0, mode="reflect")
            arr = np.hypot(gx, gy)
        elif preprocessing == "High-pass":
            arr = arr - gaussian_filter(arr, sigma=3.0, mode="reflect")
        elif preprocessing == "Gradient X":
            arr = ndi_sobel(arr, axis=1, mode="reflect")
        elif preprocessing == "Gradient Y":
            arr = ndi_sobel(arr, axis=0, mode="reflect")

        arr -= np.mean(arr)
        std = float(np.std(arr))
        if std > 0:
            arr /= std
        return arr

    def _igor_registration_image(self, image, preprocessing="Intensity"):
        """Prepare an image for the legacy Igor/SPELEEM FFT-correlation workflow."""
        arr = np.asarray(image, dtype=np.float32)
        finite = np.isfinite(arr)
        if not np.any(finite):
            raise ValueError("Registration image contains no finite pixels.")
        fill = float(np.nanmedian(arr))
        arr = np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)

        # The original Igor routine offered no filter, edge finding and sharpening.
        if preprocessing in ("Find edges", "Sobel edges"):
            gx = ndi_sobel(arr, axis=1, mode="reflect")
            gy = ndi_sobel(arr, axis=0, mode="reflect")
            arr = np.hypot(gx, gy)
        elif preprocessing == "Sharpen":
            blurred = gaussian_filter(arr, sigma=1.0, mode="reflect")
            arr = arr + (arr - blurred)

        arr -= float(np.mean(arr))

        # Legacy 2-D sine window: suppress ROI boundary discontinuities before FFT.
        ny, nx = arr.shape
        wy = np.sin(np.pi * (np.arange(ny, dtype=np.float32) + 0.5) / ny)
        wx = np.sin(np.pi * (np.arange(nx, dtype=np.float32) + 0.5) / nx)
        return arr * wy[:, None] * wx[None, :]

    def _igor_fft_shift(self, reference, moving, interpolation=4, preprocessing="Intensity"):
        """Return (dy, dx) using windowed FFT cross-correlation at interpolated sampling."""
        factor = int(interpolation)
        ref = self._igor_registration_image(reference, preprocessing)
        mov = self._igor_registration_image(moving, preprocessing)

        if factor > 1:
            ref = ndi_zoom(ref, factor, order=1, mode="nearest", prefilter=False)
            mov = ndi_zoom(mov, factor, order=1, mode="nearest", prefilter=False)

        # IFFT(conj(FFT(reference))*FFT(moving)); the peak gives moving relative
        # to reference, so the applied correction has the opposite sign.
        corr = np.fft.ifft2(np.conj(np.fft.fft2(ref)) * np.fft.fft2(mov)).real
        peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
        dy, dx = float(peak[0]), float(peak[1])
        ny, nx = corr.shape
        if dy > ny / 2:
            dy -= ny
        if dx > nx / 2:
            dx -= nx
        return np.array([-dy / factor, -dx / factor], dtype=np.float64)

    def calculate_and_apply_igor_drift(self, reference_idx=None, roi=None,
                                       interpolation=4, preprocessing="Intensity",
                                       max_iterations=8, second_pass=True):
        """Legacy Igor/SPELEEM-style progressive-reference FFT drift correction."""
        if self.data is None:
            return

        stack = np.asarray(self.data, dtype=np.float32)
        n_images = stack.shape[0]
        if reference_idx is None:
            reference_idx = n_images // 2
        reference_idx = int(np.clip(reference_idx, 0, n_images - 1))
        interpolation = int(interpolation)
        max_iterations = int(max(1, max_iterations))

        def crop(frame):
            if roi is None:
                return frame
            x1, x2, y1, y2 = roi
            return frame[y1:y2, x1:x2]

        try:
            # Work on a temporary aligned stack. Total shifts always refer to the
            # original input stack, not to an already shifted temporary frame.
            aligned = stack.copy()
            total_shifts = np.zeros((n_images, 2), dtype=np.float64)

            passes = 2 if second_pass else 1
            for _pass in range(passes):
                # Re-anchor the selected reference for each pass.
                aligned[reference_idx] = ndi_shift(
                    stack[reference_idx], shift=total_shifts[reference_idx],
                    order=1, mode="constant", cval=np.nan, prefilter=False
                )

                # Forward: progressive mean reference.
                progressive = aligned[reference_idx].copy()
                count = 1
                for i in range(reference_idx + 1, n_images):
                    moving = aligned[i].copy()
                    incremental = np.zeros(2, dtype=np.float64)
                    for _ in range(max_iterations):
                        delta = self._igor_fft_shift(
                            crop(progressive), crop(moving),
                            interpolation=interpolation,
                            preprocessing=preprocessing
                        )
                        incremental += delta
                        if np.linalg.norm(delta) < (0.5 / interpolation):
                            break
                        moving = ndi_shift(
                            moving, shift=delta, order=1,
                            mode="constant", cval=np.nan, prefilter=False
                        )
                    total_shifts[i] += incremental
                    aligned[i] = ndi_shift(
                        stack[i], shift=total_shifts[i], order=1,
                        mode="constant", cval=np.nan, prefilter=False
                    )
                    valid_old = np.isfinite(progressive)
                    valid_new = np.isfinite(aligned[i])
                    numerator = np.nan_to_num(progressive) * count + np.nan_to_num(aligned[i])
                    denominator = valid_old.astype(np.float32) * count + valid_new.astype(np.float32)
                    progressive = np.divide(
                        numerator, denominator,
                        out=np.full_like(progressive, np.nan),
                        where=denominator > 0
                    )
                    count += 1

                # Backward: independent progressive mean starting at same reference.
                progressive = aligned[reference_idx].copy()
                count = 1
                for i in range(reference_idx - 1, -1, -1):
                    moving = aligned[i].copy()
                    incremental = np.zeros(2, dtype=np.float64)
                    for _ in range(max_iterations):
                        delta = self._igor_fft_shift(
                            crop(progressive), crop(moving),
                            interpolation=interpolation,
                            preprocessing=preprocessing
                        )
                        incremental += delta
                        if np.linalg.norm(delta) < (0.5 / interpolation):
                            break
                        moving = ndi_shift(
                            moving, shift=delta, order=1,
                            mode="constant", cval=np.nan, prefilter=False
                        )
                    total_shifts[i] += incremental
                    aligned[i] = ndi_shift(
                        stack[i], shift=total_shifts[i], order=1,
                        mode="constant", cval=np.nan, prefilter=False
                    )
                    valid_old = np.isfinite(progressive)
                    valid_new = np.isfinite(aligned[i])
                    numerator = np.nan_to_num(progressive) * count + np.nan_to_num(aligned[i])
                    denominator = valid_old.astype(np.float32) * count + valid_new.astype(np.float32)
                    progressive = np.divide(
                        numerator, denominator,
                        out=np.full_like(progressive, np.nan),
                        where=denominator > 0
                    )
                    count += 1

        except Exception as exc:
            QMessageBox.critical(
                self, "Igor/SPELEEM drift correction failed",
                f"Could not calculate image shifts:\n{exc}"
            )
            return

        self.pre_drift_data = self.data.copy()
        corrected = np.empty_like(stack)
        for i, shift_yx in enumerate(total_shifts):
            corrected[i] = ndi_shift(
                stack[i], shift=shift_yx, order=1,
                mode="constant", cval=np.nan, prefilter=False
            )

        self.data = corrected
        self.drift_shifts = total_shifts
        self.drift_reference_idx = reference_idx
        self.drift_algorithm = "Igor/SPELEEM FFT correlation"
        self.processing_history.append("drift correction: Igor/SPELEEM FFT correlation")
        self.drift_details = {
            "interpolation": interpolation,
            "preprocessing": preprocessing,
            "max_iterations": max_iterations,
            "second_pass": bool(second_pass),
        }
        self.update_image()
        self.show_drift_plot()

        magnitudes = np.sqrt(np.sum(total_shifts ** 2, axis=1))
        max_shift = float(np.nanmax(magnitudes))
        roi_text = "full image" if roi is None else f"ROI x={roi[0]}:{roi[1]}, y={roi[2]}:{roi[3]}"
        self.metadata_label.setText(
            "Drift correction applied.\n"
            f"Algorithm: Igor/SPELEEM FFT correlation; signal: {preprocessing}; area: {roi_text}\n"
            f"Reference slice: {reference_idx}; interpolation: {interpolation}×; "
            f"maximum shift: {max_shift:.3f} pixels"
        )

        reply = QMessageBox.question(
            self, "Drift correction",
            "Igor/SPELEEM-style drift correction has been applied and the shift curves are shown.\n\n"
            "Keep this correction?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if reply == QMessageBox.No:
            self.reset_drift_correction()

    def open_drift_dialog(self):
        if self.data is None:
            QMessageBox.warning(self, "No data loaded", "Please load an HDF5 stack first.")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("XPEEM Drift Correction")
        form = QFormLayout(dialog)

        algorithm_box = QComboBox()
        algorithm_box.addItems([
            "Phase cross-correlation (current)",
            "Igor/SPELEEM FFT correlation (legacy)"
        ])
        form.addRow("Alignment algorithm:", algorithm_box)

        method_box = QComboBox()
        method_box.addItems(["Sequential", "Fixed reference", "Rolling reference"])
        form.addRow("Registration method:", method_box)

        area_box = QComboBox()
        area_box.addItems(["Full image", "Select ROI on current image"])
        form.addRow("Registration area:", area_box)

        # Keep Sobel and all existing preprocessing choices.
        prep_box = QComboBox()
        prep_box.addItems(["Intensity", "Sobel edges", "High-pass", "Gradient X", "Gradient Y"])
        form.addRow("Registration signal:", prep_box)

        ref_spin = QSpinBox()
        ref_spin.setRange(0, self.data.shape[0] - 1)
        ref_spin.setValue(self.energy_slider.value())
        form.addRow("Reference slice:", ref_spin)

        rolling_spin = QSpinBox()
        rolling_spin.setRange(2, min(25, max(2, self.data.shape[0])))
        rolling_spin.setValue(min(5, self.data.shape[0]))
        rolling_spin.setEnabled(False)
        form.addRow("Rolling window:", rolling_spin)

        accuracy_spin = QSpinBox()
        accuracy_spin.setRange(1, 100)
        accuracy_spin.setValue(20)
        form.addRow("Subpixel upsample:", accuracy_spin)

        igor_interp_box = QComboBox()
        igor_interp_box.addItems(["1×", "2×", "4×", "6×", "8×"])
        igor_interp_box.setCurrentText("4×")
        form.addRow("Igor interpolation:", igor_interp_box)

        igor_prep_box = QComboBox()
        igor_prep_box.addItems(["Intensity", "Find edges", "Sharpen"])
        form.addRow("Igor signal:", igor_prep_box)

        def update_rolling_control():
            rolling_spin.setEnabled(method_box.currentText() == "Rolling reference")

        def update_algorithm_controls():
            is_igor = algorithm_box.currentText().startswith("Igor/")
            method_box.setEnabled(not is_igor)
            rolling_spin.setEnabled((not is_igor) and method_box.currentText() == "Rolling reference")
            accuracy_spin.setEnabled(not is_igor)
            prep_box.setEnabled(not is_igor)
            igor_interp_box.setEnabled(is_igor)
            igor_prep_box.setEnabled(is_igor)

        method_box.currentTextChanged.connect(update_rolling_control)
        method_box.currentTextChanged.connect(update_algorithm_controls)
        algorithm_box.currentTextChanged.connect(update_algorithm_controls)
        update_algorithm_controls()

        info = QLabel(
            "Sobel edges is useful when XPEEM intensity/contrast changes with energy.\n"
            "ROI registration restricts alignment to a stable feature.\n"
            "Sequential compares neighbours; Fixed reference uses one frame;\n"
            "Rolling reference uses the median of nearby already-aligned frames.\n"
            "Igor/SPELEEM FFT uses a progressive averaged reference, sine window,\n"
            "interpolation-based subpixel correlation, iterative refinement and a second pass."
        )
        form.addRow(info)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        if dialog.exec() != QDialog.Accepted:
            return

        method_map = {
            "Sequential": "sequential",
            "Fixed reference": "reference",
            "Rolling reference": "rolling",
        }
        use_igor = algorithm_box.currentText().startswith("Igor/")
        if use_igor:
            kwargs = dict(
                reference_idx=ref_spin.value(),
                interpolation=int(igor_interp_box.currentText().replace("×", "")),
                preprocessing=igor_prep_box.currentText(),
                max_iterations=8,
                second_pass=True,
            )
        else:
            kwargs = dict(
                method=method_map[method_box.currentText()],
                reference_idx=ref_spin.value(),
                upsample_factor=accuracy_spin.value(),
                preprocessing=prep_box.currentText(),
                rolling_window=rolling_spin.value(),
            )

        def run_alignment(roi):
            if use_igor:
                self.calculate_and_apply_igor_drift(roi=roi, **kwargs)
            else:
                self.calculate_and_apply_drift(roi=roi, **kwargs)

        if area_box.currentText() == "Full image":
            run_alignment(roi=None)
        else:
            if abs(self.view_rotation_deg) > 1e-8:
                QMessageBox.information(
                    self, "Drift registration ROI and rotated view",
                    "The drift-registration rectangle is defined in original pixel "
                    "coordinates. Reset the view rotation to 0° before selecting "
                    "a rectangular drift ROI. Full-image drift correction remains available.")
                return
            # RectangleSelector and the Matplotlib toolbar both consume mouse
            # drags. Turn off Pan/Zoom before activating the drift ROI selector.
            if hasattr(self, "nav_toolbar"):
                mode = str(getattr(self.nav_toolbar, "mode", "")).lower()
                if "zoom" in mode:
                    self.nav_toolbar.zoom()
                elif "pan" in mode:
                    self.nav_toolbar.pan()

            self.metadata_label.setText(
                "DRIFT ROI MODE: drag a rectangle with the LEFT mouse button "
                "on the image. Pan/Zoom has been switched off temporarily."
            )

            if self.roi_selector:
                try:
                    self.roi_selector.set_active(False)
                    self.roi_selector.disconnect_events()
                except Exception:
                    pass
                self.roi_selector = None

            def onselect(eclick, erelease):
                if (eclick.xdata is None or eclick.ydata is None or
                        erelease.xdata is None or erelease.ydata is None):
                    return

                x1, x2 = sorted([int(round(eclick.xdata)), int(round(erelease.xdata))])
                y1, y2 = sorted([int(round(eclick.ydata)), int(round(erelease.ydata))])
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(self.data.shape[2], x2)
                y2 = min(self.data.shape[1], y2)

                if x2 - x1 < 8 or y2 - y1 < 8:
                    QMessageBox.warning(
                        self, "ROI too small",
                        "Choose a larger ROI for reliable registration."
                    )
                    return

                roi = (x1, x2, y1, y2)

                if self.roi_selector:
                    try:
                        self.roi_selector.set_active(False)
                        self.roi_selector.disconnect_events()
                    except Exception:
                        pass
                    self.roi_selector = None

                self.metadata_label.setText(
                    f"Drift ROI selected: x={x1}:{x2}, y={y1}:{y2}. "
                    "Calculating alignment..."
                )
                run_alignment(roi=roi)

            self.roi_selector = RectangleSelector(
                self.ax_image,
                onselect,
                useblit=False,
                button=[1],
                minspanx=8,
                minspany=8,
                spancoords="pixels",
                interactive=False,
                props=dict(facecolor="none", edgecolor="red", linewidth=2.0),
            )
            self.roi_selector.set_active(True)
            self.canvas.draw_idle()

    def calculate_and_apply_drift(self, method="sequential", reference_idx=None,
                                  upsample_factor=20, roi=None,
                                  preprocessing="Intensity", rolling_window=5):
        """Translation-only subpixel drift correction.

        Methods:
          sequential : register each frame to its neighbour and accumulate shifts.
          reference  : register every frame directly to one fixed reference.
          rolling    : register each new frame to the median of nearby frames that
                       have already been aligned into the reference coordinate system.

        ROI selection and Intensity/Sobel/High-pass/Gradient preprocessing are
        available for all three methods.  Preprocessing is used only to estimate
        shifts; the calculated translations are applied to the original images.
        """
        if self.data is None:
            return

        stack = np.asarray(self.data, dtype=np.float32)
        n_images = stack.shape[0]
        if reference_idx is None:
            reference_idx = n_images // 2
        reference_idx = int(np.clip(reference_idx, 0, n_images - 1))
        rolling_window = int(max(2, rolling_window))
        shifts = np.zeros((n_images, 2), dtype=np.float64)

        def crop(frame):
            if roi is None:
                return frame
            x1, x2, y1, y2 = roi
            return frame[y1:y2, x1:x2]

        def reg(frame):
            return self._registration_image(
                crop(frame), preprocessing=preprocessing
            )

        try:
            if method == "reference":
                ref = reg(stack[reference_idx])
                for i in range(n_images):
                    if i == reference_idx:
                        continue
                    shifts[i] = phase_cross_correlation(
                        ref, reg(stack[i]), upsample_factor=upsample_factor
                    )[0]

            elif method == "rolling":
                # Keep a temporary stack aligned to the coordinate system of
                # the selected reference.  The rolling reference is a median,
                # which reduces the influence of noise and one anomalous frame.
                aligned = np.full_like(stack, np.nan, dtype=np.float32)
                aligned[reference_idx] = stack[reference_idx]

                # Forward from the selected reference.
                for i in range(reference_idx + 1, n_images):
                    j0 = max(reference_idx, i - rolling_window)
                    previous = aligned[j0:i]
                    rolling_ref = np.nanmedian(previous, axis=0)

                    shift = phase_cross_correlation(
                        reg(rolling_ref),
                        reg(stack[i]),
                        upsample_factor=upsample_factor,
                    )[0]
                    shifts[i] = shift
                    aligned[i] = ndi_shift(
                        stack[i], shift=shift, order=1,
                        mode="constant", cval=np.nan, prefilter=False
                    )

                # Backward from the selected reference.
                for i in range(reference_idx - 1, -1, -1):
                    j1 = min(reference_idx + 1, i + rolling_window + 1)
                    following = aligned[i + 1:j1]
                    rolling_ref = np.nanmedian(following, axis=0)

                    shift = phase_cross_correlation(
                        reg(rolling_ref),
                        reg(stack[i]),
                        upsample_factor=upsample_factor,
                    )[0]
                    shifts[i] = shift
                    aligned[i] = ndi_shift(
                        stack[i], shift=shift, order=1,
                        mode="constant", cval=np.nan, prefilter=False
                    )

            else:  # sequential
                for i in range(reference_idx + 1, n_images):
                    inc = phase_cross_correlation(
                        reg(stack[i - 1]), reg(stack[i]),
                        upsample_factor=upsample_factor
                    )[0]
                    shifts[i] = shifts[i - 1] + inc

                for i in range(reference_idx - 1, -1, -1):
                    inc = phase_cross_correlation(
                        reg(stack[i + 1]), reg(stack[i]),
                        upsample_factor=upsample_factor
                    )[0]
                    shifts[i] = shifts[i + 1] + inc

        except Exception as exc:
            QMessageBox.critical(
                self, "Drift correction failed",
                f"Could not calculate image shifts:\n{exc}"
            )
            return

        self.pre_drift_data = self.data.copy()
        corrected = np.empty_like(stack)
        for i, shift_yx in enumerate(shifts):
            corrected[i] = ndi_shift(
                stack[i], shift=shift_yx, order=1,
                mode="constant", cval=np.nan, prefilter=False
            )

        self.data = corrected
        self.drift_shifts = shifts
        self.drift_reference_idx = reference_idx
        self.drift_algorithm = "Phase cross-correlation"
        self.processing_history.append("drift correction: phase cross-correlation")
        self.drift_details = {
            "method": method,
            "upsample_factor": int(upsample_factor),
            "preprocessing": preprocessing,
            "rolling_window": int(rolling_window),
        }
        self.update_image()
        self.show_drift_plot()

        magnitudes = np.sqrt(np.sum(shifts ** 2, axis=1))
        max_shift = float(np.nanmax(magnitudes))
        roi_text = (
            "full image" if roi is None
            else f"ROI x={roi[0]}:{roi[1]}, y={roi[2]}:{roi[3]}"
        )
        method_text = method
        if method == "rolling":
            method_text += f" (window={rolling_window})"

        self.metadata_label.setText(
            f"Drift correction applied.\n"
            f"Method: {method_text}; signal: {preprocessing}; area: {roi_text}\n"
            f"Reference slice: {reference_idx}; maximum shift: {max_shift:.3f} pixels"
        )

        reply = QMessageBox.question(
            self, "Drift correction",
            "Drift correction has been applied and the shift curves are shown.\n\n"
            "Keep this correction?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        )
        if reply == QMessageBox.No:
            self.reset_drift_correction()

    def show_drift_plot(self):
        """Display calculated X and Y translations on the spectrum panel."""
        if self.drift_shifts is None:
            return

        self.ax_spectrum.clear()

        # Drift is a frame-to-frame measurement. Always plot against the
        # acquired frame index, irrespective of whether an energy axis exists.
        x_axis = np.arange(len(self.drift_shifts), dtype=int)

        self.ax_spectrum.plot(x_axis, self.drift_shifts[:, 1], label="X shift")
        self.ax_spectrum.plot(x_axis, self.drift_shifts[:, 0], label="Y shift")
        self.ax_spectrum.axhline(0, linewidth=0.8)
        self.ax_spectrum.set_title("Calculated XPEEM Drift")
        self.ax_spectrum.set_xlabel("Frame number")
        self.ax_spectrum.set_ylabel("Applied shift (pixels)")
        self.ax_spectrum.legend()
        self.spectrum_canvas.draw_idle()

    def reset_drift_correction(self):
        """Restore the stack to its state immediately before the last correction."""
        if self.pre_drift_data is None:
            QMessageBox.information(
                self, "Drift correction", "There is no drift correction to reset."
            )
            return
        self.data = self.pre_drift_data.copy()
        self.pre_drift_data = None
        self.drift_shifts = None
        self.drift_reference_idx = None
        self.drift_algorithm = None
        self.drift_details = {}
        # Do not silently erase the record of an earlier transformation.
        self.processing_history.append("last drift correction reset to pre-drift data")
        self.update_image()
        self.metadata_label.setText("Last drift correction was reset.")

    def _register_plotted_spectrum(self, line, spectrum, *, label, roi_type,
                                   roi_pixels=None, roi_vertices=None,
                                   roi_geometry=None):
        """Snapshot the raw trace and label its plotted line with the source file.

        Keep the short ROI name separately from the legend label so exports
        still have a clean region name, even when comparing different files.
        """
        source_path = getattr(self, "filename", "") or ""
        source_name = os.path.basename(source_path) if source_path else "unknown"
        legend_label = f"{label} ({source_name})" if source_name != "unknown" else label
        line.set_label(legend_label)
        record = {
            "line": line,
            "label": label,
            "legend_label": legend_label,
            "x": np.asarray(line.get_xdata(), dtype=np.float64).copy(),
            "x_raw": np.asarray(line.get_xdata(), dtype=np.float64).copy(),
            "display_axis_type": self.axis_type,
            "display_axis_units": self.axis_units,
            "display_hv_eV": None,
            "display_formula": None,
            "y": np.asarray(spectrum, dtype=np.float64).copy(),  # RAW; display may be normalized
            "display_intensity_normalized": False,
            "display_normalization_min": None,
            "display_normalization_max": None,
            "roi_copy_source": None,
            "roi_translation_pixels": None,
            "source_file": source_name,
            "source_file_fullpath": source_path,
            "source_image_dataset": getattr(self, "image_hdf5_path", "") or "unknown",
            "axis_path": (getattr(self, "axis_metadata", {}) or {}).get("axis_path", "") or "unknown",
            "axis_source_path": getattr(self, "axis_hdf5_path", "") or "unknown",
            "axis_type": self.axis_type,
            "axis_units": self.axis_units,
            "axis_verified": bool(self.axis_verified),
            "roi_type": roi_type,
            "roi_pixels": int(roi_pixels) if roi_pixels is not None else None,
            "roi_vertices_xy_pixels": (np.asarray(roi_vertices, dtype=float).tolist()
                                        if roi_vertices is not None else None),
            "roi_geometry": roi_geometry,
            "processing": ("; ".join(self.processing_history) if self.processing_history
                           else "no processing recorded in this session; input may already be processed"),
            "view_rotation_deg_CCW_at_extraction": float(self.view_rotation_deg),
            "viewer_version": __version__,
        }
        self.spectrum_records.append(record)
        self.current_spectrum_record = record
        self.current_spectrum = record["y"].copy()
        return record

    def _visible_spectrum_records(self):
        """Only offer current plotted spectra, not cleared or drift traces."""
        if not hasattr(self, "spectrum_records"):
            return []
        return [r for r in self.spectrum_records if r["line"] in self.ax_spectrum.lines]

    def save_roi_spectrum(self):
        """Select a plotted trace and export unmodified numerical data + provenance."""
        records = self._visible_spectrum_records()
        if not records:
            QMessageBox.information(
                self, "No plotted spectrum",
                "First plot an ROI, I0 or mean spectrum. The export only offers "
                "traces currently visible in the spectrum panel.")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Export XPEEM Spectrum")
        layout = QVBoxLayout(dialog)
        note = QLabel(
            "Choose the exact plotted trace to export. The intensity column is "
            "RAW, even if Normalize each 0–1 is checked; the first column follows the displayed x-axis choice "
            "(original STV or nominal hν − STV). "
            "Experimental conditions are optional manual entries; leave unknown values blank.")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        trace_combo = QComboBox(dialog)
        for i, record in enumerate(records):
            trace_combo.addItem(f"{i + 1}. {record.get('legend_label', record['label'])}", i)
        trace_combo.setCurrentIndex(len(records) - 1)
        form.addRow("Plotted spectrum:", trace_combo)

        region = QLineEdit(dialog)
        form.addRow("ROI/region name:", region)
        conditions = [
            ("measurement", "Measurement (e.g. Pb 4f):"),
            ("photon_energy_eV", "Photon energy (eV):"),
            ("applied_device_bias_V", "Lateral device bias (V):"),
            ("specimen_bias_V", "Specimen bias / SEC (V):"),
            ("illumination", "Illumination / conditions:"),
        ]
        edits = {}
        for key, label in conditions:
            edit = QLineEdit(dialog)
            edit.setText(self.spectrum_export_fields.get(key, ""))
            edits[key] = edit
            form.addRow(label, edit)

        def set_selected_region(_=None):
            chosen = records[trace_combo.currentData()]
            region.setText(chosen["label"])
            if chosen.get("display_axis_type") == "nominal_binding_energy":
                edits["photon_energy_eV"].setText(format(chosen["display_hv_eV"], ".12g"))
        trace_combo.currentIndexChanged.connect(set_selected_region)
        set_selected_region()
        layout.addLayout(form)
        include_metadata = QCheckBox("Include comment-prefixed provenance and conditions", dialog)
        include_metadata.setChecked(True)
        layout.addWidget(include_metadata)
        hint = QLabel(
            "Uncheck for a minimal two-column file. The two columns follow the "
            "selected plotted trace. Nominal BE = hν − STV is a display-only, "
            "uncalibrated conversion; original STV data are preserved.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel, dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.Accepted:
            return

        record = records[trace_combo.currentData()]
        entries = {key: edit.text().strip() for key, edit in edits.items()}
        # Prevent nonnumeric voltage/energy text from being mislabeled as measurements.
        for field in ("photon_energy_eV", "applied_device_bias_V", "specimen_bias_V"):
            value = entries[field]
            if value:
                try:
                    numeric = float(value)
                    if not np.isfinite(numeric):
                        raise ValueError("not finite")
                    entries[field] = format(numeric, ".17g")
                except ValueError:
                    QMessageBox.warning(self, "Invalid experimental condition",
                                        f"{field} must be a finite number or left blank. No file was saved.")
                    return

        if record.get("display_axis_type") == "nominal_binding_energy":
            hv_used = float(record["display_hv_eV"])
            entered_hv = entries.get("photon_energy_eV", "")
            if entered_hv and not np.isclose(float(entered_hv), hv_used,
                                             rtol=0, atol=1e-8):
                QMessageBox.warning(
                    self, "Photon energy mismatch",
                    f"The plotted binding-energy axis used hν = {hv_used:.9g} eV, "
                    f"but the export form contains {entered_hv} eV. "
                    "Use the same photon energy to avoid inconsistent metadata."
                )
                return
            entries["photon_energy_eV"] = format(hv_used, ".17g")
        self.spectrum_export_fields = entries
        region_name = region.text().strip() or record["label"]
        # The display label is derived only from operator-confirmed axis semantics.
        col_name = {
            "stv": "STV_V", "kinetic_energy": "ElectronKineticEnergy_eV",
            "photon_energy": "PhotonEnergy_eV", "frame": "Frame",
            "unknown": "ScanCoordinate_unverified",
        }.get(record["axis_type"], "ScanCoordinate_unverified")
        if not record["axis_verified"]:
            col_name = "ScanCoordinate_unverified"
        if record.get("display_axis_type") == "nominal_binding_energy":
            col_name = "NominalBindingEnergy_eV"
        metadata = {
            "viewer_version": record["viewer_version"],
            "source_file": record["source_file"],
            "source_image_dataset": record["source_image_dataset"],
            "axis_path": record["axis_path"],
            "axis_source_path": record["axis_source_path"],
            "axis_type": record["axis_type"],
            "axis_units": record["axis_units"],
            "axis_verified": str(record["axis_verified"]).lower(),
            "display_axis_type": record.get("display_axis_type", record["axis_type"]),
            "display_axis_units": record.get("display_axis_units", record["axis_units"]),
            "display_formula": record.get("display_formula"),
            "display_hv_eV": record.get("display_hv_eV"),
            "source_scan_axis_type": record["axis_type"],
            "source_scan_axis_units": record["axis_units"],
            "source_scan_range": [float(record["x_raw"][0]),
                                  float(record["x_raw"][-1])],
            "view_rotation_deg_CCW_at_extraction": record.get("view_rotation_deg_CCW_at_extraction", 0.0),
            "region_name": region_name,
            "roi_type": record["roi_type"],
            "roi_pixels": record["roi_pixels"],
            "roi_vertices_xy_pixels": record["roi_vertices_xy_pixels"],
            "roi_mask_method": ("matplotlib.path.contains_points(radius=0.01)"
                                if record["roi_type"] in ("polygon", "i0_polygon")
                                else None),
            "roi_geometry": record["roi_geometry"],
            "processing": record["processing"],
            "roi_copy_source": record.get("roi_copy_source"),
            "roi_translation_pixels": record.get("roi_translation_pixels"),
            "plot_normalized_minmax_0_to_1": str(bool(record.get("display_intensity_normalized"))).lower(),
            "plot_normalization_formula": ("(I - I_min) / (I_max - I_min); "
                                           "constant curves displayed as zero"
                                           if record.get("display_intensity_normalized") else None),
            "plot_normalization_min_raw": record.get("display_normalization_min"),
            "plot_normalization_max_raw": record.get("display_normalization_max"),
            "export_intensity_is_raw": "true",
            **entries,
            "columns": f"{col_name} Intensity_RAW",
        }
        if any(entries.values()):
            metadata["experimental_conditions_source"] = "manual entry; not instrument-verified"

        basename = Path(record["source_file"]).stem
        region_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", region_name).strip("_")[:40] or "ROI"
        default_path = os.path.join(self.last_directory,
                                    f"{basename}_{region_slug}_spectrum.txt")
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Two-Column Spectrum", default_path, "Text Files (*.txt)")
        if not file_path:
            return
        if not file_path.lower().endswith(".txt"):
            file_path += ".txt"
        try:
            write_two_column_spectrum(file_path, record["x"], record["y"],
                                      metadata, include_metadata.isChecked())
        except Exception as exc:
            QMessageBox.critical(self, "Spectrum export error", str(exc))
            return
        self.last_directory = os.path.dirname(file_path)
        self.settings.setValue("last_directory", self.last_directory)
        self.metadata_label.setText(
            f"Saved plotted spectrum: {record['label']} to {file_path}\n"
            f"{len(record['x'])} rows, two numeric columns"
            + (" with metadata" if include_metadata.isChecked() else " without metadata")
        )

    def save_spectrum_figure(self):
        """Export the lower Matplotlib graph (independent of spectrum data export)."""
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Save Spectrum Figure",
            os.path.join(self.last_directory, "xpeem_spectrum.png"),
            "PNG image (*.png);;PDF document (*.pdf);;SVG vector (*.svg)",
        )
        if not dest:
            return
        suffix = Path(dest).suffix.lower()
        if suffix not in (".png", ".pdf", ".svg"):
            dest += ".png"
        try:
            self.spectrum_canvas.figure.savefig(dest, dpi=180, bbox_inches="tight")
        except Exception as exc:
            QMessageBox.critical(self, "Spectrum figure export failed", str(exc))
            return
        self.last_directory = os.path.dirname(dest)
        self.settings.setValue("last_directory", self.last_directory)
        self.metadata_label.setText(f"Spectrum figure saved to {dest}")

    def _clear_cursor_artists(self):
        """Remove cursor artists before autoscaling or switching plot modes."""
        for artist in [getattr(self, "cursor_line", None)] + list(getattr(self, "cursor_markers", [])):
            if artist is None:
                continue
            try:
                artist.remove()
            except (ValueError, AttributeError):
                pass
        self.cursor_line = None
        self.cursor_markers = []

    def _hide_spectrum_cursor(self, *_):
        self._clear_cursor_artists()
        self.cursor_readout_label.setText(
            "Cursor: move the pointer over a spectrum to read values")
        self.spectrum_canvas.draw_idle()

    def _crosshair_toggled(self, checked):
        if not checked:
            self._hide_spectrum_cursor()

    def _on_spectrum_motion(self, event):
        """Colored nearest-measured-point readouts for every visible ROI trace."""
        if (not self.crosshair_checkbox.isChecked() or event.inaxes is not self.ax_spectrum
                or event.xdata is None):
            if self.cursor_line is not None:
                self._hide_spectrum_cursor()
            return
        records = self._visible_spectrum_records()
        if not records:
            return
        self._clear_cursor_artists()
        cursor_x = float(event.xdata)
        self.cursor_line = self.ax_spectrum.axvline(
            cursor_x, color="gray", linestyle="--", linewidth=0.8, alpha=0.8)
        units = self.ax_spectrum.get_xlabel()
        parts = [f"<b>Cursor x = {cursor_x:.6g}</b> ({html_escape(units)})"]
        for record in records:
            x = np.asarray(record["line"].get_xdata(), dtype=np.float64)
            y = np.asarray(record["line"].get_ydata(), dtype=np.float64)
            finite = np.isfinite(x) & np.isfinite(y)
            if not np.any(finite):
                continue
            valid = np.flatnonzero(finite)
            idx = int(valid[np.argmin(np.abs(x[finite] - cursor_x))])
            # Never report an endpoint as though it had been measured beyond the range.
            if cursor_x < np.min(x[finite]) or cursor_x > np.max(x[finite]):
                continue
            color = record["line"].get_color()
            (marker,) = self.ax_spectrum.plot(
                [float(x[idx])], [float(y[idx])], marker="o", markersize=5,
                color=color, markeredgecolor="white", markeredgewidth=0.5,
                linestyle="None", zorder=20)
            self.cursor_markers.append(marker)
            color_html = html_escape(str(color), quote=True)
            label_html = html_escape(str(record.get("legend_label", record["label"])))
            parts.append(
                f'<span style="color:{color_html}"><b>{label_html}:</b> '
                f'x={x[idx]:.6g}, y={y[idx]:.6g}</span>')
        self.cursor_readout_label.setText(" &nbsp; | &nbsp; ".join(parts))
        self.spectrum_canvas.draw_idle()

    def _line_profile_disconnect_selection(self):
        if self.line_profile_select_cid is not None:
            try:
                if self.line_profile_image_canvas is not None:
                    self.line_profile_image_canvas.mpl_disconnect(
                        self.line_profile_select_cid)
            except Exception:
                pass
        self.line_profile_select_cid = None
        self.line_profile_pending_point = None
        marker = getattr(self, "line_profile_pending_artist", None)
        if marker is not None:
            try:
                marker.remove()
            except (ValueError, AttributeError):
                pass
        self.line_profile_pending_artist = None
        if self.line_profile_image_canvas is not None:
            self.line_profile_image_canvas.draw_idle()
        if self.line_profile_draw_button is not None:
            self.line_profile_draw_button.setText("Draw line A → B")

    def _on_line_profile_dialog_closed(self, *_args):
        self._line_profile_disconnect_selection()
        self.line_profile_dialog = None
        self.line_profile_canvas = None
        self.line_profile_ax = None
        self.line_profile_image_canvas = None
        self.line_profile_image_ax = None
        self.line_profile_image_artist = None
        self.line_profile_combo = None
        self.line_profile_draw_button = None
        self.line_profile_range_first = None
        self.line_profile_range_last = None
        self.line_profile_overlays = []
        self.line_profile_records = []
        self.line_profile_sum = None
        self.line_profile_counts = None
        self.energy_slider.setEnabled(self.data is not None)
        if self.data is not None:
            self._display_range = None
            self.update_image()

    def open_line_profile_dialog(self):
        """Non-modal separate window: sum frame interval, select native-pixel line."""
        if self.data is None:
            QMessageBox.information(self, "Line profile", "Load an image stack first.")
            return
        if self.line_profile_dialog is not None:
            self.line_profile_dialog.raise_()
            self.line_profile_dialog.activateWindow()
            return
        self._remove_roi_selector()
        self.roi_button.setChecked(False)
        if hasattr(self, "nav_toolbar"):
            mode = str(getattr(self.nav_toolbar, "mode", "")).lower()
            if "zoom" in mode:
                self.nav_toolbar.zoom()
            elif "pan" in mode:
                self.nav_toolbar.pan()
        dialog = QDialog(self)
        dialog.setWindowTitle("XPEEM — Summed Image + Line Profile (native pixels)")
        dialog.resize(1220, 670)
        dialog.setMinimumSize(820, 480)
        layout = QVBoxLayout(dialog)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Sum frames inclusive:"))
        first = QSpinBox()
        last = QSpinBox()
        first.setRange(0, self.data.shape[0]-1)
        last.setRange(0, self.data.shape[0]-1)
        first.setValue(0)
        last.setValue(self.data.shape[0]-1)
        controls.addWidget(first)
        controls.addWidget(QLabel("to"))
        controls.addWidget(last)
        prepare = QPushButton("Show summed image")
        controls.addWidget(prepare)
        controls.addStretch()
        layout.addLayout(controls)
        info = QLabel(
            "The SUMMED image is on the LEFT in this window. Click 'Draw line "
            "A → B' below, then click A and B on that image. The profile "
            "appears on the RIGHT. The data are summed over frames without "
            "spatial averaging or image resampling.")
        info.setWordWrap(True)
        layout.addWidget(info)
        # Two independent canvases in the same pop-up: users no longer need to
        # move between this dialog and the underlying XPEEM image window.
        views = QSplitter(Qt.Horizontal, dialog)
        views.setChildrenCollapsible(False)
        image_panel = QWidget(dialog)
        image_column = QVBoxLayout(image_panel)
        image_column.setContentsMargins(2, 2, 2, 2)
        image_canvas = FigureCanvas(Figure(figsize=(6, 5), constrained_layout=True))
        image_ax = image_canvas.figure.add_subplot(111)
        image_canvas.setMinimumWidth(280)
        image_column.addWidget(QLabel("Summed XPEEM image — select A and B here"))
        image_column.addWidget(NavigationToolbar(image_canvas, dialog))
        image_column.addWidget(image_canvas, stretch=1)
        views.addWidget(image_panel)
        profile_panel = QWidget(dialog)
        profile_column = QVBoxLayout(profile_panel)
        profile_column.setContentsMargins(2, 2, 2, 2)
        canvas = FigureCanvas(Figure(figsize=(6, 5), constrained_layout=True))
        ax = canvas.figure.add_subplot(111)
        ax.set_xlabel("Distance along native pixel path (pixels)")
        ax.set_ylabel("Summed intensity (counts)")
        ax.set_title("Draw A–B on the image to extract the first profile")
        canvas.setMinimumWidth(280)
        profile_column.addWidget(QLabel("Intensity profile (sum over selected frames)"))
        profile_column.addWidget(NavigationToolbar(canvas, dialog))
        profile_column.addWidget(canvas, stretch=1)
        views.addWidget(profile_panel)
        views.setSizes([620, 600])
        layout.addWidget(views, stretch=1)
        bottom = QHBoxLayout()
        draw_button = QPushButton("Draw line A → B")
        clear_button = QPushButton("Clear profiles")
        combo = QComboBox()
        export_button = QPushButton("Export selected profile")
        close_button = QPushButton("Close")
        bottom.addWidget(draw_button)
        bottom.addWidget(clear_button)
        bottom.addWidget(combo, stretch=1)
        bottom.addWidget(export_button)
        bottom.addWidget(close_button)
        layout.addLayout(bottom)
        self.line_profile_dialog = dialog
        self.line_profile_canvas = canvas
        self.line_profile_ax = ax
        self.line_profile_image_canvas = image_canvas
        self.line_profile_image_ax = image_ax
        self.line_profile_image_artist = None
        self.line_profile_range_first = first
        self.line_profile_range_last = last
        self.line_profile_combo = combo
        self.line_profile_draw_button = draw_button
        self.line_profile_records = []
        self.line_profile_overlays = []
        self.line_profile_pending_point = None
        dialog.finished.connect(self._on_line_profile_dialog_closed)
        prepare.clicked.connect(lambda: self._show_line_profile_sum_view(recalculate=True))
        draw_button.clicked.connect(self._start_line_profile_selection)
        clear_button.clicked.connect(self._clear_line_profiles)
        export_button.clicked.connect(self._export_line_profile)
        close_button.clicked.connect(dialog.close)
        self.energy_slider.setEnabled(False)
        self._show_line_profile_sum_view(recalculate=True)
        dialog.show()

    def _draw_line_profile_sum_image_in_dialog(self):
        """Display summed native array in the popup, preserving view rotation.

        Only Matplotlib artists are rotated; the numeric summed image and
        sampled line pixels are not transformed or interpolated.
        """
        ax = self.line_profile_image_ax
        canvas = self.line_profile_image_canvas
        if ax is None or canvas is None or self.line_profile_sum is None:
            return
        self._line_profile_disconnect_selection()
        ax.clear()
        self.line_profile_image_artist = ax.imshow(
            self.line_profile_sum, cmap="gray", origin="lower",
            interpolation="nearest")
        ny, nx = self.line_profile_sum.shape
        affine = self._rotation_affine((ny, nx))
        self.line_profile_image_artist.set_transform(affine + ax.transData)
        corners = np.array([[-.5, -.5], [nx-.5, -.5],
                            [nx-.5, ny-.5], [-.5, ny-.5]], dtype=float)
        extent = affine.transform(corners)
        ax.set_xlim(float(extent[:, 0].min()), float(extent[:, 0].max()))
        ax.set_ylim(float(extent[:, 1].min()), float(extent[:, 1].max()))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Rotated view X (pixels)" if self.view_rotation_deg else "X (pixels)")
        ax.set_ylabel("Rotated view Y (pixels)" if self.view_rotation_deg else "Y (pixels)")
        first, last = self.line_profile_current_range
        ax.set_title(f"Sum frames {first}–{last} | view {self.view_rotation_deg:+.2f}°")
        # Preserve numeric provenance but make dense image frames easier to view.
        valid = np.asarray(self.line_profile_sum)
        valid = valid[np.isfinite(valid)]
        if valid.size:
            lo, hi = np.percentile(valid, [1, 99])
            if hi > lo:
                self.line_profile_image_artist.set_clim(lo, hi)
        canvas.draw_idle()

    def _show_line_profile_sum_view(self, recalculate=True):
        if self.data is None or self.line_profile_dialog is None:
            return
        if recalculate or self.line_profile_sum is None:
            first = self.line_profile_range_first.value()
            last = self.line_profile_range_last.value()
            if last < first:
                QMessageBox.warning(self, "Invalid frame range",
                                    "The last summed frame must be >= the first.")
                return
            try:
                summed, counts = sum_native_frames(self.data, first, last)
            except ValueError as exc:
                QMessageBox.warning(self, "Line profile", str(exc))
                return
            self.line_profile_sum = summed
            self.line_profile_counts = counts
            self.line_profile_current_range = (first, last)
        self.slice_type = "profile_sum"
        self._draw_line_profile_sum_image_in_dialog()
        self.ax_image.clear()
        self._display_range = None
        self._show_stack_image(self.line_profile_sum)
        self._redraw_saved_roi_overlays()
        self._redraw_line_profile_overlays()
        first, last = self.line_profile_current_range
        self.ax_image.set_title(
            f"Sum of frames {first}–{last} ({last-first+1} frames) | "
            f"view {self.view_rotation_deg:+.2f}°")
        self.metadata_label.setText(
            "Line profile: use the LEFT summed-image panel in the popup to "
            "select A and B; the RIGHT panel shows the spatial profile. "
            "Original pixels are used regardless of the displayed rotation.")
        self.canvas.draw_idle()

    def _start_line_profile_selection(self):
        if self.line_profile_dialog is None or self.line_profile_sum is None:
            return
        # Ensure selection corresponds to the currently selected range.
        first, last = self.line_profile_current_range
        if (self.line_profile_range_first.value(),
                self.line_profile_range_last.value()) != (first, last):
            self._show_line_profile_sum_view(recalculate=True)
            if self.line_profile_sum is None:
                return
        self._line_profile_disconnect_selection()
        self.line_profile_select_cid = self.line_profile_image_canvas.mpl_connect(
            "button_press_event", self._line_profile_click)
        self.line_profile_draw_button.setText("Click A, then B on LEFT image…")
        self.metadata_label.setText(
            "Line profile: click point A, then point B on the LEFT image "
            "inside the popup. Press Draw line again to restart.")

    def _line_profile_click(self, event):
        if event.button != 1 or event.inaxes is not self.line_profile_image_ax:
            return
        if event.xdata is None or event.ydata is None or self.data is None:
            return
        native = self._rotation_affine().inverted().transform(
            [float(event.xdata), float(event.ydata)])
        ny, nx = self.data.shape[1:]
        if not (np.all(np.isfinite(native)) and
                -.5 <= native[0] <= nx-.5 and -.5 <= native[1] <= ny-.5):
            return
        x, y = (int(round(v)) for v in native)
        ny, nx = self.data.shape[1:]
        x = max(0, min(nx-1, x))
        y = max(0, min(ny-1, y))
        if self.line_profile_pending_point is None:
            self.line_profile_pending_point = (x, y)
            if getattr(self, "line_profile_pending_artist", None) is not None:
                self.line_profile_pending_artist.remove()
            (self.line_profile_pending_artist,) = self.line_profile_image_ax.plot(
                [x], [y], marker="x", color="yellow", markersize=9,
                markeredgewidth=2, linestyle="None",
                transform=self._rotation_affine() + self.line_profile_image_ax.transData)
            self.line_profile_image_canvas.draw_idle()
            self.line_profile_draw_button.setText("Point A set — click B on LEFT image…")
            return
        start = self.line_profile_pending_point
        end = (x, y)
        self._line_profile_disconnect_selection()
        try:
            dist, values, cc, rr, counts = summed_line_pixel_profile(
                self.line_profile_sum, start, end, self.line_profile_counts)
        except ValueError as exc:
            QMessageBox.warning(self, "Line profile", str(exc))
            return
        color = self.color_cycle[len(self.line_profile_records) % len(self.color_cycle)]
        first, last = self.line_profile_current_range
        label = (f"Line {len(self.line_profile_records)+1} "
                 f"({Path(getattr(self, 'filename', 'XPEEM')).name}; "
                 f"frames {first}–{last})")
        line_artist, = self.line_profile_ax.plot(dist, values, "-o", markersize=2,
                                                   label=label, color=color)
        self.line_profile_ax.set_title("Summed-intensity line profiles")
        self.line_profile_ax.legend(fontsize="small")
        self.line_profile_canvas.draw_idle()
        record = {
            "x": dist, "y": values, "coords_x": cc, "coords_y": rr,
            "valid_frame_count": counts, "first": first, "last": last,
            "start": start, "end": end, "color": color, "label": label,
            "rotation_deg": float(self.view_rotation_deg),
            "line_artist": line_artist,
        }
        self.line_profile_records.append(record)
        self.line_profile_combo.addItem(label, len(self.line_profile_records)-1)
        self.line_profile_combo.setCurrentIndex(len(self.line_profile_records)-1)
        self.line_profile_overlays.append(record)
        self._redraw_line_profile_overlays()
        incomplete = int(np.sum((counts < last-first+1) if counts is not None
                                else ~np.isfinite(values)))
        self.metadata_label.setText(
            f"{label}: {len(values)} native path pixels; frames {first}–{last}. "
            f"{incomplete} positions have incomplete/invalid frame coverage.")

    def _redraw_line_profile_overlays(self):
        if not getattr(self, "line_profile_overlays", None):
            return
        for record in self.line_profile_overlays:
            xs = np.asarray(record["coords_x"], dtype=float)
            ys = np.asarray(record["coords_y"], dtype=float)
            for ax, canvas, key in (
                (self.ax_image, self.canvas, "image_artist"),
                (self.line_profile_image_ax, self.line_profile_image_canvas,
                 "dialog_image_artist"),
            ):
                if ax is None or canvas is None:
                    continue
                artist = record.get(key)
                if artist is not None:
                    try:
                        artist.remove()
                    except (ValueError, AttributeError, NotImplementedError):
                        pass
                artist, = ax.plot(
                    xs, ys, color=record["color"],
                    linewidth=1.5, marker="o", markersize=5,
                    markevery=[0, len(xs)-1],
                    transform=self._rotation_affine() + ax.transData)
                record[key] = artist
                canvas.draw_idle()

    def _clear_line_profiles(self):
        self._line_profile_disconnect_selection()
        for record in self.line_profile_overlays:
            for key in ("image_artist", "dialog_image_artist"):
                artist = record.get(key)
                if artist is not None:
                    try:
                        artist.remove()
                    except Exception:
                        pass
        self.line_profile_overlays = []
        self.line_profile_records = []
        self.line_profile_combo.clear()
        self.line_profile_ax.clear()
        self.line_profile_ax.set_xlabel("Distance along native pixel path (pixels)")
        self.line_profile_ax.set_ylabel("Summed intensity (counts)")
        self.line_profile_canvas.draw_idle()
        self.canvas.draw_idle()
        if self.line_profile_image_canvas is not None:
            self.line_profile_image_canvas.draw_idle()

    def _export_line_profile(self):
        index = self.line_profile_combo.currentData()
        if index is None:
            QMessageBox.information(self, "Line profile", "Draw at least one profile first.")
            return
        record = self.line_profile_records[int(index)]
        filename = Path(getattr(self, "filename", "xpeem") or "xpeem").stem
        suggested = os.path.join(self.last_directory,
                                 f"{filename}_line_{int(index)+1}.txt")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Summed-Intensity Line Profile", suggested,
            "Space-separated text (*.txt);;All files (*)")
        if not path:
            return
        counts = record["valid_frame_count"]
        metadata = {
            "source_file": getattr(self, "filename", "unknown"),
            "source_image_dataset": getattr(self, "image_hdf5_path", "unknown"),
            "profile": record["label"],
            "line_start_xy_native_pixels": list(record["start"]),
            "line_end_xy_native_pixels": list(record["end"]),
            "first_frame_inclusive": record["first"],
            "last_frame_inclusive": record["last"],
            "number_of_frames_requested": record["last"]-record["first"]+1,
            "display_rotation_deg_CCW_at_selection": record["rotation_deg"],
            "profile_width_pixels": 1,
            "sampling": "native one-pixel Bresenham path, no spatial averaging",
            "summation": "finite values across frames; all-invalid = NaN",
            "minimum_valid_frames_along_line": (int(np.min(counts)) if counts is not None else None),
            "maximum_valid_frames_along_line": (int(np.max(counts)) if counts is not None else None),
            "x_column": "projected distance along A-B (native pixels)",
            "y_column": "summed intensity (original units)",
        }
        try:
            write_two_column_spectrum(
                path, record["x"], record["y"], metadata=metadata,
                include_metadata=True)
        except Exception as exc:
            QMessageBox.critical(self, "Profile export failed", str(exc))
            return
        self.last_directory = os.path.dirname(path)
        self.settings.setValue("last_directory", self.last_directory)
        self.metadata_label.setText(f"Exported {record['label']} to {path}")

    def _display_mode_changed(self, *_):
        self._display_range = None
        self._apply_display()

    def _reset_display(self, *_):
        self._display_range = None
        for slider in (self.brightness_slider, self.contrast_slider):
            slider.blockSignals(True)
            slider.setValue(0)
            slider.blockSignals(False)
        self._apply_display()

    def _apply_display(self, *_):
        artist = self._display_artist
        if artist is None or artist not in self.ax_image.images:
            return
        if self._display_range is None or not self.display_lock.isChecked():
            values = np.ma.asarray(artist.get_array()).compressed()
            values = values[np.isfinite(values)]
            if values.size:
                lo, hi = (np.percentile(values, [1, 99]) if self.display_auto.isChecked()
                          else (values.min(), values.max()))
                if hi <= lo:
                    lo, hi = float(lo) - 0.5, float(hi) + 0.5
            else:
                lo, hi = 0., 1.
            self._display_range = float(lo), float(hi)
        lo, hi = self._display_range
        span = hi - lo
        center = (lo + hi) / 2 - self.brightness_slider.value() * span / 100
        half = span / (2 * 10 ** (self.contrast_slider.value() / 100))
        artist.set_clim(center - half, center + half)
        self.canvas.draw_idle()

    def _rotation_affine(self, shape=None):
        """Affine mapping native image coordinates to rotated view coordinates."""
        if shape is None:
            if self.data is None:
                return Affine2D()
            shape = self.data.shape[1:]
        ny, nx = map(int, shape[-2:])
        return Affine2D().rotate_deg_around(
            (nx - 1) / 2.0, (ny - 1) / 2.0, self.view_rotation_deg)

    def _image_overlay_transform(self):
        """Matplotlib artist transform from *native* pixel vertices to screen."""
        return self._rotation_affine() + self.ax_image.transData

    def _image_event_native_coords(self, event):
        """Convert a mouse event on the rotated image to native pixel positions."""
        if (event.inaxes is not self.ax_image or
                event.xdata is None or event.ydata is None or self.data is None):
            return None
        x, y = self._rotation_affine().inverted().transform(
            (float(event.xdata), float(event.ydata)))
        ny, nx = self.data.shape[1:]
        if not (np.isfinite(x) and np.isfinite(y) and
                -.5 <= x <= nx-.5 and -.5 <= y <= ny-.5):
            return None
        return float(x), float(y)

    def _apply_image_view_transform(self, image_artist):
        """Rotate only the image artist and define full-view axes, not data."""
        array = np.asarray(image_artist.get_array())
        ny, nx = array.shape[:2]
        affine = self._rotation_affine((ny, nx))
        image_artist.set_transform(affine + self.ax_image.transData)
        corners = np.array([[-.5, -.5], [nx-.5, -.5],
                            [nx-.5, ny-.5], [-.5, ny-.5]], dtype=float)
        displayed = affine.transform(corners)
        self.ax_image.set_xlim(float(displayed[:, 0].min()),
                               float(displayed[:, 0].max()))
        self.ax_image.set_ylim(float(displayed[:, 1].min()),
                               float(displayed[:, 1].max()))
        self.ax_image.set_aspect("equal", adjustable="box")
        self.ax_image.set_xlabel("Rotated view X (pixels)" if self.view_rotation_deg
                                 else "X (pixels)")
        self.ax_image.set_ylabel("Rotated view Y (pixels)" if self.view_rotation_deg
                                 else "Y (pixels)")

    def _show_stack_image(self, array, **kwargs):
        self._display_artist = self.ax_image.imshow(
            array, cmap="gray", origin="lower", **kwargs)
        self._apply_image_view_transform(self._display_artist)
        self._apply_display()

    def _nudge_rotation(self, delta):
        angle = ((self.rotation_spin.value() + delta + 180) % 360) - 180
        self.rotation_spin.setValue(float(angle))

    def _rotation_changed(self, angle):
        self.view_rotation_deg = float(angle)
        if self.data is None:
            return
        self._remove_roi_selector()  # cancel an unfinished gesture, retain saved ROIs
        self.roi_button.setChecked(False)
        if self.line_profile_dialog is not None:
            self._show_line_profile_sum_view(recalculate=False)
        else:
            self.update_image()
        self.metadata_label.setText(
            f"View rotation: {angle:+.2f}° CCW. Underlying stack and ROI pixel "
            "coordinates are unchanged; raster data are not interpolated.")

    def update_image(self):
        idx = self.energy_slider.value()
        if self.data is not None:
            self.slice_type = "energy"
            if self.roi_copy_state is not None:
                self._cancel_roi_move(silent=True)
            self.ax_image.clear()
            self._show_stack_image(self.data[idx, :, :])
            self._redraw_saved_roi_overlays()
            if self.axis_verified and self.axis_type != "frame":
                title = f"Frame #{idx} — {self._axis_label()}: {self.energy[idx]:.6g}"
            elif not self.axis_verified:
                title = f"Frame #{idx} — scan value {self.energy[idx]:.6g} (unverified)"
            else:
                title = f"Frame #{idx}"
            self.ax_image.set_title(title + f" | view {self.view_rotation_deg:+.2f}°")
            self.canvas.draw()

    def _clear_polygon_roi(self):
        """Disconnect active polygon picking and remove temporary artists only."""
        if self.polygon_cid is not None:
            try:
                self.canvas.mpl_disconnect(self.polygon_cid)
            except Exception:
                pass
            self.polygon_cid = None
        for artist_name in ("polygon_line", "polygon_patch"):
            artist = getattr(self, artist_name, None)
            if artist is not None:
                try:
                    artist.remove()
                except Exception:
                    pass
                setattr(self, artist_name, None)
        self.polygon_vertices = []
        self.polygon_mode = None
        self.pending_polygon_color = None
        self._refresh_cancel_roi_button()
        self.canvas.draw_idle()

    def _refresh_roi_manager(self, select_last=False):
        """Keep the ROI selector synchronized with the currently saved polygons."""
        combo = self.roi_manager_combo
        previous = combo.currentIndex()
        combo.blockSignals(True)
        combo.clear()
        for index, roi in enumerate(self.saved_roi_overlays):
            n = roi.get("pixels")
            text = f"{roi['label']} — {n} px" if n is not None else roi["label"]
            combo.addItem(text, index)
        if self.saved_roi_overlays:
            combo.setCurrentIndex(len(self.saved_roi_overlays) - 1 if select_last
                                  else max(0, min(previous, len(self.saved_roi_overlays) - 1)))
        combo.blockSignals(False)
        enabled = bool(self.saved_roi_overlays and self.data is not None)
        self.reuse_roi_button.setEnabled(enabled)
        self.duplicate_roi_button.setEnabled(enabled)
        self._refresh_cancel_roi_button()

    def _refresh_cancel_roi_button(self):
        """Keep a single button useful before and after a duplicate is placed."""
        button = getattr(self, "cancel_roi_move_button", None)
        if button is None:
            return
        if getattr(self, "roi_copy_state", None) is not None:
            button.setText("Cancel ROI move")
            button.setEnabled(True)
        elif getattr(self, "polygon_mode", None) is not None:
            button.setText("Cancel ROI selection")
            button.setEnabled(True)
        else:
            button.setText("Undo last ROI")
            button.setEnabled(bool(getattr(self, "saved_roi_overlays", [])))

    def _cancel_or_undo_last_roi(self, *_):
        """Cancel a pending operation, otherwise remove the latest finished ROI."""
        if self.roi_copy_state is not None:
            self._cancel_roi_move()
        elif self.polygon_mode is not None:
            self._remove_roi_selector()
            self.roi_button.setChecked(False)
            self.metadata_label.setText("Unfinished ROI selection cancelled. Existing ROIs were retained.")
        else:
            self.undo_last_roi()
        self._refresh_cancel_roi_button()

    def undo_last_roi(self):
        """Remove the newest polygon outline and precisely its paired trace.

        The image data / processing history are deliberately never reverted.
        In particular, removing an I0 polygon does not reverse normalization.
        """
        if not self.saved_roi_overlays:
            return
        overlay = self.saved_roi_overlays.pop()
        associated_record = overlay.get("spectrum_record")
        if associated_record is not None:
            line = associated_record.get("line")
            if line is not None:
                try:
                    line.remove()
                except (ValueError, AttributeError):
                    pass
            self.spectrum_records = [r for r in self.spectrum_records
                                     if r is not associated_record]
        else:
            # Backward-compatibility for overlays lacking an explicit link.
            # Do NOT delete a curve merely because its text label matches.
            line = None

        visible = self._visible_spectrum_records()
        self.current_spectrum_record = visible[-1] if visible else None
        self.current_spectrum = (np.asarray(visible[-1]["y"]).copy()
                                 if visible else None)
        self._clear_cursor_artists()
        self._redraw_saved_roi_overlays()
        self._refresh_roi_manager(select_last=True)
        if visible:
            self.ax_spectrum.legend()
            self._apply_spectrum_axis_display()
        else:
            legend = self.ax_spectrum.get_legend()
            if legend is not None:
                legend.remove()
            self.ax_spectrum.relim()
            self.ax_spectrum.autoscale_view()
        self.spectrum_canvas.draw_idle()
        suffix = (" The earlier I0 processing is unchanged."
                  if associated_record is not None
                  and associated_record.get("roi_type") == "i0_polygon"
                  else "")
        self.metadata_label.setText(
            f"Removed last ROI: {overlay.get('label', 'ROI')} (outline and spectrum)."
            + suffix)

    def clear_roi_manager(self, *_):
        """Clear reusable polygon templates and outlines, retaining all spectra.

        This intentionally has a different scope from Reset Plots + ROIs.
        Any existing lines remain traceable/exportable with their ROI metadata.
        """
        n = len(self.saved_roi_overlays)
        pending = self.roi_copy_state is not None
        self._remove_roi_selector()  # also cancels a preview or unfinished polygon
        self.roi_button.setChecked(False)
        self._clear_saved_roi_overlays()
        self._refresh_cancel_roi_button()
        self.metadata_label.setText(
            f"Cleared {n} saved ROI polygon(s) and their image outlines; "
            "plotted spectra and image data are unchanged."
            + (" Pending ROI move was cancelled." if pending else "")
        )

    def reset_plots_and_rois(self, *_):
        """Start a fresh comparison, without altering the current image stack.

        Preserve the current file, stack, scan-axis metadata, photon energy,
        normalization toggle, image processing, and all numerical image values.
        Remove only analysis graphics and their associated export records.
        """
        has_content = bool(
            self.saved_roi_overlays or self.roi_copy_state is not None
            or self.polygon_mode is not None or len(self.ax_spectrum.lines) > 0
            or len(self.ax_spectrum.collections) > 0
            or bool(self.spectrum_records)
        )
        if has_content:
            reply = QMessageBox.question(
                self, "Reset plots and ROIs",
                "Clear all spectrum plots and saved polygon ROIs from the current "
                "view?\n\nThe loaded image stack, processing and scan-axis "
                "calibration will NOT be changed.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                return
        self._remove_roi_selector()  # cancel in-progress draw/move safely
        self.roi_button.setChecked(False)
        self._clear_saved_roi_overlays()
        self._clear_cursor_artists()
        self.ax_spectrum.clear()
        self.spectrum_records = []
        self.current_spectrum_record = None
        self.current_spectrum = None
        self.current_color_index = 0
        self.cursor_readout_label.setText(
            "Cursor: move the pointer over a spectrum to read values")
        self.ax_spectrum.set_title("Spectrum from ROI")
        if (self.spectrum_axis_combo.currentData() == "nominal_be"
                and self.axis_type == "stv" and self.axis_verified
                and self.spectrum_hv_eV is not None):
            self.ax_spectrum.set_xlabel(
                "Nominal binding energy (eV) — hν − STV (uncalibrated)")
            self.ax_spectrum.invert_xaxis()
        else:
            self.ax_spectrum.set_xlabel(self._axis_label())
        self.ax_spectrum.set_ylabel(
            "Min–max normalized intensity (0–1)"
            if self.normalize_spectrum_checkbox.isChecked() else "Intensity")
        self.spectrum_canvas.draw_idle()
        self._refresh_roi_manager()
        self.metadata_label.setText(
            "Plots and ROI overlays reset. Current dataset and processing are "
            "unchanged; select a new ROI to start a fresh comparison.")

    def _selected_saved_roi(self):
        index = self.roi_manager_combo.currentData()
        if index is None:
            return None
        try:
            return self.saved_roi_overlays[int(index)]
        except (IndexError, ValueError, TypeError):
            return None

    def replot_saved_roi(self):
        """Re-extract a trace with the *identical* pixel mask and polygon vertices."""
        roi = self._selected_saved_roi()
        if roi is None or self.data is None:
            return
        self._remove_roi_selector()
        self.roi_button.setChecked(False)
        vertices = np.asarray(roi["vertices"], dtype=np.float64)
        mask = self._polygon_mask(vertices)
        if int(mask.sum()) != roi.get("pixels"):
            QMessageBox.warning(self, "ROI changed", "Saved ROI geometry no longer matches the original image. Recreate it on this image.")
            return
        self.add_plot_checkbox.setChecked(True)
        self.plot_mask_spectrum(mask, label="Reused ROI", roi_vertices=vertices,
                                roi_copy_source=roi["label"],
                                roi_translation_pixels=[0, 0])
        self.metadata_label.setText(
            f"Replotted {roi['label']} using the same {int(mask.sum())} pixels.")

    def begin_duplicate_roi_move(self):
        """Begin drag-to-place of an exact polygon copy, without modifying original."""
        roi = self._selected_saved_roi()
        if roi is None or self.data is None:
            QMessageBox.information(self, "Duplicate ROI", "Select a completed polygon ROI first.")
            return
        if self.slice_type != "energy":
            QMessageBox.warning(self, "Duplicate ROI", "Return to the normal spatial image frame first.")
            return
        source = np.asarray(roi["vertices"], dtype=np.float64).copy()
        self._remove_roi_selector()
        self.roi_button.setChecked(False)
        if hasattr(self, "nav_toolbar"):
            mode = str(getattr(self.nav_toolbar, "mode", "")).lower()
            if "zoom" in mode:
                self.nav_toolbar.zoom()
            elif "pan" in mode:
                self.nav_toolbar.pan()
        self.add_plot_checkbox.setChecked(True)
        color = self.color_cycle[self.current_color_index % len(self.color_cycle)]
        self.roi_copy_state = {
            "source": roi["label"], "vertices": source,
            "candidate": source.copy(), "drag_start": None,
            "translation": (0, 0), "color": color,
            "pixel_count": int(roi["pixels"]),
        }
        self.roi_copy_artist = MplPolygon(
            source, closed=True, fill=False, edgecolor=color,
            linestyle="--", linewidth=2.2, alpha=0.9)
        self.roi_copy_artist.set_transform(self._image_overlay_transform())
        self.ax_image.add_patch(self.roi_copy_artist)
        self.roi_copy_cids = [
            self.canvas.mpl_connect("button_press_event", self._roi_copy_press),
            self.canvas.mpl_connect("motion_notify_event", self._roi_copy_motion),
            self.canvas.mpl_connect("button_release_event", self._roi_copy_release),
            self.canvas.mpl_connect("key_press_event", self._roi_copy_key),
        ]
        self._refresh_cancel_roi_button()
        self.metadata_label.setText(
            "MOVE ROI COPY: drag INSIDE the dashed polygon and release at the new "
            "position. Translation is restricted to whole pixels. "
            "Cancel ROI move discards the preview; after release, Undo last ROI "
            "removes the placed copy and its spectrum.")
        self.canvas.draw_idle()

    def _roi_copy_press(self, event):
        state = self.roi_copy_state
        if state is None or event.inaxes is not self.ax_image or event.button != 1:
            return
        native = self._image_event_native_coords(event)
        if native is None:
            return
        if MplPath(state["candidate"]).contains_point(native, radius=0.8):
            state["drag_start"] = native
            state["origin"] = state["candidate"].copy()
            state["prior_translation"] = state["translation"]

    def _roi_copy_motion(self, event):
        state = self.roi_copy_state
        if state is None or state["drag_start"] is None or event.inaxes is not self.ax_image:
            return
        native = self._image_event_native_coords(event)
        if native is None:
            return
        ox, oy = state["drag_start"]
        dx, dy = round(native[0] - ox), round(native[1] - oy)
        # Shift the PREVIOUS location, including previously completed drags if any.
        candidate = state["origin"] + [dx, dy]
        state["candidate"] = candidate
        state["translation"] = (
            state["prior_translation"][0] + dx,
            state["prior_translation"][1] + dy,
        )
        if self.roi_copy_artist is not None:
            self.roi_copy_artist.set_xy(candidate)
            self.canvas.draw_idle()

    def _roi_copy_release(self, event):
        state = self.roi_copy_state
        if state is None or state["drag_start"] is None:
            return
        if self._image_event_native_coords(event) is None:
            # Releasing outside the image must not commit an unseen selection.
            # Revert the dashed preview to its pre-drag position; keep Cancel live.
            state["candidate"] = state["origin"].copy()
            state["translation"] = state["prior_translation"]
            state["drag_start"] = None
            if self.roi_copy_artist is not None:
                self.roi_copy_artist.set_xy(state["candidate"])
            self.metadata_label.setText(
                "ROI placement not accepted: mouse released outside the image. "
                "Drag again inside the image or click Cancel ROI move.")
            self.canvas.draw_idle()
            return
        self._roi_copy_motion(event)
        state["drag_start"] = None
        dx, dy = state["translation"]
        candidate = state["candidate"].copy()
        try:
            validated = translated_polygon_vertices(
                state["vertices"], dx, dy, self.data.shape[1:])
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid ROI position", str(exc))
            return   # keep the dashed preview and allow another drag
        mask = self._polygon_mask(validated)
        if int(mask.sum()) != state["pixel_count"]:
            QMessageBox.warning(
                self, "ROI pixel-count mismatch",
                "The translated ROI did not retain the original pixel count. "
                "Move it to another position or cancel; no spectrum was added.")
            return
        source, color = state["source"], state["color"]
        self._cancel_roi_move(silent=True)
        self.plot_mask_spectrum(
            mask, label="Copied ROI", roi_vertices=validated, color=color,
            roi_copy_source=source, roi_translation_pixels=[int(dx), int(dy)])
        self.metadata_label.setText(
            f"Copied {source}: shift dx={dx} px, dy={dy} px; "
            f"{int(mask.sum())} pixels retained.")

    def _roi_copy_key(self, event):
        if event.key in ("escape", "esc"):
            self._cancel_roi_move()

    def _cancel_roi_move(self, *_args, silent=False):
        """Disconnect drag handlers and discard the transient preview only."""
        for cid in list(getattr(self, "roi_copy_cids", [])):
            try:
                self.canvas.mpl_disconnect(cid)
            except Exception:
                pass
        self.roi_copy_cids = []
        artist = getattr(self, "roi_copy_artist", None)
        if artist is not None:
            try:
                artist.remove()
            except (ValueError, AttributeError):
                pass
        self.roi_copy_artist = None
        self.roi_copy_state = None
        self._refresh_cancel_roi_button()
        if not silent:
            self.metadata_label.setText("ROI move cancelled; existing polygons and spectra were not changed.")
        self.canvas.draw_idle()

    def _clear_saved_roi_overlays(self):
        """Remove all persisted polygon ROI overlays from the image panel."""
        self._cancel_roi_move(silent=True)
        for artist in list(getattr(self, "saved_roi_artists", [])):
            try:
                artist.remove()
            except Exception:
                pass
        self.saved_roi_artists = []
        self.saved_roi_overlays = []
        self._refresh_roi_manager()
        self.canvas.draw_idle()

    def _redraw_saved_roi_overlays(self):
        """Redraw persisted ROI overlays after the image axes are refreshed."""
        for artist in list(getattr(self, "saved_roi_artists", [])):
            try:
                artist.remove()
            except Exception:
                pass
        self.saved_roi_artists = []
        for overlay in getattr(self, "saved_roi_overlays", []):
            vertices = overlay.get("vertices")
            if not vertices:
                continue
            patch = MplPolygon(
                vertices,
                closed=True,
                fill=False,
                edgecolor=overlay.get("color", "red"),
                linewidth=2.0,
            )
            patch.set_transform(self._image_overlay_transform())
            self.ax_image.add_patch(patch)
            self.saved_roi_artists.append(patch)
        self.canvas.draw_idle()

    def _store_saved_roi_overlay(self, vertices, color, label=None,
                                 spectrum_record=None):
        """Persist a polygon overlay linked to its exact spectrum record."""
        if vertices is None:
            return
        try:
            vertices_list = np.asarray(vertices, dtype=float).tolist()
        except Exception:
            return
        self.saved_roi_overlays.append({
            "vertices": vertices_list,
            "color": color,
            "label": label or "ROI",
            "pixels": int(self._polygon_mask(vertices_list).sum()) if self.data is not None else None,
            "spectrum_record": spectrum_record,
        })
        self._redraw_saved_roi_overlays()
        self._refresh_roi_manager(select_last=True)

    def _remove_roi_selector(self):
        """Remove any rectangular or polygon ROI selector and visible ROI."""
        self._cancel_roi_move(silent=True)
        if self.roi_selector is not None:
            try:
                self.roi_selector.set_active(False)
                self.roi_selector.disconnect_events()
                for artist in list(getattr(self.roi_selector, "artists", [])):
                    try:
                        artist.remove()
                    except Exception:
                        pass
            except Exception:
                pass
            self.roi_selector = None
        self._clear_polygon_roi()
        self.canvas.draw_idle()

    def _polygon_mask(self, vertices):
        """Return a boolean (y,x) mask for an arbitrary polygon."""
        ny, nx = self.data.shape[1:]
        yy, xx = np.mgrid[:ny, :nx]
        points = np.column_stack((xx.ravel(), yy.ravel()))
        path = MplPath(np.asarray(vertices, dtype=float))
        return path.contains_points(points, radius=0.01).reshape(ny, nx)

    def _start_polygon_selection(self, mode):
        if self.data is None:
            QMessageBox.warning(self, "No data loaded", "Please load an image stack first.")
            return False
        if self.slice_type != "energy":
            QMessageBox.information(
                self, "Polygon ROI",
                "Polygon ROIs must be selected on a normal XPEEM image frame."
            )
            return False

        if hasattr(self, "nav_toolbar"):
            toolbar_mode = str(getattr(self.nav_toolbar, "mode", "")).lower()
            if "zoom" in toolbar_mode:
                self.nav_toolbar.zoom()
            elif "pan" in toolbar_mode:
                self.nav_toolbar.pan()

        self._remove_roi_selector()
        self.polygon_mode = mode
        self.polygon_vertices = []
        self._refresh_cancel_roi_button()
        self.pending_polygon_color = self.color_cycle[self.current_color_index % len(self.color_cycle)]
        self.metadata_label.setText(
            "POLYGON ROI: left-click successive boundary points; "
            "DOUBLE-CLICK the final point to close and apply the ROI."
        )

        def onclick(event):
            if event.inaxes is not self.ax_image or event.button != 1:
                return
            native = self._image_event_native_coords(event)
            if native is None:
                return

            self.polygon_vertices.append(native)

            # Draw/update the open polygon while points are being added.
            if self.polygon_line is not None:
                try:
                    self.polygon_line.remove()
                except Exception:
                    pass
            xs = [p[0] for p in self.polygon_vertices]
            ys = [p[1] for p in self.polygon_vertices]
            (self.polygon_line,) = self.ax_image.plot(
                xs, ys, "-o", linewidth=1.5, markersize=4,
                color=self.pending_polygon_color or "red",
                transform=self._image_overlay_transform()
            )
            self.canvas.draw_idle()

            if event.dblclick:
                if len(self.polygon_vertices) < 3:
                    QMessageBox.warning(
                        self, "ROI too small",
                        "Select at least three polygon vertices before closing the ROI."
                    )
                    return

                vertices = list(self.polygon_vertices)
                if self.polygon_cid is not None:
                    self.canvas.mpl_disconnect(self.polygon_cid)
                    self.polygon_cid = None

                if self.polygon_line is not None:
                    try:
                        self.polygon_line.remove()
                    except Exception:
                        pass
                    self.polygon_line = None

                mask = self._polygon_mask(vertices)
                if not np.any(mask):
                    QMessageBox.warning(self, "Empty ROI", "The selected polygon contains no pixels.")
                    self._clear_polygon_roi()
                    return

                if mode == "spectrum":
                    self.plot_mask_spectrum(
                        mask,
                        label="ROI",
                        roi_vertices=vertices,
                        color=self.pending_polygon_color,
                    )
                    self.metadata_label.setText(
                        f"Polygon ROI spectrum calculated from {int(mask.sum())} pixels. "
                        "The ROI overlay and plotted spectrum were retained."
                    )
                elif mode == "i0":
                    self._finish_i0_normalization(mask, vertices, color=self.pending_polygon_color)
                # Fix checkable button: a completed polygon is no longer in selection mode.
                self.roi_button.setChecked(False)
                self.polygon_mode = None
                self.pending_polygon_color = None
                self.polygon_vertices = []
                self._refresh_cancel_roi_button()

        self.polygon_cid = self.canvas.mpl_connect("button_press_event", onclick)
        return True

    def toggle_roi_selector(self):
        """Toggle arbitrary polygon ROI spectroscopy."""
        if not self.roi_button.isChecked():
            self._remove_roi_selector()
            self.metadata_label.setText(
                "ROI spectroscopy disabled. Existing ROI overlays and plotted spectra are retained."
            )
            return

        if not self._start_polygon_selection("spectrum"):
            self.roi_button.setChecked(False)

    def plot_mask_spectrum(self, mask, label="ROI", roi_vertices=None, color=None,
                           roi_copy_source=None, roi_translation_pixels=None):
        if self.data is None:
            return
        pixels = self.data[:, mask]
        spectrum = np.nanmean(pixels, axis=1)
        self.current_spectrum = spectrum

        if not self.add_plot_checkbox.isChecked():
            self.ax_spectrum.clear()
            self._clear_saved_roi_overlays()
        color = color or self.color_cycle[self.current_color_index % len(self.color_cycle)]
        self.current_color_index += 1
        (line,) = self.ax_spectrum.plot(
            self.energy, spectrum,
            label=f"{label} {self.current_color_index}", color=color
        )
        record = self._register_plotted_spectrum(
            line, spectrum, label=line.get_label(), roi_type="polygon",
            roi_pixels=int(mask.sum()), roi_vertices=roi_vertices)
        record["roi_copy_source"] = roi_copy_source
        record["roi_translation_pixels"] = roi_translation_pixels
        if roi_vertices is not None:
            self._store_saved_roi_overlay(
                roi_vertices, color, label=line.get_label(), spectrum_record=record)
        self.ax_spectrum.set_title("Spectrum from ROI")
        self.ax_spectrum.set_xlabel(self._axis_label())
        self.ax_spectrum.set_ylabel("Intensity")
        self.ax_spectrum.legend()
        self._apply_spectrum_axis_display()
        self.spectrum_canvas.draw()

    def start_i0_normalization(self):
        """Select an arbitrary background polygon and derive I0(frame)."""
        if self.data is None:
            QMessageBox.warning(self, "No data loaded", "Please load an image stack first.")
            return
        if self.axis_type in ("stv", "kinetic_energy") and self.axis_verified:
            reply = QMessageBox.question(
                self, "XPS scan axis — I₀ normalization",
                "This stack is identified as a photoelectron scan. The I/I₀ and "
                "optical-density operations are for transmission-style data and "
                "are not automatically appropriate for XPS intensities. "
                "Continue only if this operation is intentional.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                return
        self.roi_button.setChecked(False)
        self._start_polygon_selection("i0")

    def _finish_i0_normalization(self, mask, vertices, color=None):
        i0 = np.nanmean(self.data[:, mask], axis=1)
        self.i0_spectrum = np.asarray(i0, dtype=np.float32)
        self.i0_vertices = np.asarray(vertices, dtype=np.float32)
        self.current_spectrum = self.i0_spectrum

        if not self.add_plot_checkbox.isChecked():
            self.ax_spectrum.clear()
            self._clear_saved_roi_overlays()
        color = color or self.color_cycle[self.current_color_index % len(self.color_cycle)]
        self.current_color_index += 1
        (line,) = self.ax_spectrum.plot(
            self.energy, self.i0_spectrum,
            label=f"I₀ ROI {self.current_color_index}", color=color
        )
        record = self._register_plotted_spectrum(
            line, self.i0_spectrum, label=line.get_label(), roi_type="i0_polygon",
            roi_pixels=int(mask.sum()), roi_vertices=vertices)
        self._store_saved_roi_overlay(
            vertices, color, label=line.get_label(), spectrum_record=record)
        self.ax_spectrum.set_title("I₀ Spectrum from Background ROI")
        self.ax_spectrum.set_xlabel(self._axis_label())
        self.ax_spectrum.set_ylabel("I₀ intensity")
        self.ax_spectrum.legend()
        self._apply_spectrum_axis_display()
        self.spectrum_canvas.draw()

        if np.any(~np.isfinite(self.i0_spectrum)) or np.any(self.i0_spectrum <= 0):
            QMessageBox.warning(
                self, "Invalid I₀",
                "The selected I₀ spectrum contains non-finite or non-positive values. "
                "Choose a different background region."
            )
            return

        box = QMessageBox(self)
        box.setWindowTitle("Apply I₀ normalization")
        box.setText(
            f"I₀ spectrum calculated from {int(mask.sum())} pixels.\n\n"
            "Choose the output representation:"
        )
        transmission_btn = box.addButton("Transmission I/I₀", QMessageBox.AcceptRole)
        od_btn = box.addButton("Optical Density −ln(I/I₀)", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()

        clicked = box.clickedButton()
        if clicked not in (transmission_btn, od_btn):
            self.metadata_label.setText(
                "I₀ spectrum calculated but stack was not modified."
            )
            return

        denom = self.i0_spectrum[:, None, None].astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            transmission = np.asarray(self.data, dtype=np.float32) / denom

        if clicked is transmission_btn:
            self.data = transmission.astype(np.float32, copy=False)
            self.i0_normalization_mode = "I/I0"
            mode_text = "Transmission I/I₀"
        else:
            valid = np.isfinite(transmission) & (transmission > 0)
            od = np.full_like(transmission, np.nan, dtype=np.float32)
            od[valid] = -np.log(transmission[valid])
            self.data = od
            self.i0_normalization_mode = "OD=-ln(I/I0)"
            mode_text = "Optical Density −ln(I/I₀)"

        self.processing_history.append(f"I0 normalization: {self.i0_normalization_mode}")
        self._display_range = None
        self.update_image()
        self.metadata_label.setText(
            f"I₀ normalization applied: {mode_text}. "
            f"Background polygon contained {int(mask.sum())} pixels."
        )

    def enable_crop_mode(self):
        if abs(self.view_rotation_deg) > 1e-8:
            QMessageBox.information(
                self, "Crop ROI and rotated view",
                "To avoid cropping the wrong raw pixels, reset the display rotation "
                "to 0° before using the rectangular Crop ROI tool. Polygon "
                "spectroscopy and line profiles work with rotated views.")
            return
        self.crop_mode = True
        self.metadata_label.setText("Draw a rectangle to crop the datacube.")

        def onselect(eclick, erelease):
            x1, y1 = int(eclick.xdata), int(eclick.ydata)
            x2, y2 = int(erelease.xdata), int(erelease.ydata)
            xmin, xmax = sorted([x1, x2])
            ymin, ymax = sorted([y1, y2])
            self.crop_rect = (xmin, xmax, ymin, ymax)
            self.crop_mode = False
            self.apply_crop()

        if self.roi_selector:
            self._remove_roi_selector()
        self.roi_button.setChecked(False)

        self.roi_selector = RectangleSelector(
            self.ax_image,
            onselect,
            useblit=True,
            button=[1],
            minspanx=5,
            minspany=5,
            spancoords="pixels",
            interactive=True,
        )
        self.canvas.draw()

    def plot_roi_spectrum(self, xmin, xmax, ymin, ymax):
        if self.data is None:
            return

        # ROI spectroscopy is defined spatially on an XPEEM image (y, x).
        # It is deliberately not evaluated on x/energy or y/energy cross-sections,
        # where the rectangle axes no longer correspond to two spatial dimensions.
        if self.slice_type != "energy":
            QMessageBox.information(
                self, "ROI spectroscopy",
                "ROI spectra can be selected on a normal image frame only. "
                "Return to the frame/energy image view and draw the ROI there."
            )
            return

        roi_data = self.data[:, ymin:ymax, xmin:xmax]

        if not self.add_plot_checkbox.isChecked():
            self.ax_spectrum.clear()
            self._clear_saved_roi_overlays()

        color = self.color_cycle[self.current_color_index % len(self.color_cycle)]
        self.current_color_index += 1

        spectrum = np.nanmean(roi_data, axis=(1, 2))

        self.current_spectrum = spectrum
        (line,) = self.ax_spectrum.plot(
            self.energy, spectrum, label=f"ROI {self.current_color_index}", color=color
        )
        self._register_plotted_spectrum(
            line, spectrum, label=line.get_label(), roi_type="rectangle",
            roi_pixels=max(0, xmax-xmin)*max(0, ymax-ymin),
            roi_geometry=f"x={xmin}:{xmax}; y={ymin}:{ymax}")
        self.ax_spectrum.set_title("Spectrum from ROI")
        self.ax_spectrum.set_xlabel(self._axis_label())
        self.ax_spectrum.set_ylabel("Intensity")
        self.ax_spectrum.legend()
        self._apply_spectrum_axis_display()
        self.spectrum_canvas.draw()

    def show_mean_spectrum(self):
        if self.data is None or self.energy is None:
            self.metadata_label.setText("No data loaded.")
            return

        # mean_spectrum = self.data.mean(axis=(1, 2))
        mean_spectrum = self.compute_mean_spectrum(self.data)
        self.current_spectrum = mean_spectrum

        if not self.add_plot_checkbox.isChecked():
            self.ax_spectrum.clear()
            self._clear_saved_roi_overlays()

        color = self.color_cycle[self.current_color_index % len(self.color_cycle)]
        self.current_color_index += 1

        (line,) = self.ax_spectrum.plot(
            self.energy,
            mean_spectrum,
            label=f"Mean {self.current_color_index}",
            color=color,
        )
        circle_mask = self.get_circular_mask(self.data.shape[1:], diameter=972)
        self._register_plotted_spectrum(
            line, mean_spectrum, label=line.get_label(), roi_type="central_circle",
            roi_pixels=int(circle_mask.sum()), roi_geometry="centered; diameter=972 pixels")
        self.ax_spectrum.set_title("Mean Spectrum — Circular Image Area (972 px diameter)")
        self.ax_spectrum.set_xlabel(self._axis_label())
        self.ax_spectrum.set_ylabel("Intensity")
        self.ax_spectrum.legend()
        self._apply_spectrum_axis_display()
        self.spectrum_canvas.draw()
        self.metadata_label.setText("Displayed mean spectrum from the central circular image area (972 px diameter).")

    def get_circular_mask(self, shape, diameter):
        """Returns a circular mask centered in the image with the given diameter."""
        h, w = shape
        center_y, center_x = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
        radius = diameter / 2
        mask = dist_from_center <= radius
        return mask

    def compute_mean_spectrum(self, stack):
        """
        stack: 3D numpy array with shape (frames, height, width)
        Returns mean spectrum from the central circular region (972 px diameter).
        """
        mean_image = np.nanmean(stack, axis=0)
        mask = self.get_circular_mask(mean_image.shape, diameter=972)
        masked_pixels = stack[:, mask]
        mean_spectrum = np.nanmean(masked_pixels, axis=1)
        return mean_spectrum

    def mousePressEvent(self, event):
        if (
            self.crop_mode
            and event.button() == Qt.LeftButton
            and self.image_label.underMouse()
        ):
            self.origin = event.pos()
            self.rubber_band.setGeometry(QRect(self.origin, QSize()))
            self.rubber_band.show()

    def mouseMoveEvent(self, event):
        if self.crop_mode and self.rubber_band.isVisible():
            rect = QRect(self.origin, event.pos()).normalized()
            self.rubber_band.setGeometry(rect)

    def mouseReleaseEvent(self, event):
        if self.crop_mode and self.rubber_band.isVisible():
            self.crop_mode = False
            self.rubber_band.hide()
            rect = self.rubber_band.geometry()
            self.crop_rect = rect
            self.apply_crop()

    def save_processed_stack_hdf5(self):
        """Save the current working stack losslessly for reloading in this GUI.

        Data retain their native dtype so subpixel interpolation and NaN borders from
        drift correction are preserved.  The energy axis and, when available,
        drift-shift metadata are saved alongside the stack.
        """
        if self.data is None:
            QMessageBox.warning(
                self, "No data loaded", "Please load an image stack first."
            )
            return

        stack = np.asarray(self.data)
        if stack.ndim != 3:
            QMessageBox.warning(
                self,
                "Invalid stack",
                f"Expected a 3-D stack (energy, y, x), found {stack.shape}.",
            )
            return

        if self.energy is not None and len(self.energy) == stack.shape[0]:
            energy = np.asarray(self.energy, dtype=np.float64)
        else:
            energy = np.arange(stack.shape[0], dtype=np.float64)

        axis_type = self.axis_type if self.axis_verified else "unknown"
        is_energy = axis_type in ("photon_energy", "kinetic_energy")
        axis_name = ("frame" if axis_type == "frame" else
                     "energy" if axis_type == "photon_energy" else "scan_axis")
        if getattr(self, "filename", None):
            stem = Path(self.filename).stem
            default_name = f"{stem}_processed.hdf5"
        else:
            default_name = "xpeem_processed_stack.hdf5"

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Processed XPEEM Stack",
            os.path.join(self.last_directory, default_name),
            "HDF5 Files (*.hdf5 *.h5)",
        )
        if not save_path:
            return

        if not save_path.lower().endswith((".hdf5", ".h5")):
            save_path += ".hdf5"

        if getattr(self, "filename", None) and Path(save_path).resolve() == Path(self.filename).resolve():
            QMessageBox.warning(self, "Choose another file", "Do not overwrite the loaded source file.")
            return
        try:
            ny, nx = stack.shape[1], stack.shape[2]
            sample_x = np.arange(nx, dtype=np.float64)
            sample_y = np.arange(ny, dtype=np.float64)
            nx_time = time.strftime("%Y-%m-%dT%H:%M:%S")

            with h5py.File(save_path, "w") as fout:
                fout.attrs["NeXus_version"] = "4.3.0"
                fout.attrs["creator"] = f"XPEEM Viewer v{__version__}"
                fout.attrs["file_name"] = save_path
                fout.attrs["file_time"] = nx_time
                fout.attrs["processed_stack"] = True

                entry = fout.create_group("entry1")
                entry.attrs["NX_class"] = "NXentry"
                entry.create_dataset("definition", data=np.bytes_("NXstxm"))
                entry.create_dataset("start_time", data=np.bytes_(nx_time))
                entry.create_dataset("end_time", data=np.bytes_(nx_time))
                entry.create_dataset("title", data=np.bytes_("Processed XPEEM stack"))

                xpeem = entry.create_group("xpeem")
                xpeem.attrs["NX_class"] = "NXdata"
                xpeem.attrs["display_rotation_degrees_CCW"] = float(self.view_rotation_deg)
                xpeem.attrs["display_rotation_only_not_applied_to_data"] = True
                xpeem.attrs["signal"] = "data"
                xpeem.attrs["axes"] = np.array([axis_name.encode(), b"sample_y", b"sample_x"])
                xpeem.attrs["axis_is_energy"] = is_energy  # Legacy interoperability.
                xpeem.attrs["axis_type"] = axis_type
                xpeem.attrs["axis_units"] = self.axis_units if self.axis_verified else ""
                xpeem.attrs["axis_verified"] = bool(self.axis_verified)
                xpeem.attrs["axis_source_path"] = self.axis_hdf5_path
                xpeem.attrs["image_source_path"] = self.image_hdf5_path
                xpeem.attrs["axis_original_alias"] = self.axis_metadata.get("alias", "")
                xpeem.attrs["axis_original_long_name"] = self.axis_metadata.get("long_name", "")
                xpeem.attrs["axis_original_units"] = self.axis_metadata.get("original_units", "")
                xpeem.attrs[f"{axis_name}_indices"] = 0
                xpeem.attrs["sample_y_indices"] = 1
                xpeem.attrs["sample_x_indices"] = 2
                fout.attrs["default"] = "entry1"
                entry.attrs["default"] = "xpeem"

                dset = xpeem.create_dataset(
                    "data",
                    data=stack,
                    dtype=stack.dtype,
                    compression="gzip",
                    compression_opts=4,
                    shuffle=True,
                )
                dset.attrs["long_name"] = "Processed XPEEM image stack"
                dset.attrs["dimension_order"] = f"{axis_name},y,x"
                dset.attrs["preserves_nan"] = True

                e = xpeem.create_dataset(axis_name, data=energy)
                e.attrs["units"] = self.axis_units if self.axis_verified else ""
                e.attrs["axis"] = 0
                e.attrs["axis_type"] = axis_type
                e.attrs["axis_verified"] = bool(self.axis_verified)

                sy = xpeem.create_dataset("sample_y", data=sample_y)
                sy.attrs["units"] = "pixel"
                sy.attrs["axis"] = 1

                sx = xpeem.create_dataset("sample_x", data=sample_x)
                sx.attrs["units"] = "pixel"
                sx.attrs["axis"] = 2

                xpeem.create_dataset(
                    "count_time",
                    data=np.full(stack.shape[0], np.nan, dtype=np.float32),
                )
                xpeem.create_dataset(
                    "stxm_scan_type", data=np.bytes_("sample image")
                )

                processing = entry.create_group("processing")
                processing.attrs["NX_class"] = "NXprocess"
                processing.create_dataset(
                    "program", data=np.bytes_(f"XPEEM Viewer v{__version__}")
                )
                processing.create_dataset(
                    "note",
                    data=np.bytes_(
                        "Current GUI working stack saved in its native dtype; "
                        "NaNs and subpixel-interpolated values are preserved."
                    ),
                )

                source_name = (
                    os.path.basename(self.filename)
                    if getattr(self, "filename", None)
                    else "unknown"
                )
                processing.create_dataset(
                    "source_file", data=np.bytes_(source_name)
                )

                if self.i0_spectrum is not None:
                    i0_ds = processing.create_dataset(
                        "I0_spectrum", data=np.asarray(self.i0_spectrum, dtype=np.float32)
                    )
                    i0_ds.attrs["description"] = "Mean I0 spectrum from selected background polygon"
                    if self.i0_vertices is not None:
                        processing.create_dataset(
                            "I0_polygon_xy_pixels",
                            data=np.asarray(self.i0_vertices, dtype=np.float32),
                        )
                    if self.i0_normalization_mode is not None:
                        processing.attrs["I0_normalization"] = self.i0_normalization_mode

                if self.drift_shifts is not None:
                    shifts = np.asarray(self.drift_shifts, dtype=np.float64)
                    if shifts.shape == (stack.shape[0], 2):
                        ds = processing.create_dataset(
                            "drift_shifts_yx_pixels", data=shifts
                        )
                        ds.attrs["columns"] = np.array([b"y_shift", b"x_shift"])
                        if self.drift_reference_idx is not None:
                            processing.attrs["drift_reference_slice"] = int(
                                self.drift_reference_idx
                            )
                        if self.drift_algorithm is not None:
                            processing.attrs["drift_algorithm"] = self.drift_algorithm
                        for key, value in self.drift_details.items():
                            processing.attrs[f"drift_{key}"] = value

            with h5py.File(save_path, "r") as check:
                saved = check["entry1/xpeem/data"]
                if saved.shape != stack.shape or saved.dtype != stack.dtype:
                    raise ValueError("Saved stack shape or dtype does not match.")
                for i in range(stack.shape[0]):
                    if not np.array_equal(saved[i], stack[i], equal_nan=True):
                        raise ValueError(f"Saved frame {i} differs from working data.")
                if not np.array_equal(check[f"entry1/xpeem/{axis_name}"][()], energy, equal_nan=True):
                    raise ValueError("Saved axis differs from working axis.")
                if _axis_text(check["entry1/xpeem"].attrs.get("axis_type")) != axis_type:
                    raise ValueError("Saved axis type differs from selected type.")
                if bool(check["entry1/xpeem"].attrs.get("axis_verified", False)) != bool(self.axis_verified):
                    raise ValueError("Saved axis verification flag differs.")
            self.last_directory = os.path.dirname(save_path)
            self.settings.setValue("last_directory", self.last_directory)
            self.metadata_label.setText(
                f"Processed stack saved:\n{save_path}\n"
                f"Shape: {stack.shape}; dtype: {stack.dtype}\n"
                "This file can be loaded back with Load HDF5 / NXS."
            )
            QMessageBox.information(
                self,
                "Processed stack saved",
                "The current stack was saved as HDF5 in its native dtype.\n\n"
                "Subpixel values and NaN borders are preserved, and the file "
                "can be loaded back into this GUI.",
            )

        except Exception as exc:
            QMessageBox.critical(
                self,
                "HDF5 save error",
                f"Could not save the processed stack:\n{exc}",
            )

    def save_for_axis(self):
        """Use the same precision-preserving NXdata layout for both exports."""
        self.save_processed_stack_hdf5()

    def apply_crop(self):
        if self.crop_rect and self.data is not None:
            xmin, xmax, ymin, ymax = self.crop_rect
            if self.slice_type == "energy":
                self.data = self.data[:, ymin:ymax, xmin:xmax]
            elif self.slice_type == "x":
                self.data = self.data[ymin:ymax, :, xmin:xmax]
            elif self.slice_type == "y":
                self.data = self.data[ymin:ymax, xmin:xmax, :]

            self.processing_history.append(
                f"spatial crop: x={xmin}:{xmax}, y={ymin}:{ymax}")
            # Stored ROI vertices use coordinates in the *previous* image.
            self._clear_saved_roi_overlays()
            # Update the frame slider and image after cropping.
            self.energy_slider.setMaximum(self.data.shape[0] - 1)
            self.update_image()
            self.metadata_label.setText("Data cropped to selected ROI.")

    def remove_norm(self):
        from PIL import Image  # Only import when needed

        tiff_path, _ = QFileDialog.getOpenFileName(
            self, "Open TIFF Image", self.last_directory, "TIFF Files (*.tif *.tiff)"
        )
        if not tiff_path:
            return

        try:
            tiff_image = Image.open(tiff_path)
            tiff_array = np.array(tiff_image)

            # Ensure the TIFF image matches the spatial dimensions
            if self.data is None:
                self.metadata_label.setText("Load an HDF5 file first.")
                return

            if tiff_array.shape != self.data.shape[1:]:
                self.metadata_label.setText(
                    f"TIFF shape {tiff_array.shape} does not match data shape {self.data.shape[1:]}."
                )
                return

            # Divide the TIFF image from each energy slice
            # Avoid division by zero in the normalization image.
            denom = tiff_array.astype(np.float32)
            denom[denom == 0] = np.nan
            self.data = self.data.astype(np.float32) / denom[np.newaxis, :, :]
            self.processing_history.append(
                f"spatial TIFF division: {os.path.basename(tiff_path)}")
            self.last_normalized_image = self.data[self.energy_slider.value()].copy()
            self.save_tiff_button.setEnabled(True)
            self.metadata_label.setText(
                "Normalization applied to all slices. "
                "Use 'Save TIFF Image' to export the displayed normalized slice."
            )
            self._display_range = None
            self.update_image()  # Refresh image view

        except Exception as e:
            self.metadata_label.setText(f"Error loading TIFF: {str(e)}")

    def sum_stack_and_save_tiff(self):
        """
        Sum all images in the currently loaded stack along the first
        (energy/image) axis and save the result as a 32-bit float TIFF.

        NaNs from the circular PEEM mask or drift correction are ignored.
        Pixels that are NaN in every frame remain NaN in the summed image.
        """
        if self.data is None:
            QMessageBox.warning(
                self, "No data", "Please load an HDF5 image stack first."
            )
            return

        stack = np.asarray(self.data, dtype=np.float32)

        if stack.ndim != 3:
            QMessageBox.warning(
                self,
                "Invalid stack",
                f"Expected a 3D stack (images, y, x), found {stack.shape}.",
            )
            return

        valid_count = np.sum(np.isfinite(stack), axis=0)
        summed_image = np.nansum(stack, axis=0, dtype=np.float64).astype(np.float32)
        summed_image[valid_count == 0] = np.nan

        # Display the result before asking where to save it.
        self.ax_image.clear()
        self._show_stack_image(summed_image)
        self._redraw_saved_roi_overlays()
        self.ax_image.set_title(
            f"Sum of {stack.shape[0]} frames | view {self.view_rotation_deg:+.2f}°")
        self.canvas.draw_idle()

        self.metadata_label.setText(
            f"Summed {stack.shape[0]} images from the current stack. "
            "Choose a filename to save the 32-bit TIFF."
        )

        if hasattr(self, "filename") and self.filename:
            stem = Path(self.filename).stem
            default_name = f"{stem}_sum_{stack.shape[0]}images.tif"
        else:
            default_name = f"xpeem_sum_{stack.shape[0]}images.tif"

        self._save_float_tiff(summed_image, default_name)

    def _save_float_tiff(self, array, default_name):
        """Save a 2D array as a 32-bit floating-point TIFF."""
        if array is None:
            return
        arr = np.asarray(array, dtype=np.float32)
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save TIFF Image",
            os.path.join(self.last_directory, default_name),
            "TIFF Files (*.tif *.tiff)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith((".tif", ".tiff")):
            file_path += ".tif"
        Image.fromarray(arr, mode="F").save(file_path)
        self.last_directory = os.path.dirname(file_path)
        self.settings.setValue("last_directory", self.last_directory)
        self.metadata_label.setText(f"32-bit TIFF saved to:\n{file_path}")

    def save_current_tiff(self):
        """
        Export the currently displayed energy image as a 32-bit float TIFF.
        This preserves normalized values rather than rescaling them to 8/16 bit.
        """
        if self.data is None:
            QMessageBox.warning(self, "No data", "Please load a data stack first.")
            return

        if self.slice_type != "energy":
            QMessageBox.information(
                self,
                "Energy image required",
                "TIFF export currently saves an energy image. "
                "Move the energy slider or display an energy slice first.",
            )
            return

        idx = self.energy_slider.value()
        image = self.data[idx, :, :]
        if self.energy is not None and len(self.energy) > idx:
            default_name = f"xpeem_{self.energy[idx]:.2f}eV_normalized.tif"
        else:
            default_name = f"xpeem_slice_{idx:04d}_normalized.tif"
        self._save_float_tiff(image, default_name)

    def _load_2d_tiff(self, title):
        path, _ = QFileDialog.getOpenFileName(
            self, title, self.last_directory, "TIFF Files (*.tif *.tiff)"
        )
        if not path:
            return None, None
        try:
            arr = np.asarray(Image.open(path), dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Expected a 2D TIFF, found shape {arr.shape}.")
            self.last_directory = os.path.dirname(path)
            self.settings.setValue("last_directory", self.last_directory)
            return arr, path
        except Exception as exc:
            QMessageBox.critical(self, "TIFF error", f"Could not load TIFF:\n{exc}")
            return None, None

    def align_cl_cr_and_save_stack(self):
        """
        Load normalized CL and CR TIFF images, register CR to CL using
        translation-only subpixel phase correlation, preview the result,
        and save a two-frame 32-bit TIFF stack.

        Frame 0 = CL reference
        Frame 1 = CR aligned to CL
        """
        cl, cl_path = self._load_2d_tiff("Load normalized CL TIFF image")
        if cl is None:
            return

        cr, cr_path = self._load_2d_tiff("Load normalized CR TIFF image")
        if cr is None:
            return

        if cl.shape != cr.shape:
            QMessageBox.warning(
                self,
                "Shape mismatch",
                f"CL shape {cl.shape} does not match CR shape {cr.shape}.",
            )
            return

        try:
            cl_reg = self._registration_image(cl)
            cr_reg = self._registration_image(cr)

            shift_yx, error, phasediff = phase_cross_correlation(
                cl_reg,
                cr_reg,
                upsample_factor=20,
            )

            cr_aligned = ndi_shift(
                cr.astype(np.float32),
                shift=shift_yx,
                order=1,
                mode="constant",
                cval=np.nan,
                prefilter=False,
            )

        except Exception as exc:
            QMessageBox.critical(
                self,
                "CL/CR alignment failed",
                f"Could not align the two TIFF images:\n{exc}",
            )
            return

        self.aligned_cl_cr_stack = np.stack(
            [cl.astype(np.float32), cr_aligned.astype(np.float32)],
            axis=0,
        )
        self.cl_cr_shift = np.asarray(shift_yx, dtype=float)

        # Preview the aligned CR image.
        self.ax_image.clear()
        self.ax_image.imshow(cr_aligned, cmap="gray", origin="lower")
        self.ax_image.set_title(
            f"CR aligned to CL: dy={shift_yx[0]:.3f}, dx={shift_yx[1]:.3f} px"
        )

        # Preview residual difference CL - aligned CR.
        self.ax_spectrum.clear()
        difference = cl.astype(np.float32) - cr_aligned
        finite = difference[np.isfinite(difference)]
        if finite.size:
            self.ax_spectrum.hist(finite, bins=100)
        self.ax_spectrum.set_title("CL − aligned CR difference distribution")
        self.ax_spectrum.set_xlabel("Intensity difference")
        self.ax_spectrum.set_ylabel("Pixels")
        self.canvas.draw_idle()
        self.spectrum_canvas.draw_idle()

        self.metadata_label.setText(
            "CL/CR alignment calculated.\n"
            f"CL reference: {os.path.basename(cl_path)}\n"
            f"CR moving: {os.path.basename(cr_path)}\n"
            f"Applied CR shift: dy={shift_yx[0]:.3f}, "
            f"dx={shift_yx[1]:.3f} pixels"
        )

        reply = QMessageBox.question(
            self,
            "Save aligned CL/CR stack",
            f"Calculated CR → CL shift:\n"
            f"dy = {shift_yx[0]:.3f} pixels\n"
            f"dx = {shift_yx[1]:.3f} pixels\n\n"
            "Save the aligned two-image TIFF stack?\n\n"
            "Frame 0 = CL reference\n"
            "Frame 1 = aligned CR",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return

        default_name = "CL_CR_aligned_stack.tif"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save aligned CL/CR TIFF stack",
            os.path.join(self.last_directory, default_name),
            "TIFF Files (*.tif *.tiff)",
        )
        if not file_path:
            return

        if not file_path.lower().endswith((".tif", ".tiff")):
            file_path += ".tif"

        try:
            # Pillow supports multi-page floating-point TIFFs through save_all.
            frame_cl = Image.fromarray(
                self.aligned_cl_cr_stack[0].astype(np.float32), mode="F"
            )
            frame_cr = Image.fromarray(
                self.aligned_cl_cr_stack[1].astype(np.float32), mode="F"
            )

            frame_cl.save(
                file_path,
                save_all=True,
                append_images=[frame_cr],
                compression="tiff_deflate",
                description=(
                    "XPEEM aligned CL/CR stack; "
                    "frame 0=CL reference; frame 1=CR aligned to CL; "
                    f"CR shift dy={shift_yx[0]:.6f}px, dx={shift_yx[1]:.6f}px"
                ),
            )

            self.last_directory = os.path.dirname(file_path)
            self.settings.setValue("last_directory", self.last_directory)
            self.metadata_label.setText(
                f"Aligned CL/CR TIFF stack saved:\n{file_path}\n"
                f"Frame 0 = CL; Frame 1 = aligned CR; "
                f"shift dy={shift_yx[0]:.3f}, dx={shift_yx[1]:.3f} px"
            )

        except Exception as exc:
            QMessageBox.critical(
                self,
                "TIFF save error",
                f"Could not save the aligned TIFF stack:\n{exc}",
            )

    def run_xmcd_analysis(self):
        """Calculate XMCD from an aligned 2-frame TIFF stack or separate CL/CR TIFFs."""
        box = QMessageBox(self)
        box.setWindowTitle("XMCD Analysis")
        box.setText("Choose the XMCD input:")
        stack_btn = box.addButton("Load aligned CL/CR TIFF stack", QMessageBox.AcceptRole)
        separate_btn = box.addButton("Load separate CL and CR TIFFs", QMessageBox.ActionRole)
        cancel_btn = box.addButton(QMessageBox.Cancel)
        box.exec()

        clicked = box.clickedButton()
        if clicked is None or clicked == cancel_btn:
            return

        if clicked == stack_btn:
            stack_path, _ = QFileDialog.getOpenFileName(
                self, "Load aligned CL/CR TIFF stack",
                self.last_directory, "TIFF Files (*.tif *.tiff)"
            )
            if not stack_path:
                return
            try:
                with Image.open(stack_path) as img:
                    n_frames = getattr(img, "n_frames", 1)
                    if n_frames != 2:
                        QMessageBox.warning(
                            self, "Invalid TIFF stack",
                            f"The TIFF contains {n_frames} frame(s). XMCD expects exactly 2:\n"
                            "Frame 0 = CL\nFrame 1 = aligned CR"
                        )
                        return
                    img.seek(0)
                    cl = np.asarray(img, dtype=np.float32).copy()
                    img.seek(1)
                    cr = np.asarray(img, dtype=np.float32).copy()
                self.last_directory = os.path.dirname(stack_path)
                self.settings.setValue("last_directory", self.last_directory)
                source_text = (f"Aligned stack: {os.path.basename(stack_path)}\n"
                               "Frame 0 = CL; Frame 1 = aligned CR")
            except Exception as exc:
                QMessageBox.critical(self, "TIFF stack error",
                                     f"Could not read the TIFF stack:\n{exc}")
                return
        else:
            cl, cl_path = self._load_2d_tiff("Load normalized CL TIFF image")
            if cl is None:
                return
            cr, cr_path = self._load_2d_tiff("Load normalized CR TIFF image")
            if cr is None:
                return
            source_text = (f"CL: {os.path.basename(cl_path)}\n"
                           f"CR: {os.path.basename(cr_path)}")

        if cl.ndim != 2 or cr.ndim != 2 or cl.shape != cr.shape:
            QMessageBox.warning(
                self, "Invalid XMCD input",
                f"CL and CR must be matching 2D images.\nCL: {cl.shape}\nCR: {cr.shape}"
            )
            return

        cl = np.asarray(cl, dtype=np.float32)
        cr = np.asarray(cr, dtype=np.float32)
        denominator = cl + cr
        valid = (np.isfinite(cl) & np.isfinite(cr) &
                 (np.abs(denominator) > np.finfo(np.float32).eps))

        xmcd = np.full(cl.shape, np.nan, dtype=np.float32)
        xmcd[valid] = (cl[valid] - cr[valid]) / denominator[valid]
        self.xmcd_image = xmcd

        finite = xmcd[np.isfinite(xmcd)]
        if finite.size == 0:
            QMessageBox.warning(self, "XMCD calculation",
                                "No finite XMCD pixels could be calculated.")
            return

        max_abs = float(np.nanmax(np.abs(finite)))
        if not np.isfinite(max_abs) or max_abs == 0:
            max_abs = 1.0

        if hasattr(self, "_xmcd_colorbar") and self._xmcd_colorbar is not None:
            try:
                self._xmcd_colorbar.remove()
            except Exception:
                pass
            self._xmcd_colorbar = None

        self.ax_image.clear()
        im = self.ax_image.imshow(xmcd, cmap="seismic", origin="lower",
                                  vmin=-max_abs, vmax=max_abs)
        self.ax_image.set_title("XMCD asymmetry: (CL - CR) / (CL + CR)")
        self._xmcd_colorbar = self.canvas.figure.colorbar(
            im, ax=self.ax_image, fraction=0.046, pad=0.04
        )
        self._xmcd_colorbar.set_label("XMCD asymmetry")

        self.ax_spectrum.clear()
        self.ax_spectrum.hist(finite, bins=100)
        self.ax_spectrum.set_title("XMCD asymmetry distribution")
        self.ax_spectrum.set_xlabel("(CL - CR) / (CL + CR)")
        self.ax_spectrum.set_ylabel("Pixels")
        self.canvas.draw_idle()
        self.spectrum_canvas.draw_idle()

        self.metadata_label.setText(
            f"XMCD analysis\n{source_text}\nValid pixels: {finite.size}"
        )

        reply = QMessageBox.question(
            self, "Save XMCD TIFF",
            "XMCD analysis is complete.\n\nSave the XMCD asymmetry image as a 32-bit TIFF?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if reply != QMessageBox.Yes:
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save XMCD TIFF",
            os.path.join(self.last_directory, "XMCD_asymmetry.tif"),
            "TIFF Files (*.tif *.tiff)"
        )
        if not save_path:
            return
        if not save_path.lower().endswith((".tif", ".tiff")):
            save_path += ".tif"

        try:
            Image.fromarray(xmcd.astype(np.float32), mode="F").save(save_path)
            self.last_directory = os.path.dirname(save_path)
            self.settings.setValue("last_directory", self.last_directory)
            self.metadata_label.setText(f"XMCD TIFF saved:\n{save_path}\n{source_text}")
        except Exception as exc:
            QMessageBox.critical(self, "XMCD save error",
                                 f"Could not save the XMCD TIFF:\n{exc}")

    def cluster_cube(self, data_cube, n_clusters=4):
        E, Y, X = data_cube.shape
        flat_data = data_cube.reshape(E, -1).T  # shape: (Y*X, E)

        # Find valid (non-NaN) pixels
        valid_mask = ~np.isnan(flat_data).any(axis=1)
        flat_data_valid = flat_data[valid_mask]

        # Normalize (zero mean, unit variance) to focus on shape
        flat_data_valid = flat_data_valid.astype(np.float32)
        flat_data_norm = (
            flat_data_valid - flat_data_valid.mean(axis=1, keepdims=True)
        ) / (flat_data_valid.std(axis=1, keepdims=True) + 1e-8)

        # UMAP dimensionality reduction
        scaled = StandardScaler().fit_transform(flat_data_norm)
        # embedding = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=42).fit_transform(scaled)
        embedding = umap.UMAP(n_neighbors=30, min_dist=0.1).fit_transform(scaled)
        # KMeans clustering
        labels = KMeans(n_clusters=n_clusters, random_state=42).fit_predict(embedding)

        # Create a full label image, initialized with -1
        label_img = np.full((Y * X,), -1, dtype=np.int32)
        label_img[valid_mask] = labels
        label_img = label_img.reshape(Y, X)

        # Average spectra per cluster (using the original, non-normalized spectra)
        mean_spectra = []
        for i in range(n_clusters):
            cluster_indices = labels == i
            if np.any(cluster_indices):
                mean_spectra.append(flat_data_valid[cluster_indices].mean(axis=0))
            else:
                mean_spectra.append(np.zeros(E))
        mean_spectra = np.array(mean_spectra)

        return label_img, mean_spectra

    def save_clustered_spectra(self):
        if (
            hasattr(self, "cluster_results")
            and self.cluster_results is not None
            and np.size(self.cluster_results) > 0
        ):
            spectra_to_save = self.cluster_results
            spectra_type = "Clustered Spectra"
        elif (
            hasattr(self, "pca_components")
            and self.pca_components is not None
            and np.size(self.pca_components) > 0
        ):
            spectra_to_save = self.pca_components
            spectra_type = "PCA Components"
        else:
            self.metadata_label.setText("No spectra (cluster or PCA) to save.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, f"Save {spectra_type}", self.last_directory, "Text Files (*.txt)"
        )
        if file_path:
            self.last_directory = os.path.dirname(file_path)
            with open(file_path, "w") as f:
                f.write(
                    f"# Energy (eV), {spectra_type.replace(' ', '_')}_1, {spectra_type.replace(' ', '_')}_2, ...\n"
                )
                for i in range(len(self.energy)):
                    line = f"{self.energy[i]:.4f}"
                    for spectrum in spectra_to_save:
                        line += f", {spectrum[i]:.6f}"
                    f.write(line + "\n")
            self.metadata_label.setText(f"{spectra_type} saved to {file_path}")


if __name__ == "__main__":
    # Reuse an existing QApplication if IPython/Spyder already created one.
    # Always run the Qt event loop for this standalone viewer.  This prevents
    # the window/dialogs from appearing only when the IPython session exits.
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    try:
        window = HDF5Viewer()
        window.showMaximized()
        window.raise_()
        window.activateWindow()
        app.exec()
    except Exception as e:
        print(f"Error: {e}")
