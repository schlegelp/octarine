import ctypes
import math
import sys

import numpy as np
import pygfx as gfx

from functools import wraps
from pathlib import Path

from . import utils

# Qt bindings each ship their own copy of the Qt libraries under the same
# names, so only one of them can be loaded into a given process - whichever
# got there first is what every later binding is resolved against.
OTHER_QT_BINDINGS = ("PyQt6", "PyQt5", "PySide2")

try:
    from PySide6 import QtWidgets, QtCore, QtGui
except ModuleNotFoundError:
    raise ModuleNotFoundError(
        "Showing controls requires PySide6. Please install it via:\n `pip install PySide6`."
    ) from None
except ImportError as e:
    # PySide6 is installed but will not load. By far the most likely reason is
    # that another binding beat it to it (see above), which otherwise surfaces
    # as a bare "symbol not found" naming libraries the caller never asked for.
    clashing = [name for name in OTHER_QT_BINDINGS if name in sys.modules]
    if not clashing:
        raise
    raise ImportError(
        f"Showing controls requires PySide6, but {' and '.join(clashing)} "
        "is already loaded in this process and the two cannot share it. "
        "Import octarine's controls before anything that uses another Qt "
        f"binding, or run without {' / '.join(clashing)}.\n\nPySide6 said: {e}"
    ) from e

# N.B. this must come after the import above - it pulls in PySide6 itself and
# would pre-empt the friendly error message with a bare ImportError
from .anim_controls import AnimationControlsMixin  # noqa: E402

# TODOs:
# - add custom legend formatting (e.g. "{object.name}")
# - show type of object in legend
# - add dropdown to manipulate all selected objects
# - highlight object in legend when hovered over in scene
# - make legend tabbed (QTabWidget)


def connect_color_picker(func):
    """Decorator to mark this controls as the active color picker target.

    On some backends (notably macOS) Qt uses a shared native color dialog.
    We therefore route color events through a class-level dispatcher and
    update the active controls instance whenever a color action is triggered.
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        """Wrapper to activate this controls for subsequent color events."""
        Controls._active_color_controls = self
        return func(self, *args, **kwargs)

    return wrapper


def fix_native_color_picker(picker, qcolor):
    """Re-set the native macOS color panel's color as a proper sRGB color.

    Qt's Cocoa dialog helper hands QColors to the shared NSColorPanel via
    ``colorWithCalibratedRed`` (Generic RGB, gamma 1.8), so sRGB values
    display noticeably washed-out (e.g. #1F77B4 shows as #238BC1). After the
    dialog is shown, overwrite the panel's color with the same components
    tagged as sRGB. No-op off macOS, for non-native dialogs and on failure.
    """
    if sys.platform != "darwin" or qcolor is None:
        return
    if picker.testOption(QtWidgets.QColorDialog.DontUseNativeDialog):
        return
    try:
        c_void_p, c_double = ctypes.c_void_p, ctypes.c_double
        objc = ctypes.CDLL("/usr/lib/libobjc.dylib")
        objc.objc_getClass.restype = c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]

        def send(restype, receiver, sel, *args, argtypes=()):
            fn = ctypes.cast(
                objc.objc_msgSend,
                ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes),
            )
            return fn(receiver, objc.sel_registerName(sel), *args)

        # Messaging nil is a safe no-op, so a missing class/panel falls through.
        panel = send(c_void_p, objc.objc_getClass(b"NSColorPanel"), b"sharedColorPanel")
        color = send(
            c_void_p,
            objc.objc_getClass(b"NSColor"),
            b"colorWithSRGBRed:green:blue:alpha:",
            qcolor.redF(),
            qcolor.greenF(),
            qcolor.blueF(),
            qcolor.alphaF(),
            argtypes=[c_double] * 4,
        )
        if not panel or not color:
            return
        # The panel change echoes back into the dialog; keep it from
        # dispatching a (no-op) set_color.
        picker.blockSignals(True)
        send(None, panel, b"setColor:", color, argtypes=[c_void_p])
        picker.blockSignals(False)
    except Exception:
        pass


# Fallback for a swatch whose object has no usable color (e.g. per-vertex)
_BLACK_CSS = gfx.Color("k").css


def set_swatch_color(button, css):
    """Paint a legend color swatch, skipping the restyle if nothing changed.

    `css` is a CSS color string, as `gfx.Color.css` hands out. `setStyleSheet`
    is not cheap - it re-polishes the widget's style - so a swatch remembers
    what it was last painted with and skips the call when nothing moved.
    """
    style = f"background-color: {css}"
    if button._swatch_css == style:
        return
    button.setStyleSheet(style)
    button._swatch_css = style


def next_numbered_file(directory, prefix="screenshot", suffix=".png", digits=4):
    """Return the next free ``<prefix>_0001<suffix>`` in `directory`.

    Numbering continues past the highest number already in there, so nothing
    that is on disk gets overwritten - and files deleted in between do not get
    their number re-used either.

    """
    highest = 0
    for path in directory.glob(f"{prefix}_*{suffix}"):
        number = path.name[len(prefix) + 1 : -len(suffix)]
        if number.isdigit():
            highest = max(highest, int(number))
    return directory / f"{prefix}_{highest + 1:0{digits}d}{suffix}"


def set_viewer_stale(func):
    """Decorator to set the viewer stale after a function call."""

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        self.viewer._render_stale = True
        return func(self, *args, **kwargs)

    return wrapper


class _LegendRow:
    """What the legend knows about one of its rows.

    `state` is a snapshot of everything the row displays, so a refresh can skip
    the rows that have not changed (see `Controls._entry_state`). `filter_key`
    and `member_keys` are the lower-cased names `Controls.filter_legend`
    matches on, kept here rather than rebuilt for every row on every keystroke.
    """

    __slots__ = ("widget", "is_group", "filter_key", "member_keys", "state")

    def __init__(self, widget, is_group, filter_key):
        self.widget = widget
        self.is_group = is_group
        self.filter_key = filter_key
        self.member_keys = ()
        self.state = None


def _member_filter_keys(members):
    """`(lower-cased name, member key)` pairs for `filter_legend` to match on."""
    return tuple((str(member).lower(), str(member)) for member in members)


class Controls(AnimationControlsMixin, QtWidgets.QWidget):
    _shared_color_picker = None
    _active_color_controls = None

    # Point-size slider for scatter visuals. Point sizes span orders of
    # magnitude - a handful of pixels with `size_space="screen"` but arbitrarily
    # small or large in world/model space - so instead of a fixed range the
    # slider maps its (integer) ticks logarithmically onto
    # [size / _SIZE_SPAN, size * _SIZE_SPAN], anchored on the visual's size when
    # the popup opens. That puts the current size in the middle of the slider
    # and gives the same relative control at any magnitude.
    _SIZE_TICKS = 100
    _SIZE_SPAN = 10.0
    _SIZE_FALLBACK = 2.0  # anchor to fall back on if the size is zero/invalid

    # Number of new legend rows from which on it is worth hiding the list to
    # insert them - see `Controls._refresh_legend`. Hiding and re-showing the
    # list costs ~0.05 ms per row already in it, while inserting into a
    # visible list costs ~0.0005 ms per new row per row already in it, which
    # puts the break-even between 85 and 150 new rows fairly independently of
    # how long the legend already is. Taking the hidden path too early is the
    # more expensive mistake, so round down.
    _LEGEND_BULK_INSERT = 100

    def __init__(self, viewer, width=300, height=400):
        super().__init__()
        self.viewer = viewer
        self.setWindowTitle("Controls")
        self.resize(width, height)

        # Non-modal file dialogs we have open (see `Controls.open_file_dialog`)
        self._file_dialogs = []

        self.tab_layout = QtWidgets.QVBoxLayout()
        self.setLayout(self.tab_layout)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setTabPosition(QtWidgets.QTabWidget.West)
        self.tabs.setMovable(True)

        self.tab_layout.addWidget(self.tabs)

        self.tab1 = QtWidgets.QWidget()
        self.tab2 = QtWidgets.QWidget()
        self.tab3 = QtWidgets.QWidget()
        self.tab4 = QtWidgets.QWidget()
        self.tab5 = QtWidgets.QWidget()
        self.tab1_layout = QtWidgets.QVBoxLayout()
        self.tab2_layout = QtWidgets.QVBoxLayout()
        self.tab3_layout = QtWidgets.QVBoxLayout()
        self.tab4_layout = QtWidgets.QVBoxLayout()
        self.tab5_layout = QtWidgets.QVBoxLayout()
        self.tab1.setLayout(self.tab1_layout)
        self.tab2.setLayout(self.tab2_layout)
        self.tab3.setLayout(self.tab3_layout)
        self.tab4.setLayout(self.tab4_layout)
        self.tab5.setLayout(self.tab5_layout)

        self.tabs.addTab(self.tab1, "Legend")
        self.tabs.addTab(self.tab2, "Controls")
        self.tabs.addTab(self.tab3, "Screenshot")
        self.tabs.addTab(self.tab4, "Effects")
        self.tabs.addTab(self.tab5, "Animation")

        # self.btn_layout = QtWidgets.QVBoxLayout()
        # self.setLayout(self.btn_layout)

        # # Build legend
        # self.build_gui()

        # Legend bookkeeping: an entry id onto what we know about its row, so
        # adding, removing and refreshing rows is a dict lookup rather than a
        # scan of the whole list. See `_LegendRow`.
        self._legend_rows = {}
        # Row size hints and the compact height of grouped rows force a layout
        # pass to compute but are the same for every row, so cache them.
        self._legend_row_hint = None
        self._legend_member_height = None
        # Legend refreshes are coalesced onto the event loop - see
        # `Controls.update_legend`.
        self._legend_dirty = False
        # Hover filters queued while rows are built - see
        # `_install_hover_highlight`.
        self._pending_hover_installs = []
        self._legend_timer = QtCore.QTimer(self)
        self._legend_timer.setSingleShot(True)
        self._legend_timer.setInterval(0)
        self._legend_timer.timeout.connect(self.flush_legend)

        # Build gui
        self.build_legend_gui()
        self.build_controls_gui()
        self.build_screenshot_gui()
        self.build_effects_gui()
        self.build_animation_gui()

        # Populate legend
        self.update_legend()

        # This determines the target for color changes
        self.active_objects = None
        self.active_volume = None

        self.color_picker = self._get_shared_color_picker()

        # Register as the viewer's panel (unless it already has one) so it can
        # push updates - the legend, the occlusion radius - to us
        if viewer.controls is None:
            viewer._controls = self

    def showEvent(self, event):
        """Re-layout legend rows whenever the window is (re)shown.

        Rows added while the window was hidden keep the pre-show viewport
        width, clipping the visibility checkbox and color button off the right
        edge until the view lays out its item widgets again (e.g. on resize).
        """
        super().showEvent(event)
        # Refreshes are skipped while we are hidden, so catch up now.
        self.flush_legend()
        QtCore.QTimer.singleShot(0, self.legend.doItemsLayout)

    def changeEvent(self, event):
        """Drop the cached row metrics when they stop being representative."""
        if event.type() in (QtCore.QEvent.FontChange, QtCore.QEvent.StyleChange):
            self._legend_row_hint = None
            self._legend_member_height = None
        super().changeEvent(event)

    @classmethod
    def _get_shared_color_picker(cls):
        """Return the shared QColorDialog instance used by all controls."""
        if cls._shared_color_picker is None:
            picker = QtWidgets.QColorDialog()
            picker.setOption(QtWidgets.QColorDialog.ShowAlphaChannel, on=True)
            picker.currentColorChanged.connect(cls._dispatch_color_changed)
            picker.colorSelected.connect(cls._dispatch_color_selected)
            cls._shared_color_picker = picker
        return cls._shared_color_picker

    @classmethod
    def _dispatch_color_changed(cls, color):
        """Forward color changes to the currently active controls instance."""
        active_controls = cls._active_color_controls
        if active_controls is not None:
            active_controls.set_color(color)

    @classmethod
    def _dispatch_color_selected(cls, *args):
        """Reset active selection for the currently active controls instance."""
        active_controls = cls._active_color_controls
        if active_controls is not None:
            active_controls.reset_active_objects()

    def build_legend_gui(self):
        """Build the legend GUI."""
        # Add a search box on top of the legend. Searches both group names and
        # individual entries; see `filter_legend` for the behavior.
        self.legend_filter = QtWidgets.QLineEdit()
        self.legend_filter.setPlaceholderText("Filter legend…")
        self.legend_filter.setClearButtonEnabled(True)
        self.legend_filter.setToolTip("Search groups and entries")
        self.legend_filter.textChanged.connect(self.filter_legend)
        self.tab1_layout.addWidget(self.legend_filter)

        # Add legend (i.e. a list widget)
        self.legend = self.create_legend()

        # Add the dropdown to action all selected objects
        self.sel_action = QtWidgets.QPushButton(text="Action")
        self.sel_action_menu = QtWidgets.QMenu(self)
        self.sel_action_menu.addAction("Invert Visibility")
        self.sel_action_menu.actions()[-1].triggered.connect(self.invert_visibility)
        self.sel_action_menu.addAction("Hide All")
        self.sel_action_menu.actions()[-1].triggered.connect(self.hide_all)
        self.sel_action_menu.addAction("Show All")
        self.sel_action_menu.actions()[-1].triggered.connect(self.show_all)
        self.sel_action_menu.addAction("Delete All")
        self.sel_action_menu.actions()[-1].triggered.connect(self.delete_all)
        self.sel_action_menu.addAction("Select All")
        self.sel_action_menu.actions()[-1].triggered.connect(self.select_all)
        self.sel_action_menu.addAction("Clear Selection")
        self.sel_action_menu.actions()[-1].triggered.connect(self.select_none)
        self.sel_action_menu.addAction("Invert Selection")
        self.sel_action_menu.actions()[-1].triggered.connect(self.invert_selection)
        self.sel_action_menu.addAction("Hide selected")
        self.sel_action_menu.actions()[-1].triggered.connect(self.hide_selected)
        self.sel_action_menu.addAction("Show selected")
        self.sel_action_menu.actions()[-1].triggered.connect(self.show_selected)
        self.sel_action_menu.addAction("Delete selected")
        self.sel_action_menu.actions()[-1].triggered.connect(self.delete_selected)
        self.sel_action_menu.addAction("Color selected")
        self.sel_action_menu.actions()[-1].triggered.connect(self.color_selected)
        self.sel_action.setMenu(self.sel_action_menu)
        self.tab1_layout.addWidget(self.sel_action)

    def build_controls_gui(self):
        """Build the legend GUI."""

        # Add dropdown to determine what's happening on hover
        self.on_hover_label = QtWidgets.QLabel("On Hover:")
        self.tab2_layout.addWidget(self.on_hover_label)
        self.on_hover_dropdown = QtWidgets.QComboBox()
        self.on_hover_dropdown.addItems(["Nothing", "Highlight"])
        self.on_hover_dropdown.setToolTip(
            "Action to perform when hovering over an object."
        )
        self.on_hover_dropdown.currentIndexChanged.connect(
            lambda x: setattr(
                self.viewer,
                "on_hover",
                self.on_hover_dropdown.currentText().lower()
                if self.on_hover_dropdown.currentText() != "Nothing"
                else None,
            )
        )
        self.tab2_layout.addWidget(self.on_hover_dropdown)

        # Add dropdown to determine what's happening on double click
        self.on_dclick_label = QtWidgets.QLabel("On Double Click:")
        self.tab2_layout.addWidget(self.on_dclick_label)
        self.on_dclick_dropdown = QtWidgets.QComboBox()
        self.on_dclick_dropdown.addItems(["Nothing", "Hide", "Remove", "Select"])
        self.on_dclick_dropdown.setToolTip(
            "Action to perform when double clicking on an object."
        )
        self.on_dclick_dropdown.currentIndexChanged.connect(
            lambda x: setattr(
                self.viewer,
                "on_double_click",
                self.on_dclick_dropdown.currentText().lower()
                if self.on_dclick_dropdown.currentText() != "Nothing"
                else None,
            )
        )
        self.tab2_layout.addWidget(self.on_dclick_dropdown)

        # Horizontal divider
        self.tab2_layout.addWidget(QHLine())

        # Add button to toggle wireframe
        self.mesh_wireframe_checkbox = QtWidgets.QCheckBox("Wireframe")
        self.mesh_wireframe_checkbox.setChecked(False)

        # Add button to toggle flat shading
        self.mesh_flat_checkbox = self.create_checkbox(
            "Flat Shading", self.tab2_layout, gfx.Mesh, "material.flat_shading"
        )

        # Add button to toggle wireframe
        self.mesh_wireframe_checkbox = QtWidgets.QCheckBox("Wireframe")
        self.mesh_wireframe_checkbox.setChecked(False)

        def set_wireframe(*args):
            for vis in self.viewer.scene.children:
                if isinstance(vis, gfx.Mesh):
                    vis.material.wireframe = self.mesh_wireframe_checkbox.isChecked()

        self.mesh_wireframe_checkbox.toggled.connect(set_wireframe)
        self.tab2_layout.addWidget(self.mesh_wireframe_checkbox)

        # Add button to toggle FPS
        self.fps_checkbox = QtWidgets.QCheckBox("Show FPS")
        self.fps_checkbox.setChecked(self.viewer._show_fps)

        self.fps_checkbox.toggled.connect(
            lambda x: setattr(
                self.viewer,
                "show_fps",
                self.fps_checkbox.isChecked(),
            )
        )
        self.tab2_layout.addWidget(self.fps_checkbox)

        # Add button to toggle merging
        self.merge_checkbox = QtWidgets.QCheckBox("Merge Objects")
        self.merge_checkbox.setToolTip(
            "Draw objects that agree on their material as a single object, "
            "which is much faster for scenes of many small objects. They stay "
            "individually addressable; settings a merged object cannot hold "
            "per object - a silhouette, a matcap, a blend mode - take that "
            "object back out of the merge."
        )
        self.merge_checkbox.setChecked(bool(self.viewer.merge))
        self.merge_checkbox.toggled.connect(
            lambda x: (setattr(self.viewer, "merge", x), self.sync_merge_status())
        )
        self.tab2_layout.addWidget(self.merge_checkbox)

        # ... and a readout of what it is currently saving
        self.merge_status_label = QtWidgets.QLabel("")
        self.merge_status_label.setWordWrap(True)
        self.merge_status_label.setToolTip(
            "How many objects the canvas holds, against how many objects the "
            "renderer actually has to walk - the number merging brings down."
        )
        self.merge_status_label.setEnabled(False)  # a readout, not a control
        self.tab2_layout.addWidget(self.merge_status_label)
        self.sync_merge_status()

        # Horizontal divider
        self.tab2_layout.addWidget(QHLine())

        # Add controls to adjust ambient light
        self.ambient_light_checkbox = QtWidgets.QCheckBox("Ambient Light")
        self.ambient_light_checkbox.setChecked(True)

        def toggle_ambient_light(*args):
            for vis in self.viewer.scene.children:
                if isinstance(vis, gfx.AmbientLight):
                    vis.visible = self.ambient_light_checkbox.isChecked()
                    self.viewer._render_stale = True

        self.ambient_light_checkbox.toggled.connect(toggle_ambient_light)
        self.tab2_layout.addWidget(self.ambient_light_checkbox)

        self.ambient_light_slider = self.create_slider(
            "Intensity",
            0,
            10,
            gfx.AmbientLight,
            "intensity",
            step=0.01,
            parent_layout=self.tab2_layout,
        )

        # Add checkbox to link the light to the camera
        self.headlight_checkbox = QtWidgets.QCheckBox("Headlight")
        self.headlight_checkbox.setToolTip(
            "Link the light to the camera such that objects are always lit "
            "from the front. If unchecked, the lights are fixed in space."
        )
        self.headlight_checkbox.setChecked(self.viewer.headlight)
        self.headlight_checkbox.toggled.connect(
            lambda x: setattr(self.viewer, "headlight", x)
        )
        self.tab2_layout.addWidget(self.headlight_checkbox)

        # Horizontal divider
        self.tab2_layout.addWidget(QHLine())

        # Add dropdown to pick a background
        self.build_background_dropdown()

        # Horizontal divider
        self.tab2_layout.addWidget(QHLine())

        # Add dropdown to determine render mode
        self.render_mode_label = QtWidgets.QLabel("Render trigger:")
        self.tab2_layout.addWidget(self.render_mode_label)
        self.render_mode_dropdown = QtWidgets.QComboBox()
        self.render_mode_dropdown.setToolTip(
            "Set trigger for re-rendering the scene. See documentation for details."
        )
        self.render_mode_dropdown.addItems(["Continuous", "Reactive", "Active Window"])
        self.render_mode_dropdown.setItemData(
            0, "Continuously render the scene.", QtCore.Qt.ToolTipRole
        )
        self.render_mode_dropdown.setItemData(
            1,
            "Render only when the scene changes.",
            QtCore.Qt.ToolTipRole,
        )
        self.render_mode_dropdown.setItemData(
            2, "Render only when the window is active.", QtCore.Qt.ToolTipRole
        )
        render_trigger_vals = ["continuous", "reactive", "active_window"]
        self.render_mode_dropdown.currentIndexChanged.connect(
            lambda x: setattr(
                self.viewer,
                "render_trigger",
                render_trigger_vals[self.render_mode_dropdown.currentIndex()],
            )
        )
        # Set default item to whatever the currently set render trigger is
        self.render_mode_dropdown.setCurrentIndex(
            render_trigger_vals.index(self.viewer.render_trigger)
        )
        self.tab2_layout.addWidget(self.render_mode_dropdown)

        # This would make it so the legend does not stretch when
        # we resize the window vertically
        self.tab2_layout.addStretch(1)

    def build_background_dropdown(self):
        """Build the dropdown for picking a background gradient."""
        self.background_label = QtWidgets.QLabel("Background:")
        self.tab2_layout.addWidget(self.background_label)

        self.background_dropdown = QtWidgets.QComboBox()
        self.background_dropdown.setToolTip(
            'Use a radial ("studio") gradient as background instead of a plain color.'
        )

        labels, self._background_values, current = utils.background_options(self.viewer)
        self.background_dropdown.addItems(labels)
        self.background_dropdown.setItemData(
            0,
            "Plain, single-color background - see `Viewer.set_bgcolor()`.",
            QtCore.Qt.ToolTipRole,
        )
        if len(labels) == 1:
            # Only the plain background, i.e. the custom shaders are missing
            self.background_dropdown.setEnabled(False)
        else:
            from .shaders import BACKGROUND_PRESETS

            for i, value in enumerate(self._background_values):
                if isinstance(value, str):  # i.e. a preset, not "Custom"
                    self.background_dropdown.setItemData(
                        i,
                        BACKGROUND_PRESETS[value]["description"],
                        QtCore.Qt.ToolTipRole,
                    )

        # Reflect the background that's currently in place. Note that this
        # must happen before connecting the signal below.
        self.background_dropdown.setCurrentIndex(current)

        def set_background(index):
            self.viewer.set_bg_gradient(self._background_values[index])
            self.viewer._render_stale = True

        self.background_dropdown.currentIndexChanged.connect(set_background)
        self.tab2_layout.addWidget(self.background_dropdown)

    def build_screenshot_gui(self):
        """Build the GUI for the screenshot tab."""
        # Checkbox for transparent background
        self.screenshot_alpha_checkbox = QtWidgets.QCheckBox("Transparent")
        self.screenshot_alpha_checkbox.setChecked(True)
        self.screenshot_alpha_checkbox.setToolTip(
            "Hide the background to export a transparent PNG."
        )
        self.tab3_layout.addWidget(self.screenshot_alpha_checkbox)

        # Horizontal divider
        self.tab3_layout.addWidget(QHLine())

        # Show the current (physical) canvas size, i.e. what the screenshot
        # size will be unless a custom size is set below
        self.screenshot_current_size_label = QtWidgets.QLabel("")
        # Allow wrapping so the label does not add to the tab's minimum width
        self.screenshot_current_size_label.setWordWrap(True)
        self.screenshot_current_size_label.setToolTip(
            "Size of the screenshot unless a custom size is set below. This is "
            "the canvas size times the render pixel ratio."
        )
        self.tab3_layout.addWidget(self.screenshot_current_size_label)
        self._update_screenshot_size_label()

        # The canvas emits no resize signal we could hook into, so poll
        # (cheap; skipped entirely while the tab is not visible)
        self._screenshot_size_timer = QtCore.QTimer(self)
        self._screenshot_size_timer.setInterval(500)
        self._screenshot_size_timer.timeout.connect(self._update_screenshot_size_label)
        self._screenshot_size_timer.start()

        # Checkbox + spinboxes for a custom screenshot size
        (
            self.screenshot_size_checkbox,
            self.screenshot_width_spinbox,
            self.screenshot_height_spinbox,
        ) = self.create_size_widgets(
            self.tab3_layout,
            "Render the screenshot at a custom size. The canvas is temporarily "
            "resized during the capture.",
        )
        # Grey out the current-size label while it is overridden
        self.screenshot_size_checkbox.toggled.connect(
            lambda checked: self.screenshot_current_size_label.setEnabled(not checked)
        )

        # Horizontal divider
        self.tab3_layout.addWidget(QHLine())

        # Filename + browse button
        self.tab3_layout.addWidget(QtWidgets.QLabel("File:"))
        self.screenshot_filename_edit = QtWidgets.QLineEdit("screenshot.png")
        self.screenshot_filename_edit.setToolTip(
            "File to write. Point this at a folder instead and screenshots are "
            "collected in there as screenshot_0001.png, screenshot_0002.png, ..."
        )
        self.screenshot_browse_button = QtWidgets.QPushButton("Browse...")
        self.screenshot_browse_menu = QtWidgets.QMenu(self)
        self.screenshot_browse_menu.addAction("File...")
        self.screenshot_browse_menu.actions()[-1].triggered.connect(
            self._screenshot_browse
        )
        self.screenshot_browse_menu.addAction("Folder...")
        self.screenshot_browse_menu.actions()[-1].triggered.connect(
            self._screenshot_browse_folder
        )
        self.screenshot_browse_button.setMenu(self.screenshot_browse_menu)

        filename_layout = QtWidgets.QHBoxLayout()
        filename_layout.addWidget(self.screenshot_filename_edit)
        filename_layout.addWidget(self.screenshot_browse_button)
        self.tab3_layout.addLayout(filename_layout)

        # Save + copy-to-clipboard buttons; stacked vertically to keep
        # the tab's minimum width small
        self.screenshot_save_button = QtWidgets.QPushButton("Save screenshot")
        self.screenshot_save_button.clicked.connect(self._save_screenshot)
        self.tab3_layout.addWidget(self.screenshot_save_button)
        self.screenshot_clipboard_button = QtWidgets.QPushButton("Copy to clipboard")
        self.screenshot_clipboard_button.clicked.connect(self._screenshot_to_clipboard)
        self.tab3_layout.addWidget(self.screenshot_clipboard_button)

        # Label for transient status messages (e.g. "Saved ...")
        self.screenshot_status_label = QtWidgets.QLabel("")
        self.screenshot_status_label.setWordWrap(True)
        self.tab3_layout.addWidget(self.screenshot_status_label)

        # This would make it so the widgets do not stretch when
        # we resize the window vertically
        self.tab3_layout.addStretch(1)

    def sync_merge_status(self):
        """Bring the merge toggle and its readout in line with the viewer.

        Both because the toggle is not the only way merging gets switched on
        (`Viewer.merge` can be set from code, and `Viewer.merge_objects` merges
        on request) and because the readout follows objects being added and
        removed. Called from the legend refresh, which already runs on every
        such change.

        """
        stats = self.viewer.merge_stats

        # N.B. signals blocked: this is a display-only sync, and letting it
        # emit `toggled` would re-apply the setting the viewer already has -
        # which for `merge=False` means unmerging the canvas on every refresh.
        self.merge_checkbox.blockSignals(True)
        self.merge_checkbox.setChecked(bool(self.viewer.merge))
        self.merge_checkbox.blockSignals(False)

        if not stats.merged:
            text = f"{stats.objects} objects, not merged"
        else:
            text = f"{stats.objects} objects drawn as {stats.visuals}"
            if stats.split_outs:
                text += f" ({stats.split_outs} split out)"
        self.merge_status_label.setText(text)

    def _update_screenshot_size_label(self):
        """Refresh the label showing the current canvas (=screenshot) size."""
        # `isVisible` also covers the controls window itself being hidden
        if self.screenshot_current_size_label.text() and not self.tab3.isVisible():
            return
        try:
            # The renderer snapshot comes out at logical size x pixel ratio
            w, h = self.viewer.size
            ratio = self.viewer.renderer.pixel_ratio
        except Exception:
            return
        w, h = int(round(w * ratio)), int(round(h * ratio))
        self.screenshot_current_size_label.setText(f"Current size: {w} x {h} px")

    def _screenshot_kwargs(self):
        """Collect screenshot options from the GUI."""
        return dict(
            alpha=self.screenshot_alpha_checkbox.isChecked(),
            **self._size_kwargs(
                self.screenshot_size_checkbox,
                self.screenshot_width_spinbox,
                self.screenshot_height_spinbox,
            ),
        )

    def _screenshot_browse(self):
        """Open a file dialog to pick the screenshot filename."""
        self.open_file_dialog(
            "Save screenshot",
            self.screenshot_filename_edit.setText,
            initial=self.screenshot_filename_edit.text() or "screenshot.png",
            filters=["PNG image (*.png)"],
            default_suffix="png",
        )

    def _screenshot_browse_folder(self):
        """Open a dialog to pick a folder to collect screenshots in."""
        current = Path(
            self.screenshot_filename_edit.text().strip() or "screenshot.png"
        ).expanduser()
        self.open_file_dialog(
            "Folder to collect screenshots in",
            self.screenshot_filename_edit.setText,
            initial=current if current.is_dir() else current.parent,
            directory=True,
        )

    def _screenshot_target(self):
        """Resolve the filename box to the file to write - `None` if it's empty.

        A folder collects numbered screenshots (`screenshot_0001.png`,
        `screenshot_0002.png`, ...) rather than being written to as a file.

        """
        filename = self.screenshot_filename_edit.text().strip()
        if not filename:
            return None

        path = Path(filename).expanduser()
        if path.is_dir():
            return next_numbered_file(path)
        # `Viewer.screenshot` always writes a PNG - name it accordingly
        if path.suffix != ".png":
            path = path.parent / f"{path.name}.png"
        return path

    def _save_screenshot(self):
        """Save a screenshot with the current GUI settings."""
        path = self._screenshot_target()
        if path is None:
            self._set_screenshot_status("Please choose a filename.")
            return

        try:
            self.viewer.screenshot(filename=path, **self._screenshot_kwargs())
        except Exception as e:
            self._set_screenshot_status(f"Error: {e}")
            return

        self._set_screenshot_status(f"Saved {path.resolve()}")

    def _screenshot_to_clipboard(self):
        """Copy a screenshot to the system clipboard."""
        try:
            im = self.viewer.screenshot(filename=None, **self._screenshot_kwargs())
        except Exception as e:
            self._set_screenshot_status(f"Error: {e}")
            return

        im = np.ascontiguousarray(im)
        h, w = im.shape[:2]
        qimg = QtGui.QImage(im.data, w, h, w * 4, QtGui.QImage.Format_RGBA8888)
        # The QImage merely wraps the numpy buffer - copy so the clipboard
        # owns the data even after `im` is garbage-collected
        QtWidgets.QApplication.clipboard().setImage(qimg.copy())
        self._set_screenshot_status(f"Copied {w}x{h} image to clipboard.")

    def _set_screenshot_status(self, text, timeout=5000):
        """Show a transient status message in the screenshot tab."""
        self.set_status(self.screenshot_status_label, text, timeout=timeout)

    @staticmethod
    def set_status(label, text, timeout=5000):
        """Show a message on `label`, cleared again after `timeout` ms.

        Pass ``timeout=None`` for a message that stays until it is replaced
        (e.g. "Recording...").

        """
        label.setText(text)
        label.setToolTip(text)
        # Tag the message so that a clear scheduled for an earlier one does not
        # wipe whatever has come in since
        status_id = getattr(label, "_status_id", 0) + 1
        label._status_id = status_id

        if not text or timeout is None:
            return

        def clear():
            if getattr(label, "_status_id", None) == status_id:
                label.setText("")
                label.setToolTip("")

        QtCore.QTimer.singleShot(timeout, clear)

    def open_file_dialog(
        self,
        title,
        on_selected,
        *,
        initial=None,
        filters=None,
        default_suffix=None,
        directory=False,
    ):
        """Ask for a file (or a directory) and report back through `on_selected`.

        Note that this deliberately does *not* use the static helpers
        (`QFileDialog.getSaveFileName` & co.): those are modal, i.e. they spin
        an event loop of their own until the user has picked something - and
        that nested loop does not survive every way of hosting the Qt event
        loop. Under IPython's Qt input hook, in particular, it is quit as soon
        as the prompt wants control back, so the dialog flashes up and vanishes
        again. Opening the dialog non-modally and taking the answer from a
        signal side-steps all of that.

        Parameters
        ----------
        title :         str
                        Window title.
        on_selected :   callable
                        Called with the chosen path (a str) - and not at all if
                        the user cancels.
        initial :       str | pathlib.Path, optional
                        File (or, with `directory`, folder) to start at.
        filters :       list of str, optional
                        Name filters, e.g. ``["PNG image (*.png)"]``.
        default_suffix : str, optional
                        Appended if the user types a name without an extension.
        directory :     bool
                        Ask for a directory rather than a file.

        """
        dialog = QtWidgets.QFileDialog(self, title)
        if directory:
            dialog.setFileMode(QtWidgets.QFileDialog.Directory)
            dialog.setOption(QtWidgets.QFileDialog.ShowDirsOnly, True)
            if initial:
                dialog.setDirectory(str(initial))
        else:
            dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptSave)
            if filters:
                dialog.setNameFilters(filters)
            if default_suffix:
                dialog.setDefaultSuffix(default_suffix)
            if initial:
                dialog.selectFile(str(initial))
        dialog.fileSelected.connect(on_selected)

        # A non-modal dialog is a window of its own and nothing else holds on
        # to it - park it here so it neither gets garbage-collected while open
        # nor left behind when the controls close
        self._file_dialogs.append(dialog)
        dialog.finished.connect(lambda *_: self._forget_file_dialog(dialog))
        dialog.open()
        return dialog

    def _forget_file_dialog(self, dialog):
        if dialog in self._file_dialogs:
            self._file_dialogs.remove(dialog)

    def close_file_dialogs(self):
        """Close any file dialogs this panel has open."""
        for dialog in list(self._file_dialogs):
            dialog.close()
        self._file_dialogs = []

    def create_size_widgets(self, layout, tooltip, minimum=1):
        """Add a "Custom size" checkbox plus width/height spinboxes to `layout`.

        The spinboxes start out at the viewer's current size and are only
        enabled while the checkbox is ticked. See `Controls._size_kwargs` for
        turning them back into screenshot/recording arguments.

        Returns
        -------
        (checkbox, width_spinbox, height_spinbox)

        """
        checkbox = QtWidgets.QCheckBox("Custom size")
        checkbox.setToolTip(tooltip)
        layout.addWidget(checkbox)

        width = QtWidgets.QSpinBox()
        width.setToolTip("Width in pixels.")
        height = QtWidgets.QSpinBox()
        height.setToolTip("Height in pixels.")
        for spinbox, value in zip((width, height), self.viewer.size):
            spinbox.setRange(minimum, 8192)
            spinbox.setValue(int(round(value)))
            spinbox.setEnabled(False)

        # One row per dimension - side by side they would dictate a fairly
        # large minimum width for the whole controls window
        size_layout = QtWidgets.QGridLayout()
        size_layout.addWidget(QtWidgets.QLabel("Width:"), 0, 0)
        size_layout.addWidget(width, 0, 1)
        size_layout.addWidget(QtWidgets.QLabel("Height:"), 1, 0)
        size_layout.addWidget(height, 1, 1)
        layout.addLayout(size_layout)

        checkbox.toggled.connect(width.setEnabled)
        checkbox.toggled.connect(height.setEnabled)

        return checkbox, width, height

    @staticmethod
    def _size_kwargs(checkbox, width, height):
        """Screenshot/recording arguments for `create_size_widgets`' state."""
        if not checkbox.isChecked():
            return {}
        # Without the pixel ratio the image would come out at the requested
        # size times the renderer's own ratio (e.g. 2 on HiDPI screens)
        return {"size": (width.value(), height.value()), "pixel_ratio": 1}

    def make_scrolling_tab(self, tab_layout, horizontal=False):
        """Put a tab's contents in a scroll area and return their layout.

        Without this a long tab dictates the minimum height of the whole
        controls window.

        """
        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        if not horizontal:
            scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll_area.setWidget(content)
        tab_layout.addWidget(scroll_area)
        return layout

    def add_effect_section(self, title, tooltip, checked=False, collapsible=True):
        """Add a collapsible section with an on/off checkbox to the effects tab.

        The effect's parameters (if any) go into `section.content_layout`.
        """
        if self.effects_layout.count():
            self.effects_layout.addWidget(QHLine())
        # N.B. the initial state goes through the constructor so that it
        # neither expands the section nor reaches the caller's own handler
        section = CollapsibleSection(title, checked=checked, collapsible=collapsible)
        section.checkbox.setToolTip(tooltip)
        self.effects_layout.addWidget(section)
        return section

    def build_effects_gui(self):
        """Build the GUI for the effects tab.

        Every effect gets its own collapsible section: the header carries the
        on/off checkbox and the parameters live in the (initially collapsed)
        body, so the tab stays a short list of effects.
        """
        # Expanded sections quickly add up to more than fits the window
        self.effects_layout = self.make_scrolling_tab(self.tab4_layout)

        # Most of the effects require octarine's custom shaders (pygfx >=
        # 0.17); if those are unavailable we show their controls greyed-out.
        try:
            from . import shaders  # noqa: F401

            shaders_available = True
        except ImportError:
            shaders_available = False

        # Each section below works the same way:
        # - Its widgets show the viewer's settings through a function in
        #   `self._effect_syncs`, which runs once at the end of the section and
        #   again whenever the viewer changes them (see `sync_effect`).
        # - A widget changes only its own setting: the rest is taken from what
        #   is in place, so that whatever was set via the API survives touching
        #   the panel - even settings it has no control for.
        # - Changes made while the widgets are being synced are not news, and
        #   are not sent back (`self._syncing`); changes the panel applies are
        #   not synced back to it (`self._applying`, see `_apply_effect`).

        self._effect_syncs = {}
        self._syncing = set()
        self._applying = set()

        def active(name, checkbox):
            """Whether a change to section `name` should go to the viewer."""
            return checkbox.isChecked() and name not in self._syncing

        value = self._slider_value
        selected = self._selected

        def enable(widgets, on):
            for widget in widgets:
                widget.setEnabled(on)

        def show_state(checkbox, widgets, on):
            """Show a section as on or off; returns `on`."""
            checkbox.setChecked(on)
            enable(widgets, on)
            return on

        def pass_kwargs(p, names):
            """The settings `names` as they are on pass `p`."""
            return {name: getattr(p, name) for name in names}

        def connect_toggle(name, checkbox, widgets, on, off, after=None):
            """Wire up a section's checkbox: (un)grey its widgets and - unless
            it is just being synced - call `on()` or `off()`."""

            def toggle(checked):
                enable(widgets, checked)
                if after is not None:
                    after()
                if name not in self._syncing:
                    (on if checked else off)()

            checkbox.toggled.connect(toggle)

        # --- Shadows ---
        # Shadows themselves come straight from pygfx and work without
        # octarine's custom shaders - those only widen the filter that softens
        # the edges (see `octarine.shaders.pcf`), and the viewer falls back to
        # pygfx' own if they are unavailable.
        self.shadows_section = self.add_effect_section(
            "Shadows",
            "Let objects cast shadows onto each other. Note that only meshes "
            "can receive shadows - lines and points cast them but are never "
            "shaded themselves.",
            checked=self.viewer.shadows,
            collapsible=False,  # nothing to tune
        )
        self.shadows_checkbox = self.shadows_section.checkbox
        self.shadows_checkbox.toggled.connect(
            lambda checked: "shadows" not in self._syncing
            and self._apply_effect("shadows", setattr, self.viewer, "shadows", checked)
        )
        self._effect_syncs["shadows"] = lambda: self.shadows_checkbox.setChecked(
            self.viewer.shadows
        )

        # --- Environment (image-based lighting) ---
        self.env_section = self.add_effect_section(
            "Environment",
            "Light the scene with a procedural environment map instead of "
            "with the lights alone: surfaces are lit from every direction "
            "and pick up reflections of their surroundings.",
            checked=getattr(self.viewer, "_env_map", None) is not None,
        )
        self.env_checkbox = self.env_section.checkbox

        env_presets = []
        if shaders_available:
            from .shaders import ENVIRONMENT_PRESETS

            env_presets = list(ENVIRONMENT_PRESETS)
        env_options = [(name.title(), name) for name in env_presets]

        self.env_dropdown = self.create_effect_dropdown(
            "Preset",
            [name for name, _ in env_options],
            0,
            self.env_section.content_layout,
        )
        if shaders_available:
            for i, name in enumerate(env_presets):
                self.env_dropdown.setItemData(
                    i, ENVIRONMENT_PRESETS[name]["description"], QtCore.Qt.ToolTipRole
                )

        self.env_background_checkbox = QtWidgets.QCheckBox("Show as background")
        self.env_background_checkbox.setToolTip(
            "Also use the environment as the background, so that the "
            "reflections and the backdrop agree."
        )
        self.env_section.content_layout.addWidget(self.env_background_checkbox)

        def env_kwargs(**changed):
            # The last `set_environment` call in full - including what the
            # panel has no control for - if there was one
            kwargs = dict(self.viewer._env_kwargs or {})
            if not kwargs:
                kwargs = dict(
                    preset=selected(env_options, self.env_dropdown),
                    rotation=value(self.env_rotation_slider),
                    roughness=value(self.env_roughness_slider),
                    metalness=value(self.env_metalness_slider),
                    show_background=self.env_background_checkbox.isChecked(),
                )
            kwargs.update(changed)
            return kwargs

        def update_env(**changed):
            if active("env", self.env_checkbox):
                self._apply_effect(
                    "env", self.viewer.set_environment, **env_kwargs(**changed)
                )

        self.env_rotation_slider = self.create_effect_slider(
            "Rotation",
            min=0,
            max=360,
            step=5,
            value=0,
            parent_layout=self.env_section.content_layout,
            callback=lambda v: update_env(rotation=v),
        )
        self.env_roughness_slider = self.create_effect_slider(
            "Roughness",
            min=0.0,
            max=1.0,
            step=0.05,
            value=0.4,
            parent_layout=self.env_section.content_layout,
            callback=lambda v: update_env(roughness=v),
        )
        self.env_metalness_slider = self.create_effect_slider(
            "Metalness",
            min=0.0,
            max=1.0,
            step=0.05,
            value=0.0,
            parent_layout=self.env_section.content_layout,
            callback=lambda v: update_env(metalness=v),
        )

        env_widgets = (
            self.env_dropdown,
            self.env_background_checkbox,
            self.env_rotation_slider,
            self.env_roughness_slider,
            self.env_metalness_slider,
        )

        connect_toggle(
            "env",
            self.env_checkbox,
            env_widgets,
            # An environment that was switched off comes back as it was
            on=lambda: self._apply_effect(
                "env", self.viewer.set_environment, **env_kwargs()
            ),
            off=lambda: self._apply_effect("env", self.viewer.set_environment, None),
        )

        def sync_env():
            show_state(self.env_checkbox, env_widgets, self.viewer._env_map is not None)
            kwargs = self.viewer._env_kwargs
            if kwargs is None:
                return
            # An environment made from overrides has no preset to show
            if kwargs["preset"] in env_presets:
                self._show_option(env_options, self.env_dropdown, kwargs["preset"])
            self._show_value(self.env_rotation_slider, kwargs["rotation"])
            self._show_value(self.env_roughness_slider, kwargs["roughness"])
            self._show_value(self.env_metalness_slider, kwargs["metalness"])
            self.env_background_checkbox.setChecked(bool(kwargs["show_background"]))

        self.env_dropdown.currentIndexChanged.connect(
            lambda i: update_env(preset=env_options[i][1])
        )
        self.env_background_checkbox.toggled.connect(
            lambda c: update_env(show_background=c)
        )
        self._effect_syncs["env"] = sync_env

        # --- Eye-Dome Lighting ---
        edl_pass = self.viewer._edl_pass
        self.edl_section = self.add_effect_section(
            "Eye-Dome Lighting",
            "Enhance depth perception for complex geometries by darkening "
            "edges based on depth differences between neighboring pixels.",
            checked=edl_pass is not None and edl_pass.enabled,
        )
        self.edl_checkbox = self.edl_section.checkbox

        def update_edl(**changed):
            # `add_effect` only touches the parameters it is given
            if active("edl", self.edl_checkbox):
                self._apply_effect("edl", self.viewer.add_effect, "edl", **changed)

        self.edl_strength_slider = self.create_effect_slider(
            "Strength",
            min=0.0,
            max=200.0,
            step=0.1,
            value=5.0,
            parent_layout=self.edl_section.content_layout,
            callback=lambda v: update_edl(strength=v),
        )
        self.edl_radius_slider = self.create_effect_slider(
            "Radius",
            min=0.1,
            max=10.0,
            step=0.1,
            value=1.5,
            parent_layout=self.edl_section.content_layout,
            callback=lambda v: update_edl(radius=v),
        )
        self.edl_radius_slider.setToolTip("Sampling radius in pixels.")
        edl_widgets = (self.edl_strength_slider, self.edl_radius_slider)

        connect_toggle(
            "edl",
            self.edl_checkbox,
            edl_widgets,
            on=lambda: self._apply_effect(
                "edl",
                self.viewer.add_effect,
                "edl",
                strength=value(self.edl_strength_slider),
                radius=value(self.edl_radius_slider),
            ),
            off=lambda: self._apply_effect(
                "edl", self.viewer.add_effect, "edl", disable=True
            ),
        )

        def sync_edl():
            p = self.viewer._edl_pass
            if show_state(self.edl_checkbox, edl_widgets, p is not None and p.enabled):
                self._show_value(self.edl_strength_slider, p.strength)
                self._show_value(self.edl_radius_slider, p.radius)

        self._effect_syncs["edl"] = sync_edl

        # --- Ambient occlusion ---
        ao_pass = getattr(self.viewer, "_ao_pass", None)
        self.ao_section = self.add_effect_section(
            "Ambient Occlusion",
            "Darken creases, cavities and the points where objects touch by "
            "estimating how much of the surrounding hemisphere is blocked at "
            "each pixel. Optionally adds colour bleeding: light bounced off "
            "nearby surfaces, in their colour.",
            checked=ao_pass is not None and ao_pass.enabled,
        )
        self.ao_checkbox = self.ao_section.checkbox

        # The settings `ao_kwargs` reads off the pass, i.e. the ones the panel
        # has to keep when it changes another - and likewise for the other
        # sections below. N.B. the fallbacks on the widgets are what a section
        # starts from when switched on without a pass (also after
        # `add_effect(..., disable=True)`, which leaves the widgets as they
        # were and so brings back what was there).
        ao_names = ("intensity", "bias", "samples", "power", "bleed", "blur", "debug")

        def ao_kwargs(**changed):
            ao = self.viewer._ao_pass
            if ao is not None:
                kwargs = pass_kwargs(ao, ao_names)
                # `None` lets the viewer keep deriving the radius from the scene
                kwargs["radius"] = None if self.viewer._ao_auto_radius else ao.radius
            else:
                kwargs = dict(
                    # We only pin the radius once the user has picked one
                    radius=value(self.ao_radius_slider)
                    if self._ao_radius_touched
                    else None,
                    intensity=value(self.ao_intensity_slider),
                    bias=value(self.ao_bias_slider),
                    samples=int(value(self.ao_samples_slider)),
                    power=value(self.ao_power_slider),
                    bleed=value(self.ao_bleed_slider),
                    blur=self.ao_blur_checkbox.isChecked(),
                    debug=self.ao_debug_checkbox.isChecked(),
                )
            kwargs.update(changed)
            return kwargs

        def update_ao(**changed):
            # While the radius slider is being re-ranged its value is not news
            if active("ao", self.ao_checkbox) and not self._updating_ao_radius:
                self._apply_effect(
                    "ao", self.viewer.set_ambient_occlusion, **ao_kwargs(**changed)
                )

        def update_ao_radius(value):
            # Once the user has dialled in a radius we stop overriding it
            # with the scene-derived default (see `_fit_ao_radius_slider`)
            if not self._updating_ao_radius and "ao" not in self._syncing:
                self._ao_radius_touched = True
            update_ao(radius=value)

        # The radius is in world units, so - unlike the other parameters - its
        # slider has to be scaled to the scene; see `_fit_ao_radius_slider`
        self._updating_ao_radius = False
        self._ao_radius_touched = False
        ao_radius = self.viewer._default_ao_radius()

        self.ao_radius_slider = self.create_effect_slider(
            "Radius",
            # Tick 0 would be a radius of 0, which is not a thing
            min=ao_radius * 4 / 200,
            max=ao_radius * 4,
            step=ao_radius * 4 / 200,
            value=ao_radius,
            parent_layout=self.ao_section.content_layout,
            callback=update_ao_radius,
        )
        self.ao_radius_slider.setToolTip(
            "How far to look for occluders, in world units. Too small and the "
            "effect disappears, too large and it turns into a dark haze."
        )
        self.ao_intensity_slider = self.create_effect_slider(
            "Intensity",
            min=0.0,
            max=2.0,
            step=0.05,
            value=1.0,
            parent_layout=self.ao_section.content_layout,
            callback=lambda v: update_ao(intensity=v),
        )
        self.ao_intensity_slider.setToolTip(
            "Strength of the darkening, from 0 (no effect) to 1 (fully "
            "occluded pixels turn black)."
        )
        self.ao_bias_slider = self.create_effect_slider(
            "Bias",
            min=0.0,
            max=0.1,
            step=0.005,
            value=0.01,
            parent_layout=self.ao_section.content_layout,
            callback=lambda v: update_ao(bias=v),
        )
        self.ao_bias_slider.setToolTip(
            "Occluders closer to the surface than this - as a fraction of the "
            "radius - are ignored. Raise it if flat surfaces occlude "
            "themselves, lower it for more contrast in tight creases."
        )
        self.ao_samples_slider = self.create_effect_slider(
            "Samples",
            min=4,
            max=64,
            step=4,
            value=16,
            parent_layout=self.ao_section.content_layout,
            callback=lambda v: update_ao(samples=int(v)),
        )
        self.ao_samples_slider.setToolTip(
            "Number of hemisphere samples per pixel. More samples mean less "
            "noise at a higher rendering cost (and a shader recompile)."
        )
        self.ao_power_slider = self.create_effect_slider(
            "Power",
            min=0.2,
            max=4.0,
            step=0.1,
            value=1.0,
            parent_layout=self.ao_section.content_layout,
            callback=lambda v: update_ao(power=v),
        )
        self.ao_power_slider.setToolTip(
            "Values > 1 restrict the effect to the darkest areas, values < 1 "
            "spread it out."
        )
        self.ao_bleed_slider = self.create_effect_slider(
            "Bleed",
            min=0.0,
            max=2.0,
            step=0.05,
            value=0.0,
            parent_layout=self.ao_section.content_layout,
            callback=lambda v: update_ao(bleed=v),
        )
        self.ao_bleed_slider.setToolTip(
            "Colour bleeding: how much of the occluded light comes back "
            "bounced off nearby surfaces, in their colour. 0 turns it off, 1 "
            "gives all of it back. Best on larger surfaces, e.g. close-ups or "
            "objects on a floor."
        )

        # Blur + debug side by side - they are just two switches
        ao_checkbox_row = QtWidgets.QHBoxLayout()
        self.ao_blur_checkbox = QtWidgets.QCheckBox("Blur")
        self.ao_blur_checkbox.setToolTip(
            "Blur the occlusion to remove the sampling noise. Turning this "
            "off is mostly useful for debugging."
        )
        self.ao_blur_checkbox.setChecked(True)
        self.ao_blur_checkbox.toggled.connect(lambda c: update_ao(blur=c))
        ao_checkbox_row.addWidget(self.ao_blur_checkbox)
        self.ao_debug_checkbox = QtWidgets.QCheckBox("Debug")
        self.ao_debug_checkbox.setToolTip(
            "Render the occlusion itself as greyscale instead of darkening "
            "the scene. Useful for finding a radius that suits the scene."
        )
        self.ao_debug_checkbox.toggled.connect(lambda c: update_ao(debug=c))
        ao_checkbox_row.addWidget(self.ao_debug_checkbox)
        ao_checkbox_row.addStretch(1)
        self.ao_section.content_layout.addLayout(ao_checkbox_row)

        ao_widgets = (
            self.ao_radius_slider,
            self.ao_intensity_slider,
            self.ao_bias_slider,
            self.ao_samples_slider,
            self.ao_power_slider,
            self.ao_bleed_slider,
            self.ao_blur_checkbox,
            self.ao_debug_checkbox,
        )

        def ao_on():
            # The scene may well have grown since we built the slider
            self._fit_ao_radius_slider()
            # A pass that was merely switched off comes back as it was
            self._apply_effect("ao", self.viewer.set_ambient_occlusion, **ao_kwargs())

        connect_toggle(
            "ao",
            self.ao_checkbox,
            ao_widgets,
            on=ao_on,
            off=lambda: self._apply_effect(
                "ao", self.viewer.set_ambient_occlusion, False
            ),
        )

        def sync_ao():
            ao = self.viewer._ao_pass
            show_state(self.ao_checkbox, ao_widgets, ao is not None and ao.enabled)
            if ao is None:
                return
            self._ao_radius_touched = not self.viewer._ao_auto_radius
            self._fit_ao_radius_slider(ao.radius)
            self._show_value(self.ao_intensity_slider, ao.intensity)
            self._show_value(self.ao_bias_slider, ao.bias)
            self._show_value(self.ao_samples_slider, ao.samples)
            self._show_value(self.ao_power_slider, ao.power)
            self._show_value(self.ao_bleed_slider, ao.bleed)
            self.ao_blur_checkbox.setChecked(bool(ao.blur))
            self.ao_debug_checkbox.setChecked(ao.debug)

        self._effect_syncs["ao"] = sync_ao

        # --- Outline ---
        outline_pass = getattr(self.viewer, "_outline_pass", None)
        self.outline_section = self.add_effect_section(
            "Outline",
            "Draw a line around silhouettes and along creases, the way a "
            "technical illustration would. Makes overlapping objects of "
            "similar color readable as separate things.",
            checked=outline_pass is not None and outline_pass.enabled,
        )
        self.outline_checkbox = self.outline_section.checkbox

        # Just the three colors an outline is realistically drawn in (any
        # other set via the API gets a "Custom" entry); the opacity is a
        # slider of its own
        outline_colors = [("Black", "#000"), ("White", "#fff"), ("Grey", "#888")]

        def rgb_key(c):
            return gfx.Color(c).hex

        outline_names = (
            "color",
            "thickness",
            "depth_threshold",
            "normal_threshold",
            "debug",
        )

        def outline_kwargs(**changed):
            p = self.viewer._outline_pass
            if p is not None:
                kwargs = pass_kwargs(p, outline_names)
            else:
                color = selected(outline_colors, self.outline_color_dropdown)
                kwargs = dict(
                    color=(*gfx.Color(color).rgb, value(self.outline_opacity_slider)),
                    thickness=value(self.outline_thickness_slider),
                    depth_threshold=value(self.outline_depth_slider),
                    normal_threshold=value(self.outline_normal_slider),
                    debug=self.outline_debug_checkbox.isChecked(),
                )
            kwargs.update(changed)
            return kwargs

        def update_outline(**changed):
            if active("outline", self.outline_checkbox):
                self._apply_effect(
                    "outline", self.viewer.set_outline, **outline_kwargs(**changed)
                )

        def outline_rgb(color):
            """`color`, at the current opacity."""
            return (*gfx.Color(color).rgb, gfx.Color(outline_kwargs()["color"]).a)

        def outline_alpha(alpha):
            """The current color, at opacity `alpha`."""
            return (*gfx.Color(outline_kwargs()["color"]).rgb, alpha)

        self.outline_color_dropdown = self.create_effect_dropdown(
            "Color",
            [name for name, _ in outline_colors],
            0,
            self.outline_section.content_layout,
        )
        self.outline_opacity_slider = self.create_effect_slider(
            "Opacity",
            min=0.05,
            max=1.0,
            step=0.05,
            value=1.0,
            parent_layout=self.outline_section.content_layout,
            callback=lambda v: update_outline(color=outline_alpha(v)),
        )
        self.outline_thickness_slider = self.create_effect_slider(
            "Thickness",
            min=1,
            max=5,
            step=1,
            value=1,
            parent_layout=self.outline_section.content_layout,
            callback=lambda v: update_outline(thickness=v),
        )
        self.outline_depth_slider = self.create_effect_slider(
            "Depth",
            min=0.002,
            max=0.1,
            step=0.002,
            value=0.02,
            parent_layout=self.outline_section.content_layout,
            callback=lambda v: update_outline(depth_threshold=v),
        )
        self.outline_normal_slider = self.create_effect_slider(
            "Crease",
            min=0.0,
            max=1.0,
            step=0.05,
            value=0.3,
            parent_layout=self.outline_section.content_layout,
            callback=lambda v: update_outline(normal_threshold=v),
        )

        self.outline_debug_checkbox = QtWidgets.QCheckBox("Show edges only")
        self.outline_debug_checkbox.setToolTip(
            "Render the detected edges as white on black instead of drawing "
            "them over the scene. Useful for tuning the two thresholds."
        )
        self.outline_debug_checkbox.toggled.connect(
            lambda c: update_outline(debug=c)
        )
        self.outline_section.content_layout.addWidget(self.outline_debug_checkbox)

        outline_widgets = (
            self.outline_color_dropdown,
            self.outline_opacity_slider,
            self.outline_thickness_slider,
            self.outline_depth_slider,
            self.outline_normal_slider,
            self.outline_debug_checkbox,
        )

        connect_toggle(
            "outline",
            self.outline_checkbox,
            outline_widgets,
            on=lambda: self._apply_effect(
                "outline", self.viewer.set_outline, **outline_kwargs()
            ),
            off=lambda: self._apply_effect("outline", self.viewer.set_outline, False),
        )

        def sync_outline():
            p = self.viewer._outline_pass
            show_state(self.outline_checkbox, outline_widgets, p is not None and p.enabled)
            if p is None:
                return
            self._show_option(
                outline_colors, self.outline_color_dropdown, p.color.hex, key=rgb_key
            )
            self._show_value(self.outline_opacity_slider, p.color.a)
            self._show_value(self.outline_thickness_slider, p.thickness)
            self._show_value(self.outline_depth_slider, p.depth_threshold)
            self._show_value(self.outline_normal_slider, p.normal_threshold)
            self.outline_debug_checkbox.setChecked(p.debug)

        self.outline_color_dropdown.currentIndexChanged.connect(
            lambda i: update_outline(color=outline_rgb(outline_colors[i][1]))
        )
        self._effect_syncs["outline"] = sync_outline

        # --- Halo ---
        halo_pass = getattr(self.viewer, "_halo_pass", None)
        self.halo_section = self.add_effect_section(
            "Halo",
            "Paint a band of color behind objects, without drawing over the "
            "objects themselves. Makes thin or pale objects stand out - e.g. "
            "neurons on a white background - and shows which of two "
            "overlapping objects is in front.",
            checked=halo_pass is not None and halo_pass.enabled,
        )
        self.halo_checkbox = self.halo_section.checkbox

        # "Auto" takes each object's own color, darkened, and "None" draws no
        # halo on the background (e.g. for gaps only); the API takes any
        # color (see `Viewer.set_halo`), which gets a "Custom" entry
        halo_colors = [
            ("Black", "#000"),
            ("White", "#fff"),
            ("Grey", "#888"),
            ("Object color", "auto"),
            ("None", None),
        ]

        def is_rgba(c):
            """Whether `c` is an actual color, i.e. not "auto" or None."""
            # N.B. not `c == "auto"`: comparing a `gfx.Color` to a string
            # makes pygfx parse the string as a color
            return c is not None and not (isinstance(c, str) and c == "auto")

        def halo_key(c):
            return gfx.Color(c).hex if is_rgba(c) else c

        # In the order of `HALO_BEHIND`. (Without shaders the section is
        # greyed out, and this is never needed.)
        HALO_BEHIND = shaders.HALO_BEHIND if shaders_available else ()

        halo_names = (
            "color",
            "thickness",
            "softness",
            "depth_threshold",
            "behind",
            "debug",
        )

        def halo_kwargs(**changed):
            p = self.viewer._halo_pass
            if p is not None:
                kwargs = pass_kwargs(p, halo_names)
            else:
                color = selected(halo_colors, self.halo_color_dropdown)
                if is_rgba(color):
                    color = (*gfx.Color(color).rgb, value(self.halo_opacity_slider))
                kwargs = dict(
                    color=color,
                    thickness=value(self.halo_thickness_slider),
                    softness=value(self.halo_softness_slider),
                    behind=HALO_BEHIND[self.halo_behind_dropdown.currentIndex()],
                    debug=self.halo_debug_checkbox.isChecked(),
                )
            kwargs.update(changed)
            return kwargs

        def halo_choice(color):
            """A color picked from the dropdown, at the current opacity -
            or the slider's, if the current color ("auto", None) has none."""
            if not is_rgba(color):
                return color
            current = halo_kwargs()["color"]
            alpha = (
                gfx.Color(current).a
                if is_rgba(current)
                else value(self.halo_opacity_slider)
            )
            return (*gfx.Color(color).rgb, alpha)

        def halo_alpha(alpha):
            """The current color, at opacity `alpha`. (The slider is greyed
            out unless the current color is an actual color.)"""
            return (*gfx.Color(halo_kwargs()["color"]).rgb, alpha)

        def sync_opacity_enabled():
            # The opacity is part of the color, which "auto" and "None" do
            # not have
            self.halo_opacity_slider.setEnabled(
                self.halo_checkbox.isChecked() and is_rgba(halo_kwargs()["color"])
            )

        def update_halo(**changed):
            if active("halo", self.halo_checkbox):
                self._apply_effect(
                    "halo", self.viewer.set_halo, **halo_kwargs(**changed)
                )
            sync_opacity_enabled()

        self.halo_color_dropdown = self.create_effect_dropdown(
            "Color",
            [name for name, _ in halo_colors],
            0,
            self.halo_section.content_layout,
        )
        self.halo_opacity_slider = self.create_effect_slider(
            "Opacity",
            min=0.05,
            max=1.0,
            step=0.05,
            value=1.0,
            parent_layout=self.halo_section.content_layout,
            callback=lambda v: update_halo(color=halo_alpha(v)),
        )
        # The same range as the API, so that its values survive the round trip
        self.halo_thickness_slider = self.create_effect_slider(
            "Thickness",
            min=0.5,
            max=16,
            step=0.5,
            value=2,
            parent_layout=self.halo_section.content_layout,
            callback=lambda v: update_halo(thickness=v),
        )
        self.halo_softness_slider = self.create_effect_slider(
            "Softness",
            min=0.0,
            max=1.0,
            step=0.05,
            value=0.0,
            parent_layout=self.halo_section.content_layout,
            callback=lambda v: update_halo(softness=v),
        )
        self.halo_behind_dropdown = self.create_effect_dropdown(
            "Behind objects",
            ["Halo", "Gap", "Nothing"],
            0,
            self.halo_section.content_layout,
        )
        self.halo_behind_dropdown.setToolTip(
            "What to draw on objects further back, where another one passes "
            "in front: the halo, a gap (the background showing through), or "
            "nothing - which keeps dense scenes from filling up with halos."
        )
        self.halo_behind_dropdown.currentIndexChanged.connect(
            lambda i: update_halo(behind=HALO_BEHIND[i])
        )

        self.halo_debug_checkbox = QtWidgets.QCheckBox("Show halo only")
        self.halo_debug_checkbox.setToolTip(
            "Render the halo as white on black instead of drawing it over "
            "the scene."
        )
        self.halo_debug_checkbox.toggled.connect(lambda c: update_halo(debug=c))
        self.halo_section.content_layout.addWidget(self.halo_debug_checkbox)

        halo_widgets = (
            self.halo_color_dropdown,
            self.halo_opacity_slider,
            self.halo_thickness_slider,
            self.halo_softness_slider,
            self.halo_behind_dropdown,
            self.halo_debug_checkbox,
        )

        connect_toggle(
            "halo",
            self.halo_checkbox,
            halo_widgets,
            on=lambda: self._apply_effect("halo", self.viewer.set_halo, **halo_kwargs()),
            off=lambda: self._apply_effect("halo", self.viewer.set_halo, False),
            after=sync_opacity_enabled,  # depends on the color, too
        )

        def sync_halo():
            p = self.viewer._halo_pass
            show_state(self.halo_checkbox, halo_widgets, p is not None and p.enabled)
            if p is not None:
                self._show_option(
                    halo_colors, self.halo_color_dropdown, p.color, key=halo_key
                )
                if is_rgba(p.color):
                    self._show_value(self.halo_opacity_slider, p.color.a)
                self._show_value(self.halo_thickness_slider, p.thickness)
                self._show_value(self.halo_softness_slider, p.softness)
                self.halo_behind_dropdown.setCurrentIndex(HALO_BEHIND.index(p.behind))
                self.halo_debug_checkbox.setChecked(p.debug)
            sync_opacity_enabled()

        self.halo_color_dropdown.currentIndexChanged.connect(
            lambda i: update_halo(color=halo_choice(halo_colors[i][1]))
        )
        self._effect_syncs["halo"] = sync_halo

        # --- Hatching ---
        hatch_pass = getattr(self.viewer, "_hatching_pass", None)
        self.hatching_section = self.add_effect_section(
            "Hatching",
            "Redraw the shading of objects with lines or dots that get denser "
            "the darker the surface, like a pen-and-ink drawing. Keeps the "
            "shape of large, pale meshes readable in print, even in black "
            "and white.",
            checked=hatch_pass is not None and hatch_pass.enabled,
        )
        self.hatching_checkbox = self.hatching_section.checkbox

        hatch_styles = [("Lines", "lines"), ("Dots", "dots")]
        hatch_tones = [("Image brightness", "image"), ("Fixed light", "light")]
        # `None` keeps the objects' own colors; any other fill set via the API
        # gets a "Custom" entry
        hatch_fills = [("Object colors", None), ("White", "#ffffff")]

        def fill_key(c):
            # N.B. with alpha: a see-through white is not "White"
            return None if c is None else gfx.Color(c).hexa

        layout = self.hatching_section.content_layout
        self.hatching_style_dropdown = self.create_effect_dropdown(
            "Style", [name for name, _ in hatch_styles], 0, layout
        )
        self.hatching_tone_dropdown = self.create_effect_dropdown(
            "Tone", [name for name, _ in hatch_tones], 0, layout
        )
        self.hatching_fill_dropdown = self.create_effect_dropdown(
            "Fill", [name for name, _ in hatch_fills], 0, layout
        )

        hatching_names = ("style", "tone", "fill", "color", "spacing", "angle", "density")

        def hatching_kwargs(**changed):
            p = self.viewer._hatching_pass
            if p is not None:
                kwargs = pass_kwargs(p, hatching_names)
            else:
                kwargs = dict(
                    style=selected(hatch_styles, self.hatching_style_dropdown),
                    tone=selected(hatch_tones, self.hatching_tone_dropdown),
                    fill=selected(hatch_fills, self.hatching_fill_dropdown),
                    color=(0.0, 0.0, 0.0, value(self.hatching_opacity_slider)),
                    spacing=value(self.hatching_spacing_slider),
                    angle=value(self.hatching_angle_slider),
                    density=value(self.hatching_density_slider),
                )
            kwargs.update(changed)
            return kwargs

        def sync_angle_enabled():
            # Dots have no direction
            self.hatching_angle_slider.setEnabled(
                self.hatching_checkbox.isChecked()
                and hatching_kwargs()["style"] == "lines"
            )

        def update_hatching(**changed):
            if active("hatching", self.hatching_checkbox):
                self._apply_effect(
                    "hatching", self.viewer.set_hatching, **hatching_kwargs(**changed)
                )
            sync_angle_enabled()

        def hatching_opacity(alpha):
            # There is no control for the ink's color, only for its opacity
            return (*gfx.Color(hatching_kwargs()["color"]).rgb, alpha)

        self.hatching_opacity_slider = self.create_effect_slider(
            "Opacity",
            min=0.05,
            max=1.0,
            step=0.05,
            value=1.0,
            parent_layout=layout,
            callback=lambda v: update_hatching(color=hatching_opacity(v)),
        )
        self.hatching_spacing_slider = self.create_effect_slider(
            "Spacing",
            min=2,
            max=32,
            step=0.1,
            value=6,
            parent_layout=layout,
            callback=lambda v: update_hatching(spacing=v),
        )
        self.hatching_angle_slider = self.create_effect_slider(
            "Angle",
            min=0,
            max=180,
            step=1,
            value=45,
            parent_layout=layout,
            callback=lambda v: update_hatching(angle=v),
        )
        self.hatching_density_slider = self.create_effect_slider(
            "Density",
            min=0.0,
            max=3.0,
            step=0.05,
            value=1.0,
            parent_layout=layout,
            callback=lambda v: update_hatching(density=v),
        )

        hatching_widgets = (
            self.hatching_style_dropdown,
            self.hatching_tone_dropdown,
            self.hatching_fill_dropdown,
            self.hatching_opacity_slider,
            self.hatching_spacing_slider,
            self.hatching_angle_slider,
            self.hatching_density_slider,
        )

        connect_toggle(
            "hatching",
            self.hatching_checkbox,
            hatching_widgets,
            # A pass that was merely switched off comes back as it was
            on=lambda: self._apply_effect(
                "hatching", self.viewer.set_hatching, **hatching_kwargs()
            ),
            off=lambda: self._apply_effect("hatching", self.viewer.set_hatching, False),
            after=sync_angle_enabled,  # depends on the style, too
        )

        def sync_hatching():
            p = self.viewer._hatching_pass
            show_state(self.hatching_checkbox, hatching_widgets, p is not None and p.enabled)
            if p is not None:
                self._show_option(hatch_styles, self.hatching_style_dropdown, p.style)
                self._show_option(hatch_tones, self.hatching_tone_dropdown, p.tone)
                self._show_option(
                    hatch_fills, self.hatching_fill_dropdown, p.fill, key=fill_key
                )
                self._show_value(self.hatching_opacity_slider, p.color.a)
                self._show_value(self.hatching_spacing_slider, p.spacing)
                self._show_value(self.hatching_angle_slider, p.angle % 180)
                self._show_value(self.hatching_density_slider, p.density)
            sync_angle_enabled()

        self.hatching_style_dropdown.currentIndexChanged.connect(
            lambda i: update_hatching(style=hatch_styles[i][1])
        )
        self.hatching_tone_dropdown.currentIndexChanged.connect(
            lambda i: update_hatching(tone=hatch_tones[i][1])
        )
        self.hatching_fill_dropdown.currentIndexChanged.connect(
            lambda i: update_hatching(fill=hatch_fills[i][1])
        )
        self._effect_syncs["hatching"] = sync_hatching

        # --- Silhouette & subsurface scattering ---
        # Both are a single number on the meshes' materials; the strongest one
        # in the scene is what the panel shows
        def materials_of(cls_name, pinned=True):
            """The materials of class `cls_name` on the meshes in the scene -
            without those of pinned objects if `pinned=False`."""
            if not shaders_available:
                return
            cls = getattr(shaders, cls_name)
            for vis in self.viewer.scene.children:
                if not isinstance(vis, gfx.Mesh) or not isinstance(vis.material, cls):
                    continue
                if pinned or not getattr(vis, "_pinned", False):
                    yield vis.material

        def material_max(cls_name, attr):
            return max((getattr(m, attr) for m in materials_of(cls_name)), default=0.0)

        def material_section(name, title, tooltip, label, cls_name, attr, setter, rng):
            current = material_max(cls_name, attr)
            section = self.add_effect_section(title, tooltip, checked=current > 0)
            checkbox = section.checkbox
            lo, hi, step, default = rng
            slider = self.create_effect_slider(
                label,
                min=lo,
                max=hi,
                step=step,
                value=default,
                parent_layout=section.content_layout,
                callback=lambda v: active(name, checkbox)
                and self._apply_effect(name, setter, v),
            )

            connect_toggle(
                name,
                checkbox,
                (slider,),
                on=lambda: self._apply_effect(name, setter, value(slider)),
                off=lambda: self._apply_effect(name, setter, 0),
            )

            def sync():
                current = material_max(cls_name, attr)
                if show_state(checkbox, (slider,), current > 0):
                    self._show_value(slider, current)

            self._effect_syncs[name] = sync
            return section, checkbox, slider

        (
            self.silhouette_section,
            self.silhouette_checkbox,
            self.silhouette_slider,
        ) = material_section(
            "silhouette",
            "Silhouette",
            "Emphasize the edges/creases of meshes and make face-on regions "
            "transparent, giving an x-ray-like view of their outlines "
            "(same effect as Neuroglancer's 'silhouette' setting).",
            "Power",
            "SilhouetteMeshMaterial",
            "silhouette",
            self.viewer.set_silhouette,
            (0.5, 8.0, 0.1, 2.0),
        )
        (
            self.subsurface_section,
            self.subsurface_checkbox,
            self.subsurface_slider,
        ) = material_section(
            "subsurface",
            "Subsurface",
            "Let light bleed through meshes instead of stopping at the "
            "surface, so that backlit regions glow and shading eases into "
            "shadow - the look of skin, wax or thin neurites.",
            "Strength",
            "SubsurfaceMeshMaterial",
            "subsurface",
            self.viewer.set_subsurface,
            (0.1, 3.0, 0.1, 1.0),
        )

        # --- Matcap ---
        matcap_presets = []
        if shaders_available:
            from .shaders import MATCAP_PRESETS

            matcap_presets = list(MATCAP_PRESETS)
        matcap_options = [
            (name.replace("_", " ").title(), name) for name in matcap_presets
        ]

        self.matcap_section = self.add_effect_section(
            "Matcap",
            "Shade meshes with a picture of a shaded sphere, indexed by the "
            "surface normal, instead of with the scene's lights. Surface "
            "shape reads very well, but the shading turns with the camera.",
            checked=next(materials_of("MatcapMeshMaterial"), None) is not None,
        )
        self.matcap_checkbox = self.matcap_section.checkbox

        self.matcap_dropdown = self.create_effect_dropdown(
            "Preset",
            [name for name, _ in matcap_options],
            0,
            self.matcap_section.content_layout,
        )
        if shaders_available:
            for i, name in enumerate(matcap_presets):
                self.matcap_dropdown.setItemData(
                    i, MATCAP_PRESETS[name]["description"], QtCore.Qt.ToolTipRole
                )

        def set_matcap_tint(tint):
            # Straight on the materials, which leaves everything else about
            # the matcap - including any overrides set via the API - alone.
            # Like the viewer's own matcap calls, it leaves pinned objects be.
            for material in materials_of("MatcapMeshMaterial", pinned=False):
                material.tint = tint
            self.viewer._render_stale = True

        self.matcap_tint_slider = self.create_effect_slider(
            "Tint",
            min=0.0,
            max=1.0,
            step=0.05,
            value=1.0,
            parent_layout=self.matcap_section.content_layout,
            callback=lambda v: active("matcap", self.matcap_checkbox)
            and set_matcap_tint(v),
        )
        self.matcap_tint_slider.setToolTip(
            "How much of an object's own color tints the matcap: 0 lets the "
            "matcap's colors win, 1 keeps objects distinguishable."
        )
        matcap_widgets = (self.matcap_dropdown, self.matcap_tint_slider)

        def apply_matcap_preset(*args):
            if not active("matcap", self.matcap_checkbox):
                return
            # A new preset starts from its own tint, which the slider then
            # has to show - so sync even though it is our own change
            self.viewer.set_matcap(selected(matcap_options, self.matcap_dropdown))

        connect_toggle(
            "matcap",
            self.matcap_checkbox,
            matcap_widgets,
            on=apply_matcap_preset,
            off=lambda: self._apply_effect("matcap", self.viewer.set_matcap, None),
        )

        def sync_matcap():
            material = next(materials_of("MatcapMeshMaterial"), None)
            if show_state(self.matcap_checkbox, matcap_widgets, material is not None):
                preset = getattr(material.matcap, "preset", None)
                if preset is not None:
                    self._show_option(matcap_options, self.matcap_dropdown, preset)
                self._show_value(self.matcap_tint_slider, material.tint)

        self.matcap_dropdown.currentIndexChanged.connect(apply_matcap_preset)
        self._effect_syncs["matcap"] = sync_matcap

        # --- Depth of field ---
        dof_pass = getattr(self.viewer, "_dof_pass", None)
        self.dof_section = self.add_effect_section(
            "Depth of Field",
            "Blur objects that are closer or farther than the focal plane, "
            "similar to a photographic lens.",
            checked=dof_pass is not None and dof_pass.enabled,
        )
        self.dof_checkbox = self.dof_section.checkbox

        def dof_set(**params):
            """Set parameters straight on the pass - just the ones given."""
            p = getattr(self.viewer, "_dof_pass", None)
            if p is None or not active("dof", self.dof_checkbox):
                return
            for name, v in params.items():
                setattr(p, name, v)
            self.viewer._render_stale = True

        self.dof_strength_slider = self.create_effect_slider(
            "Strength",
            min=0,
            max=300,
            step=1,
            value=100,
            parent_layout=self.dof_section.content_layout,
            callback=lambda v: dof_set(aperture=v),
        )
        self.dof_radius_slider = self.create_effect_slider(
            "Max Blur",
            min=1,
            max=40,
            step=1,
            value=16,
            parent_layout=self.dof_section.content_layout,
            callback=lambda v: dof_set(max_radius=v),
        )
        # Focus mode: autofocus or a fixed distance
        self._updating_focus_range = False  # guards apply_fixed_focus
        self.dof_focus_dropdown = self.create_effect_dropdown(
            "Focus:", ["Auto", "Fix"], 0, self.dof_section.content_layout
        )
        self.dof_focus_dropdown.setToolTip("How to determine the focal distance.")
        self.dof_focus_dropdown.setItemData(
            0,
            "Focus on whatever is at the center of the view.",
            QtCore.Qt.ToolTipRole,
        )
        self.dof_focus_dropdown.setItemData(
            1, "Focus at a fixed distance from the camera.", QtCore.Qt.ToolTipRole
        )

        def fixed_focus():
            return self.dof_focus_dropdown.currentText() == "Fix"

        # In "Fix" mode: a slider to set the focal distance
        def apply_fixed_focus(value):
            if not self._updating_focus_range and fixed_focus():
                dof_set(focus=value)

        # Wrapped in a QWidget so the whole row can be hidden in "Auto" mode
        self.dof_focus_row = QtWidgets.QWidget()
        focus_row_layout = QtWidgets.QVBoxLayout(self.dof_focus_row)
        focus_row_layout.setContentsMargins(0, 0, 0, 0)
        self.dof_focus_slider = self.create_effect_slider(
            "Distance",
            min=0.0,
            max=100.0,
            step=0.5,
            value=50.0,
            parent_layout=focus_row_layout,
            callback=apply_fixed_focus,
        )
        self.dof_section.content_layout.addWidget(self.dof_focus_row)

        def update_focus_range():
            """(Re-)fit the focus slider range to the scene and camera.

            This only moves the slider (and its label) - it does not touch
            the focus of the render pass itself.
            """
            cam = self.viewer.camera
            sphere = self.viewer.scene.get_world_bounding_sphere()
            if sphere is None:
                center, radius = np.zeros(3), 1.0
            else:
                center = np.asarray(sphere[:3], dtype=float)
                radius = max(float(sphere[3]), 1e-9)
            # View-space distance of the scene center from the camera
            p = cam.world.inverse_matrix @ np.append(center, 1.0)
            dist = -p[2] / p[3]

            dof_pass = getattr(self.viewer, "_dof_pass", None)
            current = dof_pass.focus if dof_pass is not None else None
            if current is None:
                current = dist

            # Make sure the range covers the current focus
            lo = min(dist - radius, current)
            hi = max(dist + radius, current)

            slider = self.dof_focus_slider
            self._updating_focus_range = True
            try:
                slider._step = (hi - lo) / 200
                slider.setMinimum(round(lo / slider._step))
                slider.setMaximum(round(hi / slider._step))
                slider.setValue(round(current / slider._step))
                # Force a label update even if the tick did not change
                slider.valueChanged.emit(slider.value())
            finally:
                self._updating_focus_range = False

        # In "Auto" mode: a slider for how far around the view center to
        # look for a focus target...
        self.dof_snap_row = QtWidgets.QWidget()
        snap_row_layout = QtWidgets.QVBoxLayout(self.dof_snap_row)
        snap_row_layout.setContentsMargins(0, 0, 0, 0)
        self.dof_snap_slider = self.create_effect_slider(
            "Snap",
            min=0,
            max=100,
            step=1,
            value=0,
            parent_layout=snap_row_layout,
            callback=lambda v: dof_set(snap_radius=v),
        )
        self.dof_snap_slider.setToolTip(
            "Focus on the closest object within this many pixels of the "
            "view center (0 = exact center only)."
        )
        self.dof_section.content_layout.addWidget(self.dof_snap_row)

        # ... a checkbox to ease re-focusing over time...
        self.dof_smooth_checkbox = QtWidgets.QCheckBox("Smooth")
        self.dof_smooth_checkbox.setToolTip(
            "Re-focus gradually (over ~200 ms) instead of instantly."
        )
        self.dof_section.content_layout.addWidget(self.dof_smooth_checkbox)

        def dof_kwargs(**changed):
            p = getattr(self.viewer, "_dof_pass", None)
            if p is not None:
                # N.B. `smooth` is a duration - not just on/off
                kwargs = pass_kwargs(
                    p, ("focus", "aperture", "max_radius", "snap_radius", "smooth")
                )
            else:
                kwargs = dict(
                    # None = auto-focus on whatever is at the view center
                    focus=value(self.dof_focus_slider) if fixed_focus() else None,
                    aperture=value(self.dof_strength_slider),
                    max_radius=value(self.dof_radius_slider),
                    smooth=self.dof_smooth_checkbox.isChecked(),
                    snap_radius=value(self.dof_snap_slider),
                )
            kwargs.update(changed)
            return kwargs

        def toggle_smooth(checked):
            if getattr(self.viewer, "_dof_pass", None) is None or not active(
                "dof", self.dof_checkbox
            ):
                return  # picked up when depth of field is enabled
            # Route through the API so the keep-alive animation is managed
            self._apply_effect(
                "dof", self.viewer.set_depth_of_field, **dof_kwargs(smooth=checked)
            )

        # ... and a checkbox to mark the current focal point
        self.dof_focus_marker_checkbox = QtWidgets.QCheckBox("Show focus point")
        self.dof_focus_marker_checkbox.setToolTip(
            "Show a marker that tracks the point the camera is focused on."
        )
        self.dof_section.content_layout.addWidget(self.dof_focus_marker_checkbox)

        def show_focus_mode(fix):
            """Show the widgets that go with a focus mode."""
            self.dof_focus_row.setVisible(fix)
            self.dof_snap_row.setVisible(not fix)
            self.dof_smooth_checkbox.setVisible(not fix)
            self.dof_focus_marker_checkbox.setVisible(not fix)

        def switch_focus_mode(*args):
            fix = fixed_focus()
            show_focus_mode(fix)
            if "dof" in self._syncing:
                return
            enabled = self.dof_checkbox.isChecked()
            if fix:
                self._set_dof_focus_marker(False)
                update_focus_range()
                apply_fixed_focus(value(self.dof_focus_slider))
            else:
                dof_set(focus=None)
                self._set_dof_focus_marker(
                    enabled and self.dof_focus_marker_checkbox.isChecked()
                )

        self.dof_focus_dropdown.currentIndexChanged.connect(switch_focus_mode)
        self.dof_smooth_checkbox.toggled.connect(toggle_smooth)
        self.dof_focus_marker_checkbox.toggled.connect(
            lambda checked: self._set_dof_focus_marker(
                checked and self.dof_checkbox.isChecked()
            )
        )

        dof_widgets = (
            self.dof_strength_slider,
            self.dof_radius_slider,
            self.dof_focus_dropdown,
            self.dof_focus_slider,
            self.dof_snap_slider,
            self.dof_smooth_checkbox,
            self.dof_focus_marker_checkbox,
        )

        def dof_on():
            if fixed_focus():
                update_focus_range()
            # A pass that was merely switched off comes back as it was
            kwargs = dof_kwargs()
            self._apply_effect("dof", self.viewer.set_depth_of_field, **kwargs)
            self._set_dof_focus_marker(
                kwargs["focus"] is None and self.dof_focus_marker_checkbox.isChecked()
            )

        def dof_off():
            self._apply_effect("dof", self.viewer.set_depth_of_field, False)
            self._set_dof_focus_marker(False)

        connect_toggle("dof", self.dof_checkbox, dof_widgets, on=dof_on, off=dof_off)

        def sync_dof():
            p = getattr(self.viewer, "_dof_pass", None)
            on = show_state(self.dof_checkbox, dof_widgets, p is not None and p.enabled)
            if p is None:
                show_focus_mode(fixed_focus())
                return
            self._show_value(self.dof_strength_slider, p.aperture)
            self._show_value(self.dof_radius_slider, p.max_radius)
            self._show_value(self.dof_snap_slider, p.snap_radius)
            self.dof_smooth_checkbox.setChecked(p.smooth > 0)
            fix = p.focus is not None
            self.dof_focus_dropdown.setCurrentIndex(1 if fix else 0)
            show_focus_mode(fix)
            if fix:
                update_focus_range()
            # The marker goes with auto focus, as when switched on in the panel
            self._set_dof_focus_marker(
                on and not fix and self.dof_focus_marker_checkbox.isChecked()
            )

        self._effect_syncs["dof"] = sync_dof

        # --- Tone mapping ---
        tonemap_pass = getattr(self.viewer, "_tonemap_pass", None)
        self.tonemap_section = self.add_effect_section(
            "Tone Mapping",
            "Compress the rendered high dynamic range image into what the "
            "display can show, so that bright regions roll off smoothly "
            "instead of clipping to flat white. Also sets the exposure.",
            checked=tonemap_pass is not None and tonemap_pass.enabled,
        )
        self.tonemap_checkbox = self.tonemap_section.checkbox

        tonemap_modes = []
        if shaders_available:
            from .shaders import TONEMAP_MODES

            tonemap_modes = list(TONEMAP_MODES)
        tonemap_options = [(name.title(), name) for name in tonemap_modes]

        self.tonemap_dropdown = self.create_effect_dropdown(
            "Curve",
            [name for name, _ in tonemap_options],
            tonemap_modes.index("aces") if "aces" in tonemap_modes else 0,
            self.tonemap_section.content_layout,
        )

        def tonemap_kwargs(**changed):
            p = getattr(self.viewer, "_tonemap_pass", None)
            if p is not None:
                kwargs = pass_kwargs(p, ("mode", "exposure", "white_point"))
            else:
                kwargs = dict(
                    mode=selected(tonemap_options, self.tonemap_dropdown),
                    # The slider is in stops, which is how exposure is
                    # normally thought about: +1 is twice as bright
                    exposure=2.0 ** value(self.tonemap_exposure_slider),
                    white_point=value(self.tonemap_white_slider),
                )
            kwargs.update(changed)
            return kwargs

        def update_tonemap(**changed):
            if active("tonemap", self.tonemap_checkbox):
                kwargs = tonemap_kwargs(**changed)
                self._apply_effect(
                    "tonemap", self.viewer.set_tonemapping, kwargs.pop("mode"), **kwargs
                )

        self.tonemap_exposure_slider = self.create_effect_slider(
            "Exposure",
            min=-3.0,
            max=3.0,
            step=0.25,
            value=0.0,
            parent_layout=self.tonemap_section.content_layout,
            callback=lambda v: update_tonemap(exposure=2.0**v),
        )
        self.tonemap_exposure_slider.setToolTip(
            "Exposure in stops: +1 is twice as bright, -1 half as bright."
        )
        self.tonemap_white_slider = self.create_effect_slider(
            "White point",
            min=1.0,
            max=16.0,
            step=0.5,
            value=4.0,
            parent_layout=self.tonemap_section.content_layout,
            callback=lambda v: update_tonemap(white_point=v),
        )
        self.tonemap_white_slider.setToolTip(
            'The input value that maps to white. Only used by the "Reinhard" '
            'and "Filmic" curves.'
        )

        tonemap_widgets = (
            self.tonemap_dropdown,
            self.tonemap_exposure_slider,
            self.tonemap_white_slider,
        )

        connect_toggle(
            "tonemap",
            self.tonemap_checkbox,
            tonemap_widgets,
            on=update_tonemap,
            off=lambda: self._apply_effect("tonemap", self.viewer.set_tonemapping, None),
        )

        def sync_tonemap():
            p = getattr(self.viewer, "_tonemap_pass", None)
            if show_state(self.tonemap_checkbox, tonemap_widgets, p is not None and p.enabled):
                self._show_option(tonemap_options, self.tonemap_dropdown, p.mode)
                self._show_value(self.tonemap_exposure_slider, p.stops)
                self._show_value(self.tonemap_white_slider, p.white_point)

        self.tonemap_dropdown.currentIndexChanged.connect(
            lambda i: update_tonemap(mode=tonemap_options[i][1])
        )
        self._effect_syncs["tonemap"] = sync_tonemap

        # --- Temporal accumulation ---
        accum_pass = self.viewer._accum_pass
        self.accum_section = self.add_effect_section(
            "Accumulation",
            "While nothing moves, shift the camera by a fraction of a pixel "
            "from frame to frame and average the frames: edges come out "
            "smooth, thin structures such as neurites continuous, and noisy "
            "effects calm - as in a supersampled screenshot.",
            checked=accum_pass is not None and accum_pass.enabled,
        )
        self.accum_checkbox = self.accum_section.checkbox

        def update_accum(frames):
            if active("accumulate", self.accum_checkbox):
                self._apply_effect(
                    "accumulate", self.viewer.set_accumulation, frames=frames
                )

        self.accum_frames_slider = self.create_effect_slider(
            "Frames",
            min=2,
            max=64,
            step=1,
            value=16,
            parent_layout=self.accum_section.content_layout,
            callback=lambda v: update_accum(int(v)),
        )
        self.accum_frames_slider.setToolTip(
            "How many frames to average. More smooth noisy effects further, "
            "but take longer to settle."
        )
        accum_widgets = (self.accum_frames_slider,)

        connect_toggle(
            "accumulate",
            self.accum_checkbox,
            accum_widgets,
            on=lambda: self._apply_effect(
                "accumulate",
                self.viewer.set_accumulation,
                frames=int(value(self.accum_frames_slider)),
            ),
            off=lambda: self._apply_effect(
                "accumulate", self.viewer.set_accumulation, False
            ),
        )

        def sync_accum():
            p = self.viewer._accum_pass
            if show_state(self.accum_checkbox, accum_widgets, p is not None and p.enabled):
                self._show_value(self.accum_frames_slider, p.frames)

        self._effect_syncs["accumulate"] = sync_accum

        # Show what is in place right now
        for name in self._effect_syncs:
            self.sync_effect(name)

        if not shaders_available:
            import pygfx

            msg = (
                "Effects require pygfx >= 0.17 "
                f"(you have {pygfx.__version__}). Please update pygfx."
            )
            # Disabling the sections takes their contents with them
            for section in (
                self.env_section,
                self.ao_section,
                self.outline_section,
                self.halo_section,
                self.hatching_section,
                self.silhouette_section,
                self.subsurface_section,
                self.matcap_section,
                self.dof_section,
                self.tonemap_section,
                self.accum_section,
            ):
                section.setEnabled(False)
                section.setToolTip(msg)
                section.checkbox.setToolTip(msg)

        self.effects_layout.addStretch(1)

    def _fit_ao_radius_slider(self, current=None):
        """(Re-)fit the ambient occlusion radius slider to the scene.

        The radius is in world units, so a fixed range is useless - it has to
        track the scene. Shows `current` if given; otherwise whatever the user
        dialled in is kept, or we snap to the same default the viewer derives.
        """
        slider = self.ao_radius_slider
        default = self.viewer._default_ao_radius()
        if current is None:
            current = self._slider_value(slider) if self._ao_radius_touched else default
        # Cover a good range around the default without ever cutting off the
        # value that is currently set
        hi = max(default * 4, current)

        self._updating_ao_radius = True
        try:
            slider._step = hi / 200
            # Tick 0 would be a radius of 0, which is not a thing
            slider.setMinimum(1)
            slider.setMaximum(200)
            slider.setValue(max(1, round(current / slider._step)))
            # Force a label update even if the tick did not change
            slider.valueChanged.emit(slider.value())
        finally:
            self._updating_ao_radius = False

    def sync_effect(self, name):
        """Show the viewer's current settings for one of the effect sections.

        The viewer calls this whenever an effect is changed via the API (see
        `Viewer._sync_controls`), so that the panel does not go stale while it
        is open. Changes the panel applies itself are skipped: its widgets
        already show them.
        """
        func = self._effect_syncs.get(name)
        if func is None or name in self._applying:
            return
        self._syncing.add(name)
        try:
            func()
        finally:
            self._syncing.discard(name)

    def _apply_effect(self, name, func, *args, **kwargs):
        """Apply a change made in section `name`, without syncing back to it."""
        self._applying.add(name)
        try:
            return func(*args, **kwargs)
        finally:
            self._applying.discard(name)

    @staticmethod
    def _slider_value(slider):
        """The value an effect slider is at (its ticks times its step)."""
        return slider.value() * slider._step

    @staticmethod
    def _selected(options, dropdown):
        """The value picked in a dropdown made from `(name, value)` options."""
        return options[dropdown.currentIndex()][1]

    @staticmethod
    def _show_value(slider, value):
        """Show `value` on an effect slider, widening its range rather than clip."""
        tick = round(value / slider._step)
        slider.setMinimum(min(slider.minimum(), tick))
        slider.setMaximum(max(slider.maximum(), tick))
        slider.setValue(tick)

    @staticmethod
    def _show_option(options, dropdown, value, key=lambda v: v):
        """Select `value` in a dropdown made from `(name, value)` options.

        A value that is none of them gets a "Custom" entry (replacing an
        earlier one), so that touching another control does not replace it.
        """
        for i, (_, v) in enumerate(options):
            if key(v) == key(value):
                dropdown.setCurrentIndex(i)
                return
        if options[-1][0] == "Custom":
            options[-1] = ("Custom", value)
        else:
            options.append(("Custom", value))
            dropdown.addItem("Custom")
        dropdown.setCurrentIndex(len(options) - 1)

    def _set_dof_focus_marker(self, visible):
        """Show/hide a marker tracking the depth-of-field focal point."""
        # The animation hook checks this flag: `remove_animation` is
        # deferred, so the hook runs one more time after being removed and
        # would otherwise re-show the marker we just hid.
        self._dof_focus_marker_active = visible
        marker = getattr(self, "_dof_focus_marker", None)
        if not visible:
            if marker is not None:
                self.viewer.remove_animation(self._track_dof_focus)
                if marker.visible:
                    marker.visible = False
                    self.viewer._render_stale = True
            return

        if marker is None:
            marker = gfx.Points(
                gfx.Geometry(positions=np.zeros((1, 3), dtype=np.float32)),
                gfx.PointsMarkerMaterial(
                    marker="ring",
                    size=15,
                    color="#ff00ff",
                    edge_color="#ffffff",
                    edge_width=1.5,
                ),
            )
            # The marker must neither occlude anything nor write to the
            # depth buffer (which would confuse the autofocus itself)
            marker.material.depth_write = False
            marker.material.depth_test = False
            marker.visible = False
            self._dof_focus_marker = marker
            # N.B. we add the marker directly to the scene (not via
            # viewer.add) so it does not show up in the legend
            self.viewer.scene.add(marker)

        # The animation runs every frame and moves the marker to wherever
        # the focus currently is
        self.viewer.add_animation(
            self._track_dof_focus, on_error="log", req_render=False
        )

    def _track_dof_focus(self):
        """Animation hook: move the focus marker to the current focal point."""
        marker = self._dof_focus_marker
        dof_pass = getattr(self.viewer, "_dof_pass", None)
        pos = None
        if (
            getattr(self, "_dof_focus_marker_active", False)
            and dof_pass is not None
            and dof_pass.enabled
        ):
            pos = dof_pass.get_focus_position(self.viewer.renderer)

        if pos is None:
            if marker.visible:
                marker.visible = False
                self.viewer._render_stale = True
            return

        pos = pos.astype(np.float32)
        if marker.visible and np.array_equal(marker.geometry.positions.data[0], pos):
            return
        marker.geometry.positions.data[0] = pos
        marker.geometry.positions.update_full()
        marker.visible = True
        self.viewer._render_stale = True

    def create_legend(self, spacing=0, index=None):
        """Generate the legend widget."""
        layout = QtWidgets.QHBoxLayout()
        layout.addWidget(QtWidgets.QLabel("Legend"))
        list_widget = QtWidgets.QListWidget()
        list_widget.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        # Long names elide rather than scroll, so the row never needs to scroll
        # sideways; keep the horizontal scrollbar off as a safeguard.
        list_widget.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        layout.addWidget(list_widget)
        list_widget.setSpacing(spacing)

        # Watch the list and its viewport so hover-highlighting clears when the
        # cursor moves onto empty space or leaves the legend entirely.
        list_widget.installEventFilter(self)
        list_widget.viewport().installEventFilter(self)

        if index is not None:
            self.tab1_layout.insertWidget(index, list_widget)
        else:
            self.tab1_layout.addWidget(list_widget)

        return list_widget

    def make_legend_entry(self, name, color=None, type=None):
        """Generate a legend entry.

        Parameters
        ----------
        name :      str
                    Name of the entry.
        color :     str | tuple | array
                    Color of the entry. Rows built for the legend itself leave
                    this empty and are painted by the refresh that follows.

        Returns
        -------
        item :      QtWidgets.QListWidgetItem
                    List item.
        item_widget : QtWidgets.QWidget
                    List item widget.

        """
        # Initialize widget and item
        item_widget = QtWidgets.QWidget()
        item_widget.setObjectName(str(name))
        item = QtWidgets.QListWidgetItem()
        item._id = name  # this helps to identify the item

        # Generate the label. ElidedLabel truncates long names with an ellipsis so
        # the visibility toggle + color control are never pushed out of view; the
        # full name is available via the tooltip.
        line_text = ElidedLabel(f"{name}")

        # Generate the checkbox
        line_checkbox = QtWidgets.QCheckBox()
        line_checkbox.setObjectName(str(name))  # this helps to identify the checkbox
        line_checkbox.setMaximumWidth(40)
        line_checkbox.setToolTip("Toggle visibility")
        line_checkbox.setChecked(True)

        def set_property(*args):
            for vis in self.viewer.objects.get(name, []):
                # Navigate to the correct property
                vis.visible = line_checkbox.isChecked()
                self.viewer._render_stale = True
            self.update_legend()

        line_checkbox.toggled.connect(set_property)

        # Generate the button
        if type == gfx.Volume:
            line_push_button = self.create_volume_btn(name, callback=None)
        else:
            line_push_button = self.create_color_btn(name, color=color, callback=None)

        # Generate item layout
        item_layout = QtWidgets.QHBoxLayout()
        item_layout.setContentsMargins(0, 0, 0, 0)  # make layout tight
        item_layout.setSpacing(0)

        # Add text and button to layout
        item_layout.addWidget(line_text)
        item_layout.addWidget(line_checkbox)
        item_layout.addSpacing(15)
        item_layout.addWidget(line_push_button)
        item_layout.setStretch(0, 1)

        # Set layout
        item_widget.setLayout(item_layout)

        # Keep the row's controls to hand: a refresh touches them on every row
        # it syncs and `findChild` would walk the widget tree for each of them.
        item_widget._legend_label = line_text
        item_widget._legend_checkbox = line_checkbox
        item_widget._legend_control = line_push_button

        # `QWidget.sizeHint()` forces a layout pass on the row, which on a
        # legend with thousands of entries is the most expensive part of
        # building them. Every row has the same geometry, so measure one.
        # N.B. the row is not in the list yet, so it would be measured with
        # the application's default font rather than the legend's - give it
        # the font it is about to be shown in, or it comes out too short.
        if self._legend_row_hint is None:
            item_widget.setFont(self.legend.font())
            self._legend_row_hint = item_widget.sizeHint()
        item.setSizeHint(self._legend_row_hint)

        # Highlight the underlying object while hovering this row.
        self._install_hover_highlight(
            item_widget, name, (line_text, line_checkbox, line_push_button)
        )

        return item, item_widget

    def _make_group_member_row(self, name, visuals):
        """Build one compact, unpainted group-member row widget for `name`.

        Returns the child QWidget ready to be inserted into a group's content
        layout; the caller seeds its state with `_sync_single_row`. Used both
        when a group is first expanded and when members are added to it later.
        """
        _, child_widget = self.make_legend_entry(
            name, type=type(visuals[0]) if visuals else None
        )

        child_layout = child_widget.layout()
        child_layout.setContentsMargins(0, 0, 0, 0)
        child_layout.setSpacing(0)

        # Keep rows compact but let Qt compute a non-clipping height.
        child_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred
        )

        # Apply mild compression: reduce excess row padding without clipping
        # text. Rows are uniform, so compute the height off the first one only
        # - with the legend's font, as in `make_legend_entry`.
        if self._legend_member_height is None:
            child_widget.setFont(self.legend.font())
            self._legend_member_height = max(20, child_widget.sizeHint().height() - 8)
        child_widget.setMinimumHeight(self._legend_member_height)
        child_widget.setMaximumHeight(self._legend_member_height)

        return child_widget

    def _insert_member_rows(self, item_widget, names, visible, selected):
        """Build rows for `names` and lay the group's rows out in member order.

        One place builds, paints and places a group's member rows, whether
        they are being materialized on first expand or added to a group that
        grew. `visible` and `selected` are the viewer's current sets, passed in
        because deriving them walks every object in the scene.

        The ordering pass covers the rows that were already there, not just the
        new ones: removing an object and adding it back lands it at the end of
        `_member_names` while its row is still sitting where it was, so without
        this the group would show its members in an order of its own.
        """
        objects = self.viewer.objects
        rows = {}
        for name in names:
            visuals = objects.get(name, ())
            row = self._make_group_member_row(name, visuals)
            self._sync_single_row(
                row, self._single_state(name, visuals, visible, selected)
            )
            rows[str(name)] = row

        item_widget._member_rows.update(rows)
        content_layout = item_widget._group_content.layout()
        member_rows = item_widget._member_rows
        for idx, member in enumerate(item_widget._member_names):
            row = member_rows.get(str(member))
            if row is None:
                continue
            at_idx = content_layout.itemAt(idx)
            if at_idx is not None and at_idx.widget() is row:
                continue
            # A row that has moved has to be taken out of the layout first -
            # re-inserting one that is still in it would add it twice.
            current = content_layout.indexOf(row)
            if current != -1:
                content_layout.takeAt(current)
            content_layout.insertWidget(idx, row)

    def _materialize_group_members(self, item_widget):
        """Build a group's member rows on first expand (lazy materialization).

        Rows are created from `item_widget._member_names`, so they match the
        viewer without waiting for the next refresh. No-op once they exist.
        """
        if item_widget._member_rows:
            return

        self._insert_member_rows(
            item_widget,
            item_widget._member_names,
            set(self.viewer.visible),
            set(self.viewer.selected or []),
        )
        self._install_pending_hover_highlights()

    def _install_hover_highlight(self, widget, target, children):
        """Arrange for `target` to be highlighted while the cursor is on `widget`.

        `target` is a raw object id or a (live) list of ids accepted by
        `Viewer.highlight_objects`. The filter goes on `widget` and on each of
        its interactive `children` so hovering any sub-control (label,
        checkbox, color button) counts as hovering the row: Qt sends the Enter
        to whichever widget is under the cursor, not to the row.

        The filters are queued rather than installed here. Inserting rows and
        laying the list out sends a storm of move/resize/polish events at every
        row - some 40 per row - and routing those through `eventFilter` costs
        more than building the rows does. They go on once the rows are in place
        (see `_install_pending_hover_highlights`), still before control returns
        to the event loop, so no hover can slip through in between.
        """
        widget._hover_target = target
        self._pending_hover_installs.append((widget, children))

    def _install_pending_hover_highlights(self):
        """Install the hover filters queued by `_install_hover_highlight`."""
        for widget, children in self._pending_hover_installs:
            widget.installEventFilter(self)
            for child in children:
                child.installEventFilter(self)
        self._pending_hover_installs.clear()

    def _find_hover_target(self, widget):
        """Walk up from `widget` to the nearest row carrying a hover target."""
        while widget is not None:
            target = getattr(widget, "_hover_target", None)
            if target is not None:
                return target
            widget = widget.parent()
        return None

    def _set_hover_highlight(self, target):
        """Move the hover highlight to `target` (or clear it when None)."""
        current = getattr(self, "_legend_hover_target", None)
        if target == current:
            return

        # Highlighting touches material colors; guard so a stale/removed id
        # never breaks hover handling.
        if current is not None:
            try:
                self.viewer.unhighlight_objects(current)
            except BaseException:
                pass
        if target is not None:
            try:
                self.viewer.highlight_objects(target)
            except BaseException:
                pass

        self._legend_hover_target = target
        self.viewer._render_stale = True

    def eventFilter(self, obj, event):
        """Drive legend hover-highlighting from widget enter/leave events."""
        etype = event.type()
        if etype == QtCore.QEvent.Enter:
            self._set_hover_highlight(self._find_hover_target(obj))
        elif etype == QtCore.QEvent.Leave:
            # Child leaves are followed by a sibling enter, so only clear when
            # the cursor leaves the list (or moves onto its empty background).
            if obj is self.legend or obj is self.legend.viewport():
                self._set_hover_highlight(None)
        # N.B. `QObject.eventFilter` is a no-op returning False; this runs for
        # every event of every legend row, so skip the round trip.
        return False

    def make_grouped_legend_entry(self, names, group_name=None):
        """Generate a collapsible legend entry for grouped objects.

        Parameters
        ----------
        names : list[str] | tuple[str]
                    Object names that belong to this group.
        group_name : str | None
                    Label shown in the collapsible header.

        Returns
        -------
        item_widget : QtWidgets.QWidget
                    Collapsible widget with one row per grouped member.
        """
        if not names:
            raise ValueError("`names` must contain at least one object name.")

        if group_name is None:
            group_name = f"group ({len(names)})"

        # Outer container that can be used as the list item widget.
        item_widget = QtWidgets.QWidget()
        item_widget.setObjectName(str(group_name))
        # Canonical, mutable member list shared with closures and the group color
        # button so incremental updates stay in sync without rebuilding the widget.
        item_widget._member_names = list(names)
        # Bare group label kept around so the header text (which also shows the
        # member count) can be rebuilt when membership changes.
        item_widget._group_name = group_name
        # Member rows are built lazily on first expand; see
        # `_materialize_group_members`. Until then `_member_rows` is empty,
        # which is also how "not materialized yet" is spelled.
        item_widget._member_rows = {}
        item_layout = QtWidgets.QVBoxLayout(item_widget)
        item_layout.setContentsMargins(0, 0, 0, 0)
        item_layout.setSpacing(0)

        # Header button to toggle child visibility.
        header_row = QtWidgets.QWidget()
        header_row_layout = QtWidgets.QHBoxLayout(header_row)
        header_row_layout.setContentsMargins(0, 0, 0, 0)
        header_row_layout.setSpacing(0)

        # Arrow-only toggle button. The group name lives in a separate ElidedLabel
        # so a long name truncates instead of pushing the controls out of view.
        header = QtWidgets.QToolButton()
        header.setArrowType(QtCore.Qt.RightArrow)
        header.setCheckable(True)
        header.setChecked(False)
        header.setStyleSheet(
            "QToolButton {"
            " background: transparent;"
            " border: none;"
            " padding: 0px;"
            " }"
            "QToolButton:checked { background: transparent; border: none; }"
            "QToolButton:pressed { background: transparent; border: none; }"
            "QToolButton:hover { background: transparent; border: none; }"
            "QToolButton::menu-indicator { width: 8px; height: 8px; }"
        )
        header.setAutoRaise(True)
        header.setIconSize(QtCore.QSize(8, 8))
        header.setFixedWidth(16)
        header.setToolTip("Click to expand/collapse grouped legend entries")

        # Group name + member count. Clicking it toggles the group, mirroring the
        # arrow button.
        header_label = ElidedLabel()
        header_label.clicked.connect(header.toggle)
        item_widget._group_label = header_label
        self._update_group_header_text(item_widget)

        group_checkbox = QtWidgets.QCheckBox()
        group_checkbox.setTristate(True)
        group_checkbox.setMaximumWidth(40)
        group_checkbox.setToolTip("Toggle visibility for all group members")

        def toggle_group_visibility(*args):
            # Partial is an indicator-only state: a click that lands on it (or
            # leaves it) means "show everything". N.B. this has to hang off
            # `clicked` rather than `toggled`, which does not fire when the
            # state goes from partially to fully checked.
            if group_checkbox.checkState() == QtCore.Qt.PartiallyChecked:
                group_checkbox.blockSignals(True)
                group_checkbox.setCheckState(QtCore.Qt.Checked)
                group_checkbox.blockSignals(False)

            is_visible = group_checkbox.isChecked()
            objects = self.viewer.objects
            for member_name in item_widget._member_names:
                for vis in objects.get(member_name, []):
                    vis.visible = is_visible

                # Mirror the group toggle on each member checkbox without
                # retriggering each member's callback.
                member_row = item_widget._member_rows.get(str(member_name))
                if member_row is not None:
                    member_row._legend_checkbox.blockSignals(True)
                    member_row._legend_checkbox.setChecked(is_visible)
                    member_row._legend_checkbox.blockSignals(False)
            self.viewer._render_stale = True
            # The rows are up to date, but the snapshot a refresh compares
            # against is not - without this the group would keep showing the
            # state it had before this click.
            self.update_legend()

        group_checkbox.clicked.connect(toggle_group_visibility)

        # The swatch is painted by the refresh that follows this entry being
        # added, so there is no point looking the color up here.
        group_color_button = self.create_color_btn(
            f"group::{group_name}", color=None, callback=None
        )
        group_color_button.setToolTip("Click to change color for entire group")
        # Share the canonical list so the color picker always targets the current
        # members; incremental updates mutate this list in place.
        group_color_button._id = item_widget._member_names

        header_row_layout.addWidget(header)
        header_row_layout.addWidget(header_label)
        header_row_layout.addWidget(group_checkbox)
        header_row_layout.addSpacing(15)
        header_row_layout.addWidget(group_color_button)
        header_row_layout.setStretch(1, 1)
        item_layout.addWidget(header_row)

        # Hovering the group header highlights all members. Pass the live member
        # list so the highlight always reflects the current membership.
        self._install_hover_highlight(
            header_row,
            item_widget._member_names,
            (header, header_label, group_checkbox, group_color_button),
        )

        # Child container with one standard legend row per member.
        content_widget = QtWidgets.QWidget()
        content_layout = QtWidgets.QVBoxLayout(content_widget)
        content_layout.setContentsMargins(18, 0, 0, 0)
        content_layout.setSpacing(0)
        content_widget.setVisible(False)

        # Rows are intentionally NOT built here: they are materialized on first
        # expand to avoid creating widgets for groups the user never opens.
        item_layout.addWidget(content_widget)

        def toggle_group(expanded):
            header.setArrowType(
                QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow
            )
            if expanded:
                self._materialize_group_members(item_widget)
            content_widget.setVisible(expanded)

            # Keep parent QListWidgetItem height in sync with expanded/collapsed
            # state. `_legend_item` is set before the group can be clicked.
            item_widget._legend_item.setSizeHint(item_widget.sizeHint())

        header.toggled.connect(toggle_group)

        # Kept to hand for the same reason as the single-row controls: a refresh
        # reaches for them on every group it syncs.
        item_widget._group_header = header
        item_widget._group_checkbox = group_checkbox
        item_widget._group_control = group_color_button
        item_widget._group_content = content_widget

        return item_widget

    def filter_legend(self, text):
        """Filter legend rows by `text` (case-insensitive substring).

        Searches both group names and individual entries (top-level singles and
        group members):

        - Single entry matching -> shown, otherwise hidden.
        - Group name matching -> group shown collapsed with all members (member
          matching is not applied; a group-name match wins).
        - Group member matching (group name does not) -> group shown expanded
          with only the matching member rows visible.
        - No match in a group -> group hidden.
        - Empty text -> everything shown, all member rows restored, all groups
          collapsed.
        """
        text = text.strip().lower()
        for row in self._legend_rows.values():
            item = row.widget._legend_item

            # Cleared filter -> reset everything and collapse all groups.
            if not text:
                item.setHidden(False)
                if row.is_group:
                    self._set_group_filter_state(row, False, None)
                continue

            # Single entry.
            if not row.is_group:
                item.setHidden(text not in row.filter_key)
                continue

            # Group: match the group name first (wins over member matching).
            if text in row.filter_key:
                item.setHidden(False)
                self._set_group_filter_state(row, False, None)
                continue

            matches = {key for name, key in row.member_keys if text in name}
            item.setHidden(not matches)
            if matches:
                self._set_group_filter_state(row, True, matches)

    def _set_group_filter_state(self, row, expanded, visible_members):
        """Expand/collapse a group and set per-member-row visibility for filtering.

        `visible_members` is a set of stringified member ids to keep visible, or
        ``None`` to show all members. Driven directly (signals blocked) rather
        than via the header's ``toggled`` signal, which would not fire when the
        checked state is unchanged.
        """
        item_widget = row.widget
        header = item_widget._group_header
        header.blockSignals(True)
        header.setChecked(expanded)
        header.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        header.blockSignals(False)

        # Member rows are built lazily on first expand; ensure they exist before
        # we try to toggle their visibility.
        if expanded:
            self._materialize_group_members(item_widget)

        item_widget._group_content.setVisible(expanded)

        for member_name, member_row in item_widget._member_rows.items():
            member_row.setVisible(
                visible_members is None or member_name in visible_members
            )

        item_widget._legend_item.setSizeHint(item_widget.sizeHint())

    def _update_group_header_text(self, item_widget):
        """Refresh a group header's label, including its member count."""
        count = len(item_widget._member_names)
        item_widget._group_label.setText(f"{item_widget._group_name} ({count})")

    def update_legend(self):
        """Schedule a refresh of the legend.

        The refresh is coalesced rather than run on the spot: `update_helper`
        asks for one per object added, so building a scene one `Viewer.add` at
        a time would otherwise run a full pass per object - quadratic in the
        number of objects. Flagging the legend dirty here instead means the
        work happens once, as soon as control returns to the event loop.
        """
        self._legend_dirty = True
        # Nothing to refresh while the panel is hidden; `showEvent` catches up.
        if self.isVisible() and not self._legend_timer.isActive():
            self._legend_timer.start()

    def flush_legend(self):
        """Apply a pending legend refresh now."""
        self._legend_timer.stop()
        if self._legend_dirty:
            self._refresh_legend()

    @staticmethod
    def _visual_color(vis, is_selected):
        """A visual's true color, looking through any active highlight.

        Both selection (yellow) and hover (brightened) highlights swap
        `material.color` and stash the real color away, so reading
        `material.color` directly would report the highlight color.
        """
        if is_selected and hasattr(vis, "_stored_color"):
            color = vis._stored_color
        elif getattr(vis, "_highlighted", False):
            color = vis.material._original_color
        else:
            color = vis.material.color
        return color if isinstance(color, gfx.Color) else gfx.Color(color)

    def _first_color(self, visuals, is_selected):
        """True color of the first of `visuals`, or None if none has one."""
        for vis in visuals:
            try:
                return self._visual_color(vis, is_selected)
            except BaseException:
                # E.g. per-vertex colors; try the next visual.
                # Note to self: need to make sure we also cater for color arrays
                # which are in the geometry object
                continue
        return None

    def _entry_color(self, visuals, is_selected):
        """CSS color for a swatch standing for `visuals`."""
        color = self._first_color(visuals, is_selected)
        return _BLACK_CSS if color is None else color.css

    def _collect_legend_entries(self):
        """Describe what the legend should currently show.

        Returns a ``{entry_id: spec}`` map, where `entry_id` is an object id for
        ungrouped objects and ``f"group::{name}"`` for a group.
        """
        objects = self.viewer.objects
        grouped = self.viewer.objects_grouped
        in_group = {member for members in grouped.values() for member in members}

        legend_entries = {}
        for object_id, visuals in objects.items():
            if object_id not in in_group:
                legend_entries[object_id] = dict(
                    kind="single", members=[object_id], visuals=visuals
                )
        for group_name, members in grouped.items():
            legend_entries[f"group::{group_name}"] = dict(
                kind="group",
                members=members,
                member_visuals={member: objects[member] for member in members},
                group_name=group_name,
            )
        return legend_entries

    def _single_state(self, object_id, visuals, visible, selected):
        """Snapshot what one object's row displays: color, visibility, selection."""
        is_selected = object_id in selected
        return (
            self._entry_color(visuals, is_selected),
            object_id in visible,
            is_selected,
        )

    def _entry_state(self, entry, visible, selected, with_colors=True):
        """Snapshot everything a legend row displays, for change detection.

        Re-applying state a row already shows costs a handful of Qt calls per
        row, which on a legend with thousands of entries is most of the work of
        a refresh. Comparing cheap Python tuples skips all of it.

        `with_colors` is False for a group whose member rows have not been
        built yet: there is nothing to paint them onto, and deriving a color
        per member is the expensive part of snapshotting a large group. The
        member colors are then left None, which only `_sync_group_row` sees -
        and only on the path it skips for exactly that group.
        """
        members = entry["members"]
        if entry["kind"] == "single":
            return self._single_state(members[0], entry["visuals"], visible, selected)

        member_visuals = entry["member_visuals"]
        return (
            # The group swatch follows its first member, as its color does.
            self._entry_color(member_visuals[members[0]], members[0] in selected),
            tuple(
                (
                    member,
                    self._entry_color(member_visuals[member], member in selected)
                    if with_colors
                    else None,
                    member in visible,
                    member in selected,
                )
                for member in members
            ),
        )

    def _refresh_legend(self):
        """Bring the legend in line with the objects currently in the scene."""
        self._legend_dirty = False
        entries = self._collect_legend_entries()

        # Drop rows whose objects are gone. `QListWidget.row()` is itself a
        # scan, so removals are done in one reverse pass over the list - and
        # skipped entirely when nothing was removed, which is the common case.
        stale = {entry_id for entry_id in self._legend_rows if entry_id not in entries}
        if stale:
            for i in reversed(range(self.legend.count())):
                if self.legend.item(i)._id in stale:
                    self.legend.takeItem(i)
            for entry_id in stale:
                del self._legend_rows[entry_id]

        # Add rows for objects that are new. Qt repositions every item widget
        # in the list on each insertion, which makes adding rows one at a time
        # quadratic; a hidden list skips that, so a batch is inserted with the
        # list taken off screen and laid out once at the end. The threshold is
        # only there to keep small, routine updates off that path.
        new_entries = [
            (entry_id, entry)
            for entry_id, entry in entries.items()
            if entry_id not in self._legend_rows
        ]
        bulk = len(new_entries) > self._LEGEND_BULK_INSERT
        if bulk:
            scroll_position = self.legend.verticalScrollBar().value()
            self.legend.setVisible(False)

        for entry_id, entry in new_entries:
            is_group = entry["kind"] == "group"
            if is_group:
                item = QtWidgets.QListWidgetItem()
                item._id = entry_id
                item_widget = self.make_grouped_legend_entry(
                    entry["members"], group_name=entry["group_name"]
                )
                item.setSizeHint(item_widget.sizeHint())
                filter_key = str(entry["group_name"]).lower()
            else:
                # No color: the sync pass below paints every new row's swatch.
                # A merged object is reported as a handle standing in for it
                # rather than as the visual it lives in, so this is not the
                # pygfx type there. That is fine: only volumes are checked for
                # and volumes are never merged.
                item, item_widget = self.make_legend_entry(
                    entry_id, type=type(entry["visuals"][0])
                )
                filter_key = str(entry_id).lower()

            # Lets a row resize or hide itself without scanning the list.
            item_widget._legend_item = item
            row = _LegendRow(item_widget, is_group, filter_key)
            if is_group:
                row.member_keys = _member_filter_keys(entry["members"])
            self._legend_rows[entry_id] = row

            self.legend.addItem(item)
            self.legend.setItemWidget(item, item_widget)

        if bulk:
            self.legend.setVisible(True)
            # Rows added to a hidden list keep the pre-show viewport width,
            # which clips their controls off the right edge until the view
            # lays its item widgets out again (same as `Controls.showEvent`).
            self.legend.doItemsLayout()
            self.legend.verticalScrollBar().setValue(scroll_position)

        # Sync color, visibility and selection onto the rows that changed. Both
        # are looked up once per row below, so use sets rather than the lists
        # the viewer hands out - otherwise this loop alone is quadratic.
        visible = set(self.viewer.visible)
        selected = set(self.viewer.selected or [])
        for entry_id, entry in entries.items():
            row = self._legend_rows[entry_id]
            state = self._entry_state(
                entry,
                visible,
                selected,
                with_colors=not row.is_group or bool(row.widget._member_rows),
            )
            if row.state == state:
                continue
            row.state = state

            if row.is_group:
                self._sync_group_row(row, entry["members"], state, visible, selected)
            else:
                self._sync_single_row(row.widget, state)

        # Re-apply an active filter so rows added/removed above stay consistent
        # with the current search text.
        if self.legend_filter.text():
            self.filter_legend(self.legend_filter.text())

        # This runs on every change to what is on the canvas, which is exactly
        # when the merge readout goes out of date.
        self.sync_merge_status()

        # Everything is in place and laid out; now the rows can start listening.
        self._install_pending_hover_highlights()

    def _sync_single_row(self, item_widget, state):
        """Push one entry's color, visibility and selection onto its row."""
        css, is_visible, is_selected = state

        set_swatch_color(item_widget._legend_control, css)

        # N.B. signals must be blocked here: the visuals already have the
        # visibility we are about to display (that is where `visible` came
        # from), so this is a display-only sync. Let it emit `toggled` and the
        # checkbox's own callback flags the legend dirty again, once per row
        # that changed state - which makes hiding/showing everything quadratic
        # (and recurse once per object).
        checkbox = item_widget._legend_checkbox
        checkbox.blockSignals(True)
        checkbox.setChecked(is_visible)
        checkbox.blockSignals(False)

        item_widget._legend_label.setSelected(is_selected)

    def _sync_group_row(self, row, members, state, visible, selected):
        """Push a group's membership and per-member state onto its row."""
        item_widget = row.widget
        group_css, member_states = state

        if item_widget._member_names != members:
            self._sync_group_members(row, members, visible, selected)

        set_swatch_color(item_widget._group_control, group_css)

        visible_count = sum(is_visible for _, _, is_visible, _ in member_states)
        is_mixed = 0 < visible_count < len(member_states)
        group_checkbox = item_widget._group_checkbox
        group_checkbox.blockSignals(True)
        if is_mixed:
            group_checkbox.setCheckState(QtCore.Qt.PartiallyChecked)
            group_checkbox.setToolTip("Some objects in this group are hidden")
        else:
            group_checkbox.setCheckState(
                QtCore.Qt.Checked if visible_count else QtCore.Qt.Unchecked
            )
            group_checkbox.setToolTip("Toggle visibility for all group members")
        group_checkbox.blockSignals(False)

        # Member rows only exist once the group has been expanded - and until
        # then the snapshot carries no colors for them either. `_member_rows`
        # is kept in step with the membership just above, so every member in
        # the snapshot has a row here.
        if item_widget._member_rows:
            for member, css, is_visible, is_selected in member_states:
                member_row = item_widget._member_rows[str(member)]
                self._sync_single_row(member_row, (css, is_visible, is_selected))

    def _sync_group_members(self, row, members, visible, selected):
        """Bring a group's member rows in line with `members`.

        Only the rows that changed are edited - rebuilding the whole group
        widget is expensive for large groups. A group that has never been
        expanded has no rows yet; there we only track the membership and the
        rows get built from it on first expand.
        """
        item_widget = row.widget
        materialized = bool(item_widget._member_rows)
        if materialized:
            # Remove rows for members no longer in the group.
            expected = {str(member) for member in members}
            content_layout = item_widget._group_content.layout()
            for member_name in set(item_widget._member_rows) - expected:
                member_row = item_widget._member_rows.pop(member_name)
                content_layout.removeWidget(member_row)
                member_row.deleteLater()

        # Mutate the shared list in place (raw ids) so the group color button's
        # `_id` and `toggle_group_visibility` stay in sync.
        added = [m for m in members if str(m) not in item_widget._member_rows]
        item_widget._member_names[:] = members
        row.member_keys = _member_filter_keys(members)

        # N.B. this runs even with nothing to add: the members may just have
        # been reordered, and `_insert_member_rows` is what puts the rows back
        # in step with them.
        if materialized:
            self._insert_member_rows(item_widget, added, visible, selected)

        self._update_group_header_text(item_widget)
        item_widget._legend_item.setSizeHint(item_widget.sizeHint())

    @connect_color_picker
    def color_button_clicked(self):
        """Set the active object to be the buttons target."""
        # N.B. the sender is the button itself; looking it up by object name
        # would both scan the whole widget tree and - since a grouped object
        # has a row inside its group as well - risk finding the wrong one.
        push_button = self.sender()
        self.active_objects = push_button._id
        self._sync_and_show_size_popup(anchor=push_button)
        self._show_color_picker()

    def volume_button_clicked(self):
        """Set the active object to be the buttons target."""
        self.active_volume = self.sender().objectName()
        self.volume_controls.show()

    @set_viewer_stale
    def set_color(self, color):
        """Color current active object(s). This is the callback for the color picker."""
        targets = self._resolve_targets()
        if not targets:
            return

        # Convert QColor to [0-1] RGBA
        rgba = np.array(color.toTuple()) / 255

        # The picker is pre-filled fully opaque (see `_sync_color_picker`), so
        # alpha = 1 means the slider was not touched: keep each object's
        # current alpha instead of making it opaque. Lowering the slider
        # (even to 99%) explicitly sets the alpha.
        if rgba[3] < 1:
            cmap = {name: tuple(rgba) for name in targets}
        else:
            cmap = {
                name: tuple(rgba[:3]) + (self._current_alpha(name),) for name in targets
            }

        self.viewer.set_colors(cmap)

    def _current_alpha(self, name):
        """Return the current alpha of the (first) visual of an object."""
        color = self._object_color(name)
        return tuple(color.rgba)[3] if color is not None else 1.0

    def _sync_color_picker(self):
        """Pre-set the picker to the current color of the (first) target object.

        The color is pre-filled fully opaque: with the object's alpha baked in,
        the dialog swatch blends towards its background and a translucent blue
        object would show up as a washed-out white-blue. `set_color` preserves
        the objects' alpha as long as the dialog's alpha slider stays at 100%.

        Returns the pre-filled QColor, or None if no target color resolved.
        """
        for name in self._resolve_targets():
            color = self._object_color(name)
            if color is None:
                continue
            qcolor = QtGui.QColor.fromRgbF(
                *(min(max(c, 0.0), 1.0) for c in color.rgb), 1.0
            )
            # Block signals so pre-filling doesn't fire set_color, which
            # would flatten a mixed-color selection to this one color.
            self.color_picker.blockSignals(True)
            self.color_picker.setCurrentColor(qcolor)
            self.color_picker.blockSignals(False)
            return qcolor
        return None

    def _object_color(self, name):
        """Return an object's true color, or None if it has no single color.

        See `Controls._visual_color` on what "true" means here: the legend
        entry is typically still hovered when the color picker is opened, so
        reading `material.color` directly would sync the highlight color.
        """
        is_selected = name in (self.viewer.selected or [])
        return self._first_color(self.viewer.objects.get(name, ()), is_selected)

    def _show_color_picker(self):
        """Pre-fill the picker with the active objects' color and show it."""
        qcolor = self._sync_color_picker()
        self.color_picker.show()
        # Fix up the native panel's colorspace both right away and once the
        # event loop has settled, in case Qt pushes its own (mis-converted)
        # color to the panel asynchronously while showing.
        fix_native_color_picker(self.color_picker, qcolor)
        QtCore.QTimer.singleShot(
            0, lambda: fix_native_color_picker(self.color_picker, qcolor)
        )

    def _resolve_targets(self):
        """Flatten self.active_objects into a list of object names."""
        if self.active_objects is None:
            return []
        if self.active_objects == "selected":
            return self.get_selected()
        if not isinstance(self.active_objects, (list, tuple)):
            return [self.active_objects]
        return list(self.active_objects)  # copy: group _id is a live list

    def _iter_points_visuals(self):
        """Yield active gfx.Points visuals whose size can be set (skip per-vertex)."""
        for name in self._resolve_targets():
            for vis in self.viewer.objects.get(name, []):
                if not isinstance(vis, gfx.Points):
                    continue
                # Per-vertex sizing ignores material.size; don't pretend to set it.
                if getattr(vis.material, "size_mode", None) == "vertex":
                    continue
                yield vis

    @set_viewer_stale
    def set_point_size(self, size):
        """Set material.size on all active Points visuals (size-slider callback)."""
        for vis in self._iter_points_visuals():
            vis.material.size = float(size)

    @staticmethod
    def _format_size(size):
        """Format a point size for the slider label, at any magnitude."""
        if size >= 10:
            return f"{size:.1f}"
        if size >= 0.1:
            return f"{size:.2f}"
        return f"{size:.3g}"

    def _tick_to_size(self, tick):
        """Map a slider tick onto a size within the current (log) range."""
        lo, hi = self._point_size_range
        return lo * (hi / lo) ** (tick / self._SIZE_TICKS)

    def _size_to_tick(self, size):
        """Map a size onto a slider tick within the current (log) range."""
        lo, hi = self._point_size_range
        size = max(lo, min(hi, size))
        return int(round(self._SIZE_TICKS * math.log(size / lo) / math.log(hi / lo)))

    def _anchor_size_slider(self, size):
        """Re-center the slider's range on `size` without changing the size itself."""
        if not math.isfinite(size) or size <= 0:
            size = self._SIZE_FALLBACK
        self._point_size_range = (size / self._SIZE_SPAN, size * self._SIZE_SPAN)

        lo, hi = self._point_size_range
        self._point_size_slider.setToolTip(
            f"{self._format_size(lo)} - {self._format_size(hi)}"
        )
        # Block signals: this only moves the handle to match the size we already
        # have, it must not push a (re-quantized) size back onto the visuals.
        self._point_size_slider.blockSignals(True)
        self._point_size_slider.setValue(self._size_to_tick(size))
        self._point_size_slider.blockSignals(False)
        self._point_size_label.setText(self._format_size(size))

    def _ensure_point_size_popup(self):
        """Lazily build the per-instance point-size popup and return it."""
        if getattr(self, "_point_size_popup", None) is not None:
            return self._point_size_popup

        # Qt.Tool: floats beside the (native) color dialog without stealing focus
        # or auto-closing on outside clicks.
        popup = QtWidgets.QWidget(self, QtCore.Qt.Tool)
        popup.setWindowTitle("Point size")
        layout = QtWidgets.QHBoxLayout(popup)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(QtWidgets.QLabel("Point size"))

        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(self._SIZE_TICKS)
        label = QtWidgets.QLabel()
        label.setMinimumWidth(48)

        def on_change(tick):
            size = self._tick_to_size(tick)
            label.setText(self._format_size(size))
            self.set_point_size(size)
            # Reaching an end of the range would otherwise cap how far the size
            # can be pushed; re-anchor there so the slider can keep going. While
            # dragging we wait for the release, else the handle would jump back
            # to the middle from under the cursor.
            if tick in (0, self._SIZE_TICKS) and not slider.isSliderDown():
                self._anchor_size_slider(size)

        def on_release():
            if slider.value() in (0, self._SIZE_TICKS):
                self._anchor_size_slider(self._tick_to_size(slider.value()))

        slider.valueChanged.connect(on_change)
        slider.sliderReleased.connect(on_release)
        layout.addWidget(slider, stretch=1)
        layout.addWidget(label)

        self._point_size_popup = popup
        self._point_size_slider = slider
        self._point_size_label = label
        self._point_size_range = (
            self._SIZE_FALLBACK / self._SIZE_SPAN,
            self._SIZE_FALLBACK * self._SIZE_SPAN,
        )
        return popup

    def _sync_and_show_size_popup(self, anchor=None):
        """Show the size popup near `anchor` if any active target is a Points visual."""
        first = next(self._iter_points_visuals(), None)
        if first is None:
            if getattr(self, "_point_size_popup", None) is not None:
                self._point_size_popup.hide()
            return

        popup = self._ensure_point_size_popup()
        # Anchor the range on the size these points currently have, so the
        # slider is useful whether they're 0.01 or 100 units across.
        size = getattr(first.material, "size", None)
        self._anchor_size_slider(float(size) if size is not None else 0.0)

        if anchor is not None:
            popup.move(anchor.mapToGlobal(QtCore.QPoint(0, anchor.height())))
        popup.show()
        popup.raise_()

    def select_all(self):
        """Select all objects."""
        self.legend.selectAll()

    def select_none(self):
        """Select no objects."""
        self.legend.clearSelection()

    def invert_selection(self):
        """Invert selection."""
        for i in range(self.legend.count()):
            item = self.legend.item(i)
            if item.isSelected():
                self.legend.setItemSelected(item, False)
            else:
                self.legend.setItemSelected(item, True)

    def get_selected(self):
        """Get selected items."""
        sel = []
        for item in self.legend.selectedItems():
            sel.append(item._id)
        return sel

    @connect_color_picker
    def color_selected(self):
        """Set the active object to be the selected objects."""
        self.active_objects = "selected"
        self._sync_and_show_size_popup(anchor=self)
        self._show_color_picker()

    @set_viewer_stale
    def hide_all(self):
        """Hide all objects."""
        self.viewer.hide_objects(self.viewer.objects)

    @set_viewer_stale
    def hide_selected(self):
        """Hide selected objects."""
        sel = self.get_selected()
        if sel:
            self.viewer.hide_objects(self.get_selected())

    @set_viewer_stale
    def show_all(self):
        """Show all objects."""
        self.viewer.unhide_objects(None)

    @set_viewer_stale
    def show_selected(self):
        """Show selected objects."""
        sel = self.get_selected()
        if sel:
            self.viewer.unhide_objects(self.get_selected())

    @set_viewer_stale
    def invert_visibility(self):
        """Invert visibility of all objects."""
        vis = self.viewer.visible
        invis = self.viewer.invisible
        self.viewer.hide_objects(vis)
        self.viewer.unhide_objects(invis)

    @set_viewer_stale
    def delete_all(self):
        """Delete all objects."""
        self.viewer.remove_objects(self.viewer.objects)

    @set_viewer_stale
    def delete_selected(self):
        """Delete selected objects."""
        sel = self.get_selected()
        if sel:
            self.viewer.remove_objects(self.get_selected())

    def reset_active_objects(self):
        """Reset active objects."""
        self.active_objects = None

    def create_color_btn(self, name, color=None, callback=None):
        """Generate a colorize button ."""
        # Generate button
        color_btn = QtWidgets.QPushButton()

        # Make sure it doesn't take up too much space
        color_btn.setMaximumWidth(20)
        color_btn.setMaximumHeight(20)
        color_btn.setObjectName(str(name))
        color_btn._id = name  # this helps to identify the associated object

        # Set tooltip
        color_btn.setToolTip("Click to change color")

        # Legend rows pass no color and are painted by the refresh that
        # follows, which spares every new row a second `setStyleSheet`.
        color_btn._swatch_css = None
        if color is not None:
            set_swatch_color(color_btn, gfx.Color(color).css)

        # Connect callback (this just sets the active object)
        color_btn.clicked.connect(self.color_button_clicked)

        return color_btn

    def create_volume_btn(self, name, callback=None, color=None):
        """Generate a button to bring up the volume control."""
        # Generate button
        volume_btn = QtWidgets.QPushButton()

        # Make sure it doesn't take up too much space
        volume_btn.setMaximumWidth(20)
        volume_btn.setMaximumHeight(20)
        volume_btn.setObjectName(str(name))

        # Set tooltip
        volume_btn.setToolTip("Click to adjust volume")

        # See `Controls.create_color_btn` on the color being left to the refresh
        volume_btn._swatch_css = None
        if color is not None:
            set_swatch_color(volume_btn, gfx.Color(color).css)

        # Connect callback (this just sets the active object)
        volume_btn.clicked.connect(self.volume_button_clicked)

        return volume_btn

    def create_checkbox(
        self,
        name,
        parent_layout,
        targets=None,
        property=None,
        callback=None,
        toggle=[],
        index=None,
        default_value=False,
    ):
        """Create a checkbox to toggle a property."""
        checkbox = QtWidgets.QCheckBox(name)

        checkbox.setChecked(bool(default_value))

        def set_property(*args):
            path = property.split(".")
            for vis in self.viewer.scene.children:
                if isinstance(vis, targets):
                    # Navigate to the correct property
                    for p in path[:-1]:
                        vis = getattr(vis, p)
                    setattr(vis, path[-1], checkbox.isChecked())
            for e in toggle:
                e.setEnabled(checkbox.isChecked())
            if callback:
                callback(checkbox.isChecked())

        checkbox.toggled.connect(set_property)

        # set_property()
        if index is not None:
            parent_layout.insertWidget(index, checkbox)
        else:
            parent_layout.addWidget(checkbox)
        return checkbox

    def create_slider(
        self, name, min, max, targets, property, parent_layout, step=1, callback=None
    ):
        """Generate a slider to adjust a property."""
        layout = QtWidgets.QHBoxLayout()
        layout.addWidget(QtWidgets.QLabel(name))
        slide = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slide.setMinimum(min / step)
        slide.setMaximum(max / step)
        # slide.setSingleStep(step)
        val = 0
        for vis in self.viewer.scene.children:
            if isinstance(vis, targets):
                val = getattr(vis, property)
                break
        slide.setValue(val / step)

        if isinstance(step, float):
            val_label = QtWidgets.QLabel(f"{float(val):3.2f}")
        else:
            val_label = QtWidgets.QLabel(f"{int(val):03d}")

        layout.addWidget(val_label)

        def set_value(value):
            value = value * step
            if isinstance(step, float):
                val_label.setText(f"{float(value):3.2f}")
            else:
                val_label.setText(f"{int(value):03d}")

            for target in self.viewer.scene.children:
                if not isinstance(target, targets):
                    continue
                setattr(target, property, value)
            if callback:
                callback(value)

        slide.valueChanged.connect(set_value)

        layout.addWidget(slide)

        parent_layout.addLayout(layout)
        return slide

    def create_effect_dropdown(self, name, items, index, parent_layout):
        """Generate a labelled dropdown for a viewer-level (effect) property.

        `items` are the names to show and `index` the one to select. Connect
        to the returned QComboBox's `currentIndexChanged` to react to it.
        """
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel(name))
        dropdown = QtWidgets.QComboBox()
        dropdown.addItems(items)
        dropdown.setCurrentIndex(index)
        row.addWidget(dropdown)
        parent_layout.addLayout(row)
        return dropdown

    def create_effect_slider(
        self, name, min, max, step, value, parent_layout, callback
    ):
        """Generate a slider for a viewer-level (effect) property.

        Unlike `create_slider` this does not target scene objects but simply
        reports values to a callback; the initial value is passed explicitly.
        Note that the underlying QSlider is integer-valued: `slider.value()`
        returns ticks which need to be multiplied by `step`.
        """
        layout = QtWidgets.QHBoxLayout()
        layout.addWidget(QtWidgets.QLabel(name))

        if isinstance(step, float):
            val_label = QtWidgets.QLabel(f"{float(value):3.2f}")
        else:
            val_label = QtWidgets.QLabel(f"{int(value):03d}")
        layout.addWidget(val_label)

        slide = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slide.setMinimum(round(min / step))
        slide.setMaximum(round(max / step))
        slide.setValue(round(value / step))
        # For convenience: slider.value() * slider._step = actual value.
        # `_step` may be re-assigned (together with new min/max ticks) to
        # re-range the slider.
        slide._step = step

        def set_value(tick):
            value = tick * slide._step
            if isinstance(slide._step, float):
                val_label.setText(f"{float(value):3.2f}")
            else:
                val_label.setText(f"{int(value):03d}")
            callback(value)

        slide.valueChanged.connect(set_value)
        layout.addWidget(slide)

        parent_layout.addLayout(layout)
        return slide

    def close(self):
        """Close the controls."""
        # Keep shared picker alive but hide it when this controls closes.
        if Controls._active_color_controls is self:
            Controls._active_color_controls = None
        # Stop tracking the depth-of-field focus point (if we were)
        self._set_dof_focus_marker(False)
        # Stop any animation preview / recording that is still running
        self._anim_cleanup()
        self.color_picker.hide()
        if getattr(self, "_point_size_popup", None) is not None:
            self._point_size_popup.hide()
        # Our file dialogs are windows of their own and would be left behind
        self.close_file_dialogs()
        super().close()


class ElidedLabel(QtWidgets.QLabel):
    """A QLabel that elides its text with an ellipsis instead of growing the row.

    Used for legend names so the visibility checkbox and color button always stay
    visible: the label's width hint is zeroed, and the (full) text is painted
    elided to the right at render time so it adapts to resizes without any
    size-hint recomputation. The full text is shown in the tooltip.
    """

    clicked = QtCore.Signal()

    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self._full_text = ""
        self._selected = False
        # Width hint is ignored so a long name never pushes the controls out.
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self.setMinimumWidth(0)
        self.setText(text)

    def setText(self, text):
        self._full_text = "" if text is None else str(text)
        self.setToolTip(self._full_text)
        super().setText(self._full_text)
        self.update()

    def text(self):
        return self._full_text

    def setSelected(self, selected):
        """Toggle the selection highlight (yellow vs. white text)."""
        if selected != self._selected:
            self._selected = selected
            self.update()

    def sizeHint(self):
        return QtCore.QSize(0, self.fontMetrics().height())

    def minimumSizeHint(self):
        return QtCore.QSize(0, self.fontMetrics().height())

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(
            self._full_text, QtCore.Qt.ElideRight, rect.width()
        )
        painter.setPen(
            QtGui.QColor("yellow") if self._selected else QtGui.QColor("white")
        )
        painter.drawText(rect, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, elided)

    def mousePressEvent(self, event):
        # Accept the press so the matching release (and our `clicked` signal) is
        # delivered here rather than propagating to the list item.
        if event.button() == QtCore.Qt.LeftButton:
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class CollapsibleSection(QtWidgets.QWidget):
    """A checkbox header with a collapsible body of settings.

    Used for the effects tab: the header carries the effect's on/off switch
    while its parameters live in `content_layout` and stay hidden until the
    section is expanded. Switching an effect on expands it, i.e. shows what
    there is to tune.

    Parameters
    ----------
    title :         str
                    Label for the header checkbox.
    checked :       bool
                    Initial state of the header checkbox. Unlike a later
                    (user) toggle this neither expands the section nor emits
                    a signal, so it can be used to reflect the state of an
                    effect that is already on.
    collapsible :   bool
                    If False, no arrow is shown - use this for effects that
                    have no parameters.

    """

    def __init__(self, title, checked=False, collapsible=True, parent=None):
        super().__init__(parent)
        self._collapsible = collapsible

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QtWidgets.QWidget()
        header_layout = QtWidgets.QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(0)

        # Arrow-only toggle button (same look as the legend's group headers)
        self.arrow = QtWidgets.QToolButton()
        self.arrow.setArrowType(QtCore.Qt.RightArrow)
        self.arrow.setCheckable(True)
        self.arrow.setStyleSheet(
            "QToolButton {"
            " background: transparent;"
            " border: none;"
            " padding: 0px;"
            " }"
            "QToolButton:checked { background: transparent; border: none; }"
            "QToolButton:pressed { background: transparent; border: none; }"
            "QToolButton:hover { background: transparent; border: none; }"
        )
        self.arrow.setAutoRaise(True)
        self.arrow.setIconSize(QtCore.QSize(8, 8))
        self.arrow.setFixedWidth(16)
        self.arrow.setToolTip("Click to show/hide this effect's settings")
        self.arrow.setVisible(collapsible)
        header_layout.addWidget(self.arrow)
        if not collapsible:
            # Keep the checkbox in line with the collapsible sections'
            header_layout.addSpacing(16)

        self.checkbox = QtWidgets.QCheckBox(title)
        # Set before anything is connected below: reflecting an effect that is
        # already on must not look like the user just switched it on
        self.checkbox.setChecked(checked)
        header_layout.addWidget(self.checkbox)
        header_layout.addStretch(1)
        layout.addWidget(header)

        # Wrapped in a QWidget so the whole body can be hidden in one go
        self.content = QtWidgets.QWidget()
        self.content_layout = QtWidgets.QVBoxLayout(self.content)
        # Indent so the settings read as belonging to the header above
        self.content_layout.setContentsMargins(16, 0, 0, 0)
        self.content.setVisible(False)
        layout.addWidget(self.content)

        self.arrow.toggled.connect(self.setExpanded)
        self.checkbox.toggled.connect(
            lambda checked: self.setExpanded(True) if checked else None
        )

    def setExpanded(self, expanded):
        """Show/hide the section's body."""
        expanded = bool(expanded) and self._collapsible
        # This may re-enter via the arrow's `toggled` signal - which is fine,
        # the second pass finds everything already in place and stops there.
        self.arrow.setChecked(expanded)
        self.arrow.setArrowType(
            QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow
        )
        self.content.setVisible(expanded)

    def isExpanded(self):
        """Whether the section's body is currently shown."""
        return self.arrow.isChecked()


class QHLine(QtWidgets.QFrame):
    def __init__(self):
        super(QHLine, self).__init__()
        self.setFrameShape(QtWidgets.QFrame.HLine)
        self.setFrameShadow(QtWidgets.QFrame.Sunken)


class QVLine(QtWidgets.QFrame):
    def __init__(self):
        super(QVLine, self).__init__()
        self.setFrameShape(QtWidgets.QFrame.VLine)
        self.setFrameShadow(QtWidgets.QFrame.Sunken)
