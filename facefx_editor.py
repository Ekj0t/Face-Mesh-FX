
import sys
import os
import json
import cv2

from PySide6.QtCore import Qt, QTimer, Signal, QPointF
from PySide6.QtGui import (
    QImage, QPixmap, QPainter, QPainterPath, QPen, QColor
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QGraphicsView,
    QGraphicsScene, QGraphicsPixmapItem, QGraphicsPathItem,
    QFileDialog, QDialog, QPushButton, QLabel, QSlider,
    QSpinBox, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QMessageBox, QFrame, QCheckBox
)


# =========================================================
# GRAPHICS VIEW
# =========================================================

class PreviewView(QGraphicsView):

    mouseReleased = Signal()
    sceneClicked = Signal(float, float)

    def __init__(self, scene):
        super().__init__(scene)

        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self.setFrameShape(QFrame.Shape.NoFrame)

    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(
                event.position().toPoint()
            )

            self.sceneClicked.emit(
                scene_pos.x(),
                scene_pos.y()
            )

        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.mouseReleased.emit()


# =========================================================
# MAIN APPLICATION
# =========================================================

class FaceFXEditor(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("FaceFX Editor - v0.3.1")
        self.resize(1400, 850)

        # Video
        self.cap = None
        self.video_path = None
        self.fps = 30.0
        self.total_frames = 0
        self.current_frame = 0
        self.video_width = 0
        self.video_height = 0

        # Tracking
        self.tracking_data = None
        self.tracking_path = None
        self.show_landmarks = False
        self.selected_landmarks = set()
        self.landmark_click_radius = 12

        self.landmark_path_item = None
        self.selected_landmark_path_item = None

        # Asset
        self.overlay_item = None
        self.overlay_path = None
        self.reference_frame = None

        # Playback
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

        # Graphics scene
        self.scene = QGraphicsScene(self)

        self.video_item = QGraphicsPixmapItem()
        self.video_item.setZValue(-1)
        self.scene.addItem(self.video_item)

        self.build_ui()

        self.setStyleSheet("""
            QMainWindow {
                background-color: #202124;
                color: white;
            }

            QWidget {
                color: #eeeeee;
                font-size: 13px;
            }

            QGroupBox {
                border: 1px solid #444444;
                border-radius: 6px;
                margin-top: 12px;
                padding: 10px;
                font-weight: bold;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }

            QPushButton {
                background-color: #383a40;
                border: 1px solid #505258;
                border-radius: 5px;
                padding: 7px 12px;
            }

            QPushButton:hover {
                background-color: #50545c;
            }

            QSlider::groove:horizontal {
                height: 5px;
                background: #505258;
                border-radius: 2px;
            }

            QSlider::handle:horizontal {
                background: #42a5f5;
                width: 13px;
                margin: -5px 0;
                border-radius: 6px;
            }

            QSpinBox {
                background-color: #303238;
                border: 1px solid #505258;
                border-radius: 4px;
                padding: 4px;
            }
        """)

    # =====================================================
    # USER INTERFACE
    # =====================================================

    def build_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # LEFT PANEL

        left_panel = QVBoxLayout()

        self.view = PreviewView(self.scene)

        self.view.mouseReleased.connect(
            self.sync_controls
        )

        self.view.sceneClicked.connect(
            self.select_landmark
        )

        left_panel.addWidget(self.view, stretch=1)

        playback_layout = QHBoxLayout()

        self.load_video_btn = QPushButton("Load Video")
        self.load_video_btn.clicked.connect(self.load_video)

        self.prev_btn = QPushButton("◀ Frame")
        self.prev_btn.clicked.connect(self.previous_frame)

        self.play_btn = QPushButton("▶ Play")
        self.play_btn.clicked.connect(self.toggle_playback)

        self.next_btn = QPushButton("Frame ▶")
        self.next_btn.clicked.connect(self.next_frame)

        for widget in (
            self.load_video_btn,
            self.prev_btn,
            self.play_btn,
            self.next_btn
        ):
            playback_layout.addWidget(widget)

        left_panel.addLayout(playback_layout)

        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, 0)
        self.timeline.valueChanged.connect(self.seek_frame)

        left_panel.addWidget(self.timeline)

        self.frame_label = QLabel("Frame: 0 / 0")
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        left_panel.addWidget(self.frame_label)

        # RIGHT PANEL

        right_panel = QVBoxLayout()
        right_panel.setSpacing(12)

        # ASSET GROUP

        asset_group = QGroupBox("Asset")
        asset_layout = QVBoxLayout(asset_group)

        self.load_asset_btn = QPushButton("Import PNG")
        self.load_asset_btn.clicked.connect(self.load_asset)

        self.asset_label = QLabel("No asset loaded")
        self.asset_label.setWordWrap(True)

        asset_layout.addWidget(self.load_asset_btn)
        asset_layout.addWidget(self.asset_label)

        right_panel.addWidget(asset_group)

        # REFERENCE GROUP

        reference_group = QGroupBox("Reference Frame")
        reference_layout = QVBoxLayout(reference_group)

        self.reference_label = QLabel(
            "No reference frame selected"
        )

        self.set_reference_btn = QPushButton(
            "Set Current Frame as Reference"
        )

        self.set_reference_btn.clicked.connect(
            self.set_reference_frame
        )

        reference_layout.addWidget(self.reference_label)
        reference_layout.addWidget(self.set_reference_btn)

        right_panel.addWidget(reference_group)

        # TRACKING GROUP

        tracking_group = QGroupBox("Face Tracking")
        tracking_layout = QVBoxLayout(tracking_group)

        self.load_tracking_btn = QPushButton(
            "Load Tracking JSON"
        )

        self.load_tracking_btn.clicked.connect(
            lambda: self.load_tracking_data()
        )

        self.tracking_label = QLabel(
            "No tracking data loaded"
        )

        self.tracking_label.setWordWrap(True)

        self.landmark_checkbox = QCheckBox(
            "Show Facial Landmarks"
        )

        self.landmark_checkbox.setEnabled(False)

        self.landmark_checkbox.toggled.connect(
            self.toggle_landmarks
        )

        self.landmark_info_label = QLabel(
            "Click a green landmark to select it."
        )

        self.landmark_info_label.setWordWrap(True)

        self.clear_landmarks_btn = QPushButton(
            "Clear Selected Landmarks"
        )

        self.clear_landmarks_btn.clicked.connect(
            self.clear_selected_landmarks
        )

        tracking_layout.addWidget(self.load_tracking_btn)
        tracking_layout.addWidget(self.tracking_label)
        tracking_layout.addWidget(self.landmark_checkbox)
        tracking_layout.addWidget(self.landmark_info_label)
        tracking_layout.addWidget(self.clear_landmarks_btn)

        right_panel.addWidget(tracking_group)

        # TRANSFORM GROUP

        transform_group = QGroupBox("Transform")
        transform_layout = QGridLayout(transform_group)

        transform_layout.addWidget(QLabel("Position X"), 0, 0)

        self.x_spin = self.create_spinbox(
            -10000, 10000, 0
        )

        transform_layout.addWidget(self.x_spin, 0, 1)

        transform_layout.addWidget(QLabel("Position Y"), 1, 0)

        self.y_spin = self.create_spinbox(
            -10000, 10000, 0
        )

        transform_layout.addWidget(self.y_spin, 1, 1)

        transform_layout.addWidget(QLabel("Scale (%)"), 2, 0)

        self.scale_slider = QSlider(
            Qt.Orientation.Horizontal
        )

        self.scale_slider.setRange(1, 300)
        self.scale_slider.setValue(100)

        self.scale_label = QLabel("100%")

        transform_layout.addWidget(self.scale_slider, 2, 1)
        transform_layout.addWidget(self.scale_label, 2, 2)

        transform_layout.addWidget(QLabel("Rotation"), 3, 0)

        self.rotation_slider = QSlider(
            Qt.Orientation.Horizontal
        )

        self.rotation_slider.setRange(-180, 180)

        self.rotation_label = QLabel("0°")

        transform_layout.addWidget(self.rotation_slider, 3, 1)
        transform_layout.addWidget(self.rotation_label, 3, 2)

        transform_layout.addWidget(QLabel("Opacity"), 4, 0)

        self.opacity_slider = QSlider(
            Qt.Orientation.Horizontal
        )

        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)

        self.opacity_label = QLabel("100%")

        transform_layout.addWidget(self.opacity_slider, 4, 1)
        transform_layout.addWidget(self.opacity_label, 4, 2)

        right_panel.addWidget(transform_group)

        self.x_spin.valueChanged.connect(self.update_overlay)
        self.y_spin.valueChanged.connect(self.update_overlay)

        self.scale_slider.valueChanged.connect(
            self.update_overlay
        )

        self.rotation_slider.valueChanged.connect(
            self.update_overlay
        )

        self.opacity_slider.valueChanged.connect(
            self.update_overlay
        )

        # CONFIGURATION GROUP

        config_group = QGroupBox("Configuration")
        config_layout = QVBoxLayout(config_group)

        save_btn = QPushButton("Save Effect Configuration")
        save_btn.clicked.connect(self.save_config)

        load_btn = QPushButton("Load Effect Configuration")
        load_btn.clicked.connect(self.load_config)

        config_layout.addWidget(save_btn)
        config_layout.addWidget(load_btn)

        right_panel.addWidget(config_group)
        right_panel.addStretch()

        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        right_widget.setFixedWidth(340)

        main_layout.addLayout(left_panel, stretch=1)
        main_layout.addWidget(right_widget)

    # =====================================================
    # HELPERS
    # =====================================================

    def create_spinbox(self, minimum, maximum, value):

        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)

        return spin

    def stop_playback(self):

        self.timer.stop()
        self.play_btn.setText("▶ Play")

    # =====================================================
    # VIDEO
    # =====================================================

    def load_video(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video",
            "",
            "Video Files (*.mp4 *.mov *.avi *.mkv)",
            options=QFileDialog.Option.DontUseNativeDialog
        )

        if path:
            self.open_video(path)

    def open_video(self, path):

        self.stop_playback()

        if self.cap is not None:
            self.cap.release()

        self.cap = cv2.VideoCapture(path)

        if not self.cap.isOpened():

            self.cap.release()
            self.cap = None

            QMessageBox.warning(
                self, "Error", "Could not open video."
            )

            return False

        self.video_path = os.path.abspath(path)

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

        if self.fps <= 0:
            self.fps = 30.0

        self.total_frames = int(
            self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        self.video_width = int(
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.video_height = int(
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if self.total_frames <= 0:

            self.cap.release()
            self.cap = None

            QMessageBox.warning(
                self, "Error",
                "Video contains no readable frames."
            )

            return False

        self.clear_tracking_data()

        self.reference_frame = None

        self.reference_label.setText(
            "No reference frame selected"
        )

        self.timeline.blockSignals(True)

        self.timeline.setRange(
            0, self.total_frames - 1
        )

        self.timeline.setValue(0)

        self.timeline.blockSignals(False)

        self.current_frame = 0

        self.scene.setSceneRect(
            0, 0, self.video_width, self.video_height
        )

        self.display_frame(0)

        self.view.fitInView(
            self.scene.sceneRect(),
            Qt.AspectRatioMode.KeepAspectRatio
        )

        return True

    def display_frame(self, frame_number):

        if self.cap is None:
            return

        frame_number = max(
            0,
            min(frame_number, self.total_frames - 1)
        )

        self.cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number
        )

        success, frame = self.cap.read()

        if not success:
            return

        self.current_frame = frame_number

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        h, w, _ = rgb.shape

        qimage = QImage(
            rgb.data,
            w,
            h,
            rgb.strides[0],
            QImage.Format.Format_RGB888
        ).copy()

        self.video_item.setPixmap(
            QPixmap.fromImage(qimage)
        )

        self.timeline.blockSignals(True)
        self.timeline.setValue(frame_number)
        self.timeline.blockSignals(False)

        self.frame_label.setText(
            f"Frame: {frame_number} / {self.total_frames - 1}"
        )

        self.draw_landmarks()
        self.view.viewport().update()

    def seek_frame(self, value):

        if self.cap is not None:
            self.display_frame(value)

    def previous_frame(self):

        if self.cap is None:
            return

        self.stop_playback()
        self.display_frame(self.current_frame - 1)

    def next_frame(self):

        if self.cap is None:
            return

        next_index = self.current_frame + 1

        if next_index >= self.total_frames:
            self.stop_playback()
            return

        self.display_frame(next_index)

    def toggle_playback(self):

        if self.cap is None:
            return

        if self.timer.isActive():
            self.stop_playback()

        else:

            if self.current_frame >= self.total_frames - 1:
                self.display_frame(0)

            interval = max(1, int(1000 / self.fps))

            self.timer.start(interval)
            self.play_btn.setText("⏸ Pause")

    # =====================================================
    # ASSET
    # =====================================================

    def load_asset(self):

        if self.cap is None:

            QMessageBox.warning(
                self, "No Video",
                "Load a video before importing an asset."
            )

            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select PNG Asset",
            "",
            "PNG Images (*.png)",
            options=QFileDialog.Option.DontUseNativeDialog
        )

        if not path:
            return

        pixmap = QPixmap(path)

        if pixmap.isNull():

            QMessageBox.warning(
                self, "Error", "Could not load PNG."
            )

            return

        if self.overlay_item is not None:
            self.scene.removeItem(self.overlay_item)

        self.overlay_path = os.path.abspath(path)

        self.overlay_item = QGraphicsPixmapItem(pixmap)

        self.overlay_item.setOffset(
            -pixmap.width() / 2,
            -pixmap.height() / 2
        )

        self.overlay_item.setZValue(1)

        self.overlay_item.setFlag(
            QGraphicsPixmapItem.GraphicsItemFlag.ItemIsMovable,
            True
        )

        self.overlay_item.setFlag(
            QGraphicsPixmapItem.GraphicsItemFlag.ItemIsSelectable,
            True
        )

        self.overlay_item.setFlag(
            QGraphicsPixmapItem.GraphicsItemFlag.ItemSendsGeometryChanges,
            True
        )

        self.scene.addItem(self.overlay_item)

        self.overlay_item.setPos(
            self.video_width / 2,
            self.video_height / 2
        )

        initial_scale = (
            self.video_width * 0.25
        ) / pixmap.width()

        initial_scale = max(
            0.01, min(initial_scale, 3.0)
        )

        self.scale_slider.setValue(
            int(initial_scale * 100)
        )

        self.rotation_slider.setValue(0)
        self.opacity_slider.setValue(100)

        self.asset_label.setText(
            os.path.basename(path)
        )

        self.sync_controls()
        self.update_overlay()

    def update_overlay(self, *args):

        if self.overlay_item is None:
            return

        x = self.x_spin.value()
        y = self.y_spin.value()

        scale = self.scale_slider.value() / 100.0
        rotation = self.rotation_slider.value()
        opacity = self.opacity_slider.value() / 100.0

        self.overlay_item.setPos(x, y)
        self.overlay_item.setScale(scale)
        self.overlay_item.setRotation(rotation)
        self.overlay_item.setOpacity(opacity)

        self.scale_label.setText(
            f"{self.scale_slider.value()}%"
        )

        self.rotation_label.setText(
            f"{rotation}°"
        )

        self.opacity_label.setText(
            f"{self.opacity_slider.value()}%"
        )

    def sync_controls(self):

        if self.overlay_item is None:
            return

        pos = self.overlay_item.pos()

        self.x_spin.blockSignals(True)
        self.y_spin.blockSignals(True)

        self.x_spin.setValue(round(pos.x()))
        self.y_spin.setValue(round(pos.y()))

        self.x_spin.blockSignals(False)
        self.y_spin.blockSignals(False)

    # =====================================================
    # REFERENCE FRAME
    # =====================================================

    def set_reference_frame(self):

        if self.cap is None:
            return

        self.reference_frame = self.current_frame

        self.reference_label.setText(
            f"Reference frame: {self.reference_frame}"
        )

    # =====================================================
    # TRACKING DATA
    # =====================================================

    def clear_tracking_data(self):

        self.tracking_data = None
        self.tracking_path = None
        self.show_landmarks = False

        self.selected_landmarks.clear()

        self.landmark_checkbox.blockSignals(True)
        self.landmark_checkbox.setChecked(False)
        self.landmark_checkbox.setEnabled(False)
        self.landmark_checkbox.blockSignals(False)

        self.tracking_label.setText(
            "No tracking data loaded"
        )

        self.landmark_info_label.setText(
            "Click a green landmark to select it."
        )

        self.draw_landmarks()

    def load_tracking_data(self, path=None):

        print("\n[FaceFX] Load Tracking clicked")

        if self.cap is None:

            QMessageBox.warning(
                self, "No Video",
                "Load the video before loading tracking data."
            )

            return False

        # Only open a file picker when no path was supplied.
        # load_config() supplies the tracking path directly.

        if path is None:

            print("[FaceFX] Opening Qt file dialog")

            try:

                dialog = QFileDialog(self)

                dialog.setWindowTitle(
                    "Load Tracking Data"
                )

                dialog.setNameFilter(
                    "JSON Files (*.json)"
                )

                dialog.setFileMode(
                    QFileDialog.FileMode.ExistingFile
                )

                dialog.setOption(
                    QFileDialog.Option.DontUseNativeDialog,
                    True
                )

                print("[FaceFX] Showing dialog")

                if dialog.exec() != QDialog.DialogCode.Accepted:

                    print("[FaceFX] Dialog cancelled")
                    return False

                selected_files = dialog.selectedFiles()

                if not selected_files:
                    return False

                path = selected_files[0]

                print("[FaceFX] Selected:", path)

            except Exception as error:

                print("[FaceFX] Dialog error:", repr(error))

                QMessageBox.critical(
                    self, "Dialog Error", str(error)
                )

                return False

        else:

            print(
                "[FaceFX] Using supplied tracking path:",
                path
            )

        print("[FaceFX] Starting JSON loading")

        try:

            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)

            print("[FaceFX] JSON loaded")

            # Check that this is tracking data, not effect_config.json.
            if "video" not in data or "frames" not in data:

                raise ValueError(
                    "This is not a tracking JSON file. "
                    "Select tracking_data.json."
                )

            metadata = data["video"]
            frames = data["frames"]

            if metadata["width"] != self.video_width:
                raise ValueError("Video width does not match.")

            if metadata["height"] != self.video_height:
                raise ValueError("Video height does not match.")

            if abs(metadata["fps"] - self.fps) > 0.05:
                raise ValueError("Video FPS does not match.")

            if len(frames) != self.total_frames:
                raise ValueError("Video frame count does not match.")

            detected_faces = 0

            for index, frame in enumerate(frames):

                if frame["frame"] != index:
                    raise ValueError(
                        f"Frame numbering mismatch at frame {index}."
                    )

                for face in frame.get("faces", []):

                    landmarks = face["landmarks"]

                    if len(landmarks) != 478:
                        raise ValueError(
                            f"Expected 478 landmarks at frame {index}."
                        )

                    for landmark in landmarks:

                        if not all(
                            key in landmark
                            for key in ("id", "x", "y")
                        ):
                            raise ValueError(
                                f"Invalid landmark at frame {index}."
                            )

                    detected_faces += 1

            if detected_faces == 0:
                raise ValueError("No facial landmarks found.")

            print("[FaceFX] Validation successful")

            self.tracking_data = data
            self.tracking_path = os.path.abspath(path)

            # Clear old selections when loading new tracking data.
            # load_config() restores saved selections afterwards.
            self.selected_landmarks.clear()

            self.landmark_checkbox.blockSignals(True)
            self.landmark_checkbox.setChecked(False)
            self.landmark_checkbox.setEnabled(True)
            self.landmark_checkbox.blockSignals(False)

            self.show_landmarks = False

            self.tracking_label.setText(
                f"Loaded: {os.path.basename(path)}\n"
                f"Frames: {len(frames)}\n"
                f"Face detections: {detected_faces}"
            )

            self.landmark_info_label.setText(
                "Click a green landmark to select it."
            )

            self.draw_landmarks()

            QMessageBox.information(
                self,
                "Tracking Loaded",
                "Tracking data loaded successfully."
            )

            return True

        except Exception as error:

            print(
                "[FaceFX] Tracking error:",
                repr(error)
            )

            self.clear_tracking_data()

            QMessageBox.critical(
                self, "Tracking Error", str(error)
            )

            return False

    # =====================================================
    # LANDMARK VISIBILITY
    # =====================================================

    def toggle_landmarks(self, checked):

        self.show_landmarks = checked
        self.draw_landmarks()

    # =====================================================
    # LANDMARK SELECTION
    # =====================================================

    def select_landmark(self, scene_x, scene_y):

        if not self.show_landmarks:
            return

        if self.tracking_data is None:
            return

        if self.current_frame >= len(
            self.tracking_data["frames"]
        ):
            return

        frame_data = self.tracking_data["frames"][
            self.current_frame
        ]

        faces = frame_data.get("faces", [])

        if not faces:
            return

        click_pos = self.view.mapFromScene(
            QPointF(scene_x, scene_y)
        )

        nearest_landmark = None
        nearest_distance = float("inf")

        for face_index, face in enumerate(faces):

            for landmark in face["landmarks"]:

                landmark_id = landmark["id"]

                x = landmark["x"] * self.video_width
                y = landmark["y"] * self.video_height

                landmark_view_pos = self.view.mapFromScene(
                    QPointF(x, y)
                )

                dx = landmark_view_pos.x() - click_pos.x()
                dy = landmark_view_pos.y() - click_pos.y()

                distance = (dx * dx + dy * dy) ** 0.5

                if distance < nearest_distance:

                    nearest_distance = distance

                    nearest_landmark = {
                        "id": landmark_id,
                        "x": x,
                        "y": y,
                        "normalized_x": landmark["x"],
                        "normalized_y": landmark["y"],
                        "face_index": face_index
                    }

        if (
            nearest_landmark is None
            or nearest_distance > self.landmark_click_radius
        ):
            return

        landmark_id = nearest_landmark["id"]

        if landmark_id in self.selected_landmarks:
            self.selected_landmarks.remove(landmark_id)
        else:
            self.selected_landmarks.add(landmark_id)

        self.update_landmark_info(nearest_landmark)
        self.draw_landmarks()

    def update_landmark_info(self, landmark):

        selected_count = len(self.selected_landmarks)

        self.landmark_info_label.setText(
            f"Last clicked: {landmark['id']}\n"
            f"Face: {landmark['face_index']}\n"
            f"Pixel X: {landmark['x']:.1f}\n"
            f"Pixel Y: {landmark['y']:.1f}\n"
            f"Normalized X: {landmark['normalized_x']:.4f}\n"
            f"Normalized Y: {landmark['normalized_y']:.4f}\n\n"
            f"Selected landmarks: {selected_count}\n"
            f"IDs: {sorted(self.selected_landmarks)}"
        )

    def clear_selected_landmarks(self):

        self.selected_landmarks.clear()

        self.landmark_info_label.setText(
            "Click a green landmark to select it."
        )

        self.draw_landmarks()

    # =====================================================
    # DRAW LANDMARKS
    # =====================================================

    def draw_landmarks(self):

        if self.landmark_path_item is None:

            self.landmark_path_item = QGraphicsPathItem()
            self.landmark_path_item.setZValue(0)

            self.landmark_path_item.setPen(
                QPen(QColor(0, 255, 100), 0)
            )

            self.landmark_path_item.setBrush(
                QColor(0, 255, 100)
            )

            self.scene.addItem(
                self.landmark_path_item
            )

        if self.selected_landmark_path_item is None:

            self.selected_landmark_path_item = QGraphicsPathItem()
            self.selected_landmark_path_item.setZValue(2)

            self.selected_landmark_path_item.setPen(
                QPen(QColor(255, 60, 60), 0)
            )

            self.selected_landmark_path_item.setBrush(
                QColor(255, 60, 60)
            )

            self.scene.addItem(
                self.selected_landmark_path_item
            )

        normal_path = QPainterPath()
        selected_path = QPainterPath()

        if (
            not self.show_landmarks
            or self.tracking_data is None
            or self.current_frame >= len(
                self.tracking_data["frames"]
            )
        ):

            self.landmark_path_item.setPath(normal_path)

            self.selected_landmark_path_item.setPath(
                selected_path
            )

            return

        frame_data = self.tracking_data["frames"][
            self.current_frame
        ]

        faces = frame_data.get("faces", [])

        radius = 2.0
        selected_radius = 4.0

        for face in faces:

            for landmark in face["landmarks"]:

                landmark_id = landmark["id"]

                x = landmark["x"] * self.video_width
                y = landmark["y"] * self.video_height

                if landmark_id in self.selected_landmarks:

                    selected_path.addEllipse(
                        x - selected_radius,
                        y - selected_radius,
                        selected_radius * 2,
                        selected_radius * 2
                    )

                else:

                    normal_path.addEllipse(
                        x - radius,
                        y - radius,
                        radius * 2,
                        radius * 2
                    )

        self.landmark_path_item.setPath(normal_path)

        self.selected_landmark_path_item.setPath(
            selected_path
        )

    # =====================================================
    # SAVE CONFIGURATION
    # =====================================================

    def save_config(self):

        if self.overlay_item is None:

            QMessageBox.warning(
                self, "No Asset",
                "Import a PNG before saving."
            )

            return

        if self.video_path is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Effect Configuration",
            "effect_config.json",
            "JSON Files (*.json)",
            options=QFileDialog.Option.DontUseNativeDialog
        )

        if not path:
            return

        pos = self.overlay_item.pos()

        config = {

            "schema_version": 1,

            "video": {
                "path": os.path.abspath(self.video_path),
                "fps": self.fps,
                "width": self.video_width,
                "height": self.video_height,
                "total_frames": self.total_frames
            },

            "tracking_source": (
                os.path.abspath(self.tracking_path)
                if self.tracking_path else None
            ),

            "reference_frame": (
                self.reference_frame
                if self.reference_frame is not None
                else self.current_frame
            ),

            "asset": os.path.abspath(self.overlay_path),

            "transform": {
                "x": pos.x(),
                "y": pos.y(),
                "scale": self.overlay_item.scale(),
                "rotation": self.overlay_item.rotation(),
                "opacity": self.overlay_item.opacity()
            },

            "tracking": {
                "method": None,
                "anchor_landmarks": sorted(
                    list(self.selected_landmarks)
                ),
                "reference_points": []
            }
        }

        try:

            with open(path, "w", encoding="utf-8") as file:
                json.dump(config, file, indent=4)

            QMessageBox.information(
                self,
                "Saved",
                "Effect configuration saved successfully."
            )

        except OSError as error:

            QMessageBox.critical(
                self, "Save Error", str(error)
            )

    # =====================================================
    # LOAD CONFIGURATION
    # =====================================================

    def load_config(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Effect Configuration",
            "",
            "JSON Files (*.json)",
            options=QFileDialog.Option.DontUseNativeDialog
        )

        if not path:
            return

        try:

            with open(path, "r", encoding="utf-8") as file:
                config = json.load(file)

            video_path = config["video"]["path"]

            if not os.path.exists(video_path):
                raise FileNotFoundError(
                    "Original video could not be found."
                )

            if not self.open_video(video_path):
                return

            metadata = config["video"]

            if (
                metadata["width"] != self.video_width
                or metadata["height"] != self.video_height
                or metadata["total_frames"] != self.total_frames
                or abs(metadata["fps"] - self.fps) > 0.05
            ):

                raise ValueError(
                    "Saved configuration does not match the original video."
                )

            # Reference frame

            reference = config.get("reference_frame", 0)

            if not isinstance(reference, int):
                raise ValueError("Invalid reference frame.")

            if not 0 <= reference < self.total_frames:
                raise ValueError("Reference frame is outside the video.")

            self.reference_frame = reference

            self.reference_label.setText(
                f"Reference frame: {reference}"
            )

            self.display_frame(reference)

            # Asset

            asset_path = config["asset"]

            if not os.path.exists(asset_path):
                raise FileNotFoundError(
                    "PNG asset could not be found."
                )

            pixmap = QPixmap(asset_path)

            if pixmap.isNull():
                raise RuntimeError("Could not load PNG asset.")

            if self.overlay_item is not None:
                self.scene.removeItem(self.overlay_item)

            self.overlay_item = QGraphicsPixmapItem(pixmap)

            self.overlay_item.setOffset(
                -pixmap.width() / 2,
                -pixmap.height() / 2
            )

            self.overlay_item.setZValue(1)

            self.overlay_item.setFlag(
                QGraphicsPixmapItem.GraphicsItemFlag.ItemIsMovable,
                True
            )

            self.overlay_item.setFlag(
                QGraphicsPixmapItem.GraphicsItemFlag.ItemIsSelectable,
                True
            )

            self.overlay_item.setFlag(
                QGraphicsPixmapItem.GraphicsItemFlag.ItemSendsGeometryChanges,
                True
            )

            self.scene.addItem(self.overlay_item)

            # Transform

            transform = config["transform"]

            self.overlay_item.setPos(
                transform["x"],
                transform["y"]
            )

            self.overlay_item.setScale(
                transform["scale"]
            )

            self.overlay_item.setRotation(
                transform["rotation"]
            )

            self.overlay_item.setOpacity(
                transform["opacity"]
            )

            self.overlay_path = os.path.abspath(asset_path)

            self.asset_label.setText(
                os.path.basename(asset_path)
            )

            self.scale_slider.setValue(
                round(transform["scale"] * 100)
            )

            self.rotation_slider.setValue(
                round(transform["rotation"])
            )

            self.opacity_slider.setValue(
                round(transform["opacity"] * 100)
            )

            self.sync_controls()

            # Tracking data
            tracking_path = config.get("tracking_source")

            if tracking_path:

                if os.path.exists(tracking_path):

                    tracking_loaded = self.load_tracking_data(
                        tracking_path
                    )

                    if not tracking_loaded:
                        raise ValueError(
                            "The saved tracking data could not be loaded."
                        )

                else:

                    QMessageBox.warning(
                        self,
                        "Tracking Data Missing",
                        "The saved tracking JSON could not be found."
                    )

            # Restore anchors AFTER loading tracking data,
            # because loading new tracking clears old selections.

            tracking_config = config.get("tracking", {})

            saved_landmarks = tracking_config.get(
                "anchor_landmarks", []
            )

            self.selected_landmarks = set(saved_landmarks)

            self.draw_landmarks()

            self.view.fitInView(
                self.scene.sceneRect(),
                Qt.AspectRatioMode.KeepAspectRatio
            )

        except (
            KeyError,
            TypeError,
            ValueError,
            OSError,
            RuntimeError,
            json.JSONDecodeError
        ) as error:

            QMessageBox.critical(
                self,
                "Configuration Error",
                str(error)
            )

    # =====================================================
    # CLOSE
    # =====================================================

    def closeEvent(self, event):

        self.stop_playback()

        if self.cap is not None:
            self.cap.release()

        event.accept()


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = FaceFXEditor()
    window.show()

    sys.exit(app.exec())
