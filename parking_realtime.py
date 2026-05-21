from __future__ import annotations

import argparse
import csv
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


DEFAULT_CAMERA_SOURCE = "http://10.0.10.191:4747/video"
DEFAULT_MODEL_PATH = "yolov5s.onnx"
DEFAULT_SAMPLE_IMAGE = "image-1775900030932.png"
DEFAULT_OUTPUT_IMAGE = "parking_output.png"
DEFAULT_SLOTS_PATH = "parking_slots.csv"
LEGACY_REFERENCE_WIDTH = 2592
LEGACY_REFERENCE_HEIGHT = 1944
MODEL_INPUT_SIZE = 640
WINDOW_ORIGINAL = "Original Feed"
WINDOW_OUTPUT = "Parking Detection"
WINDOW_MAPPER = "Slot Mapper"
DEFAULT_LAYOUT_KEY = "default"
VEHICLE_CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


RAW_SLOTS = [
    ("611", 1240, 1596, 380, 347),
    ("612", 292, 1552, 380, 380),
    ("206", 1964, 1002, 340, 340),
    ("207", 1485, 1011, 330, 330),
    ("208", 1088, 1016, 360, 360),
    ("209", 720, 1010, 360, 360),
    ("210", 362, 1054, 320, 320),
    ("211", 32, 1048, 300, 300),
    ("238", 2331, 477, 166, 166),
    ("239", 2139, 473, 166, 166),
    ("240", 1913, 467, 186, 186),
    ("241", 1709, 457, 186, 186),
    ("242", 1466, 440, 216, 216),
    ("243", 1212, 440, 216, 216),
    ("244", 988, 450, 216, 216),
    ("245", 774, 442, 216, 216),
    ("246", 550, 442, 216, 216),
    ("247", 298, 454, 196, 196),
    ("248", 80, 456, 196, 196),
    ("274", 2287, 285, 130, 130),
    ("275", 2103, 267, 150, 150),
    ("276", 1929, 281, 150, 150),
    ("277", 1743, 261, 170, 170),
    ("278", 1569, 259, 170, 170),
    ("279", 1371, 259, 170, 170),
    ("280", 1193, 251, 170, 170),
    ("281", 1003, 259, 170, 170),
    ("282", 825, 265, 170, 170),
    ("283", 643, 263, 170, 170),
    ("284", 453, 251, 170, 170),
    ("285", 246, 246, 160, 160),
    ("286", 32, 254, 160, 160),
    ("309", 1973, 87, 130, 130),
    ("310", 1843, 87, 130, 130),
    ("311", 1707, 85, 130, 130),
    ("312", 1564, 80, 140, 140),
    ("313", 1412, 78, 140, 140),
    ("314", 1284, 78, 140, 140),
    ("315", 1142, 78, 140, 140),
    ("316", 1000, 74, 140, 140),
    ("317", 846, 66, 140, 140),
    ("318", 716, 58, 140, 140),
    ("319", 570, 70, 140, 140),
    ("320", 416, 80, 140, 140),
    ("321", 277, 67, 130, 130),
    ("322", 135, 63, 130, 130),
]


@dataclass(frozen=True)
class ParkingSlot:
    slot_id: str
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class SlotLayout:
    source_key: str
    reference_width: int
    reference_height: int
    slots: list[ParkingSlot]


@dataclass(frozen=True)
class SlotLayoutScore:
    layout_key: str
    raw_score: float
    anchor_hits: int
    overlap_score: float
    center_score: float
    occupied_slots: int


@dataclass(frozen=True)
class ScaledParkingSlot:
    slot_id: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class Detection:
    left: int
    top: int
    width: int
    height: int
    score: float
    class_id: int

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.width, self.height)

    @property
    def class_name(self) -> str:
        return VEHICLE_CLASS_NAMES.get(self.class_id, str(self.class_id))


@dataclass
class StreamState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop_event: threading.Event = field(default_factory=threading.Event)
    latest_frame: np.ndarray | None = None
    latest_frame_id: int = 0
    latest_detections: list[Detection] = field(default_factory=list)
    latest_detection_frame_id: int = 0
    last_inference_ms: float = 0.0
    last_error: str = ""
    capture_failures: int = 0


@dataclass
class SlotLayoutSelector:
    slot_layouts: dict[str, SlotLayout]
    smoothed_scores: dict[str, float] = field(default_factory=dict)
    current_key: str | None = None
    candidate_key: str | None = None
    candidate_streak: int = 0

    def _matched_layout(self, source_name: str) -> SlotLayout | None:
        for source_key in derive_source_keys(source_name):
            layout = self.slot_layouts.get(source_key)
            if layout is not None:
                self.current_key = source_key
                self.candidate_key = None
                self.candidate_streak = 0
                return layout
        return None

    def current_layout(self) -> SlotLayout:
        if not self.slot_layouts:
            raise RuntimeError("No slot layouts were loaded.")
        if self.current_key is None or self.current_key not in self.slot_layouts:
            self.current_key = next(iter(self.slot_layouts))
        return self.slot_layouts[self.current_key]

    def choose_for_image(
        self,
        frame_shape: tuple[int, int, int],
        detections: list[Detection],
        source_name: str,
    ) -> tuple[SlotLayout, str]:
        matched_layout = self._matched_layout(source_name)
        if matched_layout is not None:
            return matched_layout, f"Layout: {matched_layout.source_key} (source match)"

        if len(self.slot_layouts) == 1:
            layout = self.current_layout()
            return layout, f"Layout: {layout.source_key}"

        ranked_scores = self._score_layouts(frame_shape, detections)
        if not ranked_scores:
            layout = self.current_layout()
            return layout, f"Layout: {layout.source_key} (waiting for vehicles)"

        self.current_key = ranked_scores[0][0]
        return self._summarize_current_layout(ranked_scores)

    def choose_for_stream(
        self,
        frame_shape: tuple[int, int, int],
        detections: list[Detection],
        source_name: str,
    ) -> tuple[SlotLayout, str]:
        matched_layout = self._matched_layout(source_name)
        if matched_layout is not None:
            return matched_layout, f"Layout: {matched_layout.source_key} (source match)"

        if len(self.slot_layouts) == 1:
            layout = self.current_layout()
            return layout, f"Layout: {layout.source_key}"

        ranked_scores = self._score_layouts(frame_shape, detections)
        if not ranked_scores:
            layout = self.current_layout()
            return layout, f"Layout: {layout.source_key} (waiting for vehicles)"

        best_key = ranked_scores[0][0]
        if self.current_key is None:
            self.current_key = best_key
        elif best_key != self.current_key:
            current_score = self.smoothed_scores.get(self.current_key, float("-inf"))
            best_score = self.smoothed_scores[best_key]
            if self.candidate_key == best_key:
                self.candidate_streak += 1
            else:
                self.candidate_key = best_key
                self.candidate_streak = 1

            if self.candidate_streak >= 2 and best_score >= current_score + 1.25:
                self.current_key = best_key
                self.candidate_key = None
                self.candidate_streak = 0
        else:
            self.candidate_key = None
            self.candidate_streak = 0

        return self._summarize_current_layout(ranked_scores)

    def _score_layouts(
        self,
        frame_shape: tuple[int, int, int],
        detections: list[Detection],
    ) -> list[tuple[str, SlotLayoutScore, float]]:
        if not detections:
            return []

        ranked_scores: list[tuple[str, SlotLayoutScore, float]] = []
        for layout_key, layout in self.slot_layouts.items():
            score = score_slot_layout(layout, frame_shape, detections)
            previous = self.smoothed_scores.get(layout_key)
            smoothed = score.raw_score if previous is None else previous * 0.6 + score.raw_score * 0.4
            self.smoothed_scores[layout_key] = smoothed
            ranked_scores.append((layout_key, score, smoothed))

        ranked_scores.sort(key=lambda item: item[2], reverse=True)
        return ranked_scores

    def _summarize_current_layout(
        self,
        ranked_scores: list[tuple[str, SlotLayoutScore, float]],
    ) -> tuple[SlotLayout, str]:
        layout = self.current_layout()
        by_key = {layout_key: (score, smoothed) for layout_key, score, smoothed in ranked_scores}
        current_score, current_smoothed = by_key.get(
            self.current_key,
            (SlotLayoutScore(self.current_key or layout.source_key, 0.0, 0, 0.0, 0.0, 0), 0.0),
        )
        next_best_smoothed = ranked_scores[1][2] if len(ranked_scores) > 1 and ranked_scores[0][0] == self.current_key else ranked_scores[0][2]
        margin = current_smoothed - next_best_smoothed if len(ranked_scores) > 1 else current_smoothed
        summary = (
            f"Layout: {layout.source_key} "
            f"(score {current_smoothed:.1f}, anchors {current_score.anchor_hits}, margin {margin:.1f})"
        )
        return layout, summary


class YoloVehicleDetector:
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        input_size: int = MODEL_INPUT_SIZE,
    ) -> None:
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file.resolve()}")

        self.net = cv2.dnn.readNet(str(model_file))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.output_names = list(self.net.getUnconnectedOutLayersNames())
        self.final_output_name = "output" if "output" in self.output_names else self.output_names[-1]

        if hasattr(self.net, "enableFusion"):
            self.net.enableFusion(True)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        predictions = self._forward_predictions(frame)
        frame_height, frame_width = frame.shape[:2]
        x_factor = frame_width / float(self.input_size)
        y_factor = frame_height / float(self.input_size)

        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []

        for row in predictions:
            objectness = float(row[4])
            if objectness < self.conf_threshold:
                continue

            class_scores = row[5:]
            class_id = int(np.argmax(class_scores))
            class_confidence = float(class_scores[class_id])
            score = objectness * class_confidence
            if score < self.conf_threshold or class_id not in VEHICLE_CLASS_NAMES:
                continue

            center_x, center_y, width, height = row[:4]
            left = int((center_x - width / 2.0) * x_factor)
            top = int((center_y - height / 2.0) * y_factor)
            right = int((center_x + width / 2.0) * x_factor)
            bottom = int((center_y + height / 2.0) * y_factor)

            left = max(0, min(left, frame_width - 1))
            top = max(0, min(top, frame_height - 1))
            right = max(0, min(right, frame_width))
            bottom = max(0, min(bottom, frame_height))

            width_px = right - left
            height_px = bottom - top
            if width_px < 4 or height_px < 4:
                continue

            boxes.append([left, top, width_px, height_px])
            scores.append(score)
            class_ids.append(class_id)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            self.conf_threshold,
            self.nms_threshold,
        )
        if indices is None or len(indices) == 0:
            return []

        detections: list[Detection] = []
        for idx in np.array(indices).reshape(-1):
            left, top, width_px, height_px = boxes[int(idx)]
            detections.append(
                Detection(
                    left=left,
                    top=top,
                    width=width_px,
                    height=height_px,
                    score=scores[int(idx)],
                    class_id=class_ids[int(idx)],
                )
            )
        return detections

    def _forward_predictions(self, frame: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            frame,
            1 / 255.0,
            (self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)

        try:
            output = self.net.forward(self.final_output_name)
            if isinstance(output, np.ndarray):
                if output.ndim == 3 and output.shape[0] == 1:
                    return output[0]
                if output.ndim == 2:
                    return output
        except cv2.error:
            pass

        outputs = self.net.forward(self.output_names)
        if not isinstance(outputs, (tuple, list)):
            outputs = (outputs,)

        for output in outputs:
            if (
                isinstance(output, np.ndarray)
                and output.ndim == 3
                and output.shape[0] == 1
                and output.shape[-1] >= 6
            ):
                return output[0]

        shapes = [getattr(output, "shape", None) for output in outputs]
        raise RuntimeError(
            "Unable to find a flattened YOLO detection tensor. "
            f"Model outputs were: {shapes}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realtime parking occupancy detection using YOLOv5 ONNX.",
    )
    parser.add_argument(
        "--source",
        default=DEFAULT_CAMERA_SOURCE,
        help="Default camera index, stream URL, video file, or image file shown in the startup prompt.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        help="Path to the YOLO ONNX model.",
    )
    parser.add_argument(
        "--slots",
        nargs="+",
        default=[DEFAULT_SLOTS_PATH],
        help=(
            "One or more parking slot CSV files. "
            "When multiple layouts are available, the stream will auto-select the best-matching one."
        ),
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=1000,
        help="Resize frames to this width for display. Use 0 for source width.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Confidence threshold for keeping detections.",
    )
    parser.add_argument(
        "--nms-threshold",
        type=float,
        default=0.45,
        help="Non-max suppression threshold.",
    )
    parser.add_argument(
        "--save-output",
        default="",
        help="Optional output image path. For image input, defaults to parking_output.png.",
    )
    parser.add_argument(
        "--show-vehicles",
        action="store_true",
        help="Draw blue YOLO vehicle detection boxes and labels.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Process the frame without opening OpenCV windows.",
    )
    parser.add_argument(
        "--map-slots",
        action="store_true",
        help="Open an interactive mapper to draw slot boxes for the selected image or first stream frame.",
    )
    return parser.parse_args()


def prompt_for_source(default_source: str) -> str:
    prompt = (
        "Enter source URL/camera/image path "
        f"[{default_source}]: "
    )
    try:
        source = input(prompt).strip()
    except EOFError:
        source = ""
    return source or default_source


def normalize_source_key(value: str) -> str:
    return value.strip().casefold()


def derive_source_keys(source_name: str) -> list[str]:
    path = Path(source_name)
    candidates = [
        path.stem,
        path.name,
        source_name,
    ]
    seen: set[str] = set()
    keys: list[str] = []
    for candidate in candidates:
        normalized = normalize_source_key(candidate)
        if normalized and normalized not in seen:
            keys.append(normalized)
            seen.add(normalized)
    if not keys:
        keys.append(DEFAULT_LAYOUT_KEY)
    return keys


def preferred_source_label(source_name: str) -> str:
    path = Path(source_name)
    for candidate in (path.stem, path.name, source_name):
        candidate = candidate.strip()
        if candidate:
            return candidate
    return DEFAULT_LAYOUT_KEY


def parse_optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    return int(float(value))


def build_legacy_slot_layout(source_key: str = DEFAULT_LAYOUT_KEY) -> SlotLayout:
    return SlotLayout(
        source_key=source_key,
        reference_width=LEGACY_REFERENCE_WIDTH,
        reference_height=LEGACY_REFERENCE_HEIGHT,
        slots=[ParkingSlot(slot_id, x, y, width, height) for slot_id, x, y, width, height in RAW_SLOTS],
    )


def split_slot_path_values(slot_values: list[str]) -> list[str]:
    tokens: list[str] = []
    for value in slot_values:
        for token in value.replace(";", ",").split(","):
            token = token.strip()
            if token:
                tokens.append(token)
    return tokens or [DEFAULT_SLOTS_PATH]


def expand_slot_paths(slot_values: list[str]) -> list[Path]:
    tokens = split_slot_path_values(slot_values)
    if tokens == [DEFAULT_SLOTS_PATH]:
        discovered: list[Path] = []
        default_path = Path(DEFAULT_SLOTS_PATH)
        if default_path.exists():
            discovered.append(default_path)

        for path in sorted(Path.cwd().glob("slots*.csv")):
            if not default_path.exists() or path.resolve() != default_path.resolve():
                discovered.append(path)

        if discovered:
            return discovered

        return []

    paths: list[Path] = []
    for token in tokens:
        path = Path(token)
        if not path.exists():
            raise FileNotFoundError(f"Slot CSV not found: {path.resolve()}")
        paths.append(path)
    return paths


def load_slot_layouts(
    slots_path: str,
    include_legacy_fallback: bool = True,
    default_source_key: str = DEFAULT_LAYOUT_KEY,
) -> dict[str, SlotLayout]:
    slot_file = Path(slots_path)
    if slot_file.exists():
        grouped_slots: dict[str, list[ParkingSlot]] = {}
        grouped_labels: dict[str, str] = {}
        grouped_sizes: dict[str, tuple[int, int] | None] = {}
        with slot_file.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not row:
                    continue
                try:
                    slot = ParkingSlot(
                        slot_id=str(row["SlotId"]).strip(),
                        x=int(float(row["X"])),
                        y=int(float(row["Y"])),
                        width=int(float(row["W"])),
                        height=int(float(row["H"])),
                    )
                except KeyError as exc:
                    raise RuntimeError(
                        f"Slots CSV is missing the required column: {exc.args[0]}"
                    ) from exc

                source_label = str(row.get("Source") or default_source_key).strip() or default_source_key
                source_key = normalize_source_key(source_label)
                image_width = parse_optional_int(row.get("ImageWidth"))
                image_height = parse_optional_int(row.get("ImageHeight"))

                if (image_width is None) != (image_height is None):
                    raise RuntimeError(
                        f"Rows for source '{source_label}' must provide both ImageWidth and ImageHeight."
                    )

                previous_size = grouped_sizes.get(source_key)
                if image_width is not None and image_height is not None:
                    current_size = (image_width, image_height)
                    if previous_size is not None and previous_size != current_size:
                        raise RuntimeError(
                            f"Source '{source_label}' has inconsistent ImageWidth/ImageHeight values."
                        )
                    grouped_sizes[source_key] = current_size
                elif source_key not in grouped_sizes:
                    grouped_sizes[source_key] = None

                grouped_labels[source_key] = source_label
                grouped_slots.setdefault(source_key, []).append(slot)

        if grouped_slots:
            if len(grouped_slots) > 1:
                missing_sizes = [
                    grouped_labels[key]
                    for key, size in grouped_sizes.items()
                    if size is None
                ]
                if missing_sizes:
                    joined = ", ".join(sorted(missing_sizes))
                    raise RuntimeError(
                        "Multi-image slot CSV rows must include ImageWidth and ImageHeight. "
                        f"Missing them for: {joined}"
                    )

            layouts: dict[str, SlotLayout] = {}
            for source_key, slots in grouped_slots.items():
                size = grouped_sizes[source_key] or (LEGACY_REFERENCE_WIDTH, LEGACY_REFERENCE_HEIGHT)
                layouts[source_key] = SlotLayout(
                    source_key=grouped_labels[source_key],
                    reference_width=size[0],
                    reference_height=size[1],
                    slots=slots,
                )
            return layouts

    if not include_legacy_fallback:
        return {}

    legacy_layout = build_legacy_slot_layout(default_source_key)
    return {normalize_source_key(legacy_layout.source_key): legacy_layout}


def load_slot_layout_candidates(slot_values: list[str], include_legacy_fallback: bool = True) -> dict[str, SlotLayout]:
    paths = expand_slot_paths(slot_values)
    candidate_layouts: dict[str, SlotLayout] = {}

    for path in paths:
        file_layouts = load_slot_layouts(
            str(path),
            include_legacy_fallback=False,
            default_source_key=path.stem,
        )
        for layout_key, layout in file_layouts.items():
            if layout_key in candidate_layouts:
                raise RuntimeError(
                    f"Duplicate slot layout key '{layout.source_key}'. "
                    "Rename the Source value or file name so each layout is unique."
                )
            candidate_layouts[layout_key] = layout

    if candidate_layouts:
        return candidate_layouts

    if not include_legacy_fallback:
        return {}

    legacy_layout = build_legacy_slot_layout()
    return {normalize_source_key(legacy_layout.source_key): legacy_layout}


def normalize_capture_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def is_image_file(source: str) -> bool:
    return Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resize_for_display(frame: np.ndarray, target_width: int) -> np.ndarray:
    if target_width <= 0 or frame.shape[1] <= target_width:
        return frame.copy()

    scale = target_width / float(frame.shape[1])
    target_height = int(frame.shape[0] * scale)
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def resolve_slot_layout(slot_layouts: dict[str, SlotLayout], source_name: str) -> SlotLayout:
    if not slot_layouts:
        raise RuntimeError("No slot layouts were loaded.")

    if len(slot_layouts) == 1:
        return next(iter(slot_layouts.values()))

    for source_key in derive_source_keys(source_name):
        layout = slot_layouts.get(source_key)
        if layout is not None:
            return layout

    fallback_layout = slot_layouts.get(DEFAULT_LAYOUT_KEY)
    if fallback_layout is not None:
        return fallback_layout

    available = ", ".join(sorted(layout.source_key for layout in slot_layouts.values()))
    raise RuntimeError(
        f"No slot layout matched source '{source_name}'. Available layout keys: {available}"
    )


def scale_box_between_sizes(
    box: tuple[int, int, int, int],
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int, int, int]:
    x, y, width, height = box
    x_scale = target_width / float(source_width)
    y_scale = target_height / float(source_height)
    return (
        int(round(x * x_scale)),
        int(round(y * y_scale)),
        max(1, int(round(width * x_scale))),
        max(1, int(round(height * y_scale))),
    )


def scale_slot_to_frame(slot: ParkingSlot, layout: SlotLayout, frame_shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
    frame_height, frame_width = frame_shape[:2]
    return scale_box_between_sizes(
        (slot.x, slot.y, slot.width, slot.height),
        layout.reference_width,
        layout.reference_height,
        frame_width,
        frame_height,
    )


def prepare_scaled_slots(
    layout: SlotLayout,
    frame_shape: tuple[int, int, int],
) -> list[ScaledParkingSlot]:
    return [ScaledParkingSlot(slot.slot_id, scale_slot_to_frame(slot, layout, frame_shape)) for slot in layout.slots]


def shrink_box(box: tuple[int, int, int, int], shrink_ratio: float) -> tuple[int, int, int, int]:
    x, y, width, height = box
    delta_x = int(width * shrink_ratio / 2.0)
    delta_y = int(height * shrink_ratio / 2.0)
    return (
        x + delta_x,
        y + delta_y,
        max(1, width - 2 * delta_x),
        max(1, height - 2 * delta_y),
    )


def overlap_area(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0
    return int((right - left) * (bottom - top))


def slot_is_occupied(slot_box: tuple[int, int, int, int], detections: list[Detection]) -> bool:
    core_box = shrink_box(slot_box, 0.12)
    slot_area = core_box[2] * core_box[3]
    slot_x, slot_y, slot_width, slot_height = core_box

    for detection in detections:
        det_box = detection.box
        anchor_x = detection.left + detection.width * 0.5
        anchor_y = detection.top + detection.height * 0.8

        if (
            slot_x <= anchor_x <= slot_x + slot_width
            and slot_y <= anchor_y <= slot_y + slot_height
        ):
            return True

        intersection = overlap_area(core_box, det_box)
        det_area = detection.width * detection.height
        if intersection >= 0.18 * min(slot_area, det_area):
            return True

    return False


def score_slot_layout(
    layout: SlotLayout,
    frame_shape: tuple[int, int, int],
    detections: list[Detection],
) -> SlotLayoutScore:
    scaled_slots = prepare_scaled_slots(layout, frame_shape)
    core_boxes = [shrink_box(slot.box, 0.12) for slot in scaled_slots]
    occupied_slots = sum(1 for slot in scaled_slots if slot_is_occupied(slot.box, detections))

    anchor_hits = 0
    overlap_score = 0.0
    center_score = 0.0

    for detection in detections:
        det_area = max(1, detection.width * detection.height)
        anchor_x = detection.left + detection.width * 0.5
        anchor_y = detection.top + detection.height * 0.8
        best_overlap = 0.0
        best_distance = float("inf")
        anchor_inside = False

        for slot_box in core_boxes:
            slot_x, slot_y, slot_width, slot_height = slot_box
            slot_area = max(1, slot_width * slot_height)
            slot_center_x = slot_x + slot_width * 0.5
            slot_center_y = slot_y + slot_height * 0.5

            if slot_x <= anchor_x <= slot_x + slot_width and slot_y <= anchor_y <= slot_y + slot_height:
                anchor_inside = True

            intersection = overlap_area(slot_box, detection.box)
            if intersection:
                best_overlap = max(best_overlap, intersection / float(min(slot_area, det_area)))

            distance = (
                ((anchor_x - slot_center_x) / max(1.0, slot_width)) ** 2
                + ((anchor_y - slot_center_y) / max(1.0, slot_height)) ** 2
            ) ** 0.5
            if distance < best_distance:
                best_distance = distance

        if anchor_inside:
            anchor_hits += 1

        overlap_score += best_overlap
        if best_distance < 1.6:
            center_score += (1.6 - best_distance) / 1.6

    raw_score = (
        anchor_hits * 5.0
        + overlap_score * 3.0
        + center_score * 1.5
        - abs(occupied_slots - len(detections)) * 0.2
    )
    return SlotLayoutScore(
        layout_key=layout.source_key,
        raw_score=raw_score,
        anchor_hits=anchor_hits,
        overlap_score=overlap_score,
        center_score=center_score,
        occupied_slots=occupied_slots,
    )


def annotate_frame(
    frame: np.ndarray,
    scaled_slots: list[ScaledParkingSlot],
    detections: list[Detection],
    draw_vehicle_boxes: bool,
    status_line: str = "",
) -> tuple[np.ndarray, int, int]:
    annotated = frame.copy()
    occupied_count = 0

    if draw_vehicle_boxes:
        for detection in detections:
            x, y, width, height = detection.box
            cv2.rectangle(annotated, (x, y), (x + width, y + height), (255, 180, 0), 2)
            cv2.putText(
                annotated,
                f"{detection.class_name} {detection.score:.2f}",
                (x, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 220, 40),
                1,
                cv2.LINE_AA,
            )

    for slot in scaled_slots:
        occupied = slot_is_occupied(slot.box, detections)
        if occupied:
            occupied_count += 1

        x, y, width, height = slot.box
        color = (0, 0, 255) if occupied else (0, 255, 0)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
        cv2.putText(
            annotated,
            slot.slot_id,
            (x, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    free_count = len(scaled_slots) - occupied_count
    summary_lines = [f"Occupied: {occupied_count}/{len(scaled_slots)}  Free: {free_count}"]
    if status_line:
        summary_lines.append(status_line)

    text_height = 12
    text_width = 0
    for line in summary_lines:
        size, _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_width = max(text_width, size[0])
        text_height += size[1] + 10

    cv2.rectangle(
        annotated,
        (10, 10),
        (30 + text_width, text_height + 2),
        (25, 25, 25),
        thickness=-1,
    )

    y = 34
    for line in summary_lines:
        cv2.putText(
            annotated,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 28

    return annotated, occupied_count, free_count


def save_output_image(path: str, image: np.ndarray) -> None:
    output_file = Path(path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_file), image):
        raise RuntimeError(f"Failed to save output image to {output_file.resolve()}")
    print(f"Saved annotated output to: {output_file.resolve()}")


def configure_capture(capture: cv2.VideoCapture) -> None:
    try:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass


def try_open_source(source: str) -> tuple[str, str, np.ndarray | cv2.VideoCapture]:
    source_path = Path(source)
    if source_path.exists() and is_image_file(source):
        frame = cv2.imread(str(source_path))
        if frame is None:
            raise RuntimeError(f"Image could not be read: {source_path.resolve()}")
        return "image", str(source_path.resolve()), frame

    capture = cv2.VideoCapture(normalize_capture_source(source))
    if capture.isOpened():
        configure_capture(capture)
        return "stream", source, capture

    capture.release()
    raise RuntimeError(f"Unable to open source: {source}")


def open_source_with_fallback(source: str) -> tuple[str, str, np.ndarray | cv2.VideoCapture]:
    errors: list[str] = []
    candidates = [source]
    sample_image = Path(DEFAULT_SAMPLE_IMAGE)

    if source == DEFAULT_CAMERA_SOURCE and sample_image.exists():
        candidates.append(str(sample_image))

    for candidate in candidates:
        try:
            mode, source_name, handle = try_open_source(candidate)
            if candidate != source:
                print(
                    f"Primary source '{source}' is unavailable. "
                    f"Falling back to sample image '{source_name}'."
                )
            return mode, source_name, handle
        except RuntimeError as exc:
            errors.append(str(exc))

    raise RuntimeError(" | ".join(errors))


def read_frame_for_mapping(capture: cv2.VideoCapture, source_name: str) -> np.ndarray:
    for _ in range(90):
        ok, frame = capture.read()
        if ok and frame is not None:
            return frame
        time.sleep(0.03)
    raise RuntimeError(f"Unable to read a frame from stream source '{source_name}' for slot mapping.")


def build_mapper_preview(
    frame: np.ndarray,
    slots: list[ParkingSlot],
    active_box: tuple[int, int, int, int] | None,
) -> np.ndarray:
    preview = frame.copy()
    for index, slot in enumerate(slots, start=1):
        x, y, width, height = slot.x, slot.y, slot.width, slot.height
        cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(
            preview,
            f"{index}:{slot.slot_id}",
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if active_box is not None:
        x, y, width, height = active_box
        cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 180, 255), 2)

    help_lines = [
        "Drag: draw slot box",
        "S: save  U: undo  C: clear  Q/Esc: cancel",
    ]
    panel_height = 18 + 28 * len(help_lines)
    cv2.rectangle(preview, (10, 10), (510, panel_height), (25, 25, 25), thickness=-1)
    y = 36
    for line in help_lines:
        cv2.putText(
            preview,
            line,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 28

    return preview


def normalize_drag_box(
    start: tuple[int, int],
    end: tuple[int, int],
) -> tuple[int, int, int, int]:
    left = min(start[0], end[0])
    top = min(start[1], end[1])
    right = max(start[0], end[0])
    bottom = max(start[1], end[1])
    return (left, top, max(1, right - left), max(1, bottom - top))


def write_slot_layouts(slots_path: str, slot_layouts: dict[str, SlotLayout]) -> None:
    slot_file = Path(slots_path)
    slot_file.parent.mkdir(parents=True, exist_ok=True)
    with slot_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["Source", "ImageWidth", "ImageHeight", "SlotId", "X", "Y", "W", "H"],
        )
        writer.writeheader()
        for _, layout in sorted(slot_layouts.items(), key=lambda item: item[1].source_key.casefold()):
            for slot in layout.slots:
                writer.writerow(
                    {
                        "Source": layout.source_key,
                        "ImageWidth": layout.reference_width,
                        "ImageHeight": layout.reference_height,
                        "SlotId": slot.slot_id,
                        "X": slot.x,
                        "Y": slot.y,
                        "W": slot.width,
                        "H": slot.height,
                    }
                )


def map_slots_interactively(
    frame: np.ndarray,
    source_name: str,
    slots_path: str,
    slot_layouts: dict[str, SlotLayout],
    display_width: int,
) -> None:
    source_label = preferred_source_label(source_name)
    source_key = normalize_source_key(source_label)
    display_frame = resize_for_display(frame, display_width)
    default_only_layout = source_key not in slot_layouts and set(slot_layouts) == {DEFAULT_LAYOUT_KEY}
    existing_layout = (
        slot_layouts.get(source_key)
        or slot_layouts.get(DEFAULT_LAYOUT_KEY)
        or (next(iter(slot_layouts.values())) if len(slot_layouts) == 1 else None)
    )

    display_slots: list[ParkingSlot] = []
    if existing_layout is not None:
        for slot in existing_layout.slots:
            x, y, width, height = scale_box_between_sizes(
                (slot.x, slot.y, slot.width, slot.height),
                existing_layout.reference_width,
                existing_layout.reference_height,
                display_frame.shape[1],
                display_frame.shape[0],
            )
            display_slots.append(ParkingSlot(slot.slot_id, x, y, width, height))

    state: dict[str, object] = {
        "drawing": False,
        "start": (0, 0),
        "current": None,
        "completed": None,
    }

    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
            state["start"] = (x, y)
            state["current"] = (x, y, 1, 1)
            return

        if event == cv2.EVENT_MOUSEMOVE and bool(state["drawing"]):
            state["current"] = normalize_drag_box(state["start"], (x, y))
            return

        if event == cv2.EVENT_LBUTTONUP and bool(state["drawing"]):
            state["drawing"] = False
            box = normalize_drag_box(state["start"], (x, y))
            state["current"] = None
            if box[2] >= 8 and box[3] >= 8:
                state["completed"] = box

    print(f"Mapping slots for source '{source_label}'.")
    print("Draw a box with the mouse, then type the slot id in the terminal.")
    print("Press 's' to save, 'u' to undo the last slot, 'c' to clear this layout, or 'q' to cancel.")

    cv2.namedWindow(WINDOW_MAPPER, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_MAPPER, on_mouse)

    try:
        while True:
            completed_box = state["completed"]
            if completed_box is not None:
                slot_id = input("Slot id for last box (leave blank to skip): ").strip()
                state["completed"] = None
                if slot_id:
                    x, y, width, height = completed_box
                    display_slots.append(ParkingSlot(slot_id, x, y, width, height))

            preview = build_mapper_preview(
                display_frame,
                display_slots,
                state["current"] if isinstance(state["current"], tuple) else None,
            )
            cv2.imshow(WINDOW_MAPPER, preview)
            key = cv2.waitKey(20) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                print("Slot mapping cancelled. No file changes were written.")
                return
            if key in (ord("u"), ord("U")) and display_slots:
                removed = display_slots.pop()
                print(f"Removed slot '{removed.slot_id}'.")
            if key in (ord("c"), ord("C")):
                display_slots.clear()
                print("Cleared all mapped slots for this source.")
            if key in (ord("s"), ord("S")):
                if not display_slots:
                    raise RuntimeError("No slots were mapped. Draw at least one slot before saving.")

                mapped_slots = [
                    ParkingSlot(
                        slot.slot_id,
                        *scale_box_between_sizes(
                            (slot.x, slot.y, slot.width, slot.height),
                            display_frame.shape[1],
                            display_frame.shape[0],
                            frame.shape[1],
                            frame.shape[0],
                        ),
                    )
                    for slot in display_slots
                ]
                if default_only_layout:
                    slot_layouts.pop(DEFAULT_LAYOUT_KEY, None)
                slot_layouts[source_key] = SlotLayout(
                    source_key=source_label,
                    reference_width=frame.shape[1],
                    reference_height=frame.shape[0],
                    slots=mapped_slots,
                )
                write_slot_layouts(slots_path, slot_layouts)
                print(
                    f"Saved {len(mapped_slots)} slots for source '{source_label}' to "
                    f"{Path(slots_path).resolve()}"
                )
                return
    finally:
        cv2.destroyWindow(WINDOW_MAPPER)


def show_frames(original: np.ndarray, annotated: np.ndarray) -> int:
    cv2.imshow(WINDOW_ORIGINAL, original)
    cv2.imshow(WINDOW_OUTPUT, annotated)
    return cv2.waitKey(1) & 0xFF


def capture_worker(
    capture: cv2.VideoCapture,
    state: StreamState,
    display_width: int,
) -> None:
    while not state.stop_event.is_set():
        ok, frame = capture.read()
        if not ok or frame is None:
            with state.lock:
                state.capture_failures += 1
            time.sleep(0.01)
            continue

        display_frame = resize_for_display(frame, display_width)
        with state.lock:
            state.latest_frame = display_frame
            state.latest_frame_id += 1
            state.capture_failures = 0


def inference_worker(
    detector: YoloVehicleDetector,
    state: StreamState,
) -> None:
    last_processed_frame_id = 0

    while not state.stop_event.is_set():
        with state.lock:
            frame_id = state.latest_frame_id
            frame = None if state.latest_frame is None or frame_id == last_processed_frame_id else state.latest_frame.copy()

        if frame is None:
            time.sleep(0.005)
            continue

        try:
            started = time.perf_counter()
            detections = detector.detect(frame)
            inference_ms = (time.perf_counter() - started) * 1000.0
        except Exception as exc:
            with state.lock:
                state.last_error = str(exc)
                state.stop_event.set()
            return

        with state.lock:
            if frame_id >= state.latest_detection_frame_id:
                state.latest_detections = detections
                state.latest_detection_frame_id = frame_id
                state.last_inference_ms = inference_ms

        last_processed_frame_id = frame_id


def process_image_source(
    frame: np.ndarray,
    source_name: str,
    detector: YoloVehicleDetector,
    layout_selector: SlotLayoutSelector,
    args: argparse.Namespace,
) -> None:
    display_frame = resize_for_display(frame, args.display_width)
    detections = detector.detect(display_frame)
    slot_layout, layout_status = layout_selector.choose_for_image(
        display_frame.shape,
        detections,
        source_name,
    )
    scaled_slots = prepare_scaled_slots(slot_layout, display_frame.shape)
    annotated, occupied_count, free_count = annotate_frame(
        display_frame,
        scaled_slots,
        detections,
        draw_vehicle_boxes=args.show_vehicles,
        status_line=f"{Path(source_name).name} | {layout_status}",
    )

    output_path = args.save_output or DEFAULT_OUTPUT_IMAGE
    save_output_image(output_path, annotated)
    print(
        f"Image processed successfully from '{Path(source_name).name}'. "
        f"Layout: {slot_layout.source_key}. "
        f"Occupied slots: {occupied_count}, Free slots: {free_count}."
    )

    if args.no_display:
        return

    while True:
        key = show_frames(display_frame, annotated)
        if key in (27, ord("q"), ord("Q"), 13, 32):
            break


def process_stream_source(
    capture: cv2.VideoCapture,
    source_name: str,
    detector: YoloVehicleDetector,
    layout_selector: SlotLayoutSelector,
    args: argparse.Namespace,
) -> None:
    state = StreamState()
    output_saved = False
    scaled_slots: list[ScaledParkingSlot] = []
    cached_signature: tuple[tuple[int, int], str] | None = None
    last_log_time = 0.0
    layout_status = f"Layout: {layout_selector.current_layout().source_key}"

    capture_thread = threading.Thread(
        target=capture_worker,
        args=(capture, state, args.display_width),
        daemon=True,
    )
    detector_thread = threading.Thread(
        target=inference_worker,
        args=(detector, state),
        daemon=True,
    )
    capture_thread.start()
    detector_thread.start()

    try:
        while True:
            with state.lock:
                frame = None if state.latest_frame is None else state.latest_frame.copy()
                frame_id = state.latest_frame_id
                detections = list(state.latest_detections)
                detection_frame_id = state.latest_detection_frame_id
                inference_ms = state.last_inference_ms
                last_error = state.last_error
                capture_failures = state.capture_failures

            if last_error:
                raise RuntimeError(last_error)

            if frame is None:
                if capture_failures and capture_failures % 50 == 0:
                    print(f"Waiting for frames from '{source_name}'...")
                if args.no_display:
                    time.sleep(0.01)
                    continue

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                time.sleep(0.01)
                continue

            slot_layout, layout_status = layout_selector.choose_for_stream(
                frame.shape,
                detections,
                source_name,
            )
            layout_signature = (frame.shape[:2], slot_layout.source_key)
            if cached_signature != layout_signature:
                scaled_slots = prepare_scaled_slots(slot_layout, frame.shape)
                cached_signature = layout_signature

            lag_frames = max(0, frame_id - detection_frame_id)
            annotated, occupied_count, free_count = annotate_frame(
                frame,
                scaled_slots,
                detections,
                draw_vehicle_boxes=args.show_vehicles,
                status_line=f"Infer: {inference_ms:.0f} ms  Lag: {lag_frames} frame(s)  {layout_status}",
            )

            if args.save_output and not output_saved and detection_frame_id > 0:
                save_output_image(args.save_output, annotated)
                output_saved = True

            now = time.perf_counter()
            if now - last_log_time >= 0.5:
                print(
                    f"\rOccupied: {occupied_count:02d} | Free: {free_count:02d} | "
                    f"Vehicles: {len(detections):02d} | Infer: {inference_ms:4.0f} ms | "
                    f"Lag frames: {lag_frames:02d} | {layout_status}",
                    end="",
                    flush=True,
                )
                last_log_time = now

            if args.no_display:
                if detection_frame_id > 0:
                    break
                time.sleep(0.01)
                continue

            key = show_frames(frame, annotated)
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        state.stop_event.set()
        capture_thread.join(timeout=1.0)
        detector_thread.join(timeout=1.0)
        print()


def main() -> None:
    cv2.setUseOptimized(True)
    args = parse_args()
    args.source = prompt_for_source(args.source)
    mode, source_name, handle = open_source_with_fallback(args.source)

    try:
        if args.map_slots:
            if args.no_display:
                raise RuntimeError("--map-slots requires display windows. Remove --no-display and try again.")

            slot_paths = split_slot_path_values(args.slots)
            if len(slot_paths) != 1:
                raise RuntimeError("--map-slots supports exactly one CSV path in --slots.")

            slot_path = slot_paths[0]
            slot_layouts = load_slot_layouts(
                slot_path,
                include_legacy_fallback=False,
                default_source_key=Path(slot_path).stem,
            )
            if mode == "image":
                map_slots_interactively(handle.copy(), source_name, slot_path, slot_layouts, args.display_width)
            else:
                frame = read_frame_for_mapping(handle, source_name)
                map_slots_interactively(frame, source_name, slot_path, slot_layouts, args.display_width)
            return

        slot_layouts = load_slot_layout_candidates(args.slots)
        layout_selector = SlotLayoutSelector(slot_layouts)
        detector = YoloVehicleDetector(
            model_path=args.model,
            conf_threshold=args.conf_threshold,
            nms_threshold=args.nms_threshold,
        )

        if mode == "image":
            process_image_source(handle, source_name, detector, layout_selector, args)
        else:
            process_stream_source(handle, source_name, detector, layout_selector, args)
    finally:
        if mode == "stream":
            handle.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
