from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


DEFAULT_CAMERA_SOURCE = "http://10.0.10.191:4747/video"
DEFAULT_SAMPLE_IMAGE = "image-1775900030932.png"
WINDOW_NAME = "Camera Test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quick source test for camera, stream, video, or image.")
    parser.add_argument(
        "--source",
        default=DEFAULT_CAMERA_SOURCE,
        help="Camera index, stream URL, video file, or image file.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Validate the source without opening an OpenCV window.",
    )
    return parser.parse_args()


def normalize_source(source: str) -> int | str:
    if source.isdigit():
        return int(source)
    return source


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def show_image(image: cv2.typing.MatLike, no_display: bool) -> None:
    if no_display:
        return

    while True:
        cv2.imshow(WINDOW_NAME, image)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q"), ord("Q"), 13, 32):
            break


def open_image_source(path: Path, no_display: bool) -> None:
    frame = cv2.imread(str(path))
    if frame is None:
        raise RuntimeError(f"Unable to read image: {path.resolve()}")

    print(f"Loaded image: {path.resolve()} ({frame.shape[1]}x{frame.shape[0]})")
    show_image(frame, no_display)


def open_stream_source(source: str, no_display: bool) -> None:
    capture = cv2.VideoCapture(normalize_source(source))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open stream source: {source}")

    try:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass

    last_log_time = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("Frame read failed. Retrying...")
                time.sleep(0.5)
                continue

            now = time.time()
            if now - last_log_time > 2.0:
                print(f"Streaming frame size: {frame.shape[1]}x{frame.shape[0]}")
                last_log_time = now

            if no_display:
                break

            cv2.putText(
                frame,
                "Press Q or ESC to exit",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        capture.release()


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)

    try:
        if source_path.exists() and is_image_file(source_path):
            open_image_source(source_path, args.no_display)
            return

        open_stream_source(args.source, args.no_display)
    except RuntimeError as exc:
        fallback = Path(DEFAULT_SAMPLE_IMAGE)
        if args.source == DEFAULT_CAMERA_SOURCE and fallback.exists():
            print(f"{exc} Falling back to sample image: {fallback.resolve()}")
            open_image_source(fallback, args.no_display)
            return
        raise SystemExit(str(exc)) from exc
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
