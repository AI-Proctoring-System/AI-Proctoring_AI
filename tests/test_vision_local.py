"""
Standalone local test script for Object & Multiple-Person Detection.
Runs independently without modifying or affecting the FastAPI server.

Examples:
    # 1. Run built-in smoke tests (blank frame, invalid image, temporal smoothing)
    .\venv\Scripts\python.exe tests/test_vision_local.py --self-test

    # 2. Test a single image directly in-process
    .\venv\Scripts\python.exe tests/test_vision_local.py --image path/to/sample.jpg

    # 3. Test a single image against a running FastAPI server
    .\venv\Scripts\python.exe tests/test_vision_local.py --image path/to/sample.jpg --api http://127.0.0.1:8000/api/vision/analyze --attempt-id demo-1

    # 4. Test live with your local webcam (press 'q' to quit)
    .\venv\Scripts\python.exe tests/test_vision_local.py --webcam --interval 1.0 --attempt-id webcam-demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _draw_overlays(
    frame: np.ndarray,
    result: dict,
    person_boxes: list[tuple[list[int], float]] | None = None,
) -> np.ndarray:
    annotated = frame.copy()

    for coords, conf in person_boxes or []:
        x1, y1, x2, y2 = coords
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            annotated,
            f"person {conf:.2f} [coco]",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 0),
            2,
        )

    for obj in result.get("detected_objects", []):
        x1, y1, x2, y2 = obj["box"]
        color = (0, 165, 255) if obj.get("source") == "custom" else (0, 0, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        tag = f"{obj['label']} {obj['confidence']:.2f} [{obj['source']}]"
        cv2.putText(
            annotated,
            tag,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    status = result.get("status", "UNKNOWN")
    person_count = result.get("person_count", 0)
    banner_color = (0, 200, 0) if status == "OK" else (0, 0, 255)
    cv2.putText(
        annotated,
        f"Status: {status} | Persons: {person_count} | Violations: {len(result.get('violations', []))}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        banner_color,
        2,
    )
    return annotated


def _analyze_via_api(api_url: str, image_bytes: bytes, attempt_id: str | None) -> dict:
    import requests

    data = {"attempt_id": attempt_id} if attempt_id else None
    response = requests.post(
        api_url,
        files={"file": ("frame.jpg", image_bytes, "image/jpeg")},
        data=data,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def run_self_test() -> None:
    from app.services.vision_service import (
        InvalidImageError,
        analyze_frame_bytes,
        clear_session_history,
        count_persons,
        detect_objects,
    )

    print("1. Testing invalid image bytes...")
    try:
        analyze_frame_bytes(b"not-a-valid-image")
        raise AssertionError("Expected InvalidImageError for corrupt bytes")
    except InvalidImageError as exc:
        print(f"   PASS: Raised InvalidImageError: {exc}")

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok, "Failed to encode synthetic test frame"
    blank_bytes = encoded.tobytes()

    print("2. Testing immediate mode (session_id=None) on blank frame...")
    immediate = analyze_frame_bytes(blank_bytes)
    assert immediate["status"] == "VIOLATION", immediate
    assert immediate["person_count"] == 0, immediate
    assert any(v["eventType"] == "NO_PERSON" for v in immediate["violations"]), immediate
    print("   PASS:", json.dumps(immediate))

    print("3. Testing temporal smoothing (2 consecutive detections required)...")
    sid = "self-test-session"
    clear_session_history(sid)
    frame_1 = analyze_frame_bytes(blank_bytes, session_id=sid)
    assert frame_1["status"] == "OK" and frame_1["violations"] == [], frame_1
    print("   PASS frame 1 (suppressed single-frame glitch):", json.dumps(frame_1))

    frame_2 = analyze_frame_bytes(blank_bytes, session_id=sid)
    assert frame_2["status"] == "VIOLATION" and any(
        v["eventType"] == "NO_PERSON" for v in frame_2["violations"]
    ), frame_2
    print("   PASS frame 2 (confirmed consecutive violation):", json.dumps(frame_2))
    clear_session_history(sid)

    print("4. Testing backward-compatible detect_objects() & count_persons()...")
    tmp_img = PROJECT_ROOT / "tests" / "_tmp_blank.jpg"
    try:
        tmp_img.write_bytes(blank_bytes)
        objs = detect_objects(str(tmp_img))
        persons = count_persons(str(tmp_img))
        assert isinstance(objs, list) and persons == 0
        print(f"   PASS: detect_objects={objs}, count_persons={persons}")
    finally:
        if tmp_img.exists():
            tmp_img.unlink()

    print("\nAll local vision self-tests PASSED.")


def run_image_test(
    image_path: str,
    attempt_id: str | None,
    api_url: str | None,
    save_path: str | None,
) -> None:
    img_file = Path(image_path)
    if not img_file.is_file():
        raise FileNotFoundError(f"Image not found: {img_file}")

    image_bytes = img_file.read_bytes()
    t0 = time.perf_counter()
    if api_url:
        result = _analyze_via_api(api_url, image_bytes, attempt_id)
    else:
        from app.services.vision_service import analyze_frame_bytes

        result = analyze_frame_bytes(image_bytes, session_id=attempt_id)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"Elapsed: {elapsed_ms:.1f} ms")
    print(json.dumps(result, indent=2))

    if save_path:
        frame = cv2.imread(str(img_file))
        if frame is not None:
            annotated = _draw_overlays(frame, result)
            cv2.imwrite(save_path, annotated)
            print(f"Saved annotated image to: {save_path}")


def _open_webcam(camera_index: int) -> cv2.VideoCapture:
    if sys.platform == "win32":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(camera_index)


def _get_person_boxes_local(frame: np.ndarray) -> tuple[list[tuple[list[int], float]], int]:
    from app.services import vision_service as vs

    h, w, _ = frame.shape
    area = w * h
    boxes: list[tuple[list[int], float]] = []
    res = vs.base_yolo_model.predict(
        source=frame,
        classes=[vs.COCO_PERSON_CLASS_ID],
        imgsz=vs.YOLO_IMGSZ,
        conf=vs.COCO_PERSON_MIN_CONF,
        verbose=False,
    )
    for r in res:
        for b in r.boxes:
            coords = vs._box_to_int_list(b)
            bw = max(0, coords[2] - coords[0])
            bh = max(0, coords[3] - coords[1])
            if (bw * bh) / area >= vs.MIN_PERSON_AREA_RATIO:
                boxes.append((coords, float(b.conf[0])))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_faces = vs._count_mediapipe_faces(rgb, w, h)
    return boxes, mp_faces


def run_webcam_test(
    camera_index: int,
    interval: float,
    attempt_id: str | None,
    api_url: str | None,
    debug: bool = False,
) -> None:
    analyze_fn = None
    if not api_url:
        from app.services import vision_service as vs

        analyze_fn = vs.analyze_frame_bytes
        print(
            f"Loaded models -> custom: {vs.CUSTOM_MODEL_PATH.name} (classes [5, 7]), "
            f"base: {vs._resolve_base_model_path(vs.YOLO_BASE_MODEL_NAME)} (COCO classes [0, 63, 67, 73])"
        )

    cap = _open_webcam(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    # Warm up camera auto-exposure (first few frames on Windows are often black)
    for _ in range(5):
        cap.read()

    print("Webcam test started. Press 'q' in the preview window to quit.")
    last_check = 0.0
    last_result: dict = {"status": "OK", "person_count": 0, "detected_objects": [], "violations": []}
    last_person_boxes: list[tuple[list[int], float]] = []
    warned_black = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            mean_brightness = float(frame.mean())
            if mean_brightness < 5.0 and not warned_black:
                print(
                    f"WARNING: Camera {camera_index} frame is nearly black "
                    f"(shape={frame.shape}, mean={mean_brightness:.2f}). "
                    "Check your webcam shutter/permissions or try --camera 1."
                )
                warned_black = True

            now = time.monotonic()
            if (now - last_check) >= interval:
                encoded_ok, buf = cv2.imencode(".jpg", frame)
                if encoded_ok:
                    payload = buf.tobytes()
                    t0 = time.perf_counter()
                    if api_url:
                        last_result = _analyze_via_api(api_url, payload, attempt_id)
                        last_person_boxes = []
                    else:
                        last_result = analyze_fn(payload, session_id=attempt_id)
                        if debug:
                            last_person_boxes, mp_faces = _get_person_boxes_local(frame)
                            print(
                                f"  [debug] shape={frame.shape} mean_brightness={mean_brightness:.1f} "
                                f"yolo_persons={len(last_person_boxes)} mp_faces={mp_faces}"
                            )
                    ms = (time.perf_counter() - t0) * 1000
                    print(f"[{ms:.0f} ms] {json.dumps(last_result)}")
                last_check = now

            preview = _draw_overlays(frame, last_result, last_person_boxes)
            cv2.imshow("Vision Local Test (Press 'q' to quit)", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local vision proctoring test runner")
    parser.add_argument("--self-test", action="store_true", help="Run built-in smoke tests")
    parser.add_argument("--image", type=str, help="Path to a sample image file to analyze")
    parser.add_argument("--save", type=str, help="Optional output path to save annotated image")
    parser.add_argument("--webcam", action="store_true", help="Run live webcam test locally")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--interval", type=float, default=1.5, help="Seconds between webcam checks")
    parser.add_argument("--attempt-id", type=str, default=None, help="Optional session/attempt ID for smoothing")
    parser.add_argument("--api", type=str, default=None, help="Optional FastAPI endpoint URL (e.g. http://127.0.0.1:8000/api/vision/analyze)")
    parser.add_argument("--debug", action="store_true", help="Print brightness/YOLO/MediaPipe breakdown and draw green person boxes")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
    elif args.image:
        run_image_test(args.image, args.attempt_id, args.api, args.save)
    elif args.webcam:
        run_webcam_test(args.camera, args.interval, args.attempt_id, args.api, debug=args.debug)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
