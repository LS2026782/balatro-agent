"""Diagnostic script for the vision pipeline.

Captures 5 frames one second apart while Balatro is running and reports:
- YOLO detector status and per-frame detection counts
- OCR status and extracted values (score, money, blind target)
- Full status vector from the observation
- Saves annotated frames with bounding boxes to vision_data/debug/
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np

from balatro.vision.vision_utils import (
    draw_detections,
    draw_ocr_regions,
    regions_for_frame,
)


def main() -> None:
    """Run the full vision pipeline diagnostic."""
    out_dir = "vision_data/debug"
    os.makedirs(out_dir, exist_ok=True)

    # ---- 1. Check model file ----
    model_path = "models/balatro_yolo.pt"
    print("=" * 60)
    print("VISION PIPELINE DIAGNOSTIC")
    print("=" * 60)
    print(f"\n[1] Model check: {model_path}")
    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / 1024 / 1024
        print(f"    EXISTS ({size_mb:.1f} MB)")
    else:
        print("    *** NOT FOUND ***")

    # ---- 2. Load detector ----
    print("\n[2] Loading BalatroDetector...")
    from balatro.vision.detector import BalatroDetector
    detector = BalatroDetector(model_path, allow_fallback=True)
    print(f"    Fallback mode: {detector.is_fallback}")
    if detector.is_fallback:
        print("    *** DETECTOR IN FALLBACK — will return zero detections ***")
    else:
        print("    Model loaded successfully.")

    # ---- 3. Check OCR ----
    print("\n[3] Loading BalatroOCR...")
    from balatro.vision.ocr import BalatroOCR
    ocr = BalatroOCR(allow_fallback=True)
    print(f"    PaddleOCR available: {ocr.is_available}")
    if not ocr.is_available:
        print("    *** OCR UNAVAILABLE — score/money will always be None ***")
        print("    Fix: python -m pip install paddleocr paddlepaddle")

    # ---- 4. Check template matcher ----
    print("\n[4] Loading TemplateMatcher...")
    from balatro.vision.template_matcher import TemplateMatcher
    tm = TemplateMatcher()
    print(f"    Templates loaded: {tm.template_count}")
    if tm.template_count == 0:
        print("    *** NO TEMPLATES — phase detection will always be None ***")

    # ---- 5. Check screen capture ----
    print("\n[5] Initialising ScreenCapture...")
    from balatro.vision.capture import ScreenCapture
    cap = ScreenCapture(target_fps=1)
    rect = cap.find_game_window()
    print(f"    Window rect: {rect}")
    if rect == (0, 0, 1920, 1080):
        print("    *** Using full-screen fallback — Balatro window not found ***")

    # ---- 6. Full state parser ----
    print("\n[6] Loading VisionStateParser...")
    from balatro.vision.state_parser import VisionStateParser
    parser = VisionStateParser(detector, ocr, tm)

    # ---- 7. Regions info ----
    from balatro.vision.regions import REGIONS
    print("\n[7] OCR Regions (calibrated for 1920x1080):")
    for name in ["score_display", "money_display", "blind_target",
                  "hands_remaining", "discards_remaining", "ante_display"]:
        r = REGIONS[name]
        print(f"    {name:24s} x={r.x} y={r.y} w={r.width} h={r.height}")

    # ---- 8. Capture and analyse frames ----
    print("\n" + "=" * 60)
    print("CAPTURING 5 FRAMES (1 second apart)")
    print("=" * 60)

    for i in range(5):
        print(f"\n--- Frame {i + 1}/5 ---")
        frame = cap.capture_frame()
        h, w = frame.shape[:2]
        print(f"  Frame size: {w}x{h}")

        detections = detector.detect(frame, conf=0.3)
        print(f"  YOLO detections: {len(detections)}")
        class_counts: dict[str, int] = {}
        for d in detections:
            class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
        if class_counts:
            for cls, cnt in sorted(class_counts.items()):
                print(f"    {cls}: {cnt}")
        else:
            print("    (none)")

        frame_regions = regions_for_frame(frame)
        money = ocr.read_money(frame)
        score = ocr.read_score(frame)
        blind_target = ocr.read_blind_target(frame)
        hands_rem = ocr.read_number(frame, frame_regions["hands_remaining"])
        discards_rem = ocr.read_number(frame, frame_regions["discards_remaining"])
        ante = ocr.read_number(frame, frame_regions["ante_display"])
        print(f"  OCR money={money}  score={score}  blind={blind_target}")
        print(f"  OCR hands_rem={hands_rem}  discards_rem={discards_rem}  ante={ante}")

        phase = tm.detect_phase(frame)
        print(f"  Phase (template): {phase}")

        obs = parser.parse_frame(frame)
        hand_count = obs.get("_hand_card_count", 0)
        joker_count = obs.get("_joker_count", 0)
        total_dets = obs.get("_total_detections", 0)
        det_counts = obs.get("_detection_counts", {})
        inferred_phase = obs.get("_phase")
        raw_ocr = obs.get("_raw_ocr", {})
        status = obs.get("status", np.zeros(15))

        print(f"  Detection metadata:")
        print(f"    hand_card_count = {hand_count}")
        print(f"    joker_count     = {joker_count}")
        print(f"    total_detects   = {total_dets}")
        print(f"    det_counts      = {det_counts}")
        print(f"    phase (tmpl)    = {inferred_phase}")
        print(f"    raw_ocr         = {raw_ocr}")
        print(f"  Status vector (selected):")
        print(f"    [0] money/200 = {status[0]:.4f}")
        print(f"    [6] score     = {status[6]:.4f}")
        print(f"    [12-14] phase = {status[12]:.0f}/{status[13]:.0f}/{status[14]:.0f}")

        annotated = draw_detections(frame, detections)
        draw_ocr_regions(annotated)

        out_path = os.path.join(out_dir, f"frame_{i + 1}.png")
        cv2.imwrite(out_path, annotated)
        print(f"  Saved: {out_path}")

        if i < 4:
            time.sleep(1.0)

    # ---- 9. Summary / diagnosis ----
    print("\n" + "=" * 60)
    print("DIAGNOSIS SUMMARY")
    print("=" * 60)
    issues: list[str] = []

    if detector.is_fallback:
        issues.append(
            "YOLO detector is in FALLBACK mode — no detections will ever "
            "be produced. The model either failed to load or is missing."
        )
    if not ocr.is_available:
        issues.append(
            "PaddleOCR is NOT installed — score, money, and all numeric "
            "values will always be None, producing an all-zeros status "
            "vector. Fix: python -m pip install paddleocr paddlepaddle"
        )
    if tm.template_count == 0:
        issues.append(
            "No phase templates found — phase detection always returns "
            "None, so status[12:15] are always 0. The action detector "
            "cannot determine which game phase is active."
        )

    if "_hand_card_count" not in obs:
        issues.append(
            "VisionStateParser is not producing _hand_card_count "
            "metadata. The state_parser.py fix may not be applied."
        )

    if issues:
        print(f"\n  Found {len(issues)} issue(s):\n")
        for idx, issue in enumerate(issues, 1):
            print(f"  [{idx}] {issue}\n")
    else:
        print("\n  No issues detected — pipeline is functional.")

    # ---- 10. ActionDetector simulation ----
    print("\n" + "=" * 60)
    print("ACTION DETECTOR SIMULATION")
    print("=" * 60)
    print(
        "\n  Simulating what the ActionDetector would see between "
        "consecutive frames:"
    )
    from balatro.imitation.action_detector import ActionDetector
    ad = ActionDetector()
    all_obs: list[dict] = []
    print("  Re-parsing saved frames...")
    for fi in range(1, 6):
        fpath = os.path.join(out_dir, f"frame_{fi}.png")
        if os.path.exists(fpath):
            f = cv2.imread(fpath)
            if f is not None:
                o = parser.parse_frame(f)
                all_obs.append(o)
    for j in range(1, len(all_obs)):
        prev_o = all_obs[j - 1]
        curr_o = all_obs[j]
        phase_prev = ad._infer_phase(prev_o)
        phase_curr = ad._infer_phase(curr_o)
        action = ad.detect_action(curr_o, prev_o)
        print(
            f"\n  Frame {j} -> {j + 1}: "
            f"phase {phase_prev}->{phase_curr}  "
            f"hand {prev_o.get('_hand_card_count', '?')}"
            f"->{curr_o.get('_hand_card_count', '?')}  "
            f"jokers {prev_o.get('_joker_count', '?')}"
            f"->{curr_o.get('_joker_count', '?')}  "
            f"total {prev_o.get('_total_detections', '?')}"
            f"->{curr_o.get('_total_detections', '?')}"
        )
        if action:
            print(
                f"  -> DETECTED: {action.action_type} "
                f"(conf={action.confidence:.2f}) "
                f"{action.action_details}"
            )
        else:
            print("  -> (no action detected)")

    print("\nDebug frames saved to vision_data/debug/")


if __name__ == "__main__":
    main()
