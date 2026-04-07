"""Record human Balatro gameplay as demonstration data.

Captures the screen at a fixed rate, parses game state via the vision
pipeline, detects actions by comparing consecutive frames, and stores
state-action pairs in the demonstration database.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Optional

import numpy as np

from balatro.imitation.action_detector import ActionDetector, DetectedAction
from balatro.imitation.demo_database import DemoDatabase, DemoTransition
from balatro.vision.capture import ScreenCapture
from balatro.vision.detector import BalatroDetector
from balatro.vision.ocr import BalatroOCR
from balatro.vision.state_parser import VisionStateParser


class DemoRecorder:
    """Records human gameplay by watching the screen and detecting actions."""

    def __init__(
        self,
        db_path: str = "data/demonstrations.db",
        capture_fps: int = 4,
        min_action_interval: float = 0.5,
    ) -> None:
        self.db = DemoDatabase(db_path)
        self.capture = ScreenCapture(target_fps=capture_fps)
        self.vision = VisionStateParser(BalatroDetector(), BalatroOCR())
        self.action_detector = ActionDetector()
        self.capture_fps = capture_fps
        self.min_action_interval = min_action_interval

        self.current_run_id: Optional[str] = None
        self.previous_state: Optional[dict] = None
        self.last_action_time: float = 0
        self.actions_recorded: int = 0
        self.frames_captured: int = 0

    def start_recording(self, deck_type: str = "unknown") -> str:
        """Begin recording a new run. Returns the run ID."""
        self.current_run_id = str(uuid.uuid4())[:8]
        self.db.start_run(self.current_run_id, deck_type)
        self.previous_state = None
        self.actions_recorded = 0
        self.frames_captured = 0
        print(f"Recording started — Run ID: {self.current_run_id}")
        print(f"Deck: {deck_type}")
        print("Play Balatro normally. Actions will be recorded automatically.")
        print("Press Ctrl+C to stop recording.\n")
        return self.current_run_id

    def stop_recording(
        self,
        outcome: str = "abandoned",
        final_ante: int = 0,
        final_score: int = 0,
    ) -> None:
        """End the current recording session and flush pending writes."""
        if self.current_run_id:
            self.db.end_run(
                self.current_run_id, outcome, final_ante, final_score,
            )
            self.db.flush()
            self.db.close()
            print(f"\nRecording stopped.")
            print(f"  Run ID: {self.current_run_id}")
            print(f"  Actions recorded: {self.actions_recorded}")
            print(f"  Frames captured: {self.frames_captured}")
            print(f"  Outcome: {outcome}")
            self.current_run_id = None

    def record_loop(self, deck_type: str = "unknown") -> None:
        """Main recording loop. Runs until Ctrl+C."""
        self.start_recording(deck_type)
        interval = 1.0 / self.capture_fps

        try:
            while True:
                loop_start = time.time()

                try:
                    frame = self.capture.capture_frame()
                    current_state = self.vision.parse_frame(frame)
                    self.frames_captured += 1
                except Exception as e:
                    if self.frames_captured % 100 == 0:
                        print(f"  Frame capture error: {e}")
                    time.sleep(interval)
                    continue

                if self.previous_state is not None:
                    now = time.time()
                    if now - self.last_action_time >= self.min_action_interval:
                        action = self.action_detector.detect_action(
                            current_state, self.previous_state,
                        )
                        if action is not None and action.confidence >= 0.6:
                            self._record_action(
                                action, self.previous_state, current_state,
                            )
                            self.last_action_time = now

                self.previous_state = current_state

                if self.frames_captured % (self.capture_fps * 30) == 0:
                    self._print_status()

                elapsed = time.time() - loop_start
                sleep_time = max(0.0, interval - elapsed)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            self.stop_recording()

    def _record_action(
        self,
        action: DetectedAction,
        prev_state: dict,
        curr_state: dict,
    ) -> None:
        """Save a detected action to the database."""
        context = self._extract_context(prev_state)

        transition = DemoTransition(
            timestamp=datetime.now().isoformat(),
            game_phase=self.action_detector._get_phase(prev_state),
            observation=prev_state,
            action_taken=(
                action.action_index if action.action_index is not None else -1
            ),
            action_description=(
                f"{action.action_type}: {action.action_details}"
            ),
            action_mask=[1] * 496,
            game_context=context,
            run_id=self.current_run_id or "",
        )

        self.db.record_transition(transition)
        self.actions_recorded += 1

        phase = transition.game_phase
        desc = action.action_type
        conf = action.confidence
        print(
            f"  [{phase}] {desc} (conf={conf:.2f}) "
            f"— {self.actions_recorded} total",
        )

    @staticmethod
    def _extract_context(state: dict) -> dict:
        """Extract human-readable context from a vision state."""
        raw_ocr = state.get("_raw_ocr", {})
        status = state.get("status", np.zeros(15))
        if hasattr(status, "tolist"):
            status = status.tolist()

        return {
            "money": raw_ocr.get("money") or round(status[0] * 200),
            "ante": raw_ocr.get("ante") or round(status[1] * 8),
            "hands_remaining": (
                raw_ocr.get("hands_remaining")
                or round(status[3] * 10)
            ),
            "discards_remaining": (
                raw_ocr.get("discards_remaining")
                or round(status[4] * 8)
            ),
            "hand_cards": state.get("_hand_card_count", 0),
            "joker_count": state.get("_joker_count", 0),
            "total_detections": state.get("_total_detections", 0),
            "phase": state.get("_phase") or "unknown",
        }

    def _print_status(self) -> None:
        """Print periodic status update."""
        stats = self.db.get_stats()
        ctx = (
            self._extract_context(self.previous_state)
            if self.previous_state else {}
        )
        print(f"\n  --- Status Update ---")
        print(f"  Frames captured: {self.frames_captured}")
        print(f"  Actions this run: {self.actions_recorded}")
        print(f"  Total in database: {stats['total_transitions']}")
        print(f"  Total runs: {stats['total_runs']}")
        if ctx:
            print(
                f"  Last frame: {ctx.get('hand_cards', '?')} hand cards, "
                f"{ctx.get('joker_count', '?')} jokers, "
                f"{ctx.get('total_detections', '?')} total detections, "
                f"phase={ctx.get('phase', '?')}",
            )
        print()
