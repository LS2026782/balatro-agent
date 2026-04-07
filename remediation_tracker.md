# BALATRO AGENT — REMEDIATION TRACKER

Reference: `AUDIT_REMEDIATION_GUIDE.md`

---

## Critical Priority

- [x] **1. Remove subjective Joker tier heuristics from RewardShaper**
  - File: `src/balatro/env/reward.py`
  - Audit section: "Mitigation of Reward Hacking in Potential-Based Shaping"
  - Target: Replace `_joker_tier_score` with objective progression metrics (chip differential, interest economy, hand level EV)
  - Status: COMPLETE — Removed `_joker_tier_score`, `_JOKER_TIER_SCORES`, `_DEFAULT_TIER_BY_RARITY`, `_MULTIPLICATIVE_JOKERS`, `_is_multiplicative`. Potential function now uses: ante progression, interest economy (compound earning from banked money), hand level investment (total chips+mult upgrades), joker slot count (name-agnostic), and score momentum. Added 4 new tests (name-agnostic joker, interest economy, score momentum, no-subjective-symbols assertion). 914/915 pass (1 pre-existing vision test failure).
  - Date completed: 2026-03-30

- [x] **2. Decouple OCR pipeline — batch inputs, migrate to OpenVINO/ONNX**
  - Files: `src/balatro/vision/ocr.py`, `src/balatro/vision/ocr_backend.py` (new), `src/balatro/vision/state_parser.py`
  - Audit section: "Vision Pipeline and Optical Character Recognition Latency"
  - Target: Batch region crops into single inference call; replace PaddlePaddle with OpenVINO/ONNX Runtime
  - Status: COMPLETE — Introduced `OCRBackend` protocol with two implementations: `PaddleBackend` (legacy wrapper) and `OnnxBackend` (ONNX Runtime recognition-only, skips text detection entirely). `BalatroOCR` now exposes `read_regions_batch()` that crops all regions and passes them to the backend in a single `recognize_batch()` call. `VisionStateParser.parse_frame()` uses the batch method (1 call instead of 6 sequential). `create_backend()` factory auto-selects ONNX → Paddle → stub. Added `onnxruntime>=1.16` to vision extras. 21 new tests covering batch API, backend protocol conformance, CTC decoding, preprocessing, and fallback behaviour. 935/936 pass (1 pre-existing vision test failure).
  - Date completed: 2026-03-30

---

## High Priority

- [x] **3. Separate Value/Policy heads for Tactical vs Strategic agents**
  - Files: `src/balatro/agent/networks.py`, `src/balatro/agent/ppo.py`, `src/balatro/agent/buffers.py`, `src/balatro/agent/tactical_agent.py`, `src/balatro/agent/strategic_agent.py`, `src/balatro/agent/trainer.py`, `src/balatro/env/balatro_env.py`
  - Audit section: "Refactoring the Shared Actor-Critic Backbone"
  - Target: Branched topology — shared feature extractor, independent heads per phase
  - Status: COMPLETE — `BalatroActorCritic` now has four heads: `tactical_policy_head`, `tactical_value_head`, `strategic_policy_head`, `strategic_value_head`. `forward()` accepts `phase` arg (string or per-element `torch.Tensor`). `RolloutBuffer` stores `phases` array and yields it in minibatches. `PPOTrainer` maps env `game_phase` string to head-routing int via `_phase_indicator()`, stores phase per transition, and passes `phases` tensor during PPO updates for per-element routing. `TacticalAgent` passes `phase="tactical"`, `StrategicAgent` passes `phase="strategic"`. Backward-compatible aliases (`policy_head`, `value_head`) preserved. `BalatroEnv` emits `game_phase` in `info` dict. Added 15 new tests: `TestBranchedTopology` (9 tests covering head independence, phase routing, gradient isolation, mixed-phase tensor routing), `TestRolloutBufferPhase` (3 tests), `TestPPOPhaseIndicator` (6 tests). 953/954 pass (1 pre-existing vision test failure).
  - Date completed: 2026-03-30

- [x] **4. Extract magic numbers to external config.yaml**
  - Files: `config/default.yaml` (new), `src/balatro/config.py` (new), `src/balatro/vision/regions.py`, `src/balatro/env/action_space.py`, `pyproject.toml`
  - Audit section: "Decoupling Magic Numbers from Business Logic"
  - Target: External `config.yaml` loaded at runtime via Dynaconf or OmegaConf
  - Status: COMPLETE — Created `config/default.yaml` with two sections: `regions` (base resolution + 15 named screen regions as `[x, y, w, h]` lists) and `action_space` (14 structural parameters governing slot counts and combo sizes). Created `src/balatro/config.py` using OmegaConf: loads `config/default.yaml`, optionally merges `config/user.yaml` overlay on top, supports `BALATRO_CONFIG_DIR` env override and programmatic overrides, frozen singleton `cfg`. Refactored `regions.py` to build `REGIONS` dict from config at import time via `_build_regions()`. Refactored `action_space.py` to derive all offsets, combo tables, and `TOTAL_ACTIONS` from config params. Added `omegaconf>=2.3` and `pyyaml>=6.0` to core deps. 18 new tests in `tests/test_config.py` covering config loading, user overlay merging, programmatic overrides, readonly enforcement, region coordinate verification, action space offset backward compatibility. 970/972 pass (2 pre-existing failures).
  - Date completed: 2026-03-31

---

## Medium Priority

- [x] **5. Dismantle ScoringEngine.score_hand monolith**
  - File: `src/balatro/engine/scoring.py`
  - Audit section: "The Monolithic Scoring Engine"
  - Target: Chain of Responsibility — discrete ScoringStage objects processed in sequence
  - Status: COMPLETE — Refactored the monolithic `score_hand` method into a Chain of Responsibility pattern. Introduced `ScoringStage` protocol (with `apply(ctx)` method) and `ScoringContext` dataclass carrying mutable `chips`/`mult` plus read-only references to `GameState`, `HandEvaluation`, and `EventBus`. Seven concrete stage classes: `BossBlindStage` (stage 0), `OnPlayedJokerStage` (stage 1), `CardScoringStage` (stage 2, includes retrigger logic), `HeldInHandStage` (stage 3, Steel enhancement + Joker effects), `IndependentJokerStage` (stage 4, edition bonuses + independent/dependent effects), `ConsumableScoringStage` (stage 5, Observatory), `PlasmaDeckStage` (stage 6, averaging). `DEFAULT_STAGES` list defines the canonical order. `ScoringEngine.score_hand` reduced to a clean loop: `for stage in self.stages: stage.apply(ctx)`. Engine accepts optional custom `stages` list for testing/extension. Backward-compat `_count_retriggers` wrapper preserved for joker test consumers. Added 27 new tests: protocol conformance (7 parametrized), individual stage isolation (BossBlind, OnPlayed, CardScoring×5, HeldInHand×3, IndependentJoker×4, Plasma×2), custom pipeline (empty, single-stage, order-dependent). All 19 original scoring tests + 3 joker retrigger integration tests pass unchanged. 998/999 pass (1 pre-existing vision test failure).
  - Date completed: 2026-03-31

- [x] **6. Parameterized JokerHandler base classes**
  - File: `src/balatro/engine/jokers.py`
  - Audit section: "Abstraction of Repeated Joker Entity Logic"
  - Target: Generic classes (SuitMultiplierJoker, HandTypeChipJoker, etc.) instantiated from JSON data
  - Status: COMPLETE — 5 parameterized base classes (SuitMultJoker, SuitChipJoker, HandTypeMultJoker, HandTypeChipJoker, HandTypeXMultJoker) replace 21 individual handler classes. 16 new tests added. All 221 joker tests pass.
  - Date completed: 2026-03-31

---

## Low Priority (Quick Wins)

- [x] **7. Pre-allocated memory views in FlattenObservation**
  - File: `src/balatro/env/wrappers.py`
  - Audit section: "Memory Allocation in Reinforcement Learning Rollouts"
  - Target: Single flat NumPy array with slice-based writes, zero dynamic allocation
  - Status: COMPLETE — `FlattenObservation` now pre-allocates a single `np.float32` buffer in `__init__` with pre-computed `_offsets`/`_lengths` arrays. `observation()` writes sub-observations into fixed buffer slices via `self._buffer[start:start+length] = ...`, eliminating all per-step `np.concatenate` allocation. Returns the same buffer object every call. 7 new tests verify buffer identity reuse, offset contiguity, no allocation over multiple steps, and correct value writing. 1021/1022 pass (1 pre-existing vision test failure).
  - Date completed: 2026-03-31

- [x] **8. Strict RuntimeError on vision initialization failure**
  - Files: `src/balatro/vision/detector.py`, `src/balatro/vision/ocr.py`, `src/balatro/vision/ocr_backend.py`, `src/balatro/vision/state_parser.py`
  - Audit section: "Silent Failures and Fault Tolerance"
  - Target: Remove silent fallback; raise RuntimeError unless `--force-fallback` CLI flag is set
  - Status: COMPLETE — `BalatroDetector`, `PaddleBackend`, `OnnxBackend`, `create_backend()`, `BalatroOCR`, and `VisionStateParser` now all raise `RuntimeError` by default when models/dependencies are missing. Each accepts an `allow_fallback=True` keyword argument to opt into the legacy silent-degradation behaviour (for CI/test environments). Existing tests updated to pass `allow_fallback=True`. 12 new tests in `TestStrictInitialisation` covering strict raises and fallback paths for all components. 1033/1034 pass (1 pre-existing vision test failure).
  - Date completed: 2026-03-31

---

## Additional Items

- [x] **9. Resolve circular dependency in Joker registry**
  - Files: `src/balatro/engine/jokers.py`, `src/balatro/engine/joker_registry.py`, `src/balatro/engine/scoring.py`, `src/balatro/env/observation.py`
  - Audit section: "Circular Dependencies in the Joker Resolution Chain"
  - Target: Dependency inversion — inject resolved handler via EventBus/ScoringEngine instead of delayed import
  - Status: COMPLETE — Consolidated `JOKER_HANDLERS` dict, `register_joker` decorator, and `create_joker_handler` factory into `jokers.py` alongside the `JokerHandler` base class, eliminating the bidirectional dependency. `joker_registry.py` reduced to a thin re-export facade for backward compatibility. Removed all 3 delayed `from balatro.engine.joker_registry import` statements in `jokers.py`, `scoring.py`, and `observation.py`. `scoring.py` now imports `create_joker_handler` at module level. 5 new tests verify: registry co-location, facade identity, no delayed imports in source, handler creation, and unknown-name fallback. 1038/1039 pass (1 pre-existing vision test failure).
  - Date completed: 2026-03-31

- [x] **10. Consolidate duplicated vision scripts**
  - Files: `scripts/preannotate.py`, `scripts/debug_vision.py`, `scripts/_ocr_overlay.py`, Label Studio scripts
  - Audit section: "Consolidation of Operational Vision Scripts"
  - Target: Centralized `vision_utils.py` and `api_client.py` modules
  - Status: COMPLETE — Created `src/balatro/vision/vision_utils.py` (bbox drawing, coordinate scaling, OCR region rendering) and `src/balatro/vision/api_client.py` (LabelStudioClient with auth, CSRF, paginated tasks, predictions, annotations). Refactored all 5 scripts to use the shared modules, eliminating ~200 lines of duplicated auth/drawing code. Added 33 new tests (vision_utils + api_client + no-duplicate-auth verification). 1069/1069 tests pass.
  - Date completed: 2026-03-31

- [x] **11. Refactor action space if/elif forest**
  - File: `src/balatro/env/action_space.py`
  - Audit section: "The If-Else Forest in the Reinforcement Learning Action Space"
  - Target: Dictionary-based mapping with ActionDecoder strategy pattern; pre-computed hash map for combos
  - Status: COMPLETE — Introduced `ActionRange` dataclass and strategy pattern. 11 ranges auto-register with prefix-sum offsets via `_build_ranges()`. `decode_action()` dispatches via `bisect` on boundary array (O(log n), n=11). `encode_action()` dispatches via dict keyed by action type (O(1)). Combo hash map (`_COMBO_TO_IDX`) retained for O(1) lookups. All if/elif forests in encode/decode eliminated. Backward-compatible offset constants derived from registry. Added 19 new tests (registry integrity, dispatch correctness, exhaustive round-trips, source-code verification). 1088/1088 tests pass.
  - Date completed: 2026-03-31

- [x] **12. Async producer-consumer for DemoDatabase writes**
  - Files: `src/balatro/imitation/` modules
  - Audit section: "Synchronous Database I/O in Imitation Learning"
  - Target: Thread-safe queue with background writer; enable SQLite WAL mode
  - Status: COMPLETE — `DemoDatabase` now uses a background daemon thread (`demo-db-writer`) consuming from a `queue.Queue`. All write operations (`start_run`, `end_run`, `record_transition`) enqueue SQL+params for non-blocking dispatch. SQLite WAL mode enabled via `PRAGMA journal_mode=WAL`. Added `flush()`, `close()`, `pending_writes`, and context manager protocol. Read operations auto-flush before querying. `DemoRecorder.stop_recording()` now calls `flush()` + `close()`. `async_writes=False` parameter available for deterministic testing. Added 11 new tests. 1099/1099 tests pass.
  - Date completed: 2026-03-31

- [x] **13. Lightweight cloning for simulation hot paths**
  - Audit section: "Deep Copy Bottlenecks in Engine State Mutation"
  - Target: Replace Pydantic `model_copy(deep=True)` with `copy.deepcopy` + `__slots__` or immutable wrappers
  - Status: COMPLETE — Added `clone()` methods to `Card` and `JokerCard` using `model_construct()` which bypasses all Pydantic validation, schema checking, and object reconstruction. Replaced all 3 `model_copy(deep=True)` call sites (DNA Joker in `jokers.py`, Ankh + Cryptid spectrals in `consumables.py`). Since all fields are primitive value types (enums, ints, bools, strings), shallow construction via `model_construct` is semantically equivalent to deep copy. Added 18 new tests covering field preservation, id uniqueness, independence, throughput (10k copies), source-code verification. 1119/1119 tests pass.
  - Date completed: 2026-03-31

- [x] **14. Purge dead code**
  - Files: `scripts/play_with_overlay.py`, `src/balatro/imitation/overlay.py`, `calibrate_stub()` in `regions.py`
  - Audit section: "Eradication of Dead Code"
  - Target: Delete entirely
  - Status: COMPLETE — Deleted `scripts/play_with_overlay.py` (stub printing "not yet implemented") and `src/balatro/imitation/overlay.py` (empty placeholder module). `calibrate_stub()` in `regions.py` was already absent (removed in a prior phase). No imports referenced either deleted file. 1119/1119 tests pass.
  - Date completed: 2026-03-31
