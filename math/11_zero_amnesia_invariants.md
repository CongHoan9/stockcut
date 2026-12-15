# 11. Zero-Amnesia Invariant Architecture (Axioms H1 - H4 & Law Q12)

This specification defines the structural invariants that permanently eliminate "amnesiac / blind" functions ("hàm mất não") across the StockCut C++20/WASM engine: functions that defensively re-check preconditions already proven upstream or linearly re-scan data whose properties were already known by the producer.

Zero new C++ structs are introduced (`engine_structs <= 434/434`). Every rule below is mechanically enforced either at compile time (C++20 `consteval`, non-null references, deleted `const char*` overloads) or by **Law Q12** in [`scripts/audit_7_laws.py`](file:///c:/Users/84352/Desktop/Video/scripts/audit_7_laws.py).

---

## 1. Axiom H1: Monoid Summary Completeness (Zero Consumer Re-Discovery Loops)

Whenever a producer pass visits a collection of objects (commands, GPU FX entries, shader epochs, keyframe tracks), every boolean or extremal aggregate needed by downstream consumers MUST be folded into existing free bits or unused register lanes at **zero additional bytes**:

| Aggregate Fact | Producer | Zero-Byte Carrier | Consumer Loop Eliminated |
| :--- | :--- | :--- | :--- |
| Active command reads backdrop | `QuadStream::recompute_summary` (`command.h`) | `QCMD_HAS_BACKDROP` (bit 11 of `QuadCmdFlag`) | `hasBackdropSpec` loop in `renderer.cpp` |
| Max active slot index | `QuadStream::recompute_summary` (`command.h`) | `Summary::reg[7]` (unused lane of 48B `Block<8,1>`) | `maxSlotSeen` loop in `renderer.cpp` |
| Spec has any non-opaque-out FX | `Specs::push_gpu_fx` (`spec.h`) | `spec_f::NON_OPAQUE_FX` (bit 11 of `Spec::flags`) | `Specs::is_spec_opaque_out` loop in `spec.h` |
| Epoch contains UV/SAMPLE/COLOR stage | `Plan::compile_or_patch` (`fuse.cpp`) | `Epoch::abiStageMask` (`u8`, replaces 1-bit `hasSampleStage`) | `hasItemUvStage` & `hasGroupUvFx` loops in `renderer.cpp`; `anySampleChain` in `fuse.cpp` |
| Slot has animated text-shape track | `Position::set_keyframes` (`position.h`) | `Scene::animShapeBB` (or existing `Bit` plane) | `has_animated_text_shape` track loop in `position.h` |
| Surface has any SDF edge feature | `Surface` bit word 0 (`surface.h`) | Single masked bitword test `(w & kSdfEdgeBits) != 0ULL` | 5 sequential `get_value` checks in `renderer.cpp` |

---

## 2. Axiom H2: Boundary-Once Sanitization & Unrepresentable Invalid States

Preconditions are validated **strictly once** at external system boundaries (WASM exports, JSON ingest, asset registration). Inside the engine core:

1. **Zero `clamp_slot()`:** Internal `Position`, `Scene`, `Bake` accessors take proven slot indices (`assert(slot < capacity_slots())`), eliminating silent bitmask wraparound and cold `scene_->cap` pointer chases.
2. **Flag-Proven Unchecked Reads:** Once `(cmdFlags & QCMD_HAS_SPEC)` or `(gd.isoFlags & GRP_ISO_HAS_FX)` is tested, consumers read `pos.specs().at<false>(slot)` directly (zero redundant bitboard test, zero nullable pointer branch).
3. **Constructed-Valid Singletons & Non-Null Views:**
   - `CtrlReg` initializes built-ins inside its constructor (zero `bool inited_` / `ensure_init()`).
   - `EffectRegistry` initializes `dir_` inside its constructor (zero `if (!dir_)` entry checks).
   - `FxList` holds non-null references `FxArena&` and `CtrlNode&` (zero `if (!arena || !owner)` guards).

---

## 3. Axiom H3: Length- & Hash-Preserving Ingestion (Zero `const char*` Decay)

String length and canonical token hashes are never discarded and re-measured:

1. **Compile-Time Literal-Only Hashers:** In [`native/core/hash.h`](file:///c:/Users/84352/Desktop/Video/native/core/hash.h), single-argument `fnv1a_32_norm`, `fnv1a_32_str`, and `fnv1a_64_str` accept **strictly** `const char (&lit)[N]` as `consteval` (length `N - 1` known at compile time). Runtime code MUST pass explicit `(data, len)` / `StringSpan` or precomputed `u32` hash.
2. **Single Unified `consteval` Hash LUT:** `build_hash_lut<Pow2>` and `probe_hash_lut<Pow2>(tbl, u32 h, u8 fallback)` in [`native/core/hash.h`](file:///c:/Users/84352/Desktop/Video/native/core/hash.h) replace all duplicated open-addressed probe loops (`spec.h`, `ctrl.h`, `unit.h`, `props.h`, `parse.h`) and take `u32 canonHash` directly — eliminating `parse_composite_op(const char*)`, `parse_blend(...)`, `parse_hook(const char*)`, and `parse_split(const char*)`.
3. **Length-Preserving `JsonReader` & `Bag`:**
   - `JsonReader::readStringValue` returns the exact decoded length (never discarding it before `\0`).
   - `JsonReader::hash_canon_value(start, end)` hashes directly in 1 pass over raw JSON bytes (zero scratch copy, zero trim loop, zero `strlen`).
   - `prop::Bag::cstr(Id)` is deleted; consumers read `Bag::span<false>(Id)` or `Bag::hash_canon<false>(Id)` directly after `Bag::has(Id)`.
   - Static GLSL snippets in `fuse.cpp` are typed as `constexpr StringSpan` (zero runtime `std::strlen`).

---

## 4. Axiom H4: O(1) Cold Directories & Single-Pass Compilation

Even on cold paths, blind linear rescans over known structures are replaced by O(1) indexed structures:

1. **`EffectRegistry::paramDir_`:** Flat open-addressed `MultiArray<u64[], 64>` indexing `(schemaId, groupId, keyCanonHash) -> paramIdx` for primary names, uniform names, and all aliases in 1 O(1) probe (eliminates global O(AllAliases) linear scan).
2. **LUT-Driven Manifest & Unit Parsing:** `EffectRegistry` manifest parsing replaces cascading `std::strcmp`/`std::strncmp` ladders with `hash_canon_value` + `probe_hash_lut`; `MathEval::resolve_unit` replaces its 26-entry linear loop + 11-way `switch` with `kLengthUnitLut`.
3. **Single-Pass `compiler.cpp` Style Reads:** Repeated `findSceneStyleProperty<>()` raw JSON rescans are replaced by single-pass `prop::Bag` scans.

---

## 5. Law Q12: Mechanical Enforcement Contract (`scripts/audit_7_laws.py --strict`)

1. **`[Q12/LEN]`:** Zero `while (s[n]) ++n`, zero `.cstr(prop::`, zero `std::strlen` / `from_cstr` outside explicit WASM/C ABI boundary files.
2. **`[Q12/WRAP]`:** Zero non-`consteval` runtime `(const char*)` hash/parse wrappers across `native/core/`, `native/render/`, `native/property/`, `native/effect/`, `native/timeline/`.
3. **`[Q12/TRUST]`:** Zero `clamp_slot(` in `native/`; zero `!inited_` / `!dir_` / `!arena || !owner` lazy-init/nullable guards; zero `specs().at(` inside `QCMD_HAS_SPEC` blocks in `renderer.cpp`.
4. **`[Q12/SCAN]`:** Zero unverified hot-path `bool hasX = false; for(...)` re-discovery loops; zero `strcmp`/`strncmp`/`strstr` in `compiler.cpp` and `registry.cpp`; zero `findSceneStyleProperty` in `compiler.cpp`.
