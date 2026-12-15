# SYSTEM FLOW 1:1 & SPECIALIZED TEMPLATE MAP (PHYSICS F1-F6 + ATOMIC COMPOSITOR G1-G4 + ZERO-AMNESIA H1-H4 + LAW Q1-Q12)

> Snapshot mã nguồn thật sau Kiến Trúc Bất Biến Không Mất Trí Nhớ (`11_zero_amnesia_invariants.md`, Axioms H1–H4 & Law Q12) trên nền Hệ Nguyên Tử Tổng Hợp (G1–G4) và Vật Lý Tiến Hóa Vi Sai (F1–F6):
> `433 engine structs` (**-82 struct** so với mốc `515`, xóa thêm `SceneStyleValue`) | `384 static_assert` | `492 if constexpr` | `0` hot dispatch switches (`prop_switch.inl` đã xóa) | `0` `is_batching` guard | `0` `clamp_slot()` | `0` runtime `(const char*)` wrappers ở 8 header lõi | `0` `findSceneStyleProperty`/`strcmp`/`strncmp` ở compiler & effect registry | `0` raw `.reg[`/`.bits.words`/`.active.words` ngoài `block.h` (Law Q11) | `ABI_FREEZE_HASH = 0x7AB72E2FBEAF986D` | **0 vi phạm** trên 28/28 hạt nhân toán học & 12/12 Luật kiến trúc (Q1–Q12).
> Xanh = Đã chuẩn hóa / 0-if / 0-alloc / Đạt kiểm chứng | Vàng = Định hướng gộp tầng dài hạn | Đỏ = Ràng buộc ABI JS.

---

## 1. BIỂU ĐỒ LUỒNG 1:1 HỆ THỐNG HIỆN TẠI (ACTUAL LIVE FLOW)

```mermaid
flowchart TD
    classDef resolved fill:#052e16,stroke:#22c55e,color:#bbf7d0,stroke-width:2px
    classDef remaining fill:#451a03,stroke:#f59e0b,color:#fde68a,stroke-width:1.5px
    classDef abi fill:#450a0a,stroke:#ef4444,color:#fecaca,stroke-width:1.5px
    classDef stage fill:#18181d,stroke:#52525b,color:#f4f4f5,stroke-width:1px

    subgraph COLD["COLD PATH: ISOLATED GENESIS STAGING (0 is_batching | CtrlReg/Template/Styles isolated | 1,024 obj: maxSlice 1.63ms | 100% bit-exact)"]
        direction TD
        C0["EngineManager::beginLoadProjectJson -> stepLoadProjectJson(budget) [sync = budget 0xFFFFFFFF] + O(1) abortLoadProjectJson"]:::resolved
        C1["JsonReader -> prop::Bag + prop::lookup/resolve_key (StringSpan, 0 findSceneStyleProperty, 0 strcmp, 187 frozen schemas) + consteval LUTs (Axiom E1/E3/H1/H4)"]:::resolved
        C2["INGEST_EXPANDING: stepExpandSceneGroups_ (stagingCtrlReg + stagingTemplates + SceneLayout 56B raw u64, Axiom A1-A5 + F1)"]:::resolved
        C3["INGEST_EMITTING: stepEmitItems_ -> OutputItemSpan 80B -> CompiledSpan 64B (direct u64 lane copy, 0 field decode)"]:::resolved
        C4["ABI CONTRACT: outputJson + CompiledSpan + IngestProgress u32[4] + ABI_FREEZE_HASH 0x7AB72E2FBEAF986D"]:::abi
        C5["INGEST_APPLYING -> FINALIZING: commit_staged_slots -> reset_project_state -> O(1) adopt_from swap (Scene/Regime/CtrlReg/Templates/styles sentinel)"]:::resolved
        C6["bake.h (branchless pMask + static_assert contracts + *cur++ = ... tren Regime scratch, 0 alloc)"]:::resolved
        C7["CON LAI (Dot sau): Gop 3 kho thuoc tinh (Item + Block + Planes) -> 1 SSOT Planes"]:::remaining

        C0 --> C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> C7
    end

    subgraph HOT["HOT PATH: DIFFERENTIAL-EVOLUTION F1-F6 + ZERO-AMNESIA H1-H4 -> LiveBlock UBO -> WEBGL2 (4,096 obj WASM: 6,801 FPS | diff4096 play: 516K FPS | master_1x: 992ns | Q11-Q12 0 violations)"]
        direction TD
        H0["Render::render_timeline_frame (0 is_batching, 0 clamp_slot, 100% specs.at<false>, QCMD_HAS_BACKDROP + stream_max_slot O(1), L0 RenderDirty/Epoch guard) + law::resolve_sharp_text_bg"]:::resolved
        H1["Position::advance/undo_step/notify_audio_mutated -> Seek-As-Delta (Topo XOR + Safe Plateau Pruning + Selective bgEdge + Scoped Style) -> Pull-Cleared Bake/RenderDirty"]:::resolved
        H2["eval_pure_box_varying (inline LiveBlock 16B SIMD) + 6/6 live law::* kernels (sync_frame_block_slot/update_slot_text_bounds/apply_passthrough) + Tang 0 O(1) Gate"]:::resolved
        H3["QuadStream (reads const FrameBlock* via get_value, consumes RenderDirty on all paths, law::propagate_delta_translate) + Porter-Duff SIMD128"]:::resolved
        H4["renderEffectsOnly (static kStandaloneRouteLut/kAttachedRouteLut/kFxHashLut) + GraphGpu/FusionExecutor reusable scratch"]:::resolved
        H5["Tang 1 (L2) Zobrist Breaker Skip truoc FrameJit / AreaStats / Dirty-256"]:::resolved
        H6["CON LAI (Dot sau): Hop nhat 4 nhanh GPU song song (Pull / DirectNoPost / Dirty-256 / MultiPass)"]:::remaining
        H7["emit_text_flow / emit_curved_text_glyphs (0-if inner loop, 33.85ns/glyph) -> Batch::flush -> Present"]:::resolved

        H0 --> H1 --> H2
        H2 -- "L0 static hit (0 loop)" --> H7
        H2 -- "miss" --> H3 --> H4 --> H5
        H5 -- "L2 hit (0 JIT / 0 Dirty256)" --> H7
        H5 -- "miss" --> H6 --> H7
    end

    C6 -. "Zero-Copy Contiguous Scene + Regime + Pose::bake (const FrameBlock*)" .-> H0
```

---

## 2. BIỂU ĐỒ TEMPLATE CHUYÊN BIỆT & ĐẠI SỐ DÒNG CHẢY VÔ DANH (515 -> 433 STRUCTS)

```mermaid
flowchart LR
    classDef done fill:#052e16,stroke:#22c55e,color:#bbf7d0,stroke-width:2px
    classDef keep fill:#0c4a6e,stroke:#38bdf8,color:#e0f2fe,stroke-width:1.5px
    classDef todo fill:#451a03,stroke:#f59e0b,color:#fde68a,stroke-width:1.5px

    subgraph CLEANED["DA HOI TU VE VAT LY VI SAI F1-F6 + G1-G4 + ZERO-AMNESIA H1-H4 + LAW Q8-Q12 (TONG -82 STRUCTS)"]
        X1["Pha 1-7 (-81): box.h/color.h/tensor.h + naked lanes + 0 hot alloc (Q9) + 384 static_assert"]:::done
        X2["Axiom F1: Isolated Genesis Staging (Scene/Regime/CtrlReg/TemplateArena/styles sentinel) -> O(1) atomic swap (0 is_batching)"]:::done
        X3["Axiom F2-F3: AffineBox = Block<12,1> + 6 law::* 0-if kernels (law.h) + JSON-kf DirtyDomain vs invariant MediaType law"]:::done
        X4["Axiom F4-F5: Seek-As-Delta (Topo XOR, Plateau Pruning, Selective bgEdge, Diff undo_step) + Pull-Cleared BakeDirty/RenderDirty (1B CL1 gates)"]:::done
        X5["Axiom F6 (Q11) + ABI Freeze: 0 raw .reg[/.bits.words/.active.words ngoai block.h + abi_freeze.h (0x7AB72E2FBEAF986D)"]:::done
        X6["Axiom G1-G4 (0 hardcode, 0 struct moi): field_transfer + chroma_gate + affine_blur + Luma Matte (G1 o E2) + Scoped Adjustment + Text Shader Parity"]:::done
        X7["Axiom H1-H4 (Q12, -1 struct -> 433): 0 clamp_slot + 0 runtime cstr wrappers + StringSpan length + O(1) eager summaries + 9 consteval manifest LUTs + O(1) paramDir_"]:::done
    end

    subgraph CORE["LOI TEMPLATE CHUYEN BIET & PURE-MATH 0-IF (DANG HOAT DONG)"]
        K1["Tensor / FloatTensor 64B + Block<N,B> + FrameBlock/AffineBox 64B + FieldTransferLaw/ChromaGateLaw 112B + Codec + Mask SIMD128 + Group<T> + Sparse<T> + TT + Horner"]:::keep
        K2["box.h (A1-A5, C3, E2-E3, Conv3: 0-if) + law.h (F2-F5, G1-G4: 0-if) + curve.h (256-LUT SE2: 0-if) + mat4.h (64B SIMD128: 0-if)"]:::keep
        K3["Mo rong bang du lieu: prop::kSchemas (187 frozen) + kAxisFamilies (14) + kBlendLut (E2+G4) + css::kLaws + EffectRegistry (lazy G1-G3) + CtrlReg"]:::keep
    end

    subgraph NEXT["CON LAI CHO DOT REBUILD SAU (KHONG PHA ABI)"]
        N1["Gop 3 kho thuoc tinh (Item + Block + Planes) -> 1 SSOT Planes"]:::todo
        N2["Gop 3 he effect (runtime.cpp + fuse.cpp + graph.cpp)"]:::todo
        N3["Chuyen JS worker doc binary SceneIR de bo han outputJson text buffer"]:::todo
    end

    CLEANED --> CORE --> NEXT
```
