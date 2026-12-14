# SYSTEM FLOW 1:1 & SPECIALIZED TEMPLATE MAP (POST PURE DATAFLOW + AXIOM A5 + ZERO-ALLOC)

> Snapshot mã nguồn thật sau Đại Số Dòng Chảy Vô Danh (Pha 1–6), Tiên Đề Không Gian CSS A5, và Cấm Cấp Phát Heap Luồng Nóng (Luật Q8–Q9):
> `132 files` | `96,733 LOC` | `448 engine structs` (**-67 struct** so với mốc `515` tại commit `1980817`) | `121 struct templates` | **0 vi phạm** trên 14/14 hạt nhân toán học & 9/9 Luật kiến trúc (Q1–Q9).
> Xanh = Đã chuẩn hóa / 0-if / 0-alloc / Đạt kiểm chứng | Vàng = Định hướng gộp tầng dài hạn | Đỏ = Ràng buộc ABI JS.

---

## 1. BIỂU ĐỒ LUỒNG 1:1 HỆ THỐNG HIỆN TẠI (ACTUAL LIVE FLOW)

```mermaid
flowchart TD
    classDef resolved fill:#052e16,stroke:#22c55e,color:#bbf7d0,stroke-width:2px
    classDef remaining fill:#451a03,stroke:#f59e0b,color:#fde68a,stroke-width:1.5px
    classDef abi fill:#450a0a,stroke:#ef4444,color:#fecaca,stroke-width:1.5px
    classDef stage fill:#18181d,stroke:#52525b,color:#f4f4f5,stroke-width:1px

    subgraph COLD["COLD PATH: LOAD PROJECT JSON (1,024 obj: 50.1ms | 4,096 obj: 157.1ms | 0 per-item/per-span alloc)"]
        direction TD
        C0["EngineManager::loadProjectJson -> compileProject (tai su dung compileScratch_ + trMetas/kf*Scratch_)"]:::resolved
        C1["JsonReader -> prop::resolve_key (Factored Root x Axis, 187 props) + sequence/transition desugar (Axiom E1/E3)"]:::resolved
        C2["expandSceneGroups: solveUnifiedBox2D -> box::solve_axis_box / solve_relative_axis (Axiom A1-A5, 0-if)"]:::resolved
        C3["emitCompiledItems: 64B CompiledSpan (gx,gy,gw,gh,flags,edgeBits[48..55],anchorX/Y) — 0B phinh them"]:::resolved
        C4["ABI CONTRACT: outputJson + CompiledSpan giu nguyen cho js/engine-kernel + render-worker + audit"]:::abi
        C5["applyTimeline_T + compileItemTracks: parent div CB (cbX,cbY,cbW,cbH), right/bottom anchor + HarfBuzz lock"]:::resolved
        C6["bake.h (bake_z_buckets / bake_z_shadows / bake_temporal_regimes): Stockfish *cur++ = ... tren Regime scratch (0 alloc)"]:::resolved
        C7["CON LAI (Dot sau): Gop 3 kho thuoc tinh (Item + Block + Planes) -> 1 SSOT Planes"]:::remaining

        C0 --> C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> C7
    end

    subgraph HOT["HOT PATH: FRAME TICK -> WEBGL2 PRESENT (4,096 obj: 5,546 FPS CPU | dense64: 199.3ns | 0 hot heap alloc)"]
        direction TD
        H0["Render::render_timeline_frame(nowMs, w, h) + fxmath.cpp 32KB stack LUT *fOut++ (0 alloc)"]:::resolved
        H1["Position::advance(nowMs): CL0 Horizon Gate -> eval_pure_box_varying / eval_mode_slot + HarfBuzz anchor re-lock"]:::resolved
        H2["Tang 0 O(1) Zero-Loop Gate (dynamicGroupMembersBB & activeBB, 0 for loop) -> presentZobristSkip"]:::resolved
        H3["QuadStream (Tensor<V4,U32,U8> 64B) + scopes.evaluate_groups + Porter-Duff Boolean (Axiom E2, SIMD128)"]:::resolved
        H4["renderEffectsOnly + GraphGpu::specScratch / FusionExecutor::lookPlan_ (tai su dung, 0 per-call alloc)"]:::resolved
        H5["Tang 1 (L2) Zobrist Breaker Skip truoc FrameJit / AreaStats / Dirty-256"]:::resolved
        H6["CON LAI (Dot sau): Hop nhat 4 nhanh GPU song song (Pull / DirectNoPost / Dirty-256 / MultiPass)"]:::remaining
        H7["emit_text_flow / emit_curved_text_glyphs (0-if inner loop, 33.6ns/glyph) -> Batch::flush -> Present"]:::resolved

        H0 --> H1 --> H2
        H2 -- "L0 static hit (0 loop)" --> H7
        H2 -- "miss" --> H3 --> H4 --> H5
        H5 -- "L2 hit (0 JIT / 0 Dirty256)" --> H7
        H5 -- "miss" --> H6 --> H7
    end

    C6 -. "Zero-Copy Contiguous Scene + Regime + Pose + Curves" .-> H0
```

---

## 2. BIỂU ĐỒ TEMPLATE CHUYÊN BIỆT & ĐẠI SỐ DÒNG CHẢY VÔ DANH (515 -> 448 STRUCTS)

```mermaid
flowchart LR
    classDef done fill:#052e16,stroke:#22c55e,color:#bbf7d0,stroke-width:2px
    classDef keep fill:#0c4a6e,stroke:#38bdf8,color:#e0f2fe,stroke-width:1.5px
    classDef todo fill:#451a03,stroke:#f59e0b,color:#fde68a,stroke-width:1.5px

    subgraph CLEANED["DA SAP NHAP VE DONG CHAY VO DANH (PHA 1-6: -67 STRUCTS, LAW Q8-Q9)"]
        X1["Pha 1-2: box.h (0 struct) + color.h (0 struct) + tensor.h (Tensor/FloatTensor 64B) + QuadStream/Unit/Flow"]:::done
        X2["Pha 3-4: Xoa DirtyMutation/MathOp; gom FxTrackBlock, SweepEv, GL Locs, HornerCache, SuperFlux, GroupAnimTrack"]:::done
        X3["Pha 5-6: Gom 14 struct compiler/duration (ParsedItemTrack, CompiledSpan...) + runtime/registry/renderer/bake"]:::done
        X4["Law Q9 (*out++ pattern): 0 alloc o fxmath.cpp, bake.h, graph.cpp, fuse.h/.cpp, compiler.cpp, engine-kernel.js"]:::done
        X5["Axiom A5: box::solve_axis_box + solve_relative_axis (0-if, 18.3ns/op) + edgeBits 64B + HarfBuzz right/bottom lock"]:::done
    end

    subgraph CORE["LOI TEMPLATE CHUYEN BIET & PURE-MATH 0-IF (DANG HOAT DONG)"]
        K1["Tensor / FloatTensor 64B + Block<N,B> + Codec + Mask SIMD128 + Group<T> + Sparse<T> + TT + Horner"]:::keep
        K2["box.h (A1-A5, C3, E2-E3: 0-if) + curve.h (256-LUT SE2: 0-if) + mat4.h (64B SIMD128: 0-if)"]:::keep
        K3["Mo rong bang du lieu: prop::kSchemas (187) + kAxisFamilies (14) + css::kLaws + EffectRegistry + CtrlReg"]:::keep
    end

    subgraph NEXT["CON LAI CHO DOT REBUILD SAU (KHONG PHA ABI)"]
        N1["Gop 3 kho thuoc tinh (Item + Block + Planes) -> 1 SSOT Planes"]:::todo
        N2["Gop 3 he effect (runtime.cpp + fuse.cpp + graph.cpp)"]:::todo
        N3["Chuyen JS worker doc binary SceneIR de bo han outputJson text buffer"]:::todo
    end

    CLEANED --> CORE --> NEXT
```
