# SYSTEM FLOW 1:1 & SPECIALIZED TEMPLATE MAP (POST PHASE 1–5)

> Snapshot mã nguồn thật sau Pha 1–5: `133 files` | `95,131 LOC` (`-965 LOC` sạch mã chết/trùng lặp) | `145 struct templates` (`-17` template chết).
> Xanh = Đã tối ưu / Đúng thứ tự / 0-if | Vàng = Còn trùng lặp cấu trúc cho đợt đập lớn tiếp theo | Đỏ = Ràng buộc ABI JS hoặc đa nhánh chờ gộp.

---

## 1. BIỂU ĐỒ LUỒNG 1:1 HỆ THỐNG SAU PHA 1–5 (ACTUAL LIVE FLOW)

```mermaid
flowchart TD
    classDef resolved fill:#052e16,stroke:#22c55e,color:#bbf7d0,stroke-width:2px
    classDef remaining fill:#451a03,stroke:#f59e0b,color:#fde68a,stroke-width:1.5px
    classDef abi fill:#450a0a,stroke:#ef4444,color:#fecaca,stroke-width:1.5px
    classDef stage fill:#18181d,stroke:#52525b,color:#f4f4f5,stroke-width:1px

    subgraph COLD["COLD PATH: LOAD PROJECT JSON (1,024 obj: 85.8->51.4ms [-40%] | 4,096 obj: 245.8->181.0ms [-26%])"]
        direction TD
        C0["EngineManager::loadProjectJson -> compileProject (compiler.cpp 13,466 LOC)"]:::stage
        C1["JsonReader(source) -> validate + extractTemporalStyleScopes + buildTemplateIndex"]:::stage
        C2["expandSceneGroups: scanScenePropsSinglePass + resolveBagBoxGeometry (box.h 0-if)"]:::resolved
        C3["emitCompiledItems: tai su dung sortedScratchJson_ + ghi 64B CompiledSpan (gx,gy,gw,gh,flags)"]:::resolved
        C4["ABI CONTRACT: outputJson van giu cho js/engine-kernel + render-worker + wasm-bridge + audit"]:::abi
        C5["DA SUA (Pha 3): configureCompiledAudioTracks -> O(1) bypass khi 0 audio/video; nhay thang CompiledSpan"]:::resolved
        C6["DA SUA (Pha 3): applyTimeline_T -> Doc truc tiep binary (gx,gy,gw,gh) hoac computeTimelineGeometrySpans 0-memcpy"]:::resolved
        C7["CON LAI (Dot sau): Scene::items + Scene::blocks + Scene::planes (3 kho) + bake.h + ScopeArena (pre-bake dynamicGroupMembersBB)"]:::remaining

        C0 --> C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> C7
    end

    subgraph HOT["HOT PATH: FRAME TICK -> WEBGL2 PRESENT (4,096 obj: 5,313 FPS CPU | small: 17.8ns | sparse64: 121.2ns)"]
        direction TD
        H0["Render::render_timeline_frame(nowMs, w, h)"]:::stage
        H1["Position::advance(nowMs) [5-200ns]: CL0 Horizon Gate -> eval_pure_box_varying / eval_mode_slot"]:::resolved
        H2["DA SUA (Pha 2): Tang 0 O(1) Zero-Loop Gate (dynamicGroupMembersBB & activeBB, 0 for loop!) -> presentZobristSkip"]:::resolved
        H3["QuadStream::build_from_position + scopes.evaluate_groups (tai su dung currentFrameBass_ 1x) + hasActiveIsolatedGroup"]:::resolved
        H4["renderEffectsOnly (bo qua khi !hasActiveStageFx && !hasActiveIsolatedGroup)"]:::resolved
        H5["DA SUA (Pha 2): Tang 1 (L2) Zobrist Breaker Skip KEO LEN TRUOC FrameJit / AreaStats / Dirty-256"]:::resolved
        H6["CON LAI (Dot sau): 4 nhanh GPU song song (Pull-Compositor / DirectNoPost / Dirty-256 / Legacy MultiPass)"]:::remaining
        H7["emit_text_flow / emit_curved_text_glyphs (0-if inner loop, 34ns/glyph) -> Batch::flush -> Present"]:::resolved

        H0 --> H1 --> H2
        H2 -- "L0 static hit (0 loop)" --> H7
        H2 -- "miss" --> H3 --> H4 --> H5
        H5 -- "L2 hit (0 JIT / 0 Dirty256)" --> H7
        H5 -- "miss" --> H6 --> H7
    end

    C7 -. "Zero-Copy Contiguous Scene + Regime + Pose + Curves" .-> H0
```

---

## 2. BIỂU ĐỒ TEMPLATE CHUYÊN BIỆT SAU PHA 1–5 (162 -> 145 STRUCT TEMPLATES)

```mermaid
flowchart LR
    classDef done fill:#052e16,stroke:#22c55e,color:#bbf7d0,stroke-width:2px
    classDef keep fill:#0c4a6e,stroke:#38bdf8,color:#e0f2fe,stroke-width:1.5px
    classDef todo fill:#451a03,stroke:#f59e0b,color:#fde68a,stroke-width:1.5px

    subgraph CLEANED["DA DON SACH & HOP NHAT (PHA 1–5: -965 LOC, -17 TEMPLATES)"]
        X1["XOA 6 template chet ds.h (-653 LOC): GroupStage, Pipelines, Runtime, TrackBucket, MonoidSeq, TypeMap"]:::done
        X2["XOA ownFxPipeline/bakedFxPipeline trong TemplateNode (-33 KB RAM chet) + XOA PassPolicy chet"]:::done
        X3["HOP NHAT mau ve 1 SSOT parse_css_color (xoa ban sao o color.h + registry.cpp)"]:::done
        X4["HOP NHAT 2 bang bam mo renderer.cpp -> 1 template rehash_u32_table"]:::done
        X5["XOA 6 ham CSS legacy compiler.cpp + 14 method chet position.h/scene.h/command.h"]:::done
    end

    subgraph CORE["LOI TEMPLATE CHUYEN BIET & PURE-MATH 0-IF (DANG HOAT DONG)"]
        K1["Mask SIMD128 + Group T (Monoid) + Sparse T (0B lazy) + Ring T + TT Cache + Horner + Diff"]:::keep
        K2["box.h (0-if Box/Margin/Auto/TextPad/MaskDot) + curve.h (256-LUT SE2) + mat4.h (64B SIMD128)"]:::keep
        K3["Mo rong bang du lieu: prop::kSchemas + css::kLaws + EffectRegistry (.zip/GLSL) + CtrlReg"]:::keep
    end

    subgraph NEXT["CON LAI CHO DOT REBUILD SAU (KHONG PHA ABI)"]
        N1["Gop 3 kho thuoc tinh (Item + Block + Planes) -> 1 SSOT Planes"]:::todo
        N2["Gop 3 he effect (runtime.cpp 3.5k + fuse.cpp 4.0k + graph.cpp 1.4k)"]:::todo
        N3["Chuyen JS worker doc binary SceneIR de bo han outputJson text buffer"]:::todo
    end

    CLEANED --> CORE --> NEXT
```
