// Hotel Room — Compile-time DOM scripting (lowers to C++ vm::VM; 0 JS runtime in 60 FPS hot path)
document.querySelectorAll('text.lyric').forEach((el) => {
  el.onAdd({
    flowBefore: 1,
    logic: 'opacity = clamp(tMs / 500, 0, 1); flow = 1;'
  });
});
