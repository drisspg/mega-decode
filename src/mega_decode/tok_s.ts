// First-token latency and decode speed in pi's footer, as pi observes them: while waiting
// for the reply's first chunk, show elapsed wait time; once chunks arrive, count output
// tokens after the first chunk over the time since it (first-chunk wait excluded).
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
  let turnStart = 0; // when the model turn started
  let first = 0; // when the reply's first chunk arrived
  let base = 0; // its token count
  let shown = 0;
  let timer: ReturnType<typeof setInterval> | null = null;

  function stopTimer() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  }

  function showWaiting(ctx: { ui: any }) {
    const seconds = (Date.now() - turnStart) / 1000;
    ctx.ui.setStatus("tok/s", ctx.ui.theme.fg("dim", `waiting for first token… ${seconds.toFixed(1)}s`));
  }

  function show(ctx: { ui: any }, tokens: number, done: boolean) {
    const seconds = (Date.now() - first) / 1000;
    const ttft =
      turnStart && first > turnStart ? ` · ttft ${((first - turnStart) / 1000).toFixed(1)}s` : "";
    if (tokens > base && seconds > 0) {
      const rate = `${Math.round((tokens - base) / seconds)} tok/s`;
      const text = done ? `${rate} (${tokens} tokens${ttft})` : rate;
      ctx.ui.setStatus("tok/s", ctx.ui.theme.fg(done ? "accent" : "dim", text));
      return;
    }
    if (done) {
      const text = tokens > 0 ? `${tokens} tokens${ttft}` : undefined;
      ctx.ui.setStatus("tok/s", text ? ctx.ui.theme.fg("accent", text) : undefined);
    }
  }

  pi.on("turn_start", async (_event, ctx) => {
    stopTimer();
    turnStart = Date.now();
    first = 0;
    if (ctx.hasUI === false) return;
    showWaiting(ctx);
    timer = setInterval(() => showWaiting(ctx), 250);
    timer.unref?.();
  });

  pi.on("message_update", async (event, ctx) => {
    const tokens = event.assistantMessageEvent.partial?.usage?.output ?? 0;
    const now = Date.now();
    if (!first) {
      stopTimer();
      first = now;
      base = tokens;
      shown = now;
      if (ctx.hasUI !== false) ctx.ui.setStatus("tok/s", undefined);
    } else if (now - shown > 250) {
      shown = now;
      show(ctx, tokens, false);
    }
  });

  pi.on("message_end", async (event, ctx) => {
    if (event.message.role !== "assistant") return;
    stopTimer();
    if (first) {
      show(ctx, event.message.usage?.output ?? 0, true);
    } else if (ctx.hasUI !== false) {
      ctx.ui.setStatus("tok/s", undefined);
    }
  });

  pi.on("agent_end", async (_event, ctx) => {
    stopTimer();
    if (!first && ctx.hasUI !== false) ctx.ui.setStatus("tok/s", undefined);
  });

  pi.on("session_shutdown", async () => {
    stopTimer();
  });
}
