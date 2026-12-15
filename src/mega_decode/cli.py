"""Generate or chat with Inkling, Qwen4 or Glimmer, serve a streaming endpoint, or launch Pi on one GPU.

At positive temperature, speculation uses rejection sampling against the filtered target
distribution. Filters default to off for Inkling and Glimmer and to the checkpoint settings for Qwen4.
HTTP and Pi ignore per-request sampling fields; set them here at startup.
"""

import json
import os
import shutil
import subprocess
from contextlib import redirect_stderr
from functools import partial
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer

from .inkling.chat import parse_effort
from .runtime import Backend, Model, Precision, Profile, profile

app = typer.Typer(no_args_is_help=True, add_completion=False, rich_markup_mode=None, help=__doc__)
HERE = Path(__file__).parent

MaxLen = Annotated[int | None, typer.Option(help="Cache capacity in tokens.")]
VerifyTokens = Annotated[
    int | None,
    typer.Option(
        help="Speculative width including the anchor: Inkling 2/4/8; Qwen4 2/3/4; Glimmer 2–16."
    ),
]
Thinking = Annotated[
    bool | None, typer.Option(help="Enable Qwen4 thinking (Pi defaults to high; otherwise off).")
]
ShowThinking = Annotated[bool, typer.Option("--show-thinking", help="Display Inkling reasoning.")]


@app.callback()
def configure(
    ctx: typer.Context,
    model: Annotated[Model, typer.Option(help="Model family to run.")] = "inkling",
    checkpoint: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            resolve_path=True,
            help="Local checkpoint directory (no extra Inkling adapter by default).",
        ),
    ] = None,
    precision: Annotated[
        Precision | None,
        typer.Option(
            help="Qwen4 Hub checkpoint: fp8 (default, the official FP8 release) or bf16."
        ),
    ] = None,
    temperature: Annotated[
        float | None,
        typer.Option(
            min=0,
            help="0: greedy. Inkling and Glimmer default to 1.0; Qwen4 samples per checkpoint.",
        ),
    ] = None,
    top_k: Annotated[
        int | None,
        typer.Option(help="Keep tokens at or above the Kth logit before top-p (0: off)."),
    ] = None,
    top_p: Annotated[
        float | None,
        typer.Option(
            help="Keep the highest-probability tokens until their mass reaches P (1: off)."
        ),
    ] = None,
    backend: Annotated[
        Backend | None,
        typer.Option(
            help="Use megakernel for target-only decode; otherwise speculate when available. "
            "On GB10, spark selects Qwen4 PyTorch decode."
        ),
    ] = None,
    draft_vocab: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
            help="Qwen4 megakernel-spec draft IDs as a JSON array (default: full vocabulary).",
        ),
    ] = None,
    loops: Annotated[int | None, typer.Option(help="Inkling target-only core pass count.")] = None,
    parallel_prefill: Annotated[
        bool | None,
        typer.Option(
            help="Use parallel PyTorch prefill for long Inkling speculative prompts (default on); "
            "disable to use verify blocks only."
        ),
    ] = None,
    adapter: Annotated[
        str | None,
        typer.Option(
            help="Inkling LoRA directory or Hub repo; pass '' to disable the default adapter."
        ),
    ] = None,
    reasoning_effort: Annotated[
        str | None,
        typer.Option(
            help="Inkling effort: none, minimal, low, medium, high (default), xhigh, max or 0–0.99. "
            "Glimmer: low, medium, high (default) or xhigh."
        ),
    ] = None,
):
    ctx.obj = partial(
        profile,
        model,
        checkpoint,
        temperature,
        backend,
        draft_vocab,
        precision=precision,
        top_k=top_k,
        top_p=top_p,
        loops=loops,
        parallel_prefill=parallel_prefill,
        adapter=adapter,
        reasoning_effort=reasoning_effort,
    )


@app.command()
def generate(
    ctx: typer.Context,
    prompt: str,
    max_tokens: int = typer.Option(512, min=1),
    max_len: MaxLen = None,
    verify_tokens: VerifyTokens = None,
    thinking: Thinking = None,
    show_thinking: ShowThinking = False,
):
    """Stream one answer and print prefill and decode statistics."""
    selected: Profile = ctx.obj(
        max_len=max_len,
        verify_tokens=verify_tokens,
        thinking=thinking,
        show_thinking=show_thinking,
    )
    selected.generate(prompt, max_tokens)


@app.command()
def chat(
    ctx: typer.Context,
    max_tokens: Annotated[
        int | None,
        typer.Option(min=1, help="Limit each reply (default: until stop or full cache)."),
    ] = None,
    max_len: MaxLen = None,
    verify_tokens: VerifyTokens = None,
    thinking: Thinking = None,
    show_thinking: ShowThinking = False,
):
    """Chat interactively, keeping the conversation between turns. Empty line or Ctrl-D quits."""
    selected: Profile = ctx.obj(
        max_len=max_len,
        verify_tokens=verify_tokens,
        thinking=thinking,
        show_thinking=show_thinking,
    )
    selected.chat(max_tokens)


def endpoint(selected: Profile, port: int) -> HTTPServer:
    return HTTPServer(("127.0.0.1", port), selected.handler())


@app.command()
def serve(
    ctx: typer.Context,
    port: int = typer.Option(8765, min=0, max=65535, help="0 picks a free port."),
    max_len: MaxLen = None,
    verify_tokens: VerifyTokens = None,
    thinking: Thinking = None,
):
    """Serve one conversation on loopback. Requests cannot override the startup sampling options."""
    selected = ctx.obj(max_len=max_len, verify_tokens=verify_tokens, thinking=thinking)
    with endpoint(selected, port) as httpd:
        url = f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions"
        typer.echo(f"Listening on {url}", err=True)
        httpd.serve_forever()


def pi_config(selected: Profile, port: int) -> tuple[dict, str]:
    """The temporary models.json and Pi thinking level for this server's launch settings."""
    providers = json.loads((HERE / "models.json").read_text())["providers"]
    provider = providers[selected.provider]
    context = selected.settings.max_len
    provider["baseUrl"] = f"http://127.0.0.1:{port}/v1"
    model = provider["models"][0]
    model["contextWindow"] = context
    model["maxTokens"] = min(model["maxTokens"], context)
    level = "high" if selected.settings.thinking else "off"
    effort = selected.settings.reasoning_effort
    if effort is not None:
        # Pi only selects named levels. Use its existing map when possible; bind a slot for
        # Inkling's max and numeric efforts so the client sends the exact requested value.
        levels = model["thinkingLevelMap"]
        normalized = parse_effort(effort)
        if normalized == 0:
            level = "off"
        elif normalized in levels:
            level = normalized
        else:
            level = next(
                (k for k, v in levels.items() if v == normalized),
                "xhigh" if normalized == "max" else "high",
            )
        levels[level] = str(normalized)
    return {"providers": {selected.provider: provider}}, level


def pi_command() -> list[str]:
    binary = shutil.which("pi")
    if binary is None:
        raise typer.BadParameter("Install Pi: npm install -g @earendil-works/pi-coding-agent")
    with Path(binary).open("rb") as executable:
        shebang = executable.readline(256)
    if not (shebang.startswith(b"#!") and b"node" in shebang):
        return [binary]
    node = shutil.which(os.environ.get("PI_NODE", "node"))
    if (
        node is None
        or subprocess.run(
            [node, "-e", 'process.exit(Number(process.versions.node.split(".")[0]) < 22 ? 1 : 0)'],
            check=False,
        ).returncode
    ):
        raise typer.BadParameter(f"{binary} requires Node >= 22; set PI_NODE to its executable")
    return [node, binary]


@app.command()
def pi(
    ctx: typer.Context,
    prompt: Annotated[str | None, typer.Argument()] = None,
    no_tools: bool = False,
    max_len: MaxLen = 131072,
    verify_tokens: VerifyTokens = None,
    thinking: Thinking = None,
):
    """Start Pi here, or answer one prompt in print mode, using the startup sampling options."""
    if thinking is None and ctx.parent.params["model"] == "qwen4":
        thinking = True
    selected: Profile = ctx.obj(max_len=max_len, verify_tokens=verify_tokens, thinking=thinking)
    command = pi_command()
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "mega-decode"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Bind our own ephemeral port. Never send the workspace to a pre-existing listener.
    with endpoint(selected, 0) as httpd, TemporaryDirectory() as directory:
        config, level = pi_config(selected, httpd.server_port)
        model = config["providers"][selected.provider]["models"][0]
        (Path(directory) / "models.json").write_text(json.dumps(config))
        args = [
            *command,
            "--session-dir",
            str(state / "sessions"),
            "--offline",
            "--no-extensions",
            "-e",
            str(HERE / "tok_s.ts"),
            "--no-skills",
            "--no-context-files",
            "--no-themes",
            "--no-prompt-templates",
            "--model",
            f"{selected.provider}/{model['id']}",
            "--thinking",
            level,
        ]
        if no_tools:
            args.append("--no-tools")
        if prompt is not None:
            args.extend(["--no-session", "--print", "--", prompt])
        httpd.timeout = 0.25
        with (
            (state / "serve.log").open("a", buffering=1) as log,
            redirect_stderr(log),
            subprocess.Popen(args, env={**os.environ, "PI_CODING_AGENT_DIR": directory}) as client,
        ):
            try:
                while client.poll() is None:
                    httpd.handle_request()
            finally:
                if client.poll() is None:
                    client.terminate()
        raise typer.Exit(client.returncode)
