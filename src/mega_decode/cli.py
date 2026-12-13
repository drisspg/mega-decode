"""Generate with Inkling or Qwen4, serve a streaming endpoint, or launch Pi on one GPU."""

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

from .runtime import Backend, Inkling, Model, Qwen4, profile

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
HERE = Path(__file__).parent

MaxLen = Annotated[int | None, typer.Option(help="Qwen4 cache capacity in tokens.")]
VerifyTokens = Annotated[int | None, typer.Option(help="Qwen4 verify width (anchor + drafts).")]
Thinking = Annotated[bool | None, typer.Option(help="Enable Qwen4 thinking (default off).")]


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
            help="Local checkpoint directory (merged weights without a Pi adapter for Inkling).",
        ),
    ] = None,
    temperature: Annotated[
        float | None, typer.Option(min=0, help="Inkling defaults to 1.0; Qwen4 to 0 (greedy).")
    ] = None,
    backend: Annotated[
        Backend | None, typer.Option(help="Qwen4 decode backend (default: megakernel-spec).")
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
):
    ctx.obj = partial(profile, model, checkpoint, temperature, backend, draft_vocab)


@app.command()
def generate(
    ctx: typer.Context,
    prompt: str,
    max_tokens: int = typer.Option(512, min=1),
    max_len: MaxLen = None,
    verify_tokens: VerifyTokens = None,
    thinking: Thinking = None,
):
    """Stream one answer and print prefill and decode statistics."""
    selected: Inkling | Qwen4 = ctx.obj(
        max_len=max_len, verify_tokens=verify_tokens, thinking=thinking
    )
    selected.generate(prompt, max_tokens)


def endpoint(selected: Inkling | Qwen4, port: int) -> HTTPServer:
    return HTTPServer(("127.0.0.1", port), selected.handler())


@app.command()
def serve(
    ctx: typer.Context,
    port: int = typer.Option(8765, min=1, max=65535),
    max_len: MaxLen = None,
    verify_tokens: VerifyTokens = None,
    thinking: Thinking = None,
):
    """Serve a single conversation on the loopback interface."""
    selected = ctx.obj(max_len=max_len, verify_tokens=verify_tokens, thinking=thinking)
    with endpoint(selected, port) as httpd:
        typer.echo(f"Listening on http://127.0.0.1:{port}/v1/chat/completions", err=True)
        httpd.serve_forever()


def pi_config(selected: Inkling | Qwen4, port: int) -> dict:
    providers = json.loads((HERE / "models.json").read_text())["providers"]
    provider = providers[selected.provider]
    context = selected.settings.max_len
    provider["baseUrl"] = f"http://127.0.0.1:{port}/v1"
    model = provider["models"][0]
    model["contextWindow"] = context
    model["maxTokens"] = min(model["maxTokens"], context)
    return {"providers": {selected.provider: provider}}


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
):
    """Start Pi here, or answer a single prompt in print mode."""
    selected: Inkling | Qwen4 = ctx.obj()
    command = pi_command()
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "mega-decode"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Bind our own ephemeral port. Never send the workspace to a pre-existing listener.
    with endpoint(selected, 0) as httpd, TemporaryDirectory() as directory:
        config = pi_config(selected, httpd.server_port)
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
            selected.pi_thinking,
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
