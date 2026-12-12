"""Local Inkling generation, streaming and Pi on one GPU."""

import json
import os
import shutil
import subprocess
from contextlib import redirect_stderr
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from attn_gym.warpdrive.examples.inkling_megakernel.serve import Server, make_handler
from attn_gym.warpdrive.examples.megakernel.chat import ChatOptions, run_turn

from .runtime import load, options

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
HERE = Path(__file__).parent


@app.callback()
def configure(
    ctx: typer.Context,
    checkpoint: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            resolve_path=True,
            help="Local merged checkpoint, without the Pi adapter.",
        ),
    ] = None,
    temperature: float = typer.Option(1.0, min=0, help="0 selects greedy decoding."),
):
    ctx.obj = checkpoint, options(checkpoint, temperature)


@app.command()
def generate(ctx: typer.Context, prompt: str, max_tokens: int = typer.Option(512, min=1)):
    """Stream one answer and print prefill and decode statistics."""
    checkpoint, settings = ctx.obj
    run_turn(load(checkpoint, settings), prompt, max_tokens, settings.temperature)


def endpoint(checkpoint: Path | None, settings: ChatOptions, port: int) -> HTTPServer:
    session = Server(load(checkpoint, settings), settings.temperature)
    return HTTPServer(("127.0.0.1", port), make_handler(session))


@app.command()
def serve(ctx: typer.Context, port: int = typer.Option(8765, min=1, max=65535)):
    """Serve a single conversation on the loopback interface."""
    with endpoint(*ctx.obj, port) as httpd:
        typer.echo(f"Listening on http://127.0.0.1:{port}/v1/chat/completions", err=True)
        httpd.serve_forever()


def pi_config(port: int, context: int) -> dict:
    config = json.loads((HERE / "models.json").read_text())
    provider = config["providers"]["inkling"]
    provider["baseUrl"] = f"http://127.0.0.1:{port}/v1"
    model = provider["models"][0]
    model["contextWindow"] = context
    model["maxTokens"] = min(model["maxTokens"], context)
    return config


@app.command()
def pi(
    ctx: typer.Context,
    prompt: Annotated[str | None, typer.Argument()] = None,
    no_tools: bool = False,
):
    """Start Pi here, or answer a single prompt in print mode."""
    binary = shutil.which("pi")
    if binary is None:
        raise typer.BadParameter("Install Pi: npm install -g @earendil-works/pi-coding-agent")
    checkpoint, settings = ctx.obj
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "mega-decode"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Bind our own ephemeral port. Never send the workspace to a pre-existing listener.
    with endpoint(checkpoint, settings, 0) as httpd, TemporaryDirectory() as directory:
        config = pi_config(httpd.server_port, settings.max_len)
        (Path(directory) / "models.json").write_text(json.dumps(config))
        args = [
            binary,
            "--agent-dir",
            directory,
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
            "inkling/inkling-2-mini",
            "--thinking",
            "high",
        ]
        if no_tools:
            args.append("--no-tools")
        if prompt is not None:
            args.extend(["--no-session", "--print", "--", prompt])
        httpd.timeout = 0.25
        with (
            (state / "serve.log").open("a", buffering=1) as log,
            redirect_stderr(log),
            subprocess.Popen(args) as client,
        ):
            try:
                while client.poll() is None:
                    httpd.handle_request()
            finally:
                if client.poll() is None:
                    client.terminate()
        raise typer.Exit(client.returncode)
