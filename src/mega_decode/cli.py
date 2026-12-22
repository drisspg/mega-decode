"""Generate or chat with Inkling, Qwen4 or Glimmer, serve a streaming endpoint, or launch Pi on one GPU.

At positive temperature, speculation samples exactly the filtered target distribution. Filters default to off for Inkling and Glimmer and to the checkpoint settings for Qwen4.
HTTP and Pi ignore per-request sampling fields; set them here at startup.
"""

import socket
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
import uvicorn
from typer._click.exceptions import NoArgsIsHelpError, NoSuchOption, UsageError
from typer.core import TyperCommand, TyperGroup

from .options import Backend, KVCache, Model, Precision
from .pi import launch_pi

# Importing PyTorch and the models takes seconds. Commands do it once their options are valid.
if TYPE_CHECKING:
    from .runtime import Profile


@contextmanager
def help_on_error(ctx: typer.Context) -> Iterator[None]:
    """Answer a mistyped command line with the command's whole help, then the error."""
    try:
        yield
    except NoArgsIsHelpError:
        raise
    except UsageError as error:
        # A command's own errors, such as options that conflict, keep the short form.
        if error.ctx not in (None, ctx):
            raise
        message = error.format_message()
        if isinstance(error, NoSuchOption) and ctx.parent is not None:
            name = error.option_name
            if any(name in p.opts + p.secondary_opts for p in ctx.parent.command.params):
                message = f"{name} goes before {ctx.info_name!r}, not after it."
        typer.echo(f"{ctx.get_help()}\n\nError: {message}", err=True)
        raise typer.Exit(2) from None


class Group(TyperGroup):
    def parse_args(self, ctx, args):
        with help_on_error(ctx):
            return super().parse_args(ctx, args)

    def invoke(self, ctx):
        with help_on_error(ctx):  # a missing or unknown command
            return super().invoke(ctx)


class Command(TyperCommand):
    def parse_args(self, ctx, args):
        with help_on_error(ctx):
            return super().parse_args(ctx, args)

    def format_epilog(self, ctx, formatter):
        formatter.write_paragraph()
        formatter.write_text(
            "--model, --precision, --temperature and other model options go before the command: "
            "mega-decode --model glimmer --precision nvfp4 pi. "
            "List them with mega-decode --help."
        )


app = typer.Typer(
    cls=Group, no_args_is_help=True, add_completion=False, rich_markup_mode=None, help=__doc__
)

PagedKV = Annotated[
    bool,
    typer.Option(
        "--paged-kv",
        help="Grow batched CUDA KV caches on demand or page serial histories (experimental).",
    ),
]
BatchSize = Annotated[
    int | None,
    typer.Option(help="Set concurrent decode slots. Pi batches automatically by default."),
]
Sessions = Annotated[
    int | None,
    typer.Option(min=1, help="Use serial decode with up to this many resident conversations."),
]
MaxLen = Annotated[int | None, typer.Option(help="Cache capacity in tokens.")]
VerifyTokens = Annotated[
    int | None,
    typer.Option(
        help="Speculative width including the anchor: Inkling 2/4/8; Qwen4 2/3/4 (also 8 for dflash2); Glimmer 2–16."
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
            help="Hub checkpoint. Qwen4: fp8 (default, the official FP8 release) or bf16. "
            "Glimmer: bf16 (default) or nvfp4 (Meta's Muse Glimmer 1.5 NVFP4 release)."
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
            "Qwen4: dflash2 selects RadixArk; spark selects PyTorch decode on GB10."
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
    kv_cache: Annotated[
        KVCache,
        typer.Option(
            help="KV cache storage: auto (bf16 for now), bf16 or nvfp4, which stores the "
            "full-attention layers of a Glimmer checkpoint trained for it in NVFP4."
        ),
    ] = "auto",
):
    def select(**options) -> "Profile":
        from .runtime import profile

        return profile(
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
            kv_cache=kv_cache,
            **options,
        )

    ctx.obj = select


@app.command(cls=Command)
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


@app.command(cls=Command)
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


@contextmanager
def endpoint(
    selected: "Profile", port: int, sessions: int | None = 1, paged: bool | None = None
) -> Iterator[tuple[socket.socket, uvicorn.Server]]:
    from .megakernel import dynamic, paging, serve

    batch = selected.batch_size is not None
    auto = not batch and sessions is None and selected.settings.backend == "megakernel-spec"
    if paged is None:
        paged = auto
    if batch and sessions not in (None, 1):
        raise typer.BadParameter("--batch-size cannot use multiple --sessions")
    if paged and sessions == 1 and not batch:
        raise typer.BadParameter("--paged-kv needs multiple sessions; use --sessions 2 or more")
    allocate = dynamic.dynamic_kv if batch or auto else paging.paged_kv
    with allocate(selected.device) if paged else nullcontext():
        if batch or auto:
            server, scheduler = selected.batch_server()
        else:
            server = selected.server(selected.load(), selected.settings.sampling)
            scheduler = None
    with (
        closing(scheduler) if scheduler is not None else nullcontext(),
        socket.create_server(("127.0.0.1", port)) as listener,
    ):
        api = serve.make_app(server, sessions if scheduler is None else 1, scheduler=scheduler)
        config = uvicorn.Config(
            api, ws="none", log_config=None, access_log=False, proxy_headers=False
        )
        yield listener, uvicorn.Server(config)


@app.command(cls=Command)
def serve(
    ctx: typer.Context,
    port: int = typer.Option(8765, min=0, max=65535, help="0 picks a free port."),
    max_len: MaxLen = None,
    verify_tokens: VerifyTokens = None,
    thinking: Thinking = None,
    sessions: Sessions = 1,
    paged: PagedKV = False,
    batch_size: BatchSize = None,
):
    """Serve on loopback. Requests cannot override the startup sampling options."""
    selected = ctx.obj(
        max_len=max_len, verify_tokens=verify_tokens, thinking=thinking, batch_size=batch_size
    )
    with endpoint(selected, port, sessions, paged) as (listener, httpd):
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/v1/chat/completions"
        typer.echo(f"Listening on {url}", err=True)
        httpd.run(sockets=[listener])


@app.command(cls=Command)
def pi(
    ctx: typer.Context,
    prompt: Annotated[str | None, typer.Argument()] = None,
    no_tools: bool = False,
    codemode: Annotated[
        bool,
        typer.Option(
            help="Keep Pi's codemode tool enabled (disabled by default for local models)."
        ),
    ] = False,
    max_len: MaxLen = None,
    verify_tokens: VerifyTokens = None,
    thinking: Thinking = None,
    sessions: Sessions = None,
    paged: Annotated[
        bool | None,
        typer.Option(
            "--paged-kv/--no-paged-kv",
            help="Page KV caches (default: on for automatic batching only).",
        ),
    ] = None,
    batch_size: BatchSize = None,
):
    """Start Pi here, or answer one prompt in print mode, using the startup sampling options."""
    params = ctx.parent.params
    if thinking is None and params["model"] == "qwen4":
        thinking = True
    if max_len is None:
        paged_glimmer = (
            params["model"] == "glimmer"
            and params["checkpoint"] is None
            and params["backend"] in (None, "megakernel-spec")
            and batch_size is None
            and sessions is None
            and paged is not False
        )
        max_len = 524288 if paged_glimmer else 131072
    selected: Profile = ctx.obj(
        max_len=max_len,
        verify_tokens=verify_tokens,
        thinking=thinking,
        batch_size=batch_size,
        auto_batch=sessions is None and batch_size is None,
    )
    # Bind our own ephemeral port. Never send the workspace to a pre-existing listener.
    server = endpoint(selected, 0, sessions, paged)
    raise typer.Exit(launch_pi(selected, server, prompt, no_tools=no_tools, codemode=codemode))
