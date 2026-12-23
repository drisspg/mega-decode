"""Stage a private Pi configuration and run the client alongside its local server."""

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from contextlib import AbstractContextManager, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import typer
import uvicorn

if TYPE_CHECKING:
    from .runtime import Profile

HERE = Path(__file__).parent


def pi_config(selected: "Profile", port: int) -> tuple[dict, str]:
    """The temporary models.json and Pi thinking level for this server's launch settings."""
    providers = json.loads((HERE / "models.json").read_text())["providers"]
    provider = providers[selected.provider]
    context = selected.settings.max_len
    provider["baseUrl"] = f"http://127.0.0.1:{port}/v1"
    model = provider["models"][0]
    model["contextWindow"] = context
    model["maxTokens"] = min(model["maxTokens"], context)
    if selected.images:
        model["input"] = ["text", "image"]
    level = "high" if selected.settings.thinking else "off"
    effort = selected.settings.reasoning_effort
    if effort is not None:
        from .inkling.chat import parse_effort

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


def pi_agent_source() -> Path:
    raw = os.environ.get("PI_CODING_AGENT_DIR") or str(Path.home() / ".pi" / "agent")
    # Make relative paths absolute without dereferencing symlinks: Pi resolves ../ paths lexically.
    return Path(os.path.abspath(os.path.expanduser(raw)))


PI_COMPACTION_DEFAULTS = (("reserveTokens", 16384), ("keepRecentTokens", 20000))


def clamp_compaction_thresholds(entry: dict, limit: int, *, fill_defaults: bool = False) -> None:
    """Clamp Pi compaction token thresholds to at most ``limit``."""
    for key, default in PI_COMPACTION_DEFAULTS:
        value = entry.get(key, default if fill_defaults else None)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > limit:
            entry[key] = limit


def disable_codemode(settings: dict) -> None:
    """Remove codemode without turning a tool allowlist into modifiers of Pi's defaults."""
    settings.pop("codemode", None)
    tools = settings.get("defaultTools")
    if not isinstance(tools, list) or not tools:
        return
    remaining = [tool for tool in tools if tool not in ("codemode", "+codemode")]
    if "codemode" in tools and all(
        isinstance(tool, str) and tool.startswith(("+", "-")) for tool in remaining
    ):
        settings["defaultTools"] = []
    elif remaining:
        settings["defaultTools"] = remaining
    else:
        # Only +codemode was requested. Omitting defaultTools restores Pi's built-in defaults.
        settings.pop("defaultTools")


def adapt_pi_settings(path: Path, context: int, *, codemode: bool) -> None:
    """Adapt Pi settings to this local server's context window and toolset."""
    limit = max(1, context // 4)
    needs_defaults = any(default > limit for _, default in PI_COMPACTION_DEFAULTS)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
    elif needs_defaults:
        data = {}
    else:
        return
    # Drop global model allowlists so startup does not warn about providers outside models.json.
    data.pop("enabledModels", None)
    compaction = data.get("compaction")
    if not isinstance(compaction, dict) and needs_defaults:
        compaction = {}
        data["compaction"] = compaction
    if isinstance(compaction, dict):
        # Clamp frontier-sized and built-in compaction thresholds below this server's cache so Pi
        # cannot trigger auto-compaction on every turn.
        clamp_compaction_thresholds(compaction, limit, fill_defaults=True)
        overrides = compaction.get("modelOverrides")
        if isinstance(overrides, dict):
            for override in overrides.values():
                if isinstance(override, dict):
                    clamp_compaction_thresholds(override, limit)
    if not codemode:
        disable_codemode(data)
    path.write_text(json.dumps(data))
    os.chmod(path, 0o600)


def pi_overlay_parent(source: Path) -> Path | None:
    """Stage next to ``source`` when it exists so parent-relative resource paths resolve identically."""
    if not source.is_dir():
        return None
    if not os.access(source.parent, os.W_OK | os.X_OK):
        raise typer.BadParameter(
            f"Cannot stage Pi config next to {source}: {source.parent} is not writable"
        )
    return source.parent


def stage_pi_agent_dir(
    source: Path, directory: Path, config: dict, *, context: int, codemode: bool = False
) -> None:
    """Overlay the ephemeral models.json onto the user's Pi agent directory.

    Regular files (such as settings.json and auth.json) are copied with private writable mode so
    Pi writes and locks stay isolated inside the temporary directory; subdirectories are symlinked.
    """
    if source.is_dir():
        for entry in source.iterdir():
            if entry.name == "models.json" or entry.name.endswith(".lock"):
                continue
            target = directory / entry.name
            if entry.is_dir():
                target.symlink_to(entry)
            elif entry.is_file():
                shutil.copyfile(entry, target)
                os.chmod(target, 0o600)
    adapt_pi_settings(directory / "settings.json", context, codemode=codemode)
    (directory / "models.json").write_text(json.dumps(config))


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


TURN_LOG = re.compile(r"(\d+) tokens in ([0-9.]+) s")


def print_session_decode_summary(log_path: Path, start_offset: int) -> None:
    """Print this session's server-side prefill/decode lines and overall tok/s after Pi exits."""
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(start_offset)
            lines = [line.strip() for line in f if line.strip()]
    except OSError:
        return
    if not lines:
        return
    tokens, seconds, turns = 0, 0.0, 0
    for line in lines:
        print(line, file=sys.stderr)
        if match := TURN_LOG.search(line):
            turns += 1
            tokens += int(match[1])
            seconds += float(match[2])
    if turns and seconds > 0:
        print(
            f"session: {turns} turn{'s' * (turns != 1)}, {tokens} tokens in {seconds:.2f} s "
            f"({tokens / seconds:.0f} tok/s)",
            file=sys.stderr,
        )


async def serve_pi(
    listener: socket.socket, httpd: uvicorn.Server, client: subprocess.Popen
) -> None:
    """Serve until Pi exits, or return early if the server shuts down first."""
    serving = asyncio.create_task(httpd.serve(sockets=[listener]))
    try:
        while client.poll() is None and not serving.done():
            await asyncio.wait([serving], timeout=0.25)
    finally:
        httpd.should_exit = True
        await serving


def launch_pi(
    selected: "Profile",
    endpoint: AbstractContextManager[tuple[socket.socket, uvicorn.Server]],
    prompt: list[str] | None,
    *,
    no_tools: bool,
    codemode: bool,
) -> int:
    """Check Pi and the overlay location before entering the endpoint, which loads the model."""
    command = pi_command()
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "mega-decode"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    source = pi_agent_source()
    parent = pi_overlay_parent(source)
    with (
        endpoint as (listener, httpd),
        TemporaryDirectory(prefix=".mega-decode-pi-", dir=parent) as directory,
    ):
        config, level = pi_config(selected, listener.getsockname()[1])
        model = config["providers"][selected.provider]["models"][0]
        stage_pi_agent_dir(
            source, Path(directory), config, context=selected.settings.max_len, codemode=codemode
        )
        args = [
            *command,
            "--session-dir",
            str(state / "sessions"),
            "--offline",
            "-e",
            str(HERE / "tok_s.ts"),
            "--model",
            f"{selected.provider}/{model['id']}",
            "--thinking",
            level,
        ]
        if no_tools:
            args.append("--no-tools")
        if prompt:
            args.extend(["--no-session", "--print", "--", *prompt])
        log_path = state / "serve.log"
        with (
            log_path.open("a", buffering=1) as log,
            redirect_stderr(log),
            subprocess.Popen(args, env={**os.environ, "PI_CODING_AGENT_DIR": directory}) as client,
        ):
            start_offset = log.tell()
            try:
                asyncio.run(serve_pi(listener, httpd, client))
            except KeyboardInterrupt:
                pass
            finally:
                if client.poll() is None:
                    client.terminate()
        if not prompt:
            print_session_decode_summary(log_path, start_offset)
        return client.returncode
