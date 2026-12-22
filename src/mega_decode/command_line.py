"""Fast ``--help`` and complete usage errors for every command line, importable without PyTorch.

Importing PyTorch and the models takes seconds. A script that needs them declares its options
first, checks them, and only then imports the rest:

    def main(rounds: int = 5): ...  # may use anything imported or defined further down

    if __name__ == "__main__":
        check_arguments(main)

    import torch
    ...

    if __name__ == "__main__":
        typer.run(main)
"""

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import typer
from typer._click.exceptions import NoArgsIsHelpError, NoSuchOption, UsageError
from typer.core import TyperCommand, TyperGroup


@contextmanager
def help_on_error(ctx: typer.Context) -> Iterator[None]:
    """Answer a mistyped command line with the command's whole help, then the error."""
    try:
        yield
    except NoArgsIsHelpError:
        raise
    except UsageError as error:
        # A command's own errors keep the short form, unless it raises them under this too.
        if error.ctx not in (None, ctx):
            raise
        message = error.format_message()
        if isinstance(error, NoSuchOption) and ctx.parent is not None:
            name = error.option_name
            if any(name in p.opts + p.secondary_opts for p in ctx.parent.command.params):
                message = f"{name} goes before {ctx.info_name!r}, not after it."
        typer.echo(f"{ctx.get_help()}\n\nError: {message}", err=True)
        raise typer.Exit(2) from None


class ShortHelp:
    """Accept -h as well as --help."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.context_settings = {"help_option_names": ["--help", "-h"], **self.context_settings}


class Group(ShortHelp, TyperGroup):
    def parse_args(self, ctx, args):
        with help_on_error(ctx):
            return super().parse_args(ctx, args)

    def invoke(self, ctx):
        with help_on_error(ctx):  # a missing or unknown command
            return super().invoke(ctx)


class Command(ShortHelp, TyperCommand):
    def parse_args(self, ctx, args):
        with help_on_error(ctx):
            return super().parse_args(ctx, args)


class Valid(Exception):
    """The command line parsed, and its command would run."""


def check_arguments(command: Callable | typer.Typer) -> None:
    """Parse this process's arguments without running ``command``, a function or an app of
    ``Command``s. Exit after printing the help, or on a usage error; otherwise return."""
    if isinstance(command, typer.Typer):
        app = command
    else:
        app = typer.Typer(add_completion=False, rich_markup_mode=None)
        app.command(cls=Command)(command)
    parser = typer.main.get_command(app)

    def stop(**_):
        raise Valid

    for leaf in parser.commands.values() if isinstance(parser, TyperGroup) else [parser]:
        leaf.callback = stop
    try:
        parser(sys.argv[1:])
    except Valid:
        pass
