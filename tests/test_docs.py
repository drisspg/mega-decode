"""Markdown links resolve, and links into a pinned repository's files use the pinned revision."""

import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from mega_decode.glimmer import chat as glimmer_chat
from mega_decode.glimmer.serve import MODEL as GLIMMER_MODEL
from mega_decode.inkling import ref as inkling_ref
from mega_decode.qwen4 import ref as qwen4_ref
from mega_decode.qwen4.serve import MODEL as QWEN4_MODEL

ROOT = Path(__file__).parents[1]
GYM = "meta-pytorch/attention-gym"
LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FILE_LINK = re.compile(
    r"https://(?:(?:github\.com|huggingface\.co)/([\w.-]+/[\w.-]+)/(?:tree|blob|resolve|raw)"
    r"|raw\.githubusercontent\.com/([\w.-]+/[\w.-]+))/(\w+)"
)
CODE_BLOCK = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


def markdown_files() -> list[Path]:
    names = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    return [ROOT / name for name in names if name and (ROOT / name).exists()]


def prose(path: Path) -> str:
    """The file without its code blocks."""
    return CODE_BLOCK.sub("", path.read_text())


def anchors(path: Path) -> set[str]:
    """The anchors GitHub gives the file's headings."""
    headings = re.findall(r"^#+ (.+)$", prose(path), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h).strip().lower().replace(" ", "-") for h in headings}


@pytest.mark.parametrize("path", markdown_files(), ids=lambda path: str(path.relative_to(ROOT)))
def test_relative_links_resolve(path):
    broken = []
    for target in LINK.findall(prose(path)):
        if re.match(r"[a-z]+:", target):
            continue
        name, _, anchor = target.partition("#")
        linked = (path.parent / name).resolve() if name else path
        # Only a Markdown anchor names a heading; GitHub resolves line anchors in code.
        if not linked.exists() or (
            anchor and linked.suffix == ".md" and anchor not in anchors(linked)
        ):
            broken.append(target)
    assert not broken


def pins() -> dict[str, str]:
    dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    [attention_gym] = [d for d in dependencies if d.startswith("attn-gym")]
    return {
        GYM: attention_gym.rpartition("@")[2],
        QWEN4_MODEL: qwen4_ref.CHECKPOINT_REVISION,
        qwen4_ref.FP8_MODEL: qwen4_ref.FP8_REVISION,
        **inkling_ref.REVISIONS,
        GLIMMER_MODEL: glimmer_chat.REVISION,
        glimmer_chat.NVFP4_MODEL: glimmer_chat.NVFP4_REVISION,
        glimmer_chat.ASSISTANT: glimmer_chat.ASSISTANT_REVISION,
        glimmer_chat.NVFP4_ASSISTANT: glimmer_chat.NVFP4_ASSISTANT_REVISION,
    }


def test_every_pin_names_a_commit():
    """A branch such as ``main`` moves; a pinned revision does not."""
    assert not {repo: rev for repo, rev in pins().items() if not re.fullmatch("[0-9a-f]{40}", rev)}


def test_docs_link_the_pi_adapter_inkling_serves():
    """Each Pi adapter link in the Markdown docs names the snapshot Inkling downloads."""
    adapter = inkling_ref.PI_ADAPTER
    urls = [
        url
        for path in markdown_files()
        for url in re.findall(r"\[Pi adapter\]\(([^)\s]+)\)", path.read_text())
    ]
    assert urls
    assert set(urls) == {f"https://huggingface.co/{adapter}/tree/{inkling_ref.REVISIONS[adapter]}"}


def stale_links(text: str) -> list[tuple[str, str]]:
    """The links into a pinned repository's files at another revision. A commit link is
    history and may name any commit."""
    pinned = pins()
    links = ((page or raw, revision) for page, raw, revision in FILE_LINK.findall(text))
    return [(repo, revision) for repo, revision in links if pinned.get(repo, revision) != revision]


@pytest.mark.parametrize(
    ("repo", "url"),
    [
        *(
            (
                qwen4_ref.FP8_MODEL,
                f"https://huggingface.co/{qwen4_ref.FP8_MODEL}/{kind}/{{}}/a.json",
            )
            for kind in ("tree", "blob", "resolve", "raw")
        ),
        (GYM, f"https://github.com/{GYM}/blob/{{}}/README.md"),
        (GYM, f"https://raw.githubusercontent.com/{GYM}/{{}}/README.md"),
    ],
    ids=["tree", "blob", "resolve", "raw", "github", "raw-github"],
)
def test_a_link_to_a_pinned_file_names_the_pinned_revision_in_every_url_form(repo, url):
    """A pinned file linked as a page, for download or as raw text must show the code we run."""
    assert stale_links(url.format("main")) == [(repo, "main")]
    assert not stale_links(url.format(pins()[repo]))


def test_file_links_use_the_pinned_revisions():
    stale = [
        (str(path.relative_to(ROOT)), *link)
        for path in markdown_files()
        for link in stale_links(path.read_text())
    ]
    assert not stale
