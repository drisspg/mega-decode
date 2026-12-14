"""Offline native-object compatibility cases from Attention Gym 0cac2080.

Only the patcher reads these byte buffers; the tests never load or launch them.
"""

import io
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from elftools.elf.elffile import ELFFile

from mega_decode.megakernel import code_prefetch
from mega_decode.megakernel._prefetch_cubin import _SINK_SYM, _TAB_PREFIX, patch_object_cubins

from .test_megakernel_code_prefetch import _check_prefetch_images, _embedded_cubin


def _assemble_cubin(
    tmp_path: Path, scratch: str | None, arch: str = "sm_100a", kernel: str = "k"
) -> bytes:
    """Assemble a standalone probe on the CPU; no CUDA driver or launch required."""
    if not (ptxas := shutil.which("ptxas")):
        pytest.skip("ptxas required for the cubin fixture")
    if arch not in subprocess.check_output([ptxas, "--help"], text=True):
        pytest.skip(f"ptxas with {arch} support required")
    ptx = tmp_path / "probe.ptx"
    version = "7.0" if arch == "sm_80" else "8.7"
    globals_ = ""
    if scratch is not None:
        globals_ = (
            f".visible .global .align 8 .u64 {_SINK_SYM};\n"
            f".visible .global .align 8 .u64 {_TAB_PREFIX}{kernel}[3] = {{{_SINK_SYM}, 0, {scratch}}};\n"
        )
    ptx.write_text(
        f".version {version}\n.target {arch}\n.address_size 64\n{globals_}"
        f".visible .entry {kernel}() {{ ret; }}\n"
    )
    obj = tmp_path / "probe.cubin"
    subprocess.run([ptxas, f"-arch={arch}", ptx, "-o", obj], check=True)
    data = obj.read_bytes()
    if (
        arch == "sm_100a"
        and scratch is not None
        and _embedded_cubin(data).get_section_by_name(".nv.merc.nv.global.init") is None
    ):
        pytest.skip("this ptxas does not emit the alternate merc image")
    return data


@pytest.mark.parametrize("scratch", [None, _SINK_SYM], ids=["no-table", "different-table"])
def test_compile_rejects_an_export_missing_the_traced_table(tmp_path, monkeypatch, scratch):
    # Model a compiler exporting a different, structurally valid object from the one traced.
    other = _assemble_cubin(tmp_path, scratch, kernel="other")

    def export_to_c(object_file_path, function_name):
        Path(object_file_path).write_bytes(other)

    def compile_tvm_ffi(trace):
        trace()
        return SimpleNamespace(export_to_c=export_to_c)

    def trace():
        code_prefetch._TRACED_TABLES.get().add(_TAB_PREFIX + "expected")

    monkeypatch.setattr(code_prefetch, "compile_tvm_ffi", compile_tvm_ffi)
    with pytest.raises(ValueError, match="missing traced prefetch table"):
        code_prefetch.compile_with_prefetch(trace)


def test_implicit_addend_image_requires_an_inactive_end(tmp_path):
    data = _assemble_cubin(tmp_path, scratch=_SINK_SYM, arch="sm_80")
    rel = _embedded_cubin(data).get_section_by_name(".rel.nv.global.init")
    if rel is None:
        pytest.skip("this ptxas does not use implicit addends for SM80")
    assert patch_object_cubins(data) == data
    [i] = [i for i, entry in enumerate(rel.iter_relocations()) if entry["r_offset"] == 16]
    active = bytearray(data)
    struct.pack_into("<Q", active, rel["sh_offset"] + i * rel["sh_entsize"], 8)
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(active))


def test_cubin_patch_keeps_shared_initializer_safe_in_both_images(tmp_path):
    data = _assemble_cubin(tmp_path, scratch=_SINK_SYM)
    before = _embedded_cubin(data)
    assert (
        before.get_section_by_name(".nv.global.init")["sh_offset"]
        == before.get_section_by_name(".nv.merc.nv.global.init")["sh_offset"]
    )
    _check_prefetch_images(_embedded_cubin(patch_object_cubins(data)))


@pytest.mark.parametrize(
    "layout", ["partial-instruction", "nonallocated-text", "unaligned-text", "unaligned-table"]
)
def test_prefetch_requires_aligned_allocated_text_and_table(tmp_path, layout):
    data = bytearray(_assemble_cubin(tmp_path, scratch=_SINK_SYM))
    cubin = _embedded_cubin(data)
    section = ".nv.global.init" if layout == "unaligned-table" else ".text.k"
    header = cubin["e_shoff"] + cubin.get_section_index(section) * cubin["e_shentsize"]
    if layout == "partial-instruction":
        # A last cache line with one byte cannot supply the reader's u32.
        symtab = cubin.get_section_by_name(".symtab")
        kidx = next(i for i, sym in enumerate(symtab.iter_symbols()) if sym.name == "k")
        struct.pack_into("<Q", data, symtab["sh_offset"] + kidx * symtab["sh_entsize"] + 16, 129)
        struct.pack_into("<Q", data, header + 32, 129)
    elif layout == "nonallocated-text":
        struct.pack_into("<Q", data, header + 8, 4)  # SHF_EXECINSTR without SHF_ALLOC
    else:
        struct.pack_into("<Q", data, header + 48, 4)
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


def test_end_relocation_without_matching_base_is_rejected(tmp_path):
    original = _assemble_cubin(tmp_path, scratch=_SINK_SYM)
    partial = bytearray(patch_object_cubins(original))
    rela = _embedded_cubin(original).get_section_by_name(".rela.nv.global.init")
    # Restore *only* the original sink relocation at word 0. The orphaned end at
    # word 1 would still resolve to kernel+size if the patcher only cleared a literal.
    [i] = [i for i, r in enumerate(rela.iter_relocations()) if r["r_offset"] == 0]
    pos = rela["sh_offset"] + i * 24
    partial[pos : pos + 24] = original[pos : pos + 24]
    with pytest.raises(ValueError, match="unrecognized prefetch relocations"):
        patch_object_cubins(bytes(partial))


@pytest.mark.parametrize("shared", [False, True], ids=["unknown-format", "shared-section"])
def test_uncertain_ownership_of_active_end_relocation_rejects_cubin(tmp_path, shared):
    data = bytearray(patch_object_cubins(_assemble_cubin(tmp_path, scratch=_SINK_SYM)))
    cubin = _embedded_cubin(data)
    idx = cubin.get_section_index(".rela.nv.global.init")
    header = cubin["e_shoff"] + idx * cubin["e_shentsize"]
    if shared:
        # Alias the alternate relocation section to the active native entries.
        alt = cubin.get_section_index(".nv.merc.rela.nv.global.init")
        struct.pack_into(
            "<Q",
            data,
            cubin["e_shoff"] + alt * cubin["e_shentsize"] + 24,
            cubin.get_section(idx)["sh_offset"],
        )
    else:
        struct.pack_into("<Q", data, header + 56, 32)  # unknown relocation entry size
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


@pytest.mark.parametrize("prefix", ["", ".nv.merc"], ids=["native", "mercury"])
def test_initializer_rejects_separate_unknown_writer(tmp_path, prefix):
    data = bytearray(_assemble_cubin(tmp_path, scratch=_SINK_SYM))
    cubin = _embedded_cubin(data)
    # CUDA info only describes its SHF_INFO_LINK target. The same link from an
    # unknown processor-specific section is not proof that it leaves the table alone.
    info_idx = cubin.get_section_index(prefix + ".nv.info.k")
    header = cubin["e_shoff"] + info_idx * cubin["e_shentsize"]
    assert cubin.get_section(info_idx)["sh_flags"] & 0x40
    struct.pack_into("<I", data, header + 44, cubin.get_section_index(prefix + ".nv.global.init"))
    _check_prefetch_images(_embedded_cubin(patch_object_cubins(bytes(data))))
    struct.pack_into("<I", data, header + 4, 0x7000FFFF)
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


def _assemble_host(tmp_path: Path, *images: tuple[str, bytes]) -> bytes:
    """Host object with two data relocations immediately outside its fatbinary."""
    cc, fatbinary = shutil.which("cc"), shutil.which("fatbinary")
    if not cc or not fatbinary:
        pytest.skip("C assembler and CUDA fatbinary required")
    args = [fatbinary, "--64", "--create=probe.fatbin"]
    for sm, image in images:
        obj = tmp_path / f"probe_{sm}.cubin"
        obj.write_bytes(image)
        args.append(f"--image3=kind=elf,sm={sm},file={obj.name}")
    subprocess.run(args, cwd=tmp_path, check=True)
    asm = (
        ".section .rodata\n.quad external\n.type kernels_binary,%object\nkernels_binary:\n"
        '.incbin "probe.fatbin"\n.size kernels_binary, .-kernels_binary\n.quad external\n'
    )
    subprocess.run(
        [cc, "-x", "assembler", "-c", "-o", "probe.o", "-"],
        input=asm,
        text=True,
        cwd=tmp_path,
        check=True,
    )
    return (tmp_path / "probe.o").read_bytes()


@pytest.mark.parametrize("sibling", ["k", "other"])
def test_only_images_containing_the_traced_kernel_require_its_table(tmp_path, sibling):
    obj = _assemble_host(
        tmp_path,
        ("100a", _assemble_cubin(tmp_path, _SINK_SYM)),
        ("90a", _assemble_cubin(tmp_path, None, "sm_90a", sibling)),
    )
    expected = {_TAB_PREFIX + "k"}
    if sibling == "k":
        with pytest.raises(ValueError, match="missing traced prefetch table"):
            patch_object_cubins(obj, expected_tables=expected)
    else:
        assert patch_object_cubins(obj, expected_tables=expected) != obj


def test_host_relocations_must_be_disjoint_from_fatbinary(tmp_path):
    data = bytearray(_assemble_host(tmp_path, ("100a", _assemble_cubin(tmp_path, _SINK_SYM))))
    _check_prefetch_images(_embedded_cubin(patch_object_cubins(bytes(data))))
    host = ELFFile(io.BytesIO(data))
    rel = host.get_section_by_name(".rela.rodata")
    first = next(i for i, r in enumerate(rel.iter_relocations()) if r["r_offset"] == 0)
    # Move the 8-byte relocation by four bytes so it now straddles the image boundary.
    struct.pack_into("<Q", data, rel["sh_offset"] + first * rel["sh_entsize"], 4)
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


def test_embedded_cubin_may_not_use_host_bytes_as_text(tmp_path):
    data = bytearray(_assemble_host(tmp_path, ("100a", _assemble_cubin(tmp_path, _SINK_SYM))))
    cubin = _embedded_cubin(data)
    [text] = [s for s in cubin.iter_sections() if s.name.startswith(".text.")]
    idx = cubin.get_section_index(text.name)
    start = data.index(b"\x7fELF", 4)
    # Keep the text extent inside the host object but move it across the cubin boundary.
    header = start + cubin["e_shoff"] + idx * cubin["e_shentsize"]
    struct.pack_into("<Q", data, header + 24, len(data) - start - text["sh_size"])
    with pytest.raises(ValueError):
        patch_object_cubins(bytes(data))


def test_legacy_cubin_with_shared_nonzero_length_is_rejected(tmp_path):
    # Reproduce the old disk format: no spare relocation, native base patched to code,
    # alternate base still the sink, and one literal length shared by both images.
    data = bytearray(_assemble_cubin(tmp_path, scratch="0"))
    cubin = _embedded_cubin(data)
    rela = cubin.get_section_by_name(".rela.nv.global.init")
    symtab = cubin.get_section(rela["sh_link"])
    kidx = next(i for i, sym in enumerate(symtab.iter_symbols()) if sym.name == "k")
    size = cubin.get_section_by_name(".text.k")["sh_size"]
    struct.pack_into("<QQq", data, rela["sh_offset"], 0, kidx << 32 | 2, 0)
    struct.pack_into(
        "<Q", data, cubin.get_section_by_name(".nv.global.init")["sh_offset"] + 8, size
    )

    with pytest.raises(ValueError, match="unrecognized prefetch relocations"):
        patch_object_cubins(bytes(data))
