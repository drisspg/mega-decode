"""The prefetch export must launch and cache exactly the native code extent it verified."""

import io
import struct

import pytest
import torch
from attn_gym.warpdrive.cache import jit_cache, make_fake_compact_tensor
from cutlass import Int32, Int64, Uint32, cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from elftools.elf.elffile import ELFFile

from mega_decode.megakernel import code_prefetch
from mega_decode.megakernel._prefetch_cubin import (
    _EM_CUDA,
    _SINK_SYM,
    _TAB_PREFIX,
    patch_object_cubins,
)
from mega_decode.megakernel.code_prefetch import (
    _find_enclosing_kernel_and_module,
    _reader_lanes,
    compile_with_prefetch,
    prefetch_code,
)


@pytest.fixture
def prefetch_capability() -> tuple[int, int]:
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("code prefetch requires CUDA")
    capability = torch.cuda.get_device_capability()
    if capability < (8, 0):
        pytest.skip("code prefetch requires SM80+")
    return capability


@dsl_user_op
def _probe_table(loc=None, ip=None):
    kernel, _ = _find_enclosing_kernel_and_module(ip or ir.InsertionPoint.current)
    ptr = llvm.mlir_addressof(llvm.PointerType.get(1), _TAB_PREFIX + kernel, loc=loc)
    address = Int64(llvm.ptrtoint(T.i64(), ptr, loc=loc))
    return cute.make_tensor(cute.make_ptr(Int64, address, cute.AddressSpace.gmem), (3,))


@cute.kernel
def _probe_kernel(out: cute.Tensor):
    bidx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        table = _probe_table()
        begin = table[0]
        code = cute.make_tensor(cute.make_ptr(Uint32, begin, cute.AddressSpace.gmem), (1,))
        out[0], out[1], out[2], out[3] = begin, table[1], Int64(code[0]), table[2]
    # Sample the loader's scratch initializer before any reader can write to it.
    cute.arch.sync_threads()
    prefetch_code(bidx, warps=1, stride=1)


@cute.jit
def _probe_entry(out: cute.Tensor, stream):
    _probe_kernel(out).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)


@cute.kernel
def _probe_lines(lines: cute.Tensor, result: cute.Tensor, first_z: Int32):
    # One CTA, four warps, one warp per z plane. Aim the real prefetch loop at test
    # data; its conditional scratch store observes whether a selected lane read the marker.
    x, y, z = cute.arch.thread_idx()
    tab = _probe_table()
    if x + y + z == 0:
        tab[0] = lines.iterator.toint()
        tab[1] = lines.iterator.toint() + cute.size(lines) * 4
        tab[2] = Int64(0)
    cute.arch.sync_threads()
    if z >= first_z:
        prefetch_code(Int32(0), warps=2, stride=1)
    cute.arch.sync_threads()
    if x + y + z == 0:
        result[0] = tab[2]


@cute.jit
def _probe_lines_entry(lines: cute.Tensor, result: cute.Tensor, first_z: Int32, stream):
    _probe_lines(lines, result, first_z).launch(grid=[1, 1, 1], block=[8, 4, 4], stream=stream)


def test_prefetch_selects_linear_threads_in_multidimensional_block(prefetch_capability):
    words_per_line = 128 // 4
    lines = torch.zeros(64 * words_per_line, device="cuda", dtype=torch.int32)
    result = torch.empty(1, device="cuda", dtype=torch.int64)
    fn = compile_with_prefetch(
        _probe_lines_entry,
        make_fake_compact_tensor(Int32, lines.shape),
        make_fake_compact_tensor(Int64, result.shape),
        Int32(0),
        name="test_prefetch_multidim",
    )
    marker = 0x9E3779B9  # the helper stores its XOR only for this value
    lines[47 * words_per_line] = marker - (1 << 32)
    fn(lines, result, 0)
    assert result.item() == marker, "the second participating warp must read line 47"
    lines.zero_()
    lines[0] = marker - (1 << 32)
    fn(lines, result, 2)
    assert result.item() == 0, "neither of the last two warps may prefetch"


def _embedded_cubin(obj_bytes: bytes) -> ELFFile:
    pos = obj_bytes.find(b"\x7fELF\x02\x01\x01")
    while pos != -1:
        if struct.unpack_from("<H", obj_bytes, pos + 18)[0] == _EM_CUDA:
            return ELFFile(io.BytesIO(obj_bytes[pos:]))
        pos = obj_bytes.find(b"\x7fELF\x02\x01\x01", pos + 4)
    raise AssertionError("no embedded CUDA ELF section found")


def _check_prefetch_images(cubin: ELFFile) -> None:
    """Check what each loader writes, using the symbol table linked from its relocations."""
    for prefix in ("", ".nv.merc"):
        init = cubin.get_section_by_name(prefix + ".nv.global.init")
        if prefix and init is None:
            continue
        rela = cubin.get_section_by_name(prefix + ".rela.nv.global.init")
        symtab = cubin.get_section(rela["sh_link"])
        strings = cubin.get_section(symtab["sh_link"])
        syms = [
            (strings.get_string(name), value)
            for name, _, _, _, value, _ in struct.iter_unpack("<IBBHQQ", symtab.data())
        ]
        [(table, offset)] = [sym for sym in syms if sym[0].startswith(_TAB_PREFIX)]
        kernel = table.removeprefix(_TAB_PREFIX)
        assert struct.unpack_from("<QQQ", init.data(), offset) == (0, 0, 0)
        relocs = {
            off - offset: (syms[info >> 32][0], info & 0xFFFFFFFF, addend)
            for off, info, addend in struct.iter_unpack("<QQq", rela.data())
            if offset <= off < offset + 24
        }
        if prefix:
            # No end relocation: even if the driver refinalizes this image the extent is zero.
            assert relocs == {0: (_SINK_SYM, 0x10001, 0), 16: (_SINK_SYM, 0x10001, 0)}
        else:
            size = cubin.get_section_by_name(".text." + kernel)["sh_size"]
            assert size > 0
            assert relocs == {0: (kernel, 2, 0), 8: (kernel, 2, size)}


@jit_cache
def compile_probe():
    return compile_with_prefetch(
        _probe_entry, make_fake_compact_tensor(Int64, (4,)), name="test_probe_prefetch"
    )


def test_prefetch_survives_disk_reload(prefetch_capability, tmp_path, monkeypatch):
    """Fresh and disk-cached launches read the exported native extent and first instruction."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    # A precompile worker only publishes the object; it must never instantiate its loader.
    loads = []
    load_native = code_prefetch.CrossCompiledKernel

    def record_load(obj):
        loads.append(obj)
        return load_native(obj)

    monkeypatch.setattr(code_prefetch, "CrossCompiledKernel", record_load)
    compile_probe.cache_clear()
    built = compile_probe()
    assert not loads
    compile_probe.cache_clear()
    loaded = compile_probe()
    assert compile_probe.cache_info().hits == 1
    (obj,) = tmp_path.rglob("*.o")
    data = obj.read_bytes()
    assert patch_object_cubins(data) == data
    with pytest.raises(ValueError, match="missing traced prefetch table"):
        patch_object_cubins(data, expected_tables={_TAB_PREFIX + "other_kernel"})
    cubin = _embedded_cubin(data)
    [text] = [s for s in cubin.iter_sections() if s.name.startswith(".text.")]
    expected_size, expected_word = text["sh_size"], struct.unpack_from("<I", text.data())[0]
    implicit_addend = cubin.get_section_by_name(".rel.nv.global.init") is not None

    if not implicit_addend:
        _check_prefetch_images(cubin)

    out = torch.empty(4, dtype=torch.int64, device="cuda")
    for launch in (built, built, loaded):
        launch(out)
        got_base, got_end, got_word, initial_scratch = out.tolist()
        assert got_base != 0
        if implicit_addend:
            assert got_end == 0
        elif initial_scratch:
            # Only Mercury relocates scratch to the sink. Its shared initializer has a null end.
            assert cubin.get_section_by_name(".nv.merc.rela.nv.global.init") is not None
            assert (got_base, got_end) == (initial_scratch, 0)
        else:
            assert got_end - got_base == expected_size
            assert (got_word & 0xFFFFFFFF) == expected_word
    assert len(loads) == 1  # only the first call of the uncached object needs the loader


@pytest.mark.parametrize(
    ("grid", "warps", "stride", "replicas", "expected_advance"),
    [
        ((4096, 4096, 1), 1, 1, 1, 1 << 32),  # previously wrapped to zero
        ((7, 1, 1), 2, 1, 2, 3 * 64 * 8),  # two replicas, one leftover CTA
        ((1, 1, 1), 2, 8, 2, 64 * 8),  # only one reader
        (((1 << 31) - 1, 65535, 65535), 32, 1, 1, 1 << 60),  # maximum CUDA grid
    ],
)
def test_grid_stride_advances(grid, warps, stride, replicas, expected_advance):
    # CuTe scalar constants run the device's width arithmetic without launching this grid.
    width = _reader_lanes(tuple(map(Int32, grid)), warps, stride, replicas)
    assert int(8 * width) == expected_advance


def test_prefetch_code_validation():
    with pytest.raises(ValueError, match="warps"):
        prefetch_code(Int32(0), warps=3)
    with pytest.raises(ValueError, match="stride"):
        prefetch_code(Int32(0), stride=6)
    with pytest.raises(ValueError, match="replicas"):
        prefetch_code(Int32(0), replicas=3)
    with pytest.raises(RuntimeError, match="requires compile_with_prefetch"):
        prefetch_code(Int32(0))
