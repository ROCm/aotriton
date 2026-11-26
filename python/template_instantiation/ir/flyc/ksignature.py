# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
KernelSignature — the per-compiled-instance signature of a flyc kernel.

A thin, STANDALONE class calling `ir/lib/naming.py` directly — it does NOT reuse or
subclass `ir/triton/ksignature.py`'s `KernelSignature`. That class carries Triton
vocabulary (`num_warps` / `num_stages` / `waves_per_eu`, `COMPILER_OPTIONS`) that
is specific to Triton's autotune model and does not apply here.

flyc's perf vocabulary has no C struct and no tuning grid: a functional
resolves to one hsaco per build its tuning module's per-call rules give it,
each serving `boxes` of runtime values, and each one's knob set (the
`FmhaKnobs` fields, as returned by the description alongside its deferred
builder) is carried in the entry name's `#P` section as a PON (Plain / Python
Object Notation) ';'-separated 'k=v' string, read at runtime by `class Pon`
(`include/aotriton/_internal/pon.h`) rather than by a generated struct and
accessors. `copt_section` stays permanently empty -- flyc has no
compiler-option grid.

The `#P` section is NOT a rendering of the knob dict alone. The shim stores a
kernel's knob sets compressed (`utils/registry.py`'s DedupPonRegistry): per
arch, the pairs all its knob sets share are stored once, and `#P` is
`<arch-common>;<hsaco-specific>`, which depends on every knob set of that
kernel and arch. So the code generator sets `psel_section` once all of them
are registered, and the entry name cannot be read before then.
"""

from functools import cached_property

from ..lib import naming as lib_naming


class KernelSignature:
    """The perf + compiler-option signature of one compiled flyc kernel instance
    (one build of one Functional). `psel_section` is the `#P` section the code
    generator assigns (see module docstring); `copt_section` is always empty.
    Both names are the ones the Triton signature uses, so the two languages
    describe the entry name's sections alike."""

    def __init__(self, f: 'Functional', *, psels: dict | None = None, boxes: list | None = None):
        self._functional = f
        # The calls this image serves (`ir/runtime_rules.py`): `[{}]`, every
        # call, for a functional with one build.
        self.boxes = boxes if boxes is not None else [{}]
        # The knobs that tell this build apart from the functional's others
        # (`builds.build_knobs`); set by the code generator, which sees them all.
        self.build_knobs = {}
        # The knob dict the description returned, kept verbatim. NEVER read back
        # from the on-disk <hsaco>.json: that file is produced later, at true
        # build time, by a different process.
        self._psels = dict(psels) if psels else {}
        # This knob set's index into the shim's pon_indirect_table, and the `#P`
        # section; both set by the code generator (DedupPonRegistry).
        self.pon_index = None
        self._psel_section = None

    @property
    def psels(self) -> dict:
        return dict(self._psels)

    @property
    def psel_section(self) -> str:
        assert self._psel_section is not None, (
            'flyc KernelSignature: `#P` read before the code generator compressed '
            "the kernel's knob sets (DedupPonRegistry.finalize)")
        return self._psel_section

    @psel_section.setter
    def psel_section(self, section: str):
        assert self._psel_section is None, 'flyc KernelSignature: `#P` set twice'
        self._psel_section = section

    @property
    def copt_section(self) -> str:
        # flyc has no compiler-option grid, and the runtime spells `#CO` empty
        # (FlycKernel::invoke): the shim stores no copt string at all.
        return ''

    @cached_property
    def hsaco_entry_name(self) -> str:
        return lib_naming.entry_name(self._functional,
                                     perf=self.psel_section,
                                     copt=self.copt_section)
