# Copyright © 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Generate <family>/flytune.<kernel_name>/<functional>.cc
#
# The flyc analogue of AutotuneCodeGenerator (autotune.py), but with no LUT, no
# binning and no PerfFields struct: a functional has one hsaco per build of its
# tuning module's per-call rules, and the entry selects among them with an
# if-chain over the builds' boxes of runtime values (`ir/runtime_rules.py`).
#
# The generator must NEVER invoke the FlyDSL builder / compiler -- only
# `python/flyc_compile.py`, run by ninja at build time, may do that. A flyc
# description's builder function returns `(build, knobs)`
# (`modules/flash/aot/flyc_attn_fwd.py`): `build` is a deferred callable that
# actually constructs the FlyDSL module (and, in the standalone
# `flyc_compile.py` driver, transitively imports flydsl), while `knobs` is a
# plain dict already known by the time `fn(arch, choices, hints)` returns.
# This generator calls `fn(arch, choices, hints)` for `knobs` (which carry the
# two plain strings `flyc_source`/`flyc_kernel_name`) and
# discards `build` without ever CALLING it, so a configure never pays for
# hundreds of FlyDSL compiles. `knobs` is what the shim's packed string carries
# (compressed by `utils/registry.py`'s DedupPonRegistry) and what the `#P`
# section of `ir/flyc/ksignature.py` is assigned from; the true on-disk
# `<hsaco>.json` compile metadata is a separate, later, build-time artifact this
# generator never reads.

import sys
from pathlib import Path

from ..template_instantiation.ir import Functional
from ..template_instantiation.ir.flyc import KernelSignature
from ..template_instantiation.ir.flyc.builds import build_knobs, flyc_builds
from .template import get_template
from ..utils import LazyFile, log
from .basetune import BaseTuneCodeGenerator
from ..database.csvdb import tuning_source


class FlycTuneCodeGenerator(BaseTuneCodeGenerator):
    FLYTUNE_TEMPLATE = get_template('flytune_table_entry.cc')

    def __init__(self,
                 args,
                 f : Functional,
                 view : 'TuningView | None',
                 parent_repo):
        super().__init__(args, f, view, parent_repo)
        self._tuning_source = tuning_source(view, f)
        self._sigs = list(self._gen_signatures())
        for sig, named in zip(self._sigs, build_knobs([s.psels for s in self._sigs])):
            sig.build_knobs = named

    def _gen_signatures(self):
        """Yield one KernelSignature per compiled image of this functional:
        one per build the description returns (`ir/flyc/builds.py`), each with
        its own `#P` and the boxes of runtime values it serves."""
        f = self._f
        kdesc = f.meta_object
        # `f.choices` (a FunctionalChoiceView) is the real thing, not a dict
        # rebuilt from it: this generator has a linked Functional, unlike
        # python/flyc_compile.py's build-time driver, which parses `--signature`
        # text into a MappingChoiceView instead (defined there; the interface
        # they share is ir/choices.py's ChoiceView). The
        # description reads scalar axes by attribute (`choices.BLOCK_DMODEL`)
        # and real arguments via `.arg(aname)` (`choices.arg('Q')`) -- the same
        # split root.py:write_flyc_hsaco's `--signature` string preserves
        # (rendered from `compact_choices`, unaffected by this).
        choices = f.choices
        hints = kdesc.hints()
        assert kdesc.builder_fn is not None, (
            f'flyc kernel {kdesc.NAME!r} has no builder_fn '
            f'(linker.py:_build_flycs must thread builder_fn=decl.fn)')
        # The description imports the unified entries by bare name (e.g.
        # `tuning_fwd`, which imports `gfx1201.tuning_fwd`), resolved relative to
        # kdesc.source_path -- the vendored flyc DIRECTORY itself. A path, not
        # flydsl -- fine for the generator.
        kernel_dir = str(kdesc.source_path)
        if kernel_dir not in sys.path:
            sys.path.insert(0, kernel_dir)
        # (build, knobs): `build` is a deferred callable that would construct the
        # FlyDSL module; `knobs` is already resolved. Discard `build` WITHOUT EVER
        # CALLING IT -- the one architectural rule this generator must not break.
        # `f.arch` is the builder's FIRST argument: every flyc description
        # takes (arch, choices, hints), with arch arriving as an argument in
        # its own right rather than smuggled into choices.
        for boxes, build, knobs in flyc_builds(kdesc.builder_fn(f.arch, choices, hints)):
            # `knobs['flyc_source']`/`knobs['flyc_kernel_name']` locate the
            # kernel stub; `build` is never called (see above).
            kdesc.ensure_stub_resolved(f.arch, knobs)
            yield KernelSignature(f, psels=knobs, boxes=boxes)

    def generate(self):
        log(lambda : f'Writing to {self._cc_file}')
        with LazyFile(self._cc_file) as fout:
            self.write_flytune_src(fout)
        hsaco_registry = self._parent_repo.get_hsaco_registry('hsaco')
        hsaco_registry.register(self._f, self.all_signatures)

    def write_flytune_src(self, fout):
        f = self._f
        kdesc = f.meta_object
        flatzip_path = f.full_flatzip_path.as_posix()
        assert f.filepack_inzip_name == f.unified_signature
        meta_hsacos = self.codegen_compact_kernels(self._sigs)
        pon_registry = self._parent_repo.get_dedup_pon_registry('pon')
        d = {
            'kernel_family_name'    : kdesc.FAMILY,
            'shim_kernel_name'      : kdesc.NAME,
            'godel_number'          : f.godel_number,
            'flatzip_path'          : flatzip_path,
            'func_name'             : f.unified_signature,
            'arch_name'             : f.arch,
            'meta_hsacos'           : meta_hsacos,
            'arch_common_index'     : pon_registry.arch_common_index(f.arch),
            'total_kernels'         : len(self._sigs),
            'selector_includes'     : self.codegen_selector_includes(),
            'kernel_selection'      : self.codegen_kernel_selection(),
            'context_class_name'    : kdesc.context_class_name,
            'deduplicated_pp_args_function_index' : self.codegen_deduplicated_pp_args_function_index(),
            'arch_number'           : f.arch_number,
            'human_readable_signature' : f.human_readable_signature,
            'tuning'                : self._tuning_source,
        }
        print(self.FLYTUNE_TEMPLATE.format_map(d), file=fout)

    # The range of the i32 runtime values (`kdesc.runtime_value_cxx` insists on
    # i32): a bound at its end is no test.
    _INT32 = (-2**31, 2**31 - 1)

    def codegen_selector_includes(self):
        """The operator's interface header, for a selector that reads its
        params struct: the context's own header only forward-declares it."""
        if len(self._sigs) == 1:
            return ''
        iface = self._f.meta_object.SHARED_IFACE
        return f'\n#include "../{iface.FILE_PFX}.{iface.NAME}.h"'

    def codegen_kernel_selection(self):
        """The C++ that sets `kernel_index` from the call's runtime values.

        The builds' boxes partition every value (`runtime_rules.verify` ran when
        the description returned them), so an if-chain whose last build is the
        `else` always selects exactly one -- there is no "no kernel" path.
        """
        sigs = self._sigs
        if len(sigs) == 1:
            assert sigs[0].boxes == [{}], f'one build serving only {sigs[0].boxes}'
            return 'int kernel_index = 0;'
        kdesc = self._f.meta_object
        names = sorted({n for s in sigs for b in s.boxes for n in b})
        lines = [f'const int64_t {n} = {kdesc.runtime_value_cxx(n)};' for n in names]
        lines.append('int kernel_index;')
        for i, sig in enumerate(sigs):
            if i == len(sigs) - 1:
                lines.append(f'else  // {self._cxx_boxes(sig.boxes)}')
            else:
                lines.append(f'{"if" if i == 0 else "else if"} ({self._cxx_boxes(sig.boxes)})')
            lines.append(f'    kernel_index = {i};')
        return '\n    '.join(lines)

    @staticmethod
    def _rounder(a, b):
        """Whether `a` reads as the rounder constant: more trailing zero bits."""
        def zeros(x):
            return (x & -x).bit_length() if x else 64
        return zeros(a) > zeros(b)

    @classmethod
    def _cxx_bound(cls, name, lo, hi):
        """`name`'s interval as C++ terms, each spelled with its rounder constant:
        `> 96` rather than `>= 97`, `< 1024` rather than `<= 1023`."""
        terms = []
        if lo > cls._INT32[0]:
            terms.append(f'{name} > {lo - 1}' if cls._rounder(lo - 1, lo) else f'{name} >= {lo}')
        if hi < cls._INT32[1]:
            terms.append(f'{name} < {hi + 1}' if cls._rounder(hi + 1, hi) else f'{name} <= {hi}')
        return terms

    @classmethod
    def _cxx_boxes(cls, boxes):
        def one(box):
            terms = [t for n, (lo, hi) in sorted(box.items()) for t in cls._cxx_bound(n, lo, hi)]
            return ' && '.join(terms) or 'true'
        if len(boxes) == 1:
            return one(boxes[0])
        return ' || '.join(f'({one(b)})' for b in boxes)

    def codegen_compact_kernels(self, ksigs):
        """One FlycKernelCompactMeta row per image: its knob set's index into
        the shim's pon_indirect_table (`DedupPonRegistry`). The `#P` sections
        are not known yet -- they depend on every functional of the kernel --
        so FlycShimGenerator assigns them after the last entry is written."""
        pon_registry = self._parent_repo.get_dedup_pon_registry('pon')
        rows = []
        for ksig in ksigs:
            ksig.pon_index = pon_registry.register(self._f.arch, ksig.psels)
            assert ksig.pon_index < 2**16, 'FlycKernelCompactMeta::pon_index is uint16_t'
            rows.append(f'{{ {ksig.pon_index} }},')
        ALIGN = '\n' + 4 * ' '
        return ALIGN.join(rows)

    def codegen_deduplicated_pp_args_function_index(self):
        """Unlike autotune.py's equivalent, flyc collapses every functional onto
        very few shared pp_args functions rather than one per compiled variant:
        the SignaturedFunctionRegistry deduplicates on the pp signature below,
        and on gfx1201 every functional produces the same one, so all of that
        arch's functionals share a single registration.

        **The key is (aname, is_constexpr) PAIRS, in launch order, not the bare
        constexpr pattern.** One registry serves every arch of a kernel, but
        `real_param_order` -- and therefore the emitted `return { ... }` body --
        is AST-parsed per arch from a different vendored file. Two arches with
        the same parameter COUNT and the same constexpr pattern but a different
        parameter ORDER would collide on a pattern-only key, and the collision
        is silent: the second arch reuses the first's registration and builds
        its kernarg buffer in the wrong order, with no diagnostic anywhere.
        Nothing today depends on that being caught -- gfx1201's and gfx950's
        dK/dV signatures happen to agree -- which is exactly why the key has to
        carry the names rather than rely on the coincidence.

        **What may be folded out of the vector, and what may not.** autotune.py
        comments out a launch argument whose value is constexpr for the
        functional in hand. That is sound for Triton because a `tl.constexpr`
        parameter is genuinely elided from the JIT-compiled kernel's ABI on a
        PER-FUNCTIONAL basis, so a shorter vector matches that functional's
        differently-compiled binary.

        It is not sound here in that general form. A flyc kernel's vendored
        `@flyc.kernel` function has one fixed Python signature: `window_left`,
        `window_right`, `philox_offset2`, `hdim_qk` and `hdim_vo` are always
        formal `fx.Int32`/`fx.Int64` parameters of the compiled kernel, resolved
        at runtime inside the kernel body (`fmha_utils.resolve_window`
        and friends), never elided from the kernarg ABI because the operator
        description happens to derive a constant for them. `real_param_order` is
        an arch-wide AST parse of that fixed signature, and `flyc_compile.py`'s
        `synthesise_args` builds trace placeholders from parameter ANNOTATION
        TYPE alone, never from a functional's resolved value. There is no
        per-functional ABI specialisation for such an argument to match against.

        So the fold here is narrower, and keyed to a different fact.
        `kdesc.pp_arg_doc(aname)` (`ir/flyc/kdesc.py`) answers is_constexpr from
        THIS description's own `@ati.scalar([...], options=...)` declaration for
        a real kernel argument -- not from the functional's resolved axis choice.
        For gfx950's `Workspace` / `BlockTable` / `block_table_stride` (declared
        `options=[0]` in `flyc_attn_fwd.py`) that is a build-config-wide fact,
        true uniformly for every functional because every gfx950 build here pins
        `paged=False, num_kv_splits=1`. Folding it desyncs nothing: every
        functional a pp_args registration is shared across agrees the parameter
        is skipped.

        Two mechanisms have to agree about that, and they are deliberately
        independent: this fold reads the ATI declaration, while
        `flyc_compile.py`'s `_operand_for` / `_expected_kernarg_size` read the
        real, `eval_str=True`-resolved `Constexpr` annotation to confirm FlyDSL
        itself elides the same parameters. Neither derives the other. The
        kernarg-size check in the compile driver is what catches it if they ever
        stop agreeing.

        Context helpers are populated once, in `lookup_optimal()`, before pp_args
        ever runs (see codegen/flyc.py's `codegen_context_helper_evaluate`).
        pp_args here only READS `context.scratch_params.<name>`, via
        `iter_launch_arguments`'s 'context_helper' LaunchArg kind. That split is
        deliberate: `iter_context_helpers` is per-description, while pp_args is
        per-functional and deduplicated, so evaluating helpers from pp_args would
        put a per-description job in a per-registration place."""
        kdesc = self._f.meta_object
        pp_registry = self._parent_repo.get_signatured_function_registry('pp_function')
        largs = list(kdesc.iter_launch_arguments(self._f.arch))
        # IR-neutral, flyc-shaped: kdesc.pp_arg_doc(aname) -> (is_constexpr,
        # comment_value), sourced from THIS kernel's own @ati.scalar
        # declarations (see ir/flyc/kdesc.py's pp_arg_doc for why it cannot
        # delegate to Functional.resolved the way autotune.py's does).
        doc = {larg.aname: kdesc.pp_arg_doc(larg.aname) for larg in largs}
        pp_signature = tuple((larg.aname, doc[larg.aname][0]) for larg in largs)
        hit, findex = pp_registry.contains(pp_signature)
        if hit:
            return findex
        ret_lines = []
        for larg in largs:
            is_constexpr, comment_value = doc[larg.aname]
            line = larg.expr + f', // {larg.aname}'
            # Comment out constexpr values -- see the docstring above for why
            # this is safe here (a uniform, per-description fact) and why the
            # general, per-functional fold autotune.py performs is not.
            if is_constexpr:
                line = '// ' + line + f' as constexpr {comment_value}'
            ret_lines.append(line)
        pfx = '  return { '
        join = '\n' + ' ' * len(pfx)
        sfx = '         };'
        # Do NOT join the return-vector lines with ','. There is comment text
        # after each parameter.
        src = pfx + join.join(ret_lines) + '\n' + sfx
        return pp_registry.register(pp_signature, src)

    @property
    def all_signatures(self):
        return self._sigs
