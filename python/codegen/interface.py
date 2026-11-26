# Copyright © 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Generate <family>/<prefix>.<kernel_name>.{h,cc}
# For operator and kernel

from __future__ import annotations

from abc import ABC, abstractmethod
import io
from typing import TYPE_CHECKING
from ..template_instantiation.ir import (
    typed_choice as TC,
    Functional,
    Interface,
)
if TYPE_CHECKING:
    from ..template_instantiation.ir.axis import TemplateParam
from .template import get_template
from ..utils import (
    LazyFile,
    RegistryRepository,
)
# from ..utils.is_tuning_enabled import is_tuning_on_for_kernel
from ..database.csvdb import Database
from ..gpu_targets import cluster_gpus

class InterfaceGenerator(ABC):
    HEADER_TEMPLATE = None  # get_template('shim.h')
    SOURCE_TEMPLATE = None  # get_template('shim.cc')
    PFX = None              # 'shim'/'op'

    def __init__(self, args, iface : Interface, parent_repo : RegistryRepository):
        self._args = args
        self._iface = iface
        # self._tuning = is_tuning_on_for_kernel(self._args, self._iface)
        self._target_gpus = args.target_gpus
        self._target_arch = cluster_gpus(self._target_gpus)
        self._target_arch_keys = list(self._target_arch.keys())
        # print(f'{self._target_arch=}')
        self._parent_repo = parent_repo
        self._this_repo = RegistryRepository()
        self._hdr_include_repo = self._this_repo.get_list_registry('headers_needed_in_header_file')
        self._src_include_repo = self._this_repo.get_list_registry('headers_needed_in_source_file')
        self._shim_files = []
        for hdr in iface.HEADER_EXTRA_INCLUDES:
            self._add_include_to_header(hdr)
        for hdr in iface.SOURCE_EXTRA_INCLUDES:
            self._src_include_repo.register(hdr)

    @property
    def this_repo(self):
        return self._this_repo

    @property
    def shim_files(self):
        return self._shim_files

    def generate(self):
        # Un "self._" section
        args = self._args
        iface = self._iface

        # registry
        all_functionals = []
        self.lut_stats: dict[tuple, int] = {}
        # (arch, op_name) → {'trivial': N, 'non_trivial': N}
        self.trivial_stats: dict[tuple, dict[str, int]] = {}

        # autotune phase
        db = Database.for_module(iface.MODULE_DIR, args.external_tuning_database)
        for functional in iface.gen_functionals(self._target_arch):
            view = db.lookup(functional)
            subg, use_this_functional = self.create_sub_generator(functional, view)
            if subg is not None:
                subg.generate()
                if subg.cc_file:
                    self._shim_files.append(subg.cc_file)
                if hasattr(subg, 'lut_stats'):
                    for lut_value, count in subg.lut_stats.items():
                        key = (functional.arch, functional.name, lut_value)
                        self.lut_stats[key] = self.lut_stats.get(key, 0) + count
                    ak = (functional.arch, functional.name)
                    ts = self.trivial_stats.setdefault(ak, {'trivial': 0, 'non_trivial': 0})
                    ts['trivial' if subg.is_trivial else 'non_trivial'] += 1
            if use_this_functional:
                all_functionals.append(functional)
        self.after_sub_generators()

        # Skip re-generation of shim files
        if args.build_for_tuning_second_pass:
            return

        # shim code phase
        # Must be after autotune due to common functions needed by autotune is
        # generated in autotune module
        shim_path = args.build_dir / iface.FAMILY
        shim_path.mkdir(parents=True, exist_ok=True)
        shim_fn = self.PFX + '.' + iface.NAME + '.h'
        fullfn = shim_path / shim_fn
        with LazyFile(fullfn) as fout:
            self.write_shim_header(all_functionals, fout)
        # Note: should always generate the .cc file regardless
        # AOTRITON_TARGET_ARCH has affine kernel, otherwise member functions of
        # affine kernel context will be undefined
        with LazyFile(fullfn.with_suffix('.cc')) as fout:
            self.write_shim_source(all_functionals, fout)
        self._shim_files.append(fullfn)
        self._shim_files.append(fullfn.with_suffix('.cc'))

    @abstractmethod
    def create_sub_generator(self, functional : Functional, view : 'TuningView | None'):
        pass

    def after_sub_generators(self):
        """Runs once every functional's sub-generator has, before the shim is
        written (or the second tuning pass stops)."""
        pass

    @abstractmethod
    def write_shim_header(self, functionals, fout):
        pass

    @abstractmethod
    def write_shim_source(self, functionals, fout):
        pass

    def _add_include_to_header(self, fn):
        self._hdr_include_repo.register(fn)

    def _add_iface_for_source(self, iface):
        fn = self._translate_iface_to_header(iface)
        self._src_include_repo.register(fn)

    def _translate_iface_to_header(self, iface):
        return f'{iface.FILE_PFX}.{iface.NAME}.h'

    '''
    Tuning Related functions
    '''
    def codegen_tune_struct_name(self, arch_number, godel_number):
        tune_name = self._iface.TUNE_NAME.capitalize()
        return f'{tune_name}_{self._iface.NAME}__A{arch_number}__F{godel_number}', True

    def codegen_tune_table_entry_declares(self, functionals):
        decls = []
        for arch_number, target_arch in enumerate(self._target_arch_keys):
            godel_numbers = sorted(list(set([f.godel_number for f in functionals if f.arch == target_arch])))
            for godel_number in godel_numbers:
                struct_name, is_extern = self.codegen_tune_struct_name(arch_number, godel_number)
                if is_extern:
                    decls.append(f'int {struct_name}({self._iface.context_class_name}& params, int mod_number);')
        return '\n'.join(decls)

    def codegen_tune_table_entries(self, functionals):
        lets = []
        for arch_number, target_arch in enumerate(self._target_arch_keys):
            lets.append(4 * ' ' + '{')
            godel_numbers = sorted(list(set([f.godel_number for f in functionals if f.arch == target_arch])))
            for godel_number in range(self._iface.godel_number):
                struct_name, is_extern = self.codegen_tune_struct_name(arch_number, godel_number)
                if godel_number in godel_numbers:
                    if is_extern:
                        lets.append(8 * ' ' + f'&{self._iface.TUNE_NAME}::{struct_name},')
                    else:
                        lets.append(8 * ' ' + f'&{struct_name},')
                else:
                    lets.append(8 * ' ' + f'nullptr,')
            lets.append(4 * ' ' + '},')
        return '\n'.join(lets)

    def codegen_list_of_deduplicated_lut_functions(self):
        registry = self._this_repo.get_data('lut_function', return_none=True)
        if registry is None:
            return '// This Interface does not have tuning LUT function'
        stmt = [f'{item.ret} {item.name} {fsrc};' for fsrc, item in registry.items()]
        return '\n'.join(stmt)

    def codegen_declare_list_of_deduplicated_lut_functions(self):
        registry = self._this_repo.get_data('lut_function', return_none=True)
        if registry is None:
            return '// This Interface does not have tuning LUT function'
        stmt = [f'extern {item.ret} {item.name}{item.params};' for fsrc, item in registry.items()]
        return '\n'.join(stmt)

    '''
    Godel Numbers
    '''
    def codegen_godel_number_body(self):
        body = io.StringIO()
        iface = self._iface
        for tp in iface.list_functional_params():   # tp: TemplateParam
            # A functional axis wired to a context helper reads its digit from
            # the once-per-lookup_optimal scratch cache instead of straight off
            # `params` -- see ir/interface.py's context_helper_for_functional.
            # Its default is None, a safe no-op for every Interface with no
            # helper-wired axis, in particular the Triton kernel, which has no
            # context-helper mechanism at all.
            helper_name = iface.context_helper_for_functional(tp.repr_name)
            if helper_name is None:
                self.codegen_godel_number_calculation(tp, body)
            else:
                self.codegen_godel_number_calculation(
                    tp, body, anamespace='scratch_params.', aname_override=helper_name)
        return body.getvalue()

    def codegen_godel_number_calculation(self, tp: 'TemplateParam', fout, *,
                                          anamespace='args.', aname_override=None):
        if tp.radix <= 1:
            return
        # The scratch member is named after the context helper
        # (ati.context_helper('flyc_block_dmodel')), not after the functional
        # axis (BLOCK_DMODEL) it stands in for -- matching
        # codegen_context_helper_scratch_members's `scratch_params.<name>`
        # naming in codegen/flyc.py. `aname_override` follows suit; the plain
        # `args.` path is unaffected, with aname staying the axis's repr_name.
        aname = aname_override if aname_override is not None else tp.repr_name
        INDENT = 4 * ' '
        print(INDENT + '{', file=fout)
        print(2 * INDENT + 'int64_t number = -1;', file=fout)
        for number, tc in enumerate(tp.choices):
            if isinstance(tc, TC.tensor):
                type_enum = tc.type_enum
                getter = f'{anamespace}{aname}->dtype()'
                print(2 * INDENT + f'if ({getter} == {type_enum}) number = {number} ;', file=fout)
                vgetter = getter
            else:
                value = str(tc).lower()
                getter = f'{anamespace}{aname}'
                print(2 * INDENT + f'if ({getter} == {value}) number = {number} ;', file=fout)
                # Otherwise cerr print int8 as char
                if isinstance(tc, TC.constexpr.integer_base):
                    vgetter = f'+{getter}'
                else:
                    vgetter = getter
        print(2 * INDENT +  'if (number < 0) {', file=fout)
        print(0 * INDENT +  '#ifndef NDEBUG', file=fout)
        print(3 * INDENT + f'std::cerr << __FILE__ << ":" << __LINE__ << ": Unsupported {aname}, value: " << {vgetter} << std::endl;', file=fout)
        print(0 * INDENT +  '#endif', file=fout)
        print(3 * INDENT +  'return -1;', file=fout)
        print(2 * INDENT +  '}', file=fout)
        print(2 * INDENT + f'sum += number * {tp.godel_stride};', file=fout)
        print(1 * INDENT + '}', file=fout)

    def codegen_archmod_number_body(self):
        lets = []
        for i, arch in enumerate(self._target_arch_keys):
            for j, gpu in enumerate(self._target_arch[arch]):
                gpu_enum = f'GPU_AMD_ARCH_{gpu}'.upper().replace('-', '_')
                # CAVEAT: must return j because some GPU mod may not be selected.
                lets.append(f'if (gpu == {gpu_enum}) return {{ {i}, {j} }}')
        ALIGN = ';\n' + ' ' * 4
        return ALIGN.join(lets)
