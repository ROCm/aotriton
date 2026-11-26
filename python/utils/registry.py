# Copyright © 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from dataclasses import dataclass
from collections import defaultdict

from .pon import render_pon

class StringRegistry(object):
    def __init__(self):
        self._string_dict = {None:0}

    def register(self, s):
        assert s is not None # string_dict[None] tracks the total size
        if s in self._string_dict:
            return self._string_dict[s]
        offset = self._string_dict[None]
        self._string_dict[s] = offset
        self._string_dict[None] = offset + len(s) + 1  # Need a trailing '\0'
        return offset

    '''
    NOTE: DO NOT MOVE THE C CODE CONSTRUCTION TO CODEGEN PACKAGE.
          Unlike other registry, string registry's C code is tightly coupled
          with the returned offset values.
    '''
    def get_data(self):
        packed_string = '\n'.join(['"' + s + '\\0"' for s in self._string_dict if s is not None])
        return packed_string

@dataclass
class FunctionItem:
    ret    : str = ''
    name   : str = ''
    params : str = ''

class FunctionRegistry(object):
    def __init__(self):
        self._function_registry = {}

    def register(self, fsrc, fret, fname_pfx, fparams):
        if fsrc in self._function_registry:
            return self._function_registry[fsrc].name
        findex = len(self._function_registry)
        fname = fname_pfx + f'__{findex}'
        self._function_registry[fsrc] = FunctionItem(ret=fret, name=fname, params=fparams)
        return fname

    def get_data(self):
        return self._function_registry

class SignaturedFunctionRegistry(object):
    def __init__(self):
        self._function_registry = {}

    def register(self, fsig, fsrc):
        if fsig in self._function_registry:
            return self._function_registry[fsig][0]
        findex = len(self._function_registry)
        self._function_registry[fsig] = (findex, fsrc)
        return findex

    def contains(self, fsig):
        if fsig in self._function_registry:
            return True, self._function_registry[fsig][0]
        return False, None

    def get_data(self):
        return self._function_registry

class HsacoRegistry(object):
    def __init__(self):
        self._rule_registry = defaultdict(list)

    def register(self, functional, signatures, *, append=False):
        if append:
            self._rule_registry[functional].append(signatures)
        else:
            self._rule_registry[functional] = signatures

    def get_data(self):
        return self._rule_registry

class ListRegistry(object):
    def __init__(self):
        self._list_registry = []

    def register(self, elem):
        self._list_registry.append(elem)

    def get_data(self):
        return self._list_registry

class DictRegistry(object):
    def __init__(self):
        self._dict_registry = {}

    def register(self, key, value):
        self._dict_registry[key] = value

    def get_data(self):
        return self._dict_registry

class DedupPonRegistry(object):
    '''
    The knob sets of one flyc kernel, compressed for the shim's packed string.

    A knob set is a dict rendered as PON (`k=v;k=v`). Registering one returns
    its index into the kernel's `pon_indirect_table`; equal knob sets of an
    arch share an index. `finalize` then splits every arch's knob sets in two:

      arch-common:    the pairs every knob set registered for that arch has,
                      with the same value;
      hsaco-specific: the rest.

    Each arch's arch-common part is stored once, and is itself an entry of
    `pon_indirect_table`: the arch's first registration reserves its index, so
    it is known before any knob set of that arch is (the generated entry .cc
    names it right away). Its offset, like every other one, is filled in by
    `finalize`, after all knob sets are in.

    The hsaco's `#P` section is `<arch-common>;<hsaco-specific>`, each part's
    keys sorted and an empty part omitted along with its `;`; the runtime joins
    the two views the same way (FlycKernel::invoke) to find the hsaco in its
    aks2. Nothing else may spell the section: `psel_section` is the one source.

    Deterministic as long as registrations are: gen_functionals order.
    '''
    def __init__(self):
        self._index = {}       # (arch, frozen knobs) -> index; (arch, None) -> arch-common index
        self._knobs = {}       # index -> (arch, knob dict); arch-common indices absent
        self._sections = None  # index -> (arch-common, hsaco-specific); set by finalize

    @staticmethod
    def _freeze(knobs):
        return tuple(sorted(knobs.items()))

    def register(self, arch, knobs):
        assert self._sections is None, 'DedupPonRegistry: register() after finalize()'
        common = (arch, None)
        if common not in self._index:
            self._index[common] = len(self._index)
        key = (arch, self._freeze(knobs))
        if key not in self._index:
            self._index[key] = len(self._index)
            self._knobs[self._index[key]] = (arch, dict(knobs))
        return self._index[key]

    def arch_common_index(self, arch):
        return self._index[(arch, None)]

    def finalize(self):
        assert self._sections is None, 'DedupPonRegistry: finalize() twice'
        by_arch = defaultdict(list)
        for arch, knobs in self._knobs.values():
            by_arch[arch].append(knobs)
        common = {}
        for arch, all_knobs in by_arch.items():
            first, *rest = all_knobs
            common[arch] = {k: v for k, v in first.items()
                            if all(k in o and o[k] == v for o in rest)}
        common_text = {arch: render_pon(dict(sorted(c.items()))) for arch, c in common.items()}
        self._sections = {}
        for (arch, frozen), index in self._index.items():
            if frozen is None:
                self._sections[index] = (common_text[arch], None)
            else:
                # `frozen` is sorted by key already.
                specific = {k: v for k, v in frozen if k not in common[arch]}
                self._sections[index] = (common_text[arch], render_pon(specific))

    def psel_section(self, index):
        '''The `#P` section of the hsaco whose knob set has this index.'''
        assert self._sections is not None, 'DedupPonRegistry: psel_section() before finalize()'
        arch_common, specific = self._sections[index]
        assert specific is not None, f'index {index} is an arch-common entry, not a knob set'
        return ';'.join(s for s in (arch_common, specific) if s)

    '''
    NOTE: like StringRegistry, the C code is built here: it is tightly coupled
          with the indices register() returned.
    '''
    def get_data(self):
        '''(pon_indirect_table initializer, packed string literal), in index order.'''
        assert self._sections is not None, 'DedupPonRegistry: get_data() before finalize()'
        strings = StringRegistry()
        offsets = []
        for index in range(len(self._index)):
            arch_common, specific = self._sections[index]
            offsets.append(strings.register(arch_common if specific is None else specific))
        return ', '.join(str(o) for o in offsets), strings.get_data()

'''
Class to register re-used code or objects
'''

class RegistryRepository(object):
    def __init__(self):
        self._subreg_dict = {}

    def _get_registry_with_factory(self, name, factory):
        if name not in self._subreg_dict:
            self._subreg_dict[name] = factory()
        return self._subreg_dict[name]

    def get_string_registry(self, name):
        return self._get_registry_with_factory(name, StringRegistry)

    def get_function_registry(self, name):
        return self._get_registry_with_factory(name, FunctionRegistry)

    def get_signatured_function_registry(self, name):
        return self._get_registry_with_factory(name, SignaturedFunctionRegistry)

    def get_hsaco_registry(self, name):
        return self._get_registry_with_factory(name, HsacoRegistry)

    def get_list_registry(self, name):
        return self._get_registry_with_factory(name, ListRegistry)

    def get_dict_registry(self, name):
        return self._get_registry_with_factory(name, DictRegistry)

    def get_dedup_pon_registry(self, name):
        return self._get_registry_with_factory(name, DedupPonRegistry)

    def get_data(self, name, return_none=False):
        if not return_none:
            return self._subreg_dict[name].get_data()
        if name in self._subreg_dict:
            return self._subreg_dict[name].get_data()
        return None
