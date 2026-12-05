"""CPU-only import shims for the qwen4_moe unit tests.

exllamav3 imports its compiled extension (``exllamav3.ext``) and ``triton`` while the package is being imported.
Without CUDA the extension cannot be built, and the code under test (config parsing, the n-gram codec and hash
reference, the GDN norm's torch path) never calls into it. So on a CPU-only host, ``exllamav3.ext`` is stubbed,
and ``triton`` is stubbed only when it is not importable. On a CUDA host nothing is stubbed, so a missing real
module fails loudly.
"""

import importlib.util
import sys
import types

import torch


class _Sink:
    """Attribute and call sink: module-level references resolve; calls return another sink."""

    def __getattr__(self, name):
        return _sink_attr(name)

    def __call__(self, *args, **kwargs):
        return _Sink()

    def __iter__(self):
        return iter(())


def _sink_attr(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _Sink()


def _identity_decorator(*args, **kwargs):
    # @triton.jit and @triton.autotune(...) are both identity decorators for import purposes
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def _stub_module(name, attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    setattr(mod, "__getattr__", _sink_attr)  # PEP 562 module __getattr__
    return mod


def _absent(name):
    # sys.modules first: find_spec() raises for a stand-in that was installed without a __spec__
    return name not in sys.modules and importlib.util.find_spec(name) is None


def install():
    """Install the stand-ins this host needs. Returns the names installed (for the test receipt)."""
    installed = []
    if not torch.cuda.is_available() and "exllamav3.ext" not in sys.modules:
        sys.modules["exllamav3.ext"] = _stub_module("exllamav3.ext", {"exllamav3_ext": _Sink()})
        installed.append("exllamav3.ext")
    if _absent("triton"):
        language = _stub_module("triton.language", {})
        sys.modules["triton"] = _stub_module("triton", {"jit": _identity_decorator,
                                                        "autotune": _identity_decorator, "language": language})
        sys.modules["triton.language"] = language
        installed.append("triton")
    return installed
