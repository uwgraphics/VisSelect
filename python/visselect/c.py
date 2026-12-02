# --- Imports ------------------------------------------------------------------

# standard library
import ctypes
import subprocess
from functools import cache
from pathlib import Path


# --- Importing the C Library --------------------------------------------------

class Objective(ctypes.Structure):
    """
    The Python mirror of the c/objectives.h struct
    """
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_double)),
        ("encoded", ctypes.POINTER(ctypes.c_uint8)),
        ("width", ctypes.c_int64),
        ("constants", ctypes.POINTER(ctypes.c_double)),
        ("scratch", ctypes.POINTER(ctypes.c_int64)),
    ]

# an objective's measure over a subset's members, and the report of an
# improving loss, mirroring c/objectives.h and c/greedy.h
Measure = ctypes.CFUNCTYPE(
    ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
    ctypes.POINTER(Objective))
Report = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_double)


class Loss(ctypes.Structure):
    """
    The Python mirror of the c/loss.h struct
    """
    _fields_ = [
        ("measures", ctypes.POINTER(Measure)),
        ("objectives", ctypes.POINTER(Objective)),
        ("count", ctypes.c_int64),
        ("weights", ctypes.POINTER(ctypes.c_double)),
        ("utopia", ctypes.POINTER(ctypes.c_double)),
        ("nadir", ctypes.POINTER(ctypes.c_double)),
        ("maximum", ctypes.c_int),
    ]


@cache
def library() -> ctypes.CDLL:
    """
    The compiled C library, built from the sources beside the other
    languages at the repository root when it is out of date

    Raises:
        ImportError: If no C compiler is available
    """
    folder = Path(__file__).resolve().parents[2] / "c"
    sources = sorted(folder.glob("*.c"))
    target = folder / "visselect.so"
    stale = (not target.exists()
             or any(target.stat().st_mtime < source.stat().st_mtime
                    for source in sources))
    if stale:
        try:
            subprocess.run(["cc", "-O3", "-shared", "-fPIC",
                            "-o", str(target),
                            *map(str, sources)], check=True)
        except FileNotFoundError:
            raise ImportError("Compiled solves require a C compiler")
    loaded = ctypes.CDLL(str(target))
    loaded.greedy.restype = ctypes.c_int64
    loaded.greedy.argtypes = [
        ctypes.POINTER(Loss),
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        Report, ctypes.POINTER(ctypes.c_double),
    ]
    return loaded

def objective(binding: dict) -> Objective:
    """
    Build the C objective struct from a binding, whose arrays the
    binding must keep alive while the struct is in use

    Args:
        binding: The objective's C binding: its function name and the
            arrays it reads
    """
    pointer = lambda array, kind: (
        array.ctypes.data_as(ctypes.POINTER(kind))
        if array is not None else None)
    data = binding.get("data")
    encoded = binding.get("encoded")
    view = data if data is not None else encoded
    return Objective(
        data=pointer(data, ctypes.c_double),
        encoded=pointer(encoded, ctypes.c_uint8),
        width=view.shape[1],
        constants=pointer(binding.get("constants"), ctypes.c_double),
        scratch=pointer(binding.get("scratch"), ctypes.c_int64),
    )


def loss(description: dict, loaded: ctypes.CDLL) -> Loss:
    """
    Build the C loss struct from a loss's description, holding the
    arrays and structs it points into alive on the struct itself

    Args:
        description: The loss's C description, from Loss.c
        loaded: The compiled library holding the objective functions
    """
    bindings = description["objectives"]
    objectives = (Objective * len(bindings))(
        *[objective(binding) for binding in bindings])
    measures = (Measure * len(bindings))(
        *[Measure((binding["function"], loaded))
          for binding in bindings])
    doubles = lambda array: (
        array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if array is not None else None)
    built = Loss(
        measures=ctypes.cast(measures, ctypes.POINTER(Measure)),
        objectives=ctypes.cast(objectives, ctypes.POINTER(Objective)),
        count=len(bindings),
        weights=doubles(description["weights"]),
        utopia=doubles(description["utopia"]),
        nadir=doubles(description["nadir"]),
        maximum=int(description["maximum"]),
    )
    built._bound = (description, objectives, measures)
    return built
