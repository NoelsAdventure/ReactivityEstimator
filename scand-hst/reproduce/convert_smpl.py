"""Convert the registered SMPL neutral model (SMPL_NEUTRAL.pkl from smpl.is.tue.mpg.de, v1.0.0, pickled with `chumpy` arrays) into a chumpy-free
pickle of plain numpy/scipy objects that 4D-Humans (HMR 2.0) loads, at ~/.cache/4DHumans/data/smpl/SMPL_NEUTRAL.pkl.
chumpy does not install on current numpy, so this unpickles with a tiny stand-in class that keeps each chumpy array's values.
Usage: python scand-hst/reproduce/convert_smpl.py <path/to/downloaded/SMPL_NEUTRAL.pkl> [out.pkl]"""
import pickle, sys, types
from pathlib import Path

import numpy as np


class _Ch:  # stand-in for chumpy.ch.Ch: the pickled state holds the values under 'x' (or 'a' for some subclasses)
    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"x": state})

    def value(self):
        for k in ("x", "a", "_x"):
            if k in self.__dict__ and self.__dict__[k] is not None:
                v = self.__dict__[k]; return v.value() if isinstance(v, _Ch) else np.asarray(v)
        raise ValueError(f"no array in chumpy object with keys {list(self.__dict__)}")


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"): return _Ch
        return super().find_class(module, name)


def convert(src, dst):
    with open(src, "rb") as f: d = _Unpickler(f, encoding="latin1").load()
    out = {k: (v.value() if isinstance(v, _Ch) else v) for k, v in d.items()}
    dst = Path(dst).expanduser(); dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f: pickle.dump(out, f)
    return out


if __name__ == "__main__":
    src = sys.argv[1]; dst = sys.argv[2] if len(sys.argv) > 2 else "~/.cache/4DHumans/data/smpl/SMPL_NEUTRAL.pkl"
    out = convert(src, dst)
    print("wrote", Path(dst).expanduser(), {k: getattr(v, "shape", type(v).__name__) for k, v in out.items()})
