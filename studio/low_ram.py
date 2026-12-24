"""Experimental single-use worker. Never run this inside a persistent server."""
if __name__ != "__main__":
    raise ImportError("Run via python -m studio.runner --low-ram")

import gc
import os
import runpy
import sys
import time

# The parent passes an explicit, trusted WanGP working directory.
WGP_DIR = os.getcwd()
os.chdir(WGP_DIR)
sys.path.insert(0, WGP_DIR)
sys.argv = [os.path.join(WGP_DIR, "wgp.py")] + sys.argv[1:]

import psutil  # noqa: E402

PROC = psutil.Process()
OWNER = {}


def _log(msg):
    print(f"[LOW-RAM] {msg}", flush=True)


def _mem():
    vm = psutil.virtual_memory()
    mi = PROC.memory_info()
    return dict(used_gib=round((vm.total - vm.available) / 2 ** 30, 2), ram_pct=vm.percent,
                rss_gib=round(mi.rss / 2 ** 30, 2), private_or_vms_gib=round(getattr(mi, "private", mi.vms) / 2 ** 30, 2))


def _leaves(t):
    if hasattr(t, "__tensor_flatten__"):
        names, _ = t.__tensor_flatten__()
        out = []
        for n in names:
            out.extend(_leaves(getattr(t, n)))
        return out
    return [t]


def _free_module(mod, label):
    import torch
    from mmgp import offload
    if mod is None:
        _log(f"[{label}] missing, skipped")
        return
    t0 = time.time()
    before = _mem()
    obj = getattr(offload, "last_offload_obj", None)
    model_id = None
    mapped_ranges = []
    if obj is not None and getattr(obj, "models", None):
        for k, m in obj.models.items():
            if m is mod:
                model_id = k
        try:
            obj.unload_all()
        except Exception as e:  # noqa: BLE001
            _log(f"[{label}] unload_all warning: {type(e).__name__}: {e}")
        if model_id is not None:
            for entry in [e for e in obj.blocks_of_modules if e.split("/", 1)[0] == model_id]:
                try:
                    mapped_ranges.extend(obj._mapped_pages(entry))
                except Exception as e:  # noqa: BLE001
                    _log(f"[{label}] mapped page lookup warning ({entry}): {type(e).__name__}")
    mapped_bytes = sum(e - s for s, e in mapped_ranges)
    try:
        offload._drop_mapped_pages(mapped_ranges)
    except Exception as e:  # noqa: BLE001
        _log(f"[{label}] page release warning: {type(e).__name__}: {e}")
    freed, failed, seen = 0, 0, set()
    for t in list(mod.parameters()) + list(mod.buffers()):
        base = t.data if isinstance(t, torch.nn.Parameter) else t
        for leaf in _leaves(base):
            if not isinstance(leaf, torch.Tensor) or leaf.device.type != "cpu":
                continue
            st = leaf.untyped_storage()
            key = st.data_ptr()
            if key in seen or st.nbytes() == 0:
                continue
            seen.add(key)
            n = st.nbytes()
            try:
                st.resize_(0)
                freed += n
            except Exception:  # noqa: BLE001
                failed += 1
    gc.collect()
    try:
        from mmgp.allocator import ram
        ram.release()
    except Exception:  # noqa: BLE001
        pass
    after = _mem()
    _log(f"{label}: {model_id}, mapped bytes={mapped_bytes}, released bytes={freed}, "
         f"skipped={failed}, elapsed={time.time()-t0:.2f}s, before={before}, after={after}")


def _install():
    from shared.utils import text_encoder_cache as tec
    orig = tec.TextEncoderCache.encode
    tstate = {"done": False}

    def encode(self, encode_fn, prompts, device=None, *a, **k):
        res = orig(self, encode_fn, prompts, device, *a, **k)
        if not tstate["done"]:
            owner = None
            for cell in (getattr(encode_fn, "__closure__", None) or []):
                v = cell.cell_contents
                if hasattr(v, "text_encoder"):
                    owner = v
            if owner is not None:
                tstate["done"] = True
                OWNER["obj"] = owner
                try:
                    te = getattr(owner, "text_encoder", None)
                    _free_module(getattr(te, "model", te), "T5")
                except Exception as e:  # noqa: BLE001
                    _log(f"T5 release skipped: {type(e).__name__}: {e}")
                # Allow the mapped pages to be released between blocks.
                for attr in ("model", "model2"):
                    m = getattr(owner, attr, None)
                    if m is not None:
                        m._mm_pinned_pool = False
                        _log(f"[{attr}] allow page release (_mm_pinned_pool=False)")
        return res

    tec.TextEncoderCache.encode = encode
    _log("hook installed (TextEncoderCache.encode)")

    from models.wan.modules import vae2_2
    vstate = {"done": False}

    def wrap(name):
        orig_m = getattr(vae2_2.Wan2_2_VAE, name)

        def inner(self, *a, **k):
            tile = int(os.environ["STUDIO_TILE"])
            if tile not in (128, 384):
                raise ValueError("Invalid tile")
            if k.get("tile_size") and int(k["tile_size"]) > 0:
                k["tile_size"] = tile
            elif "tile_size" not in k and len(a) >= 2 and a[1] and int(a[1]) > 0:
                a = (a[0], tile) + tuple(a[2:])
            if not vstate["done"] and "obj" in OWNER:
                vstate["done"] = True
                try:
                    _free_module(getattr(OWNER["obj"], "model", None), "transformer")
                    if getattr(OWNER["obj"], "model2", None) is not None:
                        _free_module(OWNER["obj"].model2, "transformer2")
                except Exception as e:  # noqa: BLE001
                    _log(f"transformer release skipped: {type(e).__name__}: {e}")
            return orig_m(self, *a, **k)

        setattr(vae2_2.Wan2_2_VAE, name, inner)

    wrap("decode")
    wrap("decode_to_cpu_uint8")
    _log("hook installed (Wan2_2_VAE.decode / decode_to_cpu_uint8)")


from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio.runner import plan

job = Path(sys.argv[sys.argv.index("--process") + 1])
plan(job, True, int(os.environ["STUDIO_TILE"]))
_install()
runpy.run_path(os.path.join(WGP_DIR, "wgp.py"), run_name="__main__")
