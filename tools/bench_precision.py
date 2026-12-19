"""Latency / precision benchmark of the policy server's inference path, one configuration per process. No robot, no CAN.

The configuration is whatever the YAM_TRT_* variables say (as for the server); this loads the same PolicyHost in-process:
  YAM_TRT_PRECISION=fp16 YAM_TRT_EXPERT=1 HF_HUB_OFFLINE=1 .venv/bin/python tools/bench_precision.py run --ckpt <ckpt> --obs obs.npz --out fp16.npz
  ... run --ckpt <ckpt> --obs obs.npz --out ref.npz --reference       # pure fp32 eager PyTorch (the accuracy reference)
  .venv/bin/python tools/bench_precision.py compare --ref ref.npz fp16.npz ...

obs.npz: frames (N, 3, 400, 640, 3) uint8 [high, left_wrist, right_wrist], state (N, 14).
Latency = PolicyHost.infer's own latency_s (images in -> absolute actions out), RTC on as the executor does it: the tail of
the previous chunk from tick 25 on, horizon 20, delay 4. Stage times come from a separate pass with a CUDA sync around
every stage, so they do not disturb the latency figures. Accuracy = same observation, same noise seed, RTC off.
"""
import argparse, json, os, subprocess, sys, threading, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
CAMS = ("high", "left_wrist", "right_wrist")


class GpuSampler(threading.Thread):
    """SM clock (MHz), power (W), temperature (C) every 0.5 s while the latency loop runs."""

    def __init__(self):
        super().__init__(daemon=True); self.rows = []; self.stop = False

    def run(self):
        while not self.stop:
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout
                self.rows.append([float(x) if x.strip().replace(".", "").isdigit() else np.nan for x in o.strip().split(",")])
            except Exception:
                pass
            time.sleep(0.5)


def run(a):
    from prism_pi.policy import server   # before torch: the package sets an allocator option that torch reads when it loads
    import torch
    d = np.load(a.obs); frames, states = d["frames"], d["state"]; N = len(states)
    if a.exact_rope:        # diagnostic: undo the bf16 rounding of the rotary frequency tables (policy.to(bfloat16) casts those buffers too)
        from prism_pi.policy import fast_denoise as fd
        orig = fd.load_policy_on_host

        def load_exact(*x, **k):
            p = orig(*x, **k); pwe = p.model.paligemma_with_expert
            for lm in (pwe.paligemma.model.language_model, pwe.gemma_expert.model):
                r = lm.rotary_emb; r.inv_freq = r.compute_default_rope_parameters(lm.config, "cpu")[0].float()
            return p
        fd.load_policy_on_host = load_exact
    h = server.PolicyHost()
    if a.reference:
        server.TRT_VISION = server.TRT_PREFIX = server.TRT_EXPERT = False
        h.load(a.ckpt, "fp32"); h.fast.ok = False          # the CUDA-graph step is captured under bf16 autocast: step eagerly
    else:
        h.load(a.ckpt, "bf16")
    f = h.fast
    name = lambda e, p: "pytorch-bf16" if e is None else f"{type(e).__name__}-{p}"
    cfg = dict(vision=name(f.trt, server.TRT_PRECISION), prefix=name(f.trt_lm, server.TRT_PREFIX_PRECISION),
               expert=name(f.trt_expert, server.TRT_EXPERT_PRECISION)) if not a.reference else dict(reference="fp32 eager")
    print("ACTIVE", json.dumps(cfg), flush=True)
    obs = [({c: frames[i, j] for j, c in enumerate(CAMS)}, states[i]) for i in range(N)]
    chunks = np.stack([h.infer(*obs[i], a.task, seed=i)["chunks"][0] for i in range(N)])
    out = dict(chunks=chunks, cfg=json.dumps(cfg), meta=json.dumps(h.meta))
    if a.reference:
        out["chunks_seed2"] = np.stack([h.infer(*obs[i], a.task, seed=1000 + i)["chunks"][0] for i in range(N)])
    else:
        req = lambda i: h.infer(*obs[i % N], a.task, rtc={"prev_abs": chunks[i % N][25:], "delay": 4, "horizon": 20})
        for i in range(10):
            req(i)
        smp = GpuSampler(); smp.start()
        lat = np.array([req(i)["latency_s"] for i in range(a.n)]) * 1000
        smp.stop = True
        paced = []
        for i in range(a.paced):                # the executor's rhythm: one request every 25 ticks at 30 Hz, GPU idle in between
            t = time.perf_counter(); paced.append(req(i)["latency_s"] * 1000); time.sleep(max(0, 25 / 30 - (time.perf_counter() - t)))
        out["paced"] = np.array(paced)
        if paced:
            print(f"PACED n={a.paced} median {np.median(paced):.1f} p90 {np.percentile(paced, 90):.1f} max {max(paced):.1f} ms", flush=True)
        # stage pass: sync before and after every stage
        acc = {"vision": [], "prefix": [], "model": []}

        def timed(fn, key):
            def w(*x, **k):
                torch.cuda.synchronize(); t = time.perf_counter(); r = fn(*x, **k); torch.cuda.synchronize()
                acc[key].append((time.perf_counter() - t) * 1000); return r
            return w
        f.embed_prefix = timed(f.embed_prefix, "vision")                    # SigLIP x3 + prompt embedding
        if f.trt_lm is not None:
            eng = f.trt_lm

            class P:                                                        # the engine is called as an object
                def __getattr__(self, k): return getattr(eng, k)
                __call__ = staticmethod(timed(eng.__call__, "prefix"))
            f.trt_lm = P()
        else:
            pwe = f.m.paligemma_with_expert; pwe.forward = timed(pwe.forward, "prefix")
        tm = []
        for i in range(40):
            n0 = len(acc["prefix"]); r = req(i); tm.append(r["timing_ms"]); del acc["prefix"][n0 + 1:]   # keep the prefix pass only
        st = {k: float(np.median(v)) for k, v in acc.items() if v}
        mdl = float(np.median([t["model"] for t in tm]))
        st.update(model=mdl, denoise=mdl - st["vision"] - st["prefix"], pre_post=float(np.median([t["prep"] + t["pre"] + t["post"] for t in tm])))
        out.update(lat=lat, stages=json.dumps(st), gpu=np.array(smp.rows, float))
        p = np.percentile(lat, [50, 90, 99])
        g = np.nanmedian(out["gpu"], 0) if len(smp.rows) else [np.nan] * 3
        print(f"LATENCY n={a.n} median {p[0]:.1f} p90 {p[1]:.1f} p99 {p[2]:.1f} max {lat.max():.1f} ms | stages {st} | SM {g[0]:.0f} MHz {g[1]:.1f} W {g[2]:.0f} C", flush=True)
    np.savez(a.out, **out)


def compare(a):
    ref = np.load(a.ref)
    e = lambda x, y: np.abs(x - y)[..., ARM].max((1, 2))                    # per-chunk maximum over the arm joints, rad
    q = lambda v: f"{np.median(v):.4f} / {np.percentile(v, 90):.4f} / {v.max():.4f}"
    print(f"{'seed-to-seed spread (fp32)':34s} err med/p90/max {q(e(ref['chunks'], ref['chunks_seed2']))} rad")
    for fn in a.files:
        d = np.load(fn); l = d["lat"]; s = json.loads(str(d["stages"])); g = np.nanmedian(d["gpu"], 0)
        bad = int((~np.isfinite(d["chunks"])).any((1, 2)).sum())
        print(f"{Path(fn).stem:34s} err med/p90/max {q(e(d['chunks'], ref['chunks']))} rad, non-finite {bad} | median {np.median(l):6.1f} paced {np.median(d["paced"]) if "paced" in d and len(d["paced"]) else float("nan"):6.1f} p99 {np.percentile(l, 99):6.1f} ms | "
              f"vision {s['vision']:.1f} prefix {s['prefix']:.1f} denoise {s['denoise']:.1f} other {s['pre_post']:.1f} | SM {g[0]:.0f} MHz {g[1]:.0f} W {g[2]:.0f} C | {d['cfg']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--ckpt", required=True); r.add_argument("--obs", required=True); r.add_argument("--out", required=True)
    r.add_argument("--task", default="Pick and place various fruits into containers"); r.add_argument("--n", type=int, default=100); r.add_argument("--paced", type=int, default=30); r.add_argument("--exact-rope", action="store_true"); r.add_argument("--reference", action="store_true")
    c = sp.add_parser("compare"); c.add_argument("--ref", required=True); c.add_argument("files", nargs="+")
    a = ap.parse_args(); {"run": run, "compare": compare}[a.cmd](a)
