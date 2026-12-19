"""Build the TensorRT plan of an exported ONNX in a process that holds no PyTorch model (no robot, no CAN).

On unified-memory machines (RTX Spark) `python -m prism_pi.policy.trt_prefix --export --build` runs out of memory: the PyTorch
model stays loaded while TensorRT builds, in the same pool. Export first, then build here; builder call, settings and file name
are the ones --build uses, so the policy server finds the plan:

  HF_HUB_OFFLINE=1 .venv/bin/python -m prism_pi.policy.trt_prefix --ckpt <ckpt> --export --precision fp16
  HF_HUB_OFFLINE=1 .venv/bin/python -m prism_pi.policy.trt_expert --ckpt <ckpt> --export --precision fp16
  .venv/bin/python tools/build_trt_plan.py trt_cache/*.onnx          # plans that exist already are skipped
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prism_pi.policy import trt_prefix  # noqa: E402  before torch: the package sets an allocator option torch reads when it loads
import torch  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", nargs="+", type=Path)
    cc = "sm%d%d" % torch.cuda.get_device_capability(0)
    for o in ap.parse_args().onnx:
        print(trt_prefix.build_engine(o, o.with_name(f"{o.stem}_{cc}.plan")), flush=True)
