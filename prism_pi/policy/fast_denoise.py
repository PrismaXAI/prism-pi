"""CUDA-graph replay of the pi0.5 denoising step (policy server only; the model file is untouched).

Why: one denoising step of the 300M action expert is ~1 ms of GPU work but ~8.6 ms wall time in eager mode
(deepcopy of the 18-layer KV cache, per-layer cache concatenation, hundreds of small kernel launches). Ten steps
per inference = ~86 ms of mostly overhead. A captured CUDA graph replays the whole step's kernel sequence in one go.

How: `GraphedDenoiser.sample_actions` mirrors `PI05FlowMatching.sample_actions` (prefix forward once, then the
step loop with the RTC processor) but the step is `denoise_step` captured once for batch size 1 with STATIC
buffers: the prefix KV cache is copied into fixed tensors after every prefix forward, x_t / timestep are copied
in before each replay. Any shape or capture problem falls back to the eager path. Works with RTC guidance because
LeRobot's guidance only back-propagates through `x1_t = x_t - t * v_t` (v_t is computed before x_t requires
grad), so no autograd through the network is needed; parameters are set to requires_grad=False for the same reason.
Verified 2026-09-21: max |Δ| vs eager 0 rad (same seed), step 8.6 -> ~1.7 ms.
"""
import contextlib
import os
import time as _time

import torch
from transformers.cache_utils import DynamicCache

import math

from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks


def drop_lm_heads(policy, log=print):
    """pi0.5 inference reads hidden states, never logits: the two 257k-vocabulary output projections in the checkpoint
    (PaliGemma 527M parameters, action expert 263M) are dead weight. The PaliGemma one is tied to the token embedding
    (dropping it frees nothing, the embedding stays); the expert's is a free-standing matrix: 0.5 GiB in bf16, 1 GiB in
    fp32. Call it before the model is moved to the GPU."""
    pwe = policy.model.paligemma_with_expert
    freed = 0
    emb = pwe.paligemma.model.language_model.embed_tokens.weight
    for owner in (pwe.paligemma, pwe.gemma_expert):
        head = getattr(owner, "lm_head", None)
        if head is None:
            continue
        if head.weight.data_ptr() != emb.data_ptr():
            freed += head.weight.numel()
        owner.lm_head = None
    log(f"[fast_denoise] dropped the unused LM heads ({freed / 1e6:.0f}M free-standing parameters)")


@contextlib.contextmanager
def _lean_load():
    """Unified-memory machines (RTX Spark / DGX Spark class): CPU and GPU share one pool, and the stock load peaks above
    32 GB, so it OOMs a 32 GB laptop. Two changes, neither of which alters a loaded weight:
      - random initialisation is skipped. LeRobot builds the Gemma / SigLIP stacks twice in fp32 (~24 GB) and fills them
        with random numbers the checkpoint then overwrites; untouched pages are never committed.
      - load_file returns tensors backed by a read-only mapping of the file instead of a 16.6 GB copy in anonymous RAM.
    Only used when the GPU is integrated; discrete GPUs keep the stock path."""
    import json
    import mmap
    import struct
    import warnings

    import safetensors.torch as st
    import transformers.initialization as hf_init
    real = st.load_file
    # only the RANDOM initialisers: zeros_ / ones_ / copy_ also fill buffers the checkpoint does not hold (rotary tables)
    rand = ("normal_", "uniform_", "trunc_normal_", "xavier_normal_", "xavier_uniform_", "kaiming_normal_", "kaiming_uniform_",
            "lecun_normal_", "orthogonal_")
    saved = [(mod, n, getattr(mod, n)) for mod in (torch.nn.init, hf_init) for n in rand if hasattr(mod, n)]
    types = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "F64": torch.float64,
             "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8, "BOOL": torch.bool}

    def load_file(filename, device="cpu"):
        with open(filename, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        header.pop("__metadata__", None)
        out = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # "buffer is not writable": the tensors are only copied from
            for k, v in header.items():
                a, b = v["data_offsets"]
                dt = types[v["dtype"]]
                out[k] = (torch.frombuffer(buf, dtype=dt, count=(b - a) // dt.itemsize, offset=8 + n + a) if b > a
                          else torch.empty(0, dtype=dt)).reshape(v["shape"])
        return out

    st.load_file = load_file
    for mod, n, _ in saved:
        setattr(mod, n, lambda tensor, *a, **k: tensor)
    try:
        yield
    finally:
        st.load_file = real
        for mod, n, f in saved:
            setattr(mod, n, f)


def load_policy_on_host(ckpt: str, bf16: bool = True, log=print):
    """PI05Policy.from_pretrained with the model built, filled and (bf16=True) cast in HOST RAM, LM heads dropped;
    returned on the CPU, in eval mode: move it with .to("cuda") once the GPU holds nothing it would collide with.
    PI05Policy.__init__ moves the freshly initialised model to config.device before the weights are even read, which
    used to put the fp32 model (16.6 GB) on the GPU. Built in bf16 (LeRobot keeps SigLIP and the norms fp32 at
    construction; the full cast afterwards rounds every weight fp32 -> bf16 exactly once, bit-identical to casting a
    loaded fp32 model), so the host peak is ~24 GB (state dict + model) instead of 33."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    saved_device, saved_dtype = cfg.device, cfg.dtype
    cfg.device = "cpu"
    if bf16:
        cfg.dtype = "bfloat16"
    integrated = torch.cuda.is_available() and torch.cuda.get_device_properties(0).is_integrated
    with _lean_load() if integrated else contextlib.nullcontext():
        policy = PI05Policy.from_pretrained(ckpt, config=cfg)
    policy.config.device, policy.config.dtype = saved_device, saved_dtype   # as saved: the processors read config.device
    drop_lm_heads(policy, log)
    if bf16:
        policy.to(torch.bfloat16)
    return policy.eval()


class GpuWait:
    """Wait for the GPU at the end of an inference without wasting the power limit that CPU and GPU share on an integrated GPU.

    torch.cuda.synchronize() spins a CPU core at full clock (about 8 W on an RTX Spark). Here the thread sleeps between polls and
    spins only for the last SPIN seconds of the previous wait's duration, because a core that just slept runs the code after the
    wait several ms slower. For the same reason the thread stays on the fast cores: once it sleeps, the scheduler moves it to a
    slow one. (CUDA's own blocking wait costs about 20 ms per inference.) Discrete GPUs: plain synchronize, no pinning."""
    SPIN = 5e-3

    def __init__(self):
        self.last = 0.0
        self.integrated = bool(torch.cuda.get_device_properties(0).is_integrated)
        self.fast_cores = self._fast_cores() if self.integrated else set()

    @staticmethod
    def _fast_cores():
        try:
            cap = {c: int(open(f"/sys/devices/system/cpu/cpu{c}/cpu_capacity").read()) for c in os.sched_getaffinity(0)}
        except (OSError, ValueError):
            return set()
        return {c for c in cap if cap[c] == max(cap.values())} if len(set(cap.values())) > 1 else set()

    def pin(self):
        """Keep the calling thread on the fast cores (of those it was allowed to use when the model was loaded)."""
        if self.fast_cores and os.sched_getaffinity(0) != self.fast_cores:
            os.sched_setaffinity(0, self.fast_cores)

    def __call__(self):
        if not self.integrated:
            torch.cuda.synchronize(); return
        t0 = _time.perf_counter()
        ev = torch.cuda.Event(); ev.record()
        while _time.perf_counter() - t0 < self.last - self.SPIN and not ev.query():
            _time.sleep(1e-4)
        torch.cuda.synchronize()
        self.last = _time.perf_counter() - t0


@contextlib.contextmanager
def _const_tensors():
    """embed_suffix builds its attention-mask constant with torch.tensor(<python list>) -> a synchronous H2D copy,
    which is illegal inside CUDA-graph capture. Serve such constants from a cache (created outside capture)."""
    cache = {}
    real = torch.tensor

    def fake(data, *a, **k):
        if isinstance(data, (list, tuple)) and str(k.get("device", "")).startswith("cuda"):
            key = (tuple(data), str(k.get("dtype")), str(k.get("device")))
            if key not in cache:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("constant not pre-cached before capture")
                cache[key] = real(data, *a, **k)
            return cache[key]
        return real(data, *a, **k)

    torch.tensor = fake
    try:
        yield
    finally:
        torch.tensor = real


class GraphedDenoiser:
    def __init__(self, policy):
        self.policy = policy
        self.m = policy.model
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.graph = None
        self.ok = True
        self.n_replays = 0
        self.trt = None        # optional TensorRT image encoder (trt_vision.TRTImageEncoder): all 3 images in one call
        self.trt_lm = None     # optional TensorRT Gemma prefix (trt_prefix.TRTPrefix): the 18-layer pass that fills the KV cache
        self.trt_expert = None  # optional TensorRT action expert (trt_expert.TRTExpert): one engine call per denoising step
        self.offloaded = {}     # stage -> PyTorch modules parked in host RAM while an engine serves (policy_server fills it)

    def restore(self, stage: str, why: str, drop_engine: bool = False):
        """Bring a stage's PyTorch modules back to the GPU (the policy server parks the twins of confirmed engines in
        host RAM, see policy_server._offload_replaced); drop_engine also retires the engine for all later requests."""
        if drop_engine:
            setattr(self, {"vision": "trt", "prefix": "trt_lm"}[stage], None)
        mods = self.offloaded.pop(stage, None)
        if mods:
            t0 = _time.perf_counter()
            for mod in mods:
                mod.to("cuda")
            torch.cuda.synchronize()
            print(f"[fast_denoise] {stage}: PyTorch weights back on the GPU ({why}, {_time.perf_counter() - t0:.1f} s)", flush=True)

    def _const(self, key, make):
        """Small constant tensors kept on the GPU (read-only: they are shared between inferences)."""
        c = self.__dict__.setdefault("_consts", {})
        if key not in c:
            c[key] = make()
        return c[key]

    def _rtc_inputs(self, x, left, kwargs):
        """RTC guidance inputs on the GPU without a blocking copy: previous chunk zero-padded to x's shape, prefix weights (S,)."""
        rp = self.m.rtc_processor
        left = left if left.dim() == 3 else left.unsqueeze(0)
        eh = kwargs.get("execution_horizon")
        eh = min(rp.rtc_config.execution_horizon if eh is None else eh, left.shape[1])
        delay, S, A = kwargs.get("inference_delay"), x.shape[1], x.shape[2]
        prev = torch.zeros(x.shape[0], S, A, device=x.device)
        prev[:, : left.shape[1], : left.shape[2]] = left[:, :S, :A]
        return prev, self._const(("w", int(delay), int(eh), S), lambda: rp.get_prefix_weights(delay, eh, S).to(x.device))

    def embed_prefix(self, images, img_masks, tokens, masks):
        """PI05FlowMatching.embed_prefix with the image loop replaced by one batched TensorRT call."""
        m = self.m
        if self.trt is None or len(images) != self.trt.batch or images[0].shape[0] != 1:   # the engine takes one observation
            self.restore("vision", "eager image embedding needed" if self.trt is None else "batched request")
            return m.embed_prefix(images, img_masks, tokens, masks)
        try:
            feats = self.trt(images)
        except Exception as e:   # never fail an inference over an engine
            print(f"[fast_denoise] TensorRT vision failed, eager SigLIP from now on: {e!r}", flush=True)
            self.restore("vision", "engine failure", drop_engine=True)
            return m.embed_prefix(images, img_masks, tokens, masks)
        embs, pad_masks, att = [], [], []
        for f, img_mask in zip(feats, img_masks):
            f = f.to(tokens.device)
            bsize, n = f.shape[:2]
            embs.append(f); pad_masks.append(img_mask[:, None].expand(bsize, n)); att += [0] * n
        lang = m.paligemma_with_expert.embed_language_tokens(tokens)
        lang = lang * math.sqrt(lang.shape[-1])
        embs.append(lang.to(embs[0].dtype)); pad_masks.append(masks); att += [0] * lang.shape[1]
        embs = torch.cat(embs, dim=1); pad_masks = torch.cat(pad_masks, dim=1)
        # cached on the GPU: creating it here is a blocking copy, i.e. a CPU core spinning until the vision engine is done
        att = self._const(("att", len(att)), lambda: torch.tensor(att, dtype=torch.bool, device=pad_masks.device))[None, :].expand(pad_masks.shape[0], -1)
        return embs, pad_masks, att

    # ---- static buffers + capture ----
    def _capture(self, prefix_pad_masks, pkv, x_t):
        m = self.m
        self.s_ppm = prefix_pad_masks.clone()
        self.s_cache = DynamicCache()
        for i, layer in enumerate(pkv.layers):
            self.s_cache.update(layer.keys.clone(), layer.values.clone(), i)
        self.s_x = x_t.clone()
        self.s_t = torch.ones(x_t.shape[0], dtype=torch.float32, device=x_t.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with _const_tensors():   # one context: the warm-up fills the constant cache the capture then reads
            with torch.cuda.stream(side), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(3):   # warm-up (allocator, autotune) before capture
                    m.denoise_step(prefix_pad_masks=self.s_ppm, past_key_values=self.s_cache, x_t=self.s_x, timestep=self.s_t)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                self.s_out = m.denoise_step(prefix_pad_masks=self.s_ppm, past_key_values=self.s_cache, x_t=self.s_x, timestep=self.s_t)
        self.shape = (tuple(prefix_pad_masks.shape), tuple(x_t.shape), tuple(pkv.layers[0].keys.shape))

    def _load_cache(self, prefix_pad_masks, pkv):
        self.s_ppm.copy_(prefix_pad_masks)
        for i, layer in enumerate(pkv.layers):
            self.s_cache.layers[i].keys.copy_(layer.keys)
            self.s_cache.layers[i].values.copy_(layer.values)

    def _step(self, x_t, t):
        self.s_x.copy_(x_t)
        self.s_t.fill_(float(t))
        self.graph.replay()
        self.n_replays += 1
        return self.s_out.clone()

    # ---- drop-in for PI05FlowMatching.sample_actions ----
    @torch.no_grad()
    def sample_actions(self, images, img_masks, tokens, masks, noise=None, num_steps=None, **kwargs):
        m = self.m
        if num_steps is None:
            num_steps = m.config.num_inference_steps
        bsize = tokens.shape[0]
        device = tokens.device
        # LeRobot's _preprocess_images puts the image masks (and padded missing cameras) on the device of the model's
        # FIRST parameter, a SigLIP weight, which may be parked in host RAM (policy_server._offload_replaced)
        images = [im.to(device) for im in images]
        img_masks = [mk.to(device) for mk in img_masks]
        if noise is None:
            noise = m.sample_noise((bsize, m.config.chunk_size, m.config.max_action_dim), device)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = m._prepare_attention_masks_4d(prefix_att_2d_masks)
        use_trt_expert = self.trt_expert is not None and bsize == 1 and prefix_embs.shape[1] == self.trt_expert.L
        prefix_done = False
        if self.trt_lm is not None and bsize == 1 and prefix_embs.shape[1] == self.trt_lm.L:
            # with a TensorRT expert of the same dtype the KV cache stays in the prefix engine's buffers (no PyTorch copy)
            direct = use_trt_expert and self.trt_lm.dt == self.trt_expert.dt
            try:
                past_key_values = self.trt_lm(prefix_embs, prefix_att_2d_masks_4d, prefix_position_ids, as_cache=not direct)
                prefix_done = True
            except Exception as e:   # never fail an inference over an engine
                print(f"[fast_denoise] TensorRT prefix failed, eager Gemma from now on: {e!r}", flush=True)
                self.restore("prefix", "engine failure", drop_engine=True)
            if prefix_done and use_trt_expert:
                self.trt_expert.load(prefix_pad_masks, past_key_values, self.trt_lm)
        if not prefix_done:
            self.restore("prefix", "eager prefix pass needed" if self.trt_lm is None else "batched request")
            m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, past_key_values = m.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d, position_ids=prefix_position_ids, past_key_values=None,
                inputs_embeds=[prefix_embs, None], use_cache=True)
            if use_trt_expert:
                self.trt_expert.load(prefix_pad_masks, past_key_values)

        x_t = noise
        if use_trt_expert and hasattr(self.trt_expert, "sample") and not (m.rtc_processor is not None and m.rtc_processor.is_debug_enabled()):
            # an expert backend that runs the whole denoising loop itself (mx_expert.MXExpert: one CUDA graph, RTC prefix
            # guidance in closed form); prev-chunk padding, horizon clamp and prefix weights as RTCProcessor.denoise_step
            prev, w, mg = None, None, 0.0
            left = kwargs.get("prev_chunk_left_over")
            if m._rtc_enabled() and left is not None:
                rp = m.rtc_processor
                prev, w = self._rtc_inputs(noise, left, kwargs)
                prev = prev[0]; mg = float(rp.rtc_config.max_guidance_weight)
            try:
                return self.trt_expert.sample(noise, num_steps, prev, w, mg)
            except Exception as e:   # never fail an inference over an engine
                print(f"[fast_denoise] expert loop failed, stepping the PyTorch expert from now on: {e!r}", flush=True)
                self.trt_expert = None; use_trt_expert = False
                if not prefix_done or not isinstance(past_key_values, DynamicCache):
                    self.restore("prefix", "PyTorch expert needs a KV cache")
                    m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
                    _, past_key_values = m.paligemma_with_expert.forward(
                        attention_mask=prefix_att_2d_masks_4d, position_ids=prefix_position_ids, past_key_values=None,
                        inputs_embeds=[prefix_embs, None], use_cache=True)
        use_graph = self.ok and bsize == 1 and not use_trt_expert
        if use_graph:
            try:
                shape = (tuple(prefix_pad_masks.shape), tuple(x_t.shape), tuple(past_key_values.layers[0].keys.shape))
                if self.graph is None or shape != self.shape:
                    self._capture(prefix_pad_masks, past_key_values, x_t)
                self._load_cache(prefix_pad_masks, past_key_values)
            except Exception as e:   # never fail an inference over the fast path
                print(f"[fast_denoise] capture failed, eager fallback: {e!r}", flush=True)
                self.ok = False
                use_graph = False

        left = kwargs.get("prev_chunk_left_over")
        debug_rtc = m._rtc_enabled() and m.rtc_processor.is_debug_enabled()      # records every step: LeRobot's own code
        guided = m._rtc_enabled() and left is not None and not debug_rtc
        if guided:          # LeRobot uploads weights and padding at every step, each time waiting for the GPU with a spinning core
            from prism_pi.policy.mx_expert import MXExpert
            prev, w = self._rtc_inputs(noise, left, kwargs); mg = float(m.rtc_processor.rtc_config.max_guidance_weight)
        # The launches of about three TensorRT expert steps fill the GPU's command queue, and the next launch then spins a CPU core
        # until there is room. Where that costs GPU power (see GpuWait), stay two steps ahead of the GPU and sleep instead.
        done = [torch.cuda.Event() for _ in range(num_steps)] if torch.cuda.get_device_properties(0).is_integrated else None
        dt = -1.0 / num_steps
        for step in range(num_steps):
            if done and step >= 2:
                while not done[step - 2].query():
                    _time.sleep(1e-4)
            time = 1.0 + step * dt
            if use_trt_expert:
                def denoise_step_partial_call(input_x_t, _t=time):
                    return self.trt_expert.step(input_x_t, _t)
            elif use_graph:
                def denoise_step_partial_call(input_x_t, _t=time):
                    return self._step(input_x_t, _t)
            else:
                time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)

                def denoise_step_partial_call(input_x_t, current_timestep=time_tensor):
                    return m.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values,
                                          x_t=input_x_t, timestep=current_timestep)

            if debug_rtc:
                v_t = m.rtc_processor.denoise_step(
                    x_t=x_t, prev_chunk_left_over=left, inference_delay=kwargs.get("inference_delay"),
                    time=time, original_denoise_step_partial=denoise_step_partial_call, execution_horizon=kwargs.get("execution_horizon"))
            else:
                v_t = denoise_step_partial_call(x_t)
                if guided:
                    # RTCProcessor.denoise_step in closed form: its autograd correction d(x1)/d(x_t) applied to err is err itself
                    err = (prev - (x_t - time * v_t)) * w[None, :, None]
                    v_t = v_t - MXExpert._guidance_weight(time, mg) * err
            x_t = x_t + dt * v_t
            if done:
                done[step].record()
        return x_t


def install(policy) -> GraphedDenoiser:
    """Route policy.model.sample_actions through the graphed denoiser."""
    gd = GraphedDenoiser(policy)
    policy.model.sample_actions = gd.sample_actions
    return gd
