"""Inference side: the persistent policy server, its client, and the server's acceleration stages. No robot access."""
import os

# PyTorch's aarch64 builds allocate CPU tensors with mimalloc, which keeps freed memory: ~8 GB of the host copy stayed resident
# after the model had moved to the GPU, in the same memory pool on an RTX Spark. Return it at once. Must be set before torch is
# imported; x86_64 builds use the system allocator and ignore it.
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
