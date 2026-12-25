"""Run the CPU float32 baseline with python3 benchmarks/benchmark_pytorch.py."""

import os
from statistics import median

# Set thread limits before loading numerical libraries, including Accelerate on macOS.
for variable in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from torch.utils.benchmark import Timer


M, K, N = 128, 512, 1536
REPETITIONS = 5


def random_matrix(rng, rows, cols):
    # Match std::mt19937 and the float32 mapping used by Apple libc++.
    # PyTorch's uniform_ produces a different sequence with the same seed.
    bits = rng.randint(0, 2**32, size=(rows, cols), dtype=np.uint32)
    unit = bits.astype(np.float32) / np.float32(2**32)
    return torch.from_numpy(2 * unit - 1)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"PyTorch {torch.__version__} | CPU float32 | 1 thread | ({M}, {K}) @ ({K}, {N})")

    rng = np.random.RandomState(42)
    a = random_matrix(rng, M, K)
    b = random_matrix(rng, K, N)
    output = torch.empty((M, N), dtype=torch.float32, device="cpu")

    timer = Timer(
        stmt="torch.mm(a, b, out=output)",
        globals={"torch": torch, "a": a, "b": b, "output": output},
        num_threads=1,
    )

    # Discard the warm-up, then collect five mean wall times per multiplication.
    timer.blocked_autorange(min_run_time=0.5)
    times = []
    for run in range(REPETITIONS):
        measurement = timer.blocked_autorange(min_run_time=0.5)
        times.append(measurement.mean)
        print(f"Run {run + 1}: {measurement.mean * 1000:.4f} ms")

    seconds = median(times)
    print(f"Median: {seconds * 1000:.4f} ms")
    print(f"Throughput: {2 * M * K * N / seconds / 1e9:.2f} GFLOPS")


if __name__ == "__main__":
    main()
