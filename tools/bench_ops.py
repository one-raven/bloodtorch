"""Times PyTorch on the operations in examples/ops, to compare with its output.

    blood build ops.main -o ./ops-times && ./ops-times
    uv run --no-project --with torch --with numpy python tools/bench_ops.py
"""
import time, torch


def median_us(f, runs=300):
    for _ in range(20): f()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return sorted(times)[runs // 2] * 1e6


cores = torch.get_num_threads()
x, row, m = torch.randn(1000, 1000), torch.randn(1000), torch.randn(256, 256)
ops = {"add_1m": lambda: x + x, "add_row_1m": lambda: x + row, "exp_1m": x.exp, "sum_1m": x.sum,
       "relu_1m": x.relu, "gelu_1m": lambda: torch.nn.functional.gelu(x), "transpose_1m": lambda: x.t().contiguous(), "softmax_1m": lambda: x.softmax(1), "matmul_256": lambda: m @ m}
print(f"{'':14}{'1 thread':>10}{'4 threads':>12}{f'{cores} threads':>12}   (microseconds)")
for name, f in ops.items():
    cells = []
    for threads in (1, 4, cores):
        torch.set_num_threads(threads)
        cells.append(median_us(f))
    print(f"{name:14}{cells[0]:10.0f}{cells[1]:12.0f}{cells[2]:12.0f}")
