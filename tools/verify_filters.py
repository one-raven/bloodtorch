"""`verify_mnist.py` for the model that `mnist --filters` trains: scores Blood's weights in PyTorch, and times PyTorch on the CPU
and GPU.

    uv run --no-project --with torch --with safetensors --with numpy python tools/verify_filters.py
"""
import gzip, itertools, time, numpy as np, torch
from safetensors.torch import load_file


def read(name):
    x = np.frombuffer(gzip.open(f"data/{name}-images-idx3-ubyte.gz").read(), np.uint8, offset=16).reshape(-1, 784)
    y = np.frombuffer(gzip.open(f"data/{name}-labels-idx1-ubyte.gz").read(), np.uint8, offset=8)
    return (torch.tensor(x, dtype=torch.float32) / 255 - 0.1307) / 0.3081, torch.tensor(y, dtype=torch.int64)


class Filters(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second = torch.nn.Conv2d(1, 32, 3, padding=1), torch.nn.Conv2d(32, 64, 3, padding=1)
        self.scores = torch.nn.Linear(64 * 7 * 7, 10)

    def forward(self, x):
        x = x.reshape(-1, 1, 28, 28)
        for filters in (self.first, self.second):
            x = torch.nn.functional.max_pool2d(filters(x), 2).relu()
        return self.scores(x.flatten(1))


def right(model):
    with torch.no_grad():
        return sum((model(x).argmax(1) == y).sum().item() for x, y in zip(test_x.split(500), test_y.split(500)))


(train_x, train_y), (test_x, test_y) = read("train"), read("t10k")
model = Filters()
model.load_state_dict(load_file("filters.safetensors"))
print("Blood's weights in PyTorch:", right(model), "of 10000 right")

# It recommends the second layout for filters.
for threads, layout in itertools.product((1, 4, 6, 12), (torch.contiguous_format, torch.channels_last)):
    torch.set_num_threads(threads)
    torch.manual_seed(1)
    model = Filters().to(memory_format=layout)
    adam = torch.optim.Adam(model.parameters(), fused=True)
    times = []
    # 200 batches at a time, after a few to warm up. Multiplied up to a whole pass.
    for start in (0, 200, 400):
        began = time.perf_counter()
        for picks in torch.randperm(60000)[: 200 * 64].reshape(-1, 64):
            loss = torch.nn.functional.cross_entropy(model(train_x[picks].reshape(-1, 1, 28, 28).contiguous(memory_format=layout)), train_y[picks])
            adam.zero_grad()
            loss.backward()
            adam.step()
        times.append((time.perf_counter() - began) * 1000 * 937 / 200)
    print(f"PyTorch, {threads} threads, {str(layout)[6:]}: {min(times):.0f} ms a pass")

# On the GPU, with the images already there, which is much faster for PyTorch than sending each batch.
gpu_x, gpu_y = train_x.to("mps"), train_y.to("mps")
for layout in (torch.contiguous_format, torch.channels_last):
    model = Filters().to("mps", memory_format=layout)
    adam = torch.optim.Adam(model.parameters(), fused=True)
    times = []
    for _ in range(4):
        order = torch.randperm(60000).to("mps")
        torch.mps.synchronize()
        began = time.perf_counter()
        for picks in order[: 937 * 64].reshape(-1, 64):
            loss = torch.nn.functional.cross_entropy(model(gpu_x[picks].reshape(-1, 1, 28, 28).contiguous(memory_format=layout)), gpu_y[picks])
            adam.zero_grad()
            loss.backward()
            adam.step()
        torch.mps.synchronize()
        times.append((time.perf_counter() - began) * 1000)
    print(f"PyTorch, GPU, {str(layout)[6:]}: {min(times):.0f} ms a pass")
