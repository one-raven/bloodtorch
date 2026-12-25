"""Loads the weights Blood trained into PyTorch, scores them, and times PyTorch training the same model.

    uv run --no-project --with torch --with safetensors --with numpy python tools/verify_mnist.py
"""
import gzip, time, numpy as np, torch
from safetensors.torch import load_file


def read(name):
    x = np.frombuffer(gzip.open(f"data/{name}-images-idx3-ubyte.gz").read(), np.uint8, offset=16).reshape(-1, 784)
    y = np.frombuffer(gzip.open(f"data/{name}-labels-idx1-ubyte.gz").read(), np.uint8, offset=8)
    return (torch.tensor(x, dtype=torch.float32) / 255 - 0.1307) / 0.3081, torch.tensor(y, dtype=torch.int64)


class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden, self.scores = torch.nn.Linear(784, 128), torch.nn.Linear(128, 10)

    def forward(self, x):
        return self.scores(self.hidden(x).relu())


def right(model):
    with torch.no_grad():
        return (model(test_x).argmax(1) == test_y).sum().item()


(train_x, train_y), (test_x, test_y) = read("train"), read("t10k")
model = Classifier()
model.load_state_dict(load_file("mnist.safetensors"))
print("Blood's weights in PyTorch:", right(model), "of 10000 right")

# Its fastest setup is one of these: the fused Adam does each step in one pass.
for threads in (1, torch.get_num_threads()):
    for fused in (False, True):
        torch.set_num_threads(threads)
        torch.manual_seed(1)
        model = Classifier()
        adam = torch.optim.Adam(model.parameters(), fused=fused)
        best = float("inf")
        for epoch in range(5):
            start = time.perf_counter()
            for picks in torch.randperm(60000)[: 60000 // 64 * 64].reshape(-1, 64):
                loss = torch.nn.functional.cross_entropy(model(train_x[picks]), train_y[picks])
                adam.zero_grad()
                loss.backward()
                adam.step()
            best = min(best, (time.perf_counter() - start) * 1000)
        print(f"PyTorch, {threads} threads, fused={fused}: {right(model)} of 10000 right, best epoch {best:.0f} ms")
