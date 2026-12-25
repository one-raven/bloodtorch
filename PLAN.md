# bloodtorch

A rewrite of PyTorch in Blood. Status: scaffold only, no tensor code yet.

Measured against pytorch/pytorch `7f8d66436db4` (2026-12-25) with Blood 0.0.21 (pre-alpha, so expect breaking changes).

## Size of the original

| Part | Source | Approx. tokens |
|---|---|---|
| Shipping code (`torch`, `aten`, `c10`, `torchgen`, `functorch`, `caffe2`) | 114 MB | 36M |
| Tests (`test/`) | 65 MB | 20M |

It declares 2,605 operators in `native_functions.yaml`. Token counts assume 3.2 bytes per token. They were not run through a tokenizer.

## Token estimates

| Scope | Finished Blood code | Output tokens | All tokens, mostly cached input |
|---|---|---|---|
| 1. Small core | 0.4-0.6M | 1.5-3M | 50-150M |
| 2. Useful CPU library | 3-5M | 10-15M | 0.4-0.9B |
| 3. Everything, with tests | about 56M | 110-220M | 4-13B |

Assumptions: each finished token costs 2-5 output tokens after rewrites and debugging, and agents re-read about 30-60 tokens of context per token written. These are guesses until step 3 below replaces them with measurements.

## Scope 1: small core (start here)

- Tensors: shape, strides, views, broadcasting, `f32`/`f64`/`i64`/`bool`
- About 150 CPU operators
- Reverse-mode autograd
- Basic layers, losses, SGD and Adam
- Saving and loading weights
- Done when: a small MNIST classifier trains, and operators and gradients match PyTorch within tolerance

Not included: GPU backends, `torch.compile`, distributed, quantization, ONNX, Python bindings.

## First steps

1. Tensor storage, shapes and views, with tests
2. Elementwise operators, reductions and `matmul` (try Blood's `blas` package first; it is marked early)
3. Record the real tokens used for steps 1-2 and redo the table above
4. Autograd, with gradients checked against finite differences
5. Layers, optimizers, then the MNIST run
