# Training a model

A model is a function with a lot of adjustable numbers, called **parameters** or weights. Training shows it examples, measures how wrong it is, and nudges every number in the direction that makes it less wrong. The library has one piece for each part of that.

| Piece | Job | In PyTorch |
|---|---|---|
| `Tensor` | Holds numbers in a grid of any number of dimensions | `torch.Tensor` |
| `View` | Looks at part of a tensor, or the same numbers in another order, without copying | A tensor sharing storage |
| `Params` | Holds every weight, by name | `module.parameters()` |
| `Tape` | Records each calculation, so it can work backwards afterwards | `torch.autograd` |
| `nn` | Ready-made layers | `torch.nn` |
| `optim` | Rules for nudging the weights | `torch.optim` |
| `safetensors` | Reads and writes weight files | The `safetensors` package |

## One training step

This is the heart of `examples/mnist/main.blood`:

```blood
let t = params.to_tape()                    // 1
let x = t.constant(train.images.view().index_select(0, picks)?)
let scores = model.forward(mut t, x)?       // 2
let loss = t.cross_entropy(scores, labels)? // 3
adam.step(mut params, t.backward(loss)?)    // 4
```

1. Start a new tape holding the current weights, then add a batch of examples. `constant` marks data that isn't being learned.
2. Run the model. The tape records every operation.
3. Boil the result down to one number, the **loss**: how surprised the model was by the right answers.
4. Work backwards through the tape. That gives each weight's **gradient**, which is how much the loss changes when that weight does. The optimizer then moves each weight a little the other way.

The main difference from PyTorch is that the tape is something you make and pass around, where PyTorch keeps it out of sight. There's also no `zero_grad`: each tape starts fresh.

## Big tables

Some parameters are tables where a step uses only a few rows, such as one row per word. Add those with `Params.add_table`, or use `nn.EmbeddingBag`, which does it for you.

The tape then holds only the rows the batch used, and the optimizer updates only those. For Adam, this gives the same results as PyTorch's `SparseAdam`. It's much faster, with two costs:

- Rows learn slightly less per pass than with ordinary Adam, because Adam's momentum doesn't carry on moving a row between the batches that use it.
- A tape can pick from each table only once. A second pick stops the program.

`nn.Embedding` works the same way, but gives each word its own row instead of averaging them. [Teaching DistilBERT](teach.md) uses it.

## Checking against PyTorch

`tools/reference.py` runs each operation in real PyTorch and writes `bloodtorch/reference_tests.blood` with PyTorch's answers. To cover a new operation, add a case at the end of the script and run it again.
