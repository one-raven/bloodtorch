"""Writes bloodtorch/reference_tests.blood: the same operations run by real PyTorch, with its answers.

    uv run --no-project --with torch python tools/reference.py
"""
import collections, math, pathlib, torch

torch.manual_seed(7)
F, I, B = torch.float32, torch.int64, torch.bool
NAMES = {F: "f32", torch.float64: "f64", I: "i64", B: "bool"}
tests, names = [], set()


def num(x, dtype):
    if dtype == B:
        return "true" if x else "false"
    if dtype == I:
        return str(x)
    if math.isnan(x):
        return f"std.{NAMES[dtype]}.NAN"
    if math.isinf(x):
        return f"std.{NAMES[dtype]}." + ("INFINITY" if x > 0 else "NEG_INFINITY")
    return f"{x:.9g}" if any(c in f"{x:.9g}" for c in ".e") else f"{x:.9g}.0"


def vec(t):
    return "[" + ", ".join(num(x, t.dtype) for x in t.reshape(-1).tolist()) + "]"


def shape(t):
    return "[" + ", ".join(map(str, t.shape)) + "]"


def case(name, call, want, **inputs):
    """`call` is Blood source that uses the inputs by name. `want` is PyTorch's answer."""
    assert name not in names, name
    names.add(name)
    lines = [f'test "{name} matches PyTorch" {{']
    for key, t in inputs.items():
        lines.append(f"    let {key} = bloodtorch.Tensor.from_vec<{NAMES[t.dtype]}>({vec(t)}, {shape(t)})?")
    check = "close" if want.dtype.is_floating_point else "same"
    body = f"{check}({call}, {shape(want)}, {vec(want)})"
    lines += ["    provide { blas.Ref, std.tasks.PoolTasks } {", f"        assert {body}", "    }"]
    tests.append("\n".join(lines + ["}"]))


def rand(*size, lo=-3.0, hi=3.0):
    return ((torch.rand(size) * (hi - lo) + lo) * 1000).round() / 1000


special = torch.tensor([[0.0, -0.0, math.inf], [-math.inf, math.nan, 1.0]])
ANY = {"neg": "neg", "abs": "abs", "sign": "sign", "square": "square", "relu": "relu", "exp": "exp", "log1p": "log1p",
       "expm1": "expm1", "sin": "sin", "cos": "cos", "tan": "tan", "atan": "atan", "sinh": "sinh", "cosh": "cosh",
       "tanh": "tanh", "erf": "erf", "floor": "floor", "ceil": "ceil", "trunc": "trunc", "round": "round",
       "recip": "reciprocal", "sigmoid": "sigmoid", "ln": "log", "log2": "log2", "log10": "log10", "sqrt": "sqrt",
       "rsqrt": "rsqrt", "asin": "asin", "acos": "acos"}
for ours, theirs in ANY.items():
    op = getattr(torch, theirs)
    domain = {"ln", "log2", "log10", "sqrt", "rsqrt", "log1p"}
    x = rand(2, 3, lo=0.01) if ours in domain else rand(2, 3, lo=-1, hi=1) if ours in {"asin", "acos"} else rand(2, 3)
    case(ours, f"x.{ours}()", op(x), x=x)
    case(f"{ours} on special values", f"x.{ours}()", op(special), x=special)
halves = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
case("round on halves", "x.round()", halves.round(), x=halves)

for ours in ["add", "sub", "mul", "div", "maximum", "minimum", "atan2"]:
    a, b = rand(2, 1, 3), rand(4, 1)
    case(f"{ours} with broadcasting", f"a.{ours}(b)?", getattr(torch, ours)(a, b), a=a, b=b)
a, b = rand(2, 3, lo=0.1), rand(2, 3)
case("pow", "a.pow(b)?", a.pow(b), a=a, b=b)
a, b = rand(2, 3), rand(3, 2)
case("add on a transposed view", "a.view().add(b.view().transpose(0, 1)?)?", a + b.T, a=a, b=b)
a, b = torch.tensor([1.0, math.nan, 3.0]), torch.tensor([math.nan, 2.0, 2.0])
case("maximum with NaN", "a.maximum(b)?", torch.maximum(a, b), a=a, b=b)
a, b = torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([1, 5, 3])
for ours, theirs in {"equal": "eq", "not_equal": "ne", "less": "lt", "less_equal": "le", "greater": "gt", "greater_equal": "ge"}.items():
    case(ours, f"a.{ours}(b)?", getattr(torch, theirs)(a, b), a=a, b=b)
big = torch.tensor([2**63 - 1, -(2**63 - 1)])
case("integer add wraps", "a.add(a)?", big + big, a=big)
p, q = torch.tensor([True, True, False, False]), torch.tensor([True, False, True, False])
for ours, theirs in {"and": "logical_and", "or": "logical_or", "xor": "logical_xor"}.items():
    case(ours, f"p.{ours}(q)?", getattr(torch, theirs)(p, q), p=p, q=q)
case("not", "p.not()", ~p, p=p)
x = rand(2, 3)
case("add_scalar", "x.add_scalar(1.5)", x + 1.5, x=x)
case("mul_scalar", "x.mul_scalar(-2.0)", x * -2, x=x)
case("pow_scalar", "x.pow_scalar(3.0)", x**3, x=x)
case("clamp", "x.clamp(-1.0, 1.0)", x.clamp(-1, 1), x=x)
m = x > 0
case("choose", "bloodtorch.choose(m.view(), x.view(), y.view())?", torch.where(m, x, torch.zeros(3)), m=m, x=x, y=torch.zeros(3))
case("cast to integers", "x.view().cast<f32, i64>()", x.to(I), x=x)

x = rand(2, 3, 4)
for ours, theirs in {"sum": torch.sum, "mean": torch.mean}.items():
    case(f"{ours} of everything", f"x.{ours}([], .Drop)?", theirs(x), x=x)
    case(f"{ours} over a middle dim", f"x.{ours}([1], .Drop)?", theirs(x, 1), x=x)
    case(f"{ours} over two dims, kept", f"x.{ours}([0, -1], .Keep)?", theirs(x, (0, -1), keepdim=True), x=x)
case("prod", "x.prod([2], .Drop)?", x.prod(2), x=x)
case("max", "x.max([1], .Drop)?", x.amax(1), x=x)
case("min", "x.min([0], .Keep)?", x.amin(0, keepdim=True), x=x)
case("argmax", "x.argmax([1], .Drop)?", x.argmax(1), x=x)
case("argmin", "x.argmin([], .Drop)?", x.argmin(), x=x)
nan = torch.tensor([[1.0, math.nan, 3.0], [4.0, 5.0, 2.0]])
case("max with NaN", "x.max([1], .Drop)?", nan.amax(1), x=nan)
case("argmax with NaN", "x.argmax([1], .Drop)?", nan.argmax(1), x=nan)
case("variance of a sample", "x.variance([2], .Drop, 1.0)?", x.var(2), x=x)
case("variance of a population", "x.variance([0, 1], .Keep, 0.0)?", x.var((0, 1), correction=0, keepdim=True), x=x)
case("norm", "x.norm([-1], .Drop)?", x.norm(dim=-1), x=x)
case("logsumexp", "x.logsumexp([1], .Drop)?", x.logsumexp(1), x=x)
large = torch.tensor([[1000.0, 1001.0, 999.0]])
case("logsumexp without overflow", "x.logsumexp([1], .Keep)?", large.logsumexp(1, keepdim=True), x=large)
case("cumsum", "x.cumsum(1)?", x.cumsum(1), x=x)
case("softmax", "x.softmax(1)?", x.softmax(1), x=x)
case("softmax without overflow", "x.softmax(-1)?", large.softmax(-1), x=large)
case("log_softmax", "x.log_softmax(0)?", x.log_softmax(0), x=x)
i = torch.arange(12).reshape(3, 4)
case("integer sum", "x.sum([0], .Drop)?", i.sum(0), x=i)
case("sum_to", "x.sum_to([3, 1])?", x.sum_to_size(3, 1), x=x)
case("any", "x.any([1], .Drop)?", (x > 2).any(1), x=x > 2)
case("all", "x.all([2], .Drop)?", (x > -2).all(2), x=x > -2)
empty = torch.zeros(0, 3)
case("sum of nothing", "x.sum([0], .Drop)?", empty.sum(0), x=empty)
case("mean of nothing", "x.mean([0], .Drop)?", empty.mean(0), x=empty)

for name, sa, sb in [("matrices", (2, 3), (3, 4)), ("vector by vector", (3,), (3,)), ("matrix by vector", (2, 3), (3,)),
                     ("vector by matrix", (3,), (3, 2)), ("batches", (2, 2, 3), (2, 3, 2)),
                     ("broadcast batches", (2, 1, 2, 3), (3, 3, 2)), ("batch by vector", (2, 2, 3), (3,))]:
    a, b = rand(*sa), rand(*sb)
    case(f"matmul of {name}", "a.matmul(b)?", a @ b, a=a, b=b)
a, b = rand(3, 2), rand(4, 3)
case("matmul of transposed views", "a.view().transpose(0, 1)?.matmul(b.view().transpose(0, 1)?)?", a.T @ b.T, a=a, b=b)
a, b = rand(4, 4), rand(2, 3)
case("matmul of strided slices", "a.view().slice(0, 0, 4, 2)?.slice(1, 0, 4, 2)?.matmul(b.view())?", a[::2, ::2] @ b, a=a, b=b)
a, b = rand(2, 3, 2), rand(3, 2)
case("matmul of a permuted batch", "a.view().permute([2, 0, 1])?.matmul(b.view())?", a.permute(2, 0, 1) @ b, a=a, b=b)

a, b = rand(2, 2), rand(2, 3)
case("cat", "bloodtorch.cat([a.view(), b.view()], 1)?", torch.cat([a, b], 1), a=a, b=b)
a, b = rand(2, 2), rand(2, 2)
case("stack", "bloodtorch.stack([a.view(), b.view()], 1)?", torch.stack([a, b], 1), a=a, b=b)
x = rand(3, 4)
case("index_select", "x.view().index_select(1, [3, 0, 0])?", x.index_select(1, torch.tensor([3, 0, 0])), x=x)
case("index_select on a transposed view", "x.view().transpose(0, 1)?.slice(0, 1, 4, 1)?.index_select(0, [2, 0])?", x.T[1:].index_select(0, torch.tensor([2, 0])), x=x)
index = torch.tensor([[1], [3], [0]])
case("gather", "x.view().gather(1, index.view())?", x.gather(1, index), x=x, index=index)
case("gather on a transposed view", "x.view().transpose(0, 1)?.gather(0, index.view().transpose(0, 1)?)?", x.T.gather(0, index.T), x=x, index=index)
case("tril", "x.view().tril(0)?", x.tril(), x=x)
case("triu", "x.view().triu(1)?", x.triu(1), x=x)


def grad(name, build, fn, **inputs):
    """Checks the gradient of `sum(y * w)` for every input. `build` is Blood source that makes `y` on tape `t`."""
    inputs = {k: v.clone().requires_grad_() for k, v in inputs.items()}
    y = fn(**inputs)
    w = rand(*y.shape)
    (y * w).sum().backward()
    lines = [f'test "gradient of {name} matches PyTorch" {{', "    let t = bloodtorch.Tape.new<f32>()"]
    for k, v in inputs.items():
        lines.append(f"    let {k} = t.leaf(bloodtorch.Tensor.from_vec<f32>({vec(v.detach())}, {shape(v)})?)")
    lines += ["    provide { blas.Ref, std.tasks.PoolTasks } {", f"        let y = {build}",
              f"        let w = t.leaf(bloodtorch.Tensor.from_vec<f32>({vec(w)}, {shape(w)})?)",
              "        let weighted = t.mul(y, w)?", "        let total = t.sum(weighted, [])?", "        let grads = t.backward(total)?"]
    for k, v in inputs.items():
        lines += [f"        let .Some(d{k}) = grads.get_view({k}) else {{ assert false; return }}".replace("{ assert false; return }", "{ return assert false }"),
                  f"        assert close(d{k}, {shape(v)}, {vec(v.grad)})"]
    tests.append("\n".join(lines + ["    }", "}"]))


for op, f in {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div}.items():
    grad(f"{op} with broadcasting", f"t.{op}(a, b)?", lambda a, b: f(a, b), a=rand(2, 1, 3), b=rand(4, 1, lo=0.5))
grad("matmul", "t.matmul(a, b)?", lambda a, b: a @ b, a=rand(2, 3), b=rand(3, 4))
grad("batched matmul", "t.matmul(a, b)?", lambda a, b: a @ b, a=rand(2, 2, 3), b=rand(3, 2))
for op, f in {"relu": torch.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh, "exp": torch.exp}.items():
    grad(op, f"t.{op}(x)", lambda x: f(x), x=rand(2, 3))
for op, f in {"ln": torch.log, "sqrt": torch.sqrt}.items():
    grad(op, f"t.{op}(x)", lambda x: f(x), x=rand(2, 3, lo=0.2))
grad("sum", "t.sum(x, [1])?", lambda x: x.sum(1, keepdim=True), x=rand(2, 3, 2))
grad("mean", "t.mean(x, [0, 2])?", lambda x: x.mean((0, 2), keepdim=True), x=rand(2, 3, 2))
grad("scale", "t.scale(x, 2.5)", lambda x: x * 2.5, x=rand(3))
grad("reshape", "t.reshape(x, [3, -1])?", lambda x: x.reshape(3, -1), x=rand(2, 3))
grad("transpose", "t.transpose(x, 0, -1)?", lambda x: x.transpose(0, -1), x=rand(2, 3, 2))
grad("log_softmax", "t.log_softmax(x, 1)?", lambda x: x.log_softmax(1), x=rand(2, 3))
grad("cross_entropy", "t.cross_entropy(x, [2, 0, 1, 2])?", lambda x: torch.nn.functional.cross_entropy(x, torch.tensor([2, 0, 1, 2])).reshape(1, 1), x=rand(4, 3))
grad("mse", "t.mse(a, b)?", lambda a, b: ((a - b) ** 2).mean().reshape(1, 1), a=rand(2, 3), b=rand(2, 3))
grad("a value used twice", "t.mul(x, x)?", lambda x: x * x, x=rand(2, 3))


def optimizer(name, make, build):
    """Five steps towards a target, where the last parameter is never used and so must not move."""
    p, target = rand(2, 3), rand(2, 3)
    x = p.clone().requires_grad_()
    o = build([x])
    for _ in range(5):
        o.zero_grad(); ((x - target) ** 2).sum().backward(); o.step()
    tests.append(f'''test "{name} matches PyTorch" {{
    let params = bloodtorch.Params.new<f32>()
    let x = params.add("x", bloodtorch.Tensor.from_vec({vec(p)}, [2, 3])?)
    let idle = params.add("idle", bloodtorch.Tensor.ones<f32>([2]))
    let o = {make}
    provide {{ blas.Ref, std.tasks.PoolTasks }} {{
        for _ in 0..5 {{
            let t = params.to_tape()
            let target = t.leaf(bloodtorch.Tensor.from_vec({vec(target)}, [2, 3])?)
            let d = t.sub(x.var(), target)?
            let square = t.mul(d, d)?
            let loss = t.sum(square, [])?
            o.step(mut params, t.backward(loss)?)
        }}
    }}
    assert close(params.value(x), [2, 3], {vec(x.detach())})
    assert close(params.value(idle), [2], [1.0, 1.0])
}}''')


O = torch.optim
optimizer("Sgd", "bloodtorch.optim.Sgd.new(params, bloodtorch.optim.Sgd.Options { rate: 0.1 })", lambda p: O.SGD(p, lr=0.1))
optimizer("Sgd with momentum and decay", "bloodtorch.optim.Sgd.new(params, bloodtorch.optim.Sgd.Options { rate: 0.05, momentum: 0.9, weight_decay: 0.01 })",
          lambda p: O.SGD(p, lr=0.05, momentum=0.9, weight_decay=0.01))
optimizer("Adam", "bloodtorch.optim.Adam.new(params, bloodtorch.optim.Adam.Options { rate: 0.1 })", lambda p: O.Adam(p, lr=0.1))

# New cases go last, so the random inputs of the ones above stay the same.
bags = [[1, 3, 1], [], [0]]
grad("embedding_bag", "t.embedding_bag(x, [[1, 3, 1], [], [0]])?",
     lambda x: torch.nn.functional.embedding_bag(torch.tensor(sum(bags, [])), x, torch.tensor([0, 3, 3]), mode="mean"), x=rand(4, 3))
x = rand(4, 3)
case("embedding_bag", "x.embedding_bag([[1, 3, 1], [], [0]])?",
     torch.nn.functional.embedding_bag(torch.tensor(sum(bags, [])), x, torch.tensor([0, 3, 3]), mode="mean"), x=x)


def row_optimizer(name, make, build):
    """Five steps on a table where each step uses only some rows, and row 4 is never used."""
    table, target = rand(5, 3), rand(2, 3)
    steps = [[[1, 3, 1], [0]], [[3, 2], [2, 1]], [[1], [1]], [[0, 2], [3]], [[3, 1], []]]
    x = table.clone().requires_grad_()
    o = build([x])
    for bags in steps:
        o.zero_grad()
        out = torch.nn.functional.embedding_bag(torch.tensor(sum(bags, [])), x, torch.tensor([0, len(bags[0])]), mode="mean", sparse=True)
        ((out - target) ** 2).sum().backward()
        o.step()
    tests.append(f'''test "{name} on a table's rows matches PyTorch" {{
    let params = bloodtorch.Params.new<f32>()
    let layer = bloodtorch.nn.EmbeddingBag {{ table: params.add_table("x", bloodtorch.Tensor.from_vec({vec(table)}, [5, 3])?) }}
    let o = {make}
    let steps: Vec<Vec<Vec<u64>>> = {steps}
    provide {{ blas.Ref, std.tasks.PoolTasks }} {{
        for bags in steps {{
            let t = params.to_tape()
            let target = t.constant(bloodtorch.Tensor.from_vec({vec(target)}, [2, 3])?)
            let out = layer.forward(mut t, params, bags.clone())?
            let d = t.sub(out, target)?
            let square = t.mul(d, d)?
            let loss = t.sum(square, [])?
            o.step(mut params, t.backward(loss)?)
        }}
    }}
    assert close(params.value(layer.table), [5, 3], {vec(x.detach())})
}}''')


row_optimizer("Sgd", "bloodtorch.optim.Sgd.new(params, bloodtorch.optim.Sgd.Options { rate: 0.1 })", lambda p: O.SGD(p, lr=0.1))
row_optimizer("Adam", "bloodtorch.optim.Adam.new(params, bloodtorch.optim.Adam.Options { rate: 0.1 })", lambda p: O.SparseAdam(p, lr=0.1))

x = rand(2, 3)
case("gelu", "x.gelu()", torch.nn.functional.gelu(x), x=x)
case("gelu on special values", "x.gelu()", torch.nn.functional.gelu(special), x=special)
x = rand(2, 5)
case("normalize", "x.view().normalize(0.01)?", torch.nn.functional.layer_norm(x, (5,), eps=0.01), x=x)
x = torch.full((1, 3), 2.0)
case("normalize on equal numbers", "x.view().normalize(0.00001)?", torch.nn.functional.layer_norm(x, (3,)), x=x)


def layer(name, module, x, build):
    """Checks a layer that runs without a tape. Its weights go in by PyTorch's names, and `build` is Blood source that makes it."""
    lines = [f'test "{name} matches PyTorch" {{', "    let params = bloodtorch.Params.new<f32>()"]
    for key, v in module.state_dict().items():
        v.copy_(rand(*v.shape, lo=-1, hi=1))
        lines.append(f'    let _ = params.add("{key}", bloodtorch.Tensor.from_vec<f32>({vec(v)}, {shape(v)})?)')
    want = module(x).detach()
    lines += [f"    let x = bloodtorch.Tensor.from_vec<f32>({vec(x)}, {shape(x)})?", f"    let layer = {build}", "    provide { blas.Ref, std.tasks.PoolTasks } {",
              f"        assert close(layer.infer(params, x.view())?, {shape(want)}, {vec(want)})", "    }", "}"]
    tests.append("\n".join(lines))


class Attention(torch.nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = (torch.nn.Linear(width, width) for _ in range(4))

    def forward(self, x):
        q, k, v = (f(x).reshape(len(x), self.heads, -1).transpose(0, 1) for f in (self.q, self.k, self.v))
        return self.out(torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(x.shape))


layer("LayerNorm", torch.nn.Sequential(collections.OrderedDict(norm=torch.nn.LayerNorm(4))), rand(2, 4), 'bloodtorch.nn.LayerNorm.named(params, "norm", 0.00001)?')
layer("Attention", Attention(6, 2), rand(3, 6),
      """bloodtorch.nn.Attention {
        query: bloodtorch.nn.Linear.named(params, "q")?
        key: bloodtorch.nn.Linear.named(params, "k")?
        value: bloodtorch.nn.Linear.named(params, "v")?
        out: bloodtorch.nn.Linear.named(params, "out")?
        heads: 2
    }""")

q, k, v = rand(2, 6, 4), rand(2, 6, 4), rand(2, 6, 4)
apart = (torch.arange(6)[:, None] - torch.arange(6)).abs()
for name, window, mask in [("attend", ".None", None), ("attend with a window", ".Some(2)", apart <= 2)]:
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask).transpose(0, 1).reshape(6, 8)
    case(name, f"bloodtorch.nn.attend(q.view(), k.view(), v.view(), {window})?", want, q=q, k=k, v=v)

grad("gelu", "t.gelu(x)", lambda x: torch.nn.functional.gelu(x), x=rand(2, 5, lo=-6, hi=6))
grad("index_select", "t.index_select(x, [2, 0, 2])?", lambda x: x[[2, 0, 2]], x=rand(4, 3))
grad("layer_norm", "t.layer_norm(x, weight, bias, 0.01)?", lambda x, weight, bias: torch.nn.functional.layer_norm(x, (5,), weight, bias, eps=0.01), x=rand(3, 5), weight=rand(5), bias=rand(5))


def attend_texts(q, k, v, heads=2, lengths=(3, 1, 2)):
    out = []
    for q, k, v in zip(*(x.split(lengths) for x in (q, k, v))):
        q, k, v = (x.reshape(len(x), heads, -1).transpose(0, 1) for x in (q, k, v))
        out.append(torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(q.shape[1], -1))
    return torch.cat(out)


q, k, v = rand(6, 4), rand(6, 4), rand(6, 4)
grad("attention over three texts", "t.attend(q, k, v, 2, [3, 1, 2])?", attend_texts, q=q, k=k, v=v)
tests.append(f'''test "attention over three texts matches PyTorch" {{
    let t = bloodtorch.Tape.new<f32>()
    let q = t.leaf(bloodtorch.Tensor.from_vec<f32>({vec(q)}, [6, 4])?)
    let k = t.leaf(bloodtorch.Tensor.from_vec<f32>({vec(k)}, [6, 4])?)
    let v = t.leaf(bloodtorch.Tensor.from_vec<f32>({vec(v)}, [6, 4])?)
    provide {{ blas.Ref, std.tasks.PoolTasks }} {{
        let out = t.attend(q, k, v, 2, [3, 1, 2])?
        assert close(t.value(out), [6, 4], {vec(attend_texts(q, k, v))})
    }}
}}''')

for name, a, b in [("nothing to add up", (2, 0), (0, 3)), ("no rows", (0, 3), (3, 2)), ("an empty batch", (0, 2, 3), (3, 4))]:
    case(f"matmul with {name}", "a.matmul(b)?", torch.ones(a) @ torch.ones(b), a=torch.ones(a), b=torch.ones(b))

# Images: filters and pooling, on sides of different lengths so a mix-up shows.
F2 = torch.nn.functional
# Numbers within 1, because these sums are long enough for `f32` rounding to show otherwise.
images = rand(2, 3, 5, 6, lo=-1, hi=1)
for size, stride, padding in [(3, 1, 1), (2, 2, 0), (3, 2, 2), (2, 3, 1)]:
    label = f"size {size}, stride {stride}, padding {padding}"
    filters = dict(weight=rand(4, 3, size, size, lo=-1, hi=1), bias=rand(4))
    case(f"conv2d with {label}", f"x.conv2d(weight, bias, {stride}, {padding})?", F2.conv2d(images, **filters, stride=stride, padding=padding), x=images, **filters)
    grad(f"conv2d with {label}", f"t.conv2d(x, weight, bias, {stride}, {padding})?", lambda x, weight, bias: F2.conv2d(x, weight, bias, stride=stride, padding=padding), x=images, **filters)
for size, stride in [(2, 2), (3, 1), (2, 3)]:
    case(f"max_pool2d with size {size} and stride {stride}", f"x.max_pool2d({size}, {stride})?", F2.max_pool2d(images, size, stride), x=images)
    grad(f"max_pool2d with size {size} and stride {stride}", f"t.max_pool2d(x, {size}, {stride})?", lambda x: F2.max_pool2d(x, size, stride), x=images)
# Whole numbers, so several in a patch are the largest.
grad("max_pool2d with ties", "t.max_pool2d(x, 3, 1)?", lambda x: F2.max_pool2d(x, 3, 1), x=torch.randint(0, 3, (1, 2, 5, 6)).float())

HEAD = f'''// Written by tools/reference.py from PyTorch {torch.__version__}. Edit that file, not this one.
namespace bloodtorch.reference_tests

/// Whether `got` has this shape and is within float32 rounding of `want`.
priv fn close(got: bloodtorch.Tensor<f32>, shape: [u64], want: [f32]) -> bool {{
    if got.shape() != shape || got.len() != want.len() {{ return false }}
    for i in 0..want.len() {{
        let (g, w) = (got.as_slice()[i], want[i])
        let ok = g == w || (g.is_nan() && w.is_nan()) || (w.is_finite() && (g - w).abs() <= 0.000002 + 0.000002 * w.abs())
        if !ok {{
            dbg("element $i: got $g, PyTorch has $w")
            return false
        }}
    }}
    true
}}

priv fn same<T: Eq>(got: bloodtorch.Tensor<T>, shape: [u64], want: [T]) -> bool {{
    got.shape() == shape && got.as_slice() == want
}}

'''
path = pathlib.Path(__file__).parent.parent / "bloodtorch" / "reference_tests.blood"
path.write_text(HEAD + "\n\n".join(tests) + "\n")
print(len(tests), "cases")
