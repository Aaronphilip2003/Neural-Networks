# Neural Networks from Scratch

A hands-on learning journey through neural networks: from building a single neuron by hand in NumPy to training a multi-layer network in PyTorch.

The goal of this repository is **understanding**, not just working code. Each step adds one new idea on top of the last.

---

## Contents

| Part | What it does | Key ideas |
|---|---|---|
| **1. Single sigmoid neuron** (NumPy) | Builds one neuron from scratch and trains it on logic gates (AND, OR, NOT) | Weights and bias, sigmoid activation, cost function, chain rule, gradient descent |
| **2. XOR network** (PyTorch) | A 2 → 4 → 1 network that learns XOR | Hidden layers, backpropagation, `nn.Module`, optimizers, binary cross-entropy |

---

## Part 1: A single sigmoid neuron (NumPy)

### Anatomy of a neuron

```mermaid
graph LR
    x1(("x₁")) -- "w₁" --> S["Σ<br/>z = w₁x₁ + w₂x₂ + b"]
    x2(("x₂")) -- "w₂" --> S
    one(("1")) -- "b (bias)" --> S
    S --> A["σ(z)<br/>sigmoid"]
    A --> Y(("y"))
    Y --> T{"y ≥ 0.5?"}
    T -- "yes" --> P1["predict 1"]
    T -- "no" --> P0["predict 0"]
```

The neuron takes a weighted sum of its inputs, adds a bias, and passes the result through a sigmoid:

```
z = w₁x₁ + w₂x₂ + b
y = σ(z) = 1 / (1 + e⁻ᶻ)
```

### The sigmoid function

```
 σ(z)
 1.0 ┤                          ••••••••••
     │                     •••
     │                  ••
 0.5 ┤ - - - - - - - - • - - - - - - - - -   ← decision threshold
     │              ••
     │           •••
 0.0 ┤••••••••••
     └───────────────┼───────────────────── z
                     0
       negative z → close to 0    positive z → close to 1
```

The output is always between 0 and 1, so it can be read as *"how confident the neuron is that the answer is 1"*. Because the curve is smooth, it has a slope everywhere, which is what makes gradient descent possible. A step function is flat everywhere, so it has no slope to follow.

### The training loop

```mermaid
flowchart LR
    I["Initialise<br/>small random weights,<br/>bias = 0"] --> F["Forward pass<br/>y = σ(w·x + b)"]
    F --> C["Cost<br/>C = ½(y − t)²"]
    C --> G["Gradients<br/>via chain rule"]
    G --> U["Update<br/>w ← w − η·∂C/∂w"]
    U -- "repeat for<br/>every epoch" --> F
```

### The chain rule, visualised

A weight doesn't affect the cost directly; it works through a chain of steps. The gradient is the product of each link's derivative:

```mermaid
graph LR
    w(("w")) -- "∂z/∂w = x" --> z(("z"))
    z -- "∂y/∂z = y(1 − y)" --> y(("y"))
    y -- "∂C/∂y = (y − t)" --> C(("C"))
```

```
∂C/∂wᵢ = (y − t) · y(1 − y) · xᵢ
         └─error─┘ └─σ'(z)─┘ └input┘
```

- **(y − t)**: bigger error, bigger correction
- **y(1 − y)**: an undecided neuron (y ≈ 0.5) learns fast; a confident one barely moves
- **xᵢ**: an input that was 0 played no part, so its weight isn't changed

### Results on AND

```
Learned weights: [6.53 6.53]
Learned bias:    -9.88

Input (x1, x2)    σ output  Prediction  Target
(0, 0)               0.000           0       0
(0, 1)               0.034           0       0
(1, 0)               0.034           0       0
(1, 1)               0.960           1       1
```

The large negative bias means both inputs must be on before the neuron fires. Trained on **OR** instead, the neuron learns similar weights but a much weaker bias (about −3.4), so one input alone is enough.

| Gate | w₁ | w₂ | Bias | One input on → z | Fires? |
|---|---|---|---|---|---|
| AND | 6.53 | 6.53 | −9.88 | −3.35 | No |
| OR | 7.20 | 7.20 | −3.36 | +3.84 | Yes |

### The limitation: linear separability

A single neuron can only draw **one straight line** through the input space. Plotting the four inputs as corners of a square (● = 1, ○ = 0):

```
        AND                    OR                    XOR

  x₂                     x₂                     x₂
  1 │ ○       ●          1 │ ●       ●          1 │ ●       ○
    │     ╲                │ ╲                    │
    │      ╲               │  ╲                   │      ?
  0 │ ○     ╲ ○          0 │ ○ ╲     ●          0 │ ○       ●
    └──────────── x₁       └──────────── x₁       └──────────── x₁
      0       1              0       1              0       1

   one line works ✓       one line works ✓       no single line ✗
```

AND, OR, NOT, NAND and NOR are all **linearly separable**, so one neuron learns them. **XOR is not**: its 1s sit on opposite corners. That's the motivation for Part 2.

---

## Part 2: Solving XOR with a hidden layer (PyTorch)

### Network architecture

```mermaid
graph LR
    subgraph Input
        x1(("x₁"))
        x2(("x₂"))
    end
    subgraph Hidden["Hidden layer (tanh)"]
        h1(("h₁"))
        h2(("h₂"))
        h3(("h₃"))
        h4(("h₄"))
    end
    subgraph Output
        z(("z"))
    end
    x1 --> h1 & h2 & h3 & h4
    x2 --> h1 & h2 & h3 & h4
    h1 & h2 & h3 & h4 --> z
    z --> s["σ(z)"] --> p{"≥ 0.5?"}
```

```
nn.Linear(2, 4)            nn.Linear(4, 1)
 2 inputs → 4 neurons       4 inputs → 1 neuron
 8 weights + 4 biases       4 weights + 1 bias       = 17 learnable parameters
```

Each hidden neuron learns its own line. The output neuron combines them, letting the network carve out the region XOR needs, for example one neuron learning OR, another learning NAND, and the output ANDing them together:

```
   OR line             NAND line            combined = XOR
 1 │ ●     ●         1 │ ●     ○          1 │ ●     ○
   │╲                  │      ╱             │╲     ╱
 0 │ ○╲    ●         0 │ ●   ╱ ●          0 │ ○╲  ╱ ●
   └──────────         └──────────          └──────────
```

### The PyTorch training loop

```mermaid
flowchart TD
    A["z = model(X)<br/>forward pass"] --> B["loss = loss_fn(z, T)<br/>compute cost"]
    B --> C["optimizer.zero_grad()<br/>clear old gradients"]
    C --> D["loss.backward()<br/>backprop: every ∂C/∂w"]
    D --> E["optimizer.step()<br/>w ← w − η·∂C/∂w"]
    E -- "next epoch" --> A
```

### NumPy → PyTorch mapping

| Hand-written NumPy | PyTorch |
|---|---|
| `self.w = rng.normal(...)`, `self.b = 0.0` | `nn.Linear(in, out)` |
| `np.dot(w, x) + b` | `layer(x)` |
| Chain rule derived by hand | `loss.backward()` |
| `w -= eta * grad` | `optimizer.step()` |
| `0.5 * (y - t) ** 2` | `nn.BCEWithLogitsLoss()` |

### Design choices

- **One hidden layer:** the minimum XOR needs.
- **4 hidden neurons:** 2 is the theoretical minimum, but extra neurons make training reliable across random initialisations. This is a hyperparameter; odd or even makes no difference.
- **tanh activation:** zero-centred with stronger gradients than sigmoid, and avoids the "dead neuron" problem ReLU can have in very small networks.
- **No sigmoid in `forward()`:** `BCEWithLogitsLoss` applies it internally for numerical stability. Sigmoid is applied manually only when reading predictions.
- **`optimizer.zero_grad()`:** PyTorch accumulates gradients by default, so they must be cleared each step.
- **Threshold of 0.5:** the point where the model considers 1 more likely than 0 (equivalent to z > 0). It can be moved to trade precision against recall.

---

## Getting started

```bash
pip install numpy torch
```

Then run either script with `python`.

To train the single neuron on a different gate, change the targets `T`:

```python
T = np.array([0, 0, 0, 1])   # AND
T = np.array([0, 1, 1, 1])   # OR
T = np.array([0, 1, 1, 0])   # XOR (fails for a single neuron)
```

---

## Experiments to try

- Change the seed and see whether the learned weights change.
- Set the learning rate very small (`0.01`) or very large (`50`) and watch the cost.
- Shrink the XOR hidden layer to 2 neurons and try several seeds.
- Remove the hidden layer entirely and confirm XOR fails.
- Swap SGD for `torch.optim.Adam(model.parameters(), lr=0.05)`.

---

## Key concepts glossary

| Term | Meaning |
|---|---|
| **Weight** | How strongly an input influences a neuron's output |
| **Bias** | Shifts the activation; controls how easily a neuron fires |
| **Activation function** | Non-linear function applied to the weighted sum (sigmoid, tanh, ReLU) |
| **Cost / loss** | A measure of how wrong the predictions are; lower is better |
| **Learning rate (η)** | Step size for each gradient descent update |
| **Epoch** | One full pass over the training data |
| **Backpropagation** | Applying the chain rule backwards through the network to get every gradient |
| **Linearly separable** | Classes that can be split by a single straight line (or hyperplane) |
| **Hyperparameter** | A setting chosen by you, not learned (learning rate, layer sizes, epochs) |

---

## References

- Michael Nielsen, *[Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)*
- 3Blue1Brown, *[Neural Networks](https://www.3blue1brown.com/topics/neural-networks)* video series
- Andrej Karpathy, *[The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0)*