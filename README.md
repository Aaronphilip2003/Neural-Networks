# Neural Networks from Scratch

A hands-on learning journey through neural networks: from building a single neuron by hand in NumPy to training networks that read handwritten digits and predict the next word in PyTorch.

The goal of this repository is **understanding**, not just working code. Each step adds one new idea on top of the last.

---

## Contents

| Part | What it does | Key ideas |
|---|---|---|
| **1. Single sigmoid neuron** (NumPy) | Builds one neuron from scratch and trains it on logic gates (AND, OR, NOT) | Weights and bias, sigmoid activation, cost function, chain rule, gradient descent |
| **2. XOR network** (PyTorch) | A 2 → 4 → 1 network that learns XOR | Hidden layers, backpropagation, `nn.Module`, optimizers, binary cross-entropy |
| **3. MNIST digit classifier** (PyTorch) | A 784 → 16 → 16 → 10 network that recognises handwritten digits | Mini-batches, ReLU, softmax, cross-entropy, testing on unseen data |
| **4. Next-word predictor** (PyTorch) | Reads 3 words of Shakespeare and predicts the 4th | Vocabulary, embeddings, Adam, language modelling |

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

## Part 3: Classifying handwritten digits (PyTorch)

The network from 3Blue1Brown's series: it takes a 28×28 image of a handwritten digit and predicts which digit (0–9) it is.

### Network architecture

![Network with 784 inputs, two hidden layers of 16 neurons and 10 outputs](MNIST/Architecture.png)

*Image: 3Blue1Brown*

```mermaid
graph LR
    I["Image<br/>28 × 28"] -- "flatten" --> X["Input<br/>784 pixels"]
    X -- "W₁, b₁" --> H1["Hidden 1<br/>16 neurons, ReLU"]
    H1 -- "W₂, b₂" --> H2["Hidden 2<br/>16 neurons, ReLU"]
    H2 -- "W₃, b₃" --> O["Output<br/>10 scores"]
    O -- "argmax" --> P["Predicted digit"]
```

| Layer | Weights | Biases | Parameters |
|---|---|---|---|
| `nn.Linear(784, 16)` | 12,544 | 16 | 12,560 |
| `nn.Linear(16, 16)` | 256 | 16 | 272 |
| `nn.Linear(16, 10)` | 160 | 10 | 170 |
| **Total** | | | **13,002** |

The input layer has no parameters. Each input neuron just holds the brightness of one pixel, from 0 (black) to 1 (white).

### From scores to loss

The 10 output scores are turned into probabilities that add up to 1 (softmax). The loss looks only at the probability given to the correct digit:

```
loss = −ln(probability of the correct digit)
```

| Probability of correct digit | Loss | |
|---|---|---|
| 10% | 2.303 | pure guessing across 10 digits |
| 50% | 0.693 | |
| 100% | 0 | perfect |

**Loss** is for one image. **Cost** is the average loss over a batch.

### Mini-batches

Part 2 trained on all four XOR inputs at once. MNIST has 60,000 training images, so each step uses a batch of 64 instead:

```
60,000 images ÷ 64 per batch = 938 batches = 938 weight updates per epoch
```

Each update runs the same steps as Part 2: forward pass, cost, `zero_grad()`, `backward()`, `step()`.

### Results

Cost during the first epoch:

| Batch | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 |
|---|---|---|---|---|---|---|---|---|---|---|
| Cost | 2.33 | 2.29 | 2.25 | 2.19 | 2.12 | 1.88 | 1.73 | 1.53 | 1.33 | 1.37 |

Cost of the last batch in each of the next five epochs:

| Epoch | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Cost | 0.63 | 0.35 | 0.48 | 0.44 | 0.42 |

The cost starts at guessing level and falls to about 0.4. It jumps around because each number comes from a single batch.

**Test accuracy: 91.1%**, measured on 10,000 images the network never trained on.

### Drawing your own digits

The notebook includes a 28×28 grid you can draw on, which shows the network's guess and its probability for each digit as you draw.

### The limitation: position matters

An 8 drawn off-centre and slightly too large was classified as a **3 with 100% confidence**. Two things to take from that:

- **Each input neuron is tied to one fixed pixel.** MNIST digits are centred and fit in a 20×20 box, so the network hasn't learned to recognise a digit that is shifted or resized.
- **High confidence doesn't mean correct.** The probabilities must add up to 100% across the 10 digits, and there is no "I don't know" option.

### Design choices

- **ReLU activation:** usually trains faster than the sigmoid used in the videos.
- **No activation on the output layer:** `cross_entropy` applies softmax internally, so it needs the raw scores.
- **Cross-entropy instead of squared error:** the standard choice for picking one class out of several.
- **SGD, learning rate 0.01, batch size 64:** simple starting values, not tuned.

---

## Part 4: Predicting the next word (PyTorch)

A small language model: it takes 3 words and predicts the 4th. It learns from Tiny Shakespeare, about 1.1 million characters of Shakespeare's plays.

It is a classifier like Part 3, with words in place of digits:

| | Part 3: MNIST | Part 4: Next word |
|---|---|---|
| **Input** | 784 pixels | the previous 3 words |
| **Output** | 10 scores, one per digit | 5,000 scores, one per word |
| **Label** | the digit, labelled by a person | the word that actually came next |
| **Loss** | cross-entropy | cross-entropy |

### Network architecture

![Three words pass through an embedding layer, are joined into 96 numbers, then go through a hidden layer of 128 neurons to 5,000 output scores](Next_Word_Neural_Net/image.png)

| Layer | Weights | Biases | Parameters |
|---|---|---|---|
| `nn.Embedding(5000, 32)` | 160,000 | none | 160,000 |
| `nn.Linear(96, 128)` | 12,288 | 128 | 12,416 |
| `nn.Linear(128, 5000)` | 640,000 | 5,000 | 645,000 |
| **Total** | | | **817,416** |

### From text to numbers

```mermaid
flowchart LR
    A["Raw text"] --> B["Split into words<br/>250,371 words and<br/>punctuation marks"]
    B --> C["Build vocabulary<br/>4,999 most common<br/>+ unk"]
    C --> D["Swap each word<br/>for its number"]
    D --> E["Slide along the text<br/>3 words in, 1 word out"]
```

The corpus has 12,637 different words. Those outside the 4,999 most common are replaced by `<unk>` (unknown), which is about 4% of the text.

The labels come free, because the text itself says which word came next:

```
[first, citizen, :]      →  before
[citizen, :, before]     →  we
[:, before, we]          →  proceed
```

This gives 250,368 examples. The first 90% are used for training and the last 10% are held out for testing.

### The new idea: embeddings

A word's number is only its position in the vocabulary, so it says nothing about meaning. The embedding layer is a table that gives each word its own row of 32 numbers. The rows start out random and are learned by backpropagation, like any other weights.

### Results

Average training cost per epoch:

| Epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Cost | 5.54 | 4.95 | 4.69 | 4.48 | 4.31 |

Guessing across 5,000 words would cost −ln(1/5000) ≈ 8.52. A cost of 4.31 means the network typically gives the correct word a probability of about 1.3%, roughly 67 times better than guessing.

The cost can't get close to 0 here, because several different words can reasonably follow the same 3 words.

Top 5 predictions after `First, you`:

| Word | Probability |
|---|---|
| know | 6.9% |
| have | 6.2% |
| must | 5.8% |
| are | 3.8% |
| , | 3.6% |

The phrase "First, you know" appears in the training text, so this shows what the network has learned rather than how it handles new text.

### The limitation: a short memory

The network only ever sees the last 3 words. Anything earlier in the sentence is invisible to it, so it can't keep track of a subject or a topic. GPT models also predict the next word, but use a design called a transformer, which can look back over far more text.

### Design choices

- **3 words of context, 32 numbers per word, 128 hidden neurons:** simple starting values, not tuned.
- **5,000-word vocabulary:** rarer words appear at most 3 times, too few to learn much from.
- **Punctuation counts as words:** this lets the network learn where sentences pause and end.
- **Adam instead of SGD:** it adapts the step size for each weight, which helps because rare words get far fewer updates than common ones.
- **Average cost per epoch:** steadier than the last-batch cost reported in Part 3.

---

## Getting started

```bash
pip install numpy torch torchvision matplotlib
```

Each part is a notebook: run its cells from top to bottom. MNIST and the Shakespeare text download automatically.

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
- In Part 2, swap SGD for `torch.optim.Adam(model.parameters(), lr=0.05)`.
- Draw the same digit in the centre of the grid, then off to one side, and compare the guesses.
- Train the MNIST network for more epochs and see when the test accuracy stops improving.
- Give the next-word network 5 words of context instead of 3 and compare the cost.
- Train the next-word network on a different text and see how its predictions change.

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
| **Mini-batch** | A small group of training examples used for one weight update |
| **Backpropagation** | Applying the chain rule backwards through the network to get every gradient |
| **Softmax** | Turns a list of scores into probabilities that add up to 1 |
| **Cross-entropy** | Loss based on the probability given to the correct class |
| **Test set** | Data kept out of training, used to check how well the network handles new examples |
| **Corpus** | The body of text a language model learns from |
| **Vocabulary** | The fixed list of words a model knows |
| **Embedding** | A learned list of numbers that represents a word |
| **Linearly separable** | Classes that can be split by a single straight line (or hyperplane) |
| **Hyperparameter** | A setting chosen by you, not learned (learning rate, layer sizes, epochs) |

---

## References

- Michael Nielsen, *[Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)*
- 3Blue1Brown, *[Neural Networks](https://www.3blue1brown.com/topics/neural-networks)* video series
- Andrej Karpathy, *[The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0)*
- Andrej Karpathy, [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) dataset