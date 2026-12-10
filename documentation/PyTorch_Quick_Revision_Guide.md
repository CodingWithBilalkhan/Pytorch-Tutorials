# PyTorch Codebase — Quick Revision Guide

> **Scope:** Root-directory notebooks (`Intro_To_Collab.ipynb`, `2_Tensors.ipynb`, `3_Tensors_Operations.ipynb`, `4_Tensor_math_op.ipynb`, `5_6_simple_NeuralNetwork.ipynb`, `Iris_model.ipynb`, `14_Minst_img.ipynb`).
> **Goal:** Revise every core PyTorch concept, formula, pattern, and gotcha in **under 5 minutes**.

---

## 1. 60-Second File Map

| Notebook | Core Topic | Key Takeaways |
| :--- | :--- | :--- |
| `Intro_To_Collab.ipynb` | Colab & Environment | Basic cell execution, `import torch`, `!pip list` check (`torch`, `torchvision`, T4 GPU runtime). |
| `2_Tensors.ipynb` | Lists, NumPy & Tensors | `torch.randn` (2D), `torch.zeros` (3D), `torch.tensor(np_arr)` inherits NumPy's `float64` dtype. |
| `3_Tensors_Operations.ipynb` | Shapes, Views & Slicing | `arange`, `reshape` vs `view`, `-1` auto-dimension, **shared memory mutation**, `[:, 1]` vs `[:, 1:]`. |
| `4_Tensor_math_op.ipynb` | Element-wise Math | Operators (`+ - * / % **`) vs `torch.*` functions vs **in-place `_` methods** (`add_()`). |
| `5_6_simple_NeuralNetwork.ipynb` | Tabular MLP (Iris) | `nn.Module` (`4 -> 8 -> 9 -> 3`), `FloatTensor`/`LongTensor`, `CrossEntropyLoss`, `Adam`, `state_dict` save/load. |
| `Iris_model.ipynb` | Tabular MLP Variant | Same Iris pipeline, but applies `F.relu` on output layer (important gotcha — see Section 4.3). |
| `14_Minst_img.ipynb` | Image CNN (MNIST) | `datasets.MNIST`, `DataLoader`, `Conv2d` + `max_pool2d` shape math (`28x28 -> 5x5`), **98.42%** test accuracy. |

---

## 2. Tensors, Shapes & Memory (`2_Tensors` & `3_Tensors_Operations`)

### Creation & Data Types (Dtypes)
```python
np1 = np.random.rand(3, 4)          # NumPy default: float64
t_from_np = torch.tensor(np1)       # Inherits dtype=torch.float64!
t_2d = torch.randn(3, 4)            # Standard normal (mean 0, std 1), default: torch.float32
t_3d = torch.zeros(2, 3, 4)         # 3D zero tensor: 2 blocks x 3 rows x 4 cols (float32)
t_seq = torch.arange(10)            # 1D sequence: tensor([0, 1, ..., 9]) (int64)
```
* **Revision Rule:** PyTorch neural network weights default to `float32`, while NumPy defaults to `float64`. Convert features explicitly (`torch.FloatTensor` or `.float()`) before feeding models.

### `reshape()` vs `view()` & Shared Memory
* **Dynamic dimension (`-1`):** `torch.arange(15).reshape(3, -1)` automatically computes column count (`3 x 5`). Used constantly in CNN flattening (`X.view(-1, 16*5*5)`) so batch size can vary.
* **Memory Sharing Trap:** Both `.view()` and `.reshape()` (when contiguous) return a **view of the same underlying memory**, not a copy:
  ```python
  a = torch.arange(10)
  b = a.reshape(2, 5)
  a[1] = 8          # b[0, 1] ALSO becomes 8 automatically! (Use .clone() if you need an independent copy)
  ```

### Indexing vs. Column Slicing
Given `t = torch.arange(10).reshape(5, 2)` (shape `[5, 2]`):
* `t[7]` (on 1D) -> `tensor(7)` (0D scalar tensor; call `.item()` to get a plain Python number `7`).
* `t[:, 1]` -> `tensor([1, 3, 5, 7, 9])` — **1D tensor** (shape `[5]`, collapses column dimension).
* `t[:, 1:]` -> `tensor([[1], [3], [5], [7], [9]])` — **2D column tensor** (shape `[5, 1]`, preserves 2D shape).

---

## 3. Tensor Math & In-Place Ops (`4_Tensor_math_op`)

All operations below act **element-wise** on equal-shaped (or broadcastable) tensors `a` and `b`:

| Operation | Shorthand | Torch Function | Method | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Add** | `a + b` | `torch.add(a, b)` | `a.add(b)` | Returns a new tensor |
| **Subtract** | `b - a` | `torch.sub(b, a)` | `b.sub(a)` | Returns a new tensor |
| **Multiply** | `a * b` | `torch.mul(a, b)` | `a.mul(b)` | Element-wise (NOT matrix multiply `@` / `matmul`) |
| **Divide** | `b / a` | `torch.div(b, a)` | `b.div(a)` | Promotes integer tensors to `float32` |
| **Remainder** | `b % a` | `torch.remainder(b, a)` | `b.remainder(a)` | Modulo remainder |
| **Power** | `a ** b` | `torch.pow(a, b)` | `a.pow(b)` | Element-wise exponentiation $a_i^{b_i}$ |

* **Trailing Underscore (`_`) = In-Place Mutation:**
  * `a = a + b` allocates new memory and reassigns `a`.
  * `a.add_(b)` (or `sub_`, `mul_`) mutates `a` **directly in memory** without reassignment. *(Avoid in-place ops on autograd variables needed for gradient computation.)*

---

## 4. Feedforward Neural Network / MLP (`5_6_simple_NeuralNetwork` & `Iris_model`)

### 4.1 Model Architecture (`nn.Module`)
Predicts 3 Iris flower species (`Setosa=0`, `Versicolor=1`, `Virginica=2`) from 4 tabular measurements (`sepal.length`, `sepal.width`, `petal.length`, `petal.width`):

```python
class Model(nn.Module):
    def __init__(self, in_features=4, h1=8, h2=9, out_features=3):
        super().__init__()                      # Required: initializes nn.Module internals
        self.fc1 = nn.Linear(in_features, h1)   # 4 -> 8
        self.fc2 = nn.Linear(h1, h2)            # 8 -> 9
        self.out = nn.Linear(h2, out_features)  # 9 -> 3

    def forward(self, x):
        x = F.relu(self.fc1(x))                 # Hidden activation: max(0, x)
        x = F.relu(self.fc2(x))
        x = self.out(x)                         # Raw logits (NO activation before CrossEntropyLoss)
        return x
```

### 4.2 Critical Data & Training Rules
1. **Reproducibility:** `torch.manual_seed(41)` fixes random weight initialization (`random_state=41` in `train_test_split`, 80/20 split -> 120 train / 30 test).
2. **Dtype Contract for `nn.CrossEntropyLoss()`:**
   * Features `X_train`, `X_test` **must** be `torch.FloatTensor` (`float32`).
   * Class targets `y_train`, `y_test` **must** be `torch.LongTensor` (`int64` class indices `0, 1, 2`, NOT one-hot floats).
3. **The 5-Step Training Loop (100 Epochs, `Adam(model.parameters(), lr=0.01)`):**
   ```python
   for epoch in range(epochs):
       y_pred = model(X_train)                  # 1. Forward pass (prefer model(X) over model.forward(X))
       loss = criterion(y_pred, y_train)        # 2. Compute CrossEntropyLoss
       losses.append(loss.detach().numpy())     #    Detach from autograd graph before plotting!

       optimizer.zero_grad()                    # 3. Clear old gradients (otherwise PyTorch accumulates them!)
       loss.backward()                          # 4. Backpropagation (compute dLoss/dWeights)
       optimizer.step()                         # 5. Update weights using Adam
   ```

### 4.3 Codebase Gotcha: `5_6_simple_NeuralNetwork.ipynb` vs `Iris_model.ipynb`
* In `5_6_simple_NeuralNetwork.ipynb`, `forward()` ends with `x = self.out(x)` (raw logits).
* In `Iris_model.ipynb`, `forward()` ends with `x = F.relu(self.out(x))`.
* **Why `5_6` is right:** Never put `ReLU` on the final classification output layer — it clamps all negative logits to `0.0`, destroying relative ordering among negative scores and zeroing gradients for negative outputs. Always feed **raw logits** directly into `nn.CrossEntropyLoss()`. (Both achieved `28/30` = 93.3% test accuracy on Iris because the winning class logit stayed positive.)

### 4.4 Evaluation, Inference & Persistence
* **Disable Autograd at Test/Inference Time:** Wrap evaluation in `with torch.no_grad():` to save memory, speed up computation, and guarantee test data never alters gradients.
* **Extract Predicted Class:** `y_val.argmax().item()` returns the index (`0`, `1`, or `2`) of the highest logit.
* **Save & Load Weights (`state_dict` pattern):**
  ```python
  # Save learned parameters only (lightweight & recommended)
  torch.save(model.state_dict(), 'my_iris_model.pt')

  # Load into a fresh instance of the same architecture
  new_model = Model()
  new_model.load_state_dict(torch.load('my_iris_model.pt'))
  new_model.eval()   # Switch layers (like Dropout/BatchNorm) to evaluation mode
  ```

---

## 5. Convolutional Neural Network / CNN (`14_Minst_img`)

### 5.1 Data Pipeline (`MNIST` + `DataLoader`)
* **Dataset:** 60,000 train + 10,000 test grayscale handwritten digits (`0–9`), size `1 x 28 x 28`.
* **`transforms.ToTensor()`:** Converts PIL images `(H, W)` in `[0, 255]` -> PyTorch `FloatTensor` `(C, H, W)` scaled to `[0.0, 1.0]`.
* **`DataLoader(..., batch_size=10, shuffle=True)`:** Batches images into 4D tensors `[Batch, Channels, Height, Width]` = `[10, 1, 28, 28]` (6,000 batches/epoch).

### 5.2 Spatial Shape Trace (Memorize This Formula!)
Output spatial size for `Conv2d` or `Pool2d` with input $W$, kernel $K$, padding $P$, stride $S$:

$$W_{\text{out}} = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1$$

| Step / Layer | Config | Output Shape `[B, C, H, W]` | Math Explanation |
| :--- | :--- | :--- | :--- |
| **Input** | Grayscale MNIST batch | `[B, 1, 28, 28]` | `1` color channel, `28x28` pixels |
| **`conv1` + `ReLU`** | `Conv2d(1, 6, kernel=3, stride=1)` | `[B, 6, 26, 26]` | $P=0 \implies 28 - 3 + 1 = 26$ (loses 1px border) |
| **`pool1`** | `F.max_pool2d(X, kernel=2, stride=2)` | `[B, 6, 13, 13]` | Halves spatial dims: $26 / 2 = 13$ |
| **`conv2` + `ReLU`** | `Conv2d(6, 16, kernel=3, stride=1)` | `[B, 16, 11, 11]` | $P=0 \implies 13 - 3 + 1 = 11$ (loses 1px border) |
| **`pool2`** | `F.max_pool2d(X, kernel=2, stride=2)` | `[B, 16, 5, 5]` | $\lfloor 11 / 2 \rfloor = 5$ (1 odd edge pixel dropped) |
| **Flatten** | `X.view(-1, 16 * 5 * 5)` | `[B, 400]` | $16 \times 5 \times 5 = 400$ features per image |
| **`fc1 -> fc2 -> fc3`** | `400 -> 120 -> 84 -> 10` | `[B, 10]` | ReLU on `fc1`, `fc2`; 10 digit scores on `fc3` |

### 5.3 CNN Training, Accuracy & Subtle Code Notes
* **Hyperparameters:** 5 epochs, `batch_size=10`, `nn.CrossEntropyLoss()`, `Adam(model.parameters(), lr=0.001)`.
* **Batch Accuracy Counting:**
  ```python
  predicted = torch.max(y_pred.data, 1)[1]   # Index of max score along class dim=1 (same as y_pred.argmax(dim=1))
  batch_corr = (predicted == y_train).sum()  # Sum boolean matches (True=1, False=0)
  ```
* **Result:** Achieved **98.42%** test accuracy (`9,842 / 10,000` correct).
* **Two Important Codebase Notes for Revision:**
  1. **`log_softmax` + `CrossEntropyLoss`:** `ConvolutionalNetwork.forward()` returns `F.log_softmax(X, dim=1)` and trains with `nn.CrossEntropyLoss()`. Since `CrossEntropyLoss` internally applies `log_softmax` + `NLLLoss`, applying `log_softmax` twice works mathematically (log-softmax of already normalized log-probabilities is an identity operation), **but canonical PyTorch pairs either**:
     * Raw logits + `nn.CrossEntropyLoss()`, **OR**
     * `F.log_softmax(X, dim=1)` + `nn.NLLLoss()`.
  2. **Epoch Loss Tracking:** In the training loop, `train_losses.append(loss)` and `test_losses.append(loss)` append the **final mini-batch's loss** of each epoch (and require `[tl.item() for tl in train_losses]` before Matplotlib plotting). Averaging batch losses across the epoch gives smoother learning curves.

### 5.4 Single-Image Inference Pattern
`Conv2d` **always expects a 4D tensor `[B, C, H, W]`** — passing a 3D `[1, 28, 28]` single image directly raises a shape error!
```python
model.eval()
with torch.no_grad():
    img_4d = test_data[4143][0].view(1, 1, 28, 28)  # Add batch dim=1 -> [1, 1, 28, 28]
    pred_digit = model(img_4d).argmax().item()      # -> 9
```

---

## 6. Rapid-Fire Self-Test (30-Second Revision)

1. **Why `optimizer.zero_grad()` every step?** PyTorch accumulates `.grad` buffers by default; skipping it adds previous step gradients to current ones.
2. **What dtypes does `nn.CrossEntropyLoss()` require?** Predictions: `float32` shape `[B, NumClasses]`; Targets: `int64` (`LongTensor`) shape `[B]`.
3. **Does `b = a.reshape(2, 5)` copy data?** No (when contiguous) — mutating `a` mutates `b`. Use `.clone()` for a copy.
4. **Difference between `t[:, 1]` and `t[:, 1:]` on a `(5, 2)` tensor?** `t[:, 1]` is 1D `[5]`; `t[:, 1:]` keeps 2D `[5, 1]`.
5. **What does a trailing `_` mean in PyTorch (`a.add_(b)`)?** In-place mutation of `a` without allocating a new tensor.
6. **Why `loss.detach().numpy()` or `loss.item()` when logging?** Detaches scalar loss from the autograd computation graph so old graphs aren't kept in RAM across epochs.
7. **How do you compute flattened `nn.Linear` input size after `Conv2d`/`Pool2d`?** Trace $W_{\text{out}} = \lfloor(W - K + 2P)/S\rfloor + 1$ per layer, then multiply `Channels * H_out * W_out` (`16 * 5 * 5 = 400`).
8. **What 2 things must you do before single-image CNN inference?** Switch to `model.eval()` + `with torch.no_grad():`, and reshape `[C, H, W]` -> `[1, C, H, W]`.
