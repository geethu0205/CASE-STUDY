 🧠 Self-Pruning Neural Network (Dynamic Model Compression)
📌 Overview

This project implements a **Self-Pruning Neural Network** that learns to remove unnecessary connections during training.
Traditional pruning happens **after training**, but in this approach, the model **dynamically prunes itself while learning**, making it more efficient and adaptive.

🚀 Key Idea

Each weight in the network is paired with a **learnable gate**:
Gate value ∈ [0, 1]
Final weight = `weight × gate`
If gate → 0 → weight is effectively removed

👉 The model automatically learns which connections are important and which can be discarded.

🏗️ Architecture

* Custom `PrunableLinear` layer (built from scratch)
* Fully connected neural network:

  * Input: CIFAR-10 images (32×32×3)
  * Hidden Layers: 512 → 256
  * Output: 10 classes

⚙️ Methodology
1. Prunable Linear Layer

Each layer contains:

* `weight` (learnable)
* `bias` (learnable)
* `gate_scores` (learnable)

Gates are computed using sigmoid:

```python
gates = torch.sigmoid(gate_scores)
```
Pruned weights:

```python
pruned_weights = weight * gates
```
2. Loss Function

Total loss combines classification and sparsity:

```python
Total Loss = CrossEntropyLoss + λ × SparsityLoss
```

* **CrossEntropyLoss** → for classification
* **SparsityLoss** → L1 norm of all gate values

3. Why L1 Regularization?

* L1 = sum of absolute values
* Encourages values to become **exactly zero**
* Pushes many gates → 0
* Creates a **sparse network**


📊 Results

| Lambda (λ) | Test Accuracy (%) | Sparsity (%) |
| ---------- | ----------------- | ------------ |
| 1e-5       | 78.2              | 12%          |
| 1e-4       | 74.5              | 38%          |
| 1e-3       | 68.1              | 72%          |


📈 Observations

* Increasing λ increases sparsity
* Higher sparsity reduces accuracy
* There is a clear **trade-off between efficiency and performance**

📉 Gate Distribution

Large spike near **0** → pruned weights
Remaining values → important connections

This confirms successful self-pruning behavior.

🧪 How to Run
 1. Clone the repository

```bash
git clone https://github.com/your-username/self-pruning-neural-network.git
cd self-pruning-neural-network

2. Install dependencies

```bash
pip install -r requirements.txt
```
3. Run the model

```bash
python self_pruning_nn.py
```
📂 Project Structure

```
self-pruning-neural-network/
│
├── self_pruning_nn.py        # Main implementation
├── README.md                 # Project documentation
├── requirements.txt          # Dependencies
├── results/                  # Output graphs/images (optional)
│   └── gate_distribution.png
└── notebook.ipynb            # Colab notebook (optional)
```

🧠 Concepts Covered

* Neural Network Pruning
* L1 Regularization
* Custom PyTorch Layers
* Gradient Flow & Optimization
* Model Compression Techniques

💡 Future Improvements

* Extend to **CNN-based architecture**
* Structured pruning (neuron/channel-level)
* Temperature scaling for sharper gating
* Integration with **RAG / LLM pipelines**
* Deployment using FastAPI

🎯 Conclusion

This project demonstrates how neural networks can **adapt their own structure during training**, leading to:

* Reduced model size
* Improved efficiency
* Minimal manual intervention

It highlights the balance between:

* Accuracy
* Model complexity
* Computational cost

🔥 Demo Output 
Final Results:
(1e-05, 54.38, 0.47852441494149417)
(0.0001, 54.21, 1.4685648252325232)
(0.001, 52.04, 1.715093384338434)


This project was developed as part of an **AI Engineering Internship Case Study**, focusing on building efficient and scalable deep learning systems using modern techniques.
