# Recognising clothes with a neural network (Fashion-MNIST)

A multi-layer perceptron in **PyTorch** that classifies 28×28 clothing images into 10 categories, with an experiment showing how **dropout** controls overfitting.

**Notebook:** [`neural_network.ipynb`](neural_network.ipynb) (the readable source is [`neural_network.py`](neural_network.py))

## Dataset
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research (MIT licence): 60,000 training and 10,000 test images,
10 balanced classes, in `data/fashion/`.

## Process
1. Load the raw files, look at examples, and normalise the pixels.
2. Hold out 10,000 training images as a validation set.
3. Build an MLP: 784 → 512 → 256 → 10 with ReLU (535,818 parameters).
4. Train with cross-entropy loss and the Adam optimiser for 15 epochs.
5. Train once **without** and once **with dropout (0.3)**, and compare training and validation loss.
6. Evaluate on the test set with a per-class report, a confusion matrix and examples of mistakes.

## Results
| Model | Final train loss | Final validation loss | Gap | Test accuracy |
|---|---|---|---|---|
| No dropout | 0.127 | 0.357 | 0.229 | 88.8% |
| Dropout 0.3 | 0.181 | 0.303 | **0.122** | **88.8%** |

- Dropout **halved the train–validation gap** (less overfitting) at the same accuracy.
- The easiest classes are trousers, bags, sandals and ankle boots (F1 above 0.95).
- The hardest class is **shirt** (F1 0.71), which is often confused with T-shirt, pullover and coat.
- The natural next step is a **convolutional network (CNN)**, which uses the 2D layout of the pixels.

Training both models takes about 4 minutes on a laptop CPU.

## Run it yourself
```bash
pip install -r requirements.txt
jupyter notebook neural_network.ipynb
```
