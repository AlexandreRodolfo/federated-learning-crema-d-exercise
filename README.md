# Federated Learning for Multimodal Emotion Classification

## Now it's your turn!

In this exercise, you will train a multimodal ensemble on the CREMA-D dataset and explore how different features, architectures and federated learning strategies affect emotion classification.

The features have already been extracted, so you can focus on experimentation rather than data preprocessing.

## Getting started

1. Clone or download this repository and extract it if needed.
2. Open `Federated_Learning_Exercise_CREMA_D.ipynb` in Jupyter or Google Colab.
3. Make sure `utilities.py`, `id.npy`, `y.npy` and the `features/` directory are available in the notebook's working directory.
4. Run the notebook cells in order. A GPU is recommended but not required.

The notebook uses NumPy, pandas, Matplotlib, PyTorch and scikit-learn.

## Your challenge

- Explore the available audio, visual and sentence features.
- Design your own ensemble by combining features, architectures and voting weights.
- Establish a centralized baseline with one client.
- Experiment with FedAvg and FedProx using 2, 4, 8 and 16 clients.
- Vary the number of rounds, local epochs and proximal penalty (μ).
- Compare accuracy and macro F1-score across the training, validation and test sets. Use validation results to guide your choices.

Can your ensemble generalize well to unseen actors, even when training data is distributed across multiple clients?

The goal is not necessarily to achieve the highest score, but to understand how your decisions influence the results. Be curious, test your ideas and have fun!

## Repository structure

```text
features/                               # Precomputed input features (.npy)
id.npy                                  # Actor identifiers
y.npy                                   # One-hot emotion labels
utilities.py                            # Feature loading
Federated_Learning_Exercise_CREMA_D.ipynb # Interactive exercise
```

**Dataset:** [CREMA-D - Crowd-sourced Emotional Multimodal Actors Dataset](https://github.com/CheyneyComputerScience/CREMA-D)
