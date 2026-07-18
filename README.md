# Next Word Predictor

This project implements a Next Word Prediction model using a Long Short-Term Memory (LSTM) neural network in PyTorch. The model is trained on a text corpus to learn the sequence of words and predict the most likely next word given an input sequence.

## Overview

The model is built using PyTorch and processes text data through the following steps:
1. **Tokenization:** Uses NLTK's `word_tokenize` to convert the text into individual lowercase tokens.
2. **Vocabulary Building:** Creates a mapping of unique tokens to numerical indices, including an `<unk>` token for unknown words.
3. **Sequence Generation:** Generates padded training sequences of words to train the model.
4. **Model Architecture:** 
   - An `Embedding` layer to convert numerical indices into dense vectors.
   - An `LSTM` layer to capture sequential dependencies and context.
   - A `Linear` (fully connected) layer to output the probabilities for the next word across the vocabulary.

## Dataset

The default dataset used for training is "The Adventures of Sherlock Holmes" (provided in `1661-0.txt`). The script reads the text file, tokenizes it, and trains the model to predict the subsequent words based on this corpus.

## Prerequisites

Ensure you have Python installed along with the following libraries:

- `torch` (PyTorch)
- `numpy`
- `nltk`

You can install the required packages using pip:

```bash
pip install torch numpy nltk
```

*Note: The script will automatically download the required NLTK data (`punkt` and `punkt_tab`) during runtime.*

## Project Structure

- `main.ipynb`: The main Jupyter Notebook containing the data preprocessing, model definition, training loop, and prediction logic.
- `1661-0.txt`: The text corpus used for training the model.
- `myenv/`: Python virtual environment (if applicable).

## Model Architecture

The `LSTMModel` class is defined as follows:
- **Embedding Layer:** Embedding dimension of `100`.
- **LSTM Layer:** Hidden dimension of `150`, with `batch_first=True`.
- **Fully Connected Layer:** Outputs logits matching the size of the vocabulary.

## Training

The model is trained with the following hyperparameters:
- **Batch Size:** 32
- **Epochs:** 50
- **Learning Rate:** 0.001
- **Optimizer:** Adam
- **Loss Function:** CrossEntropyLoss
- **Hardware:** Automatically uses CUDA (GPU) if available, otherwise falls back to CPU.

## Usage

You can run the notebook `main.ipynb` cell by cell. At the end of the notebook, you can use the `prediction` function to generate the next word:

```python
output_text = prediction(model, vocab, "I had seen little of Holmes")
print(output_text)
```

There is also a loop at the end of the notebook that continuously generates the next `num_tokens` (e.g., 15 tokens) to form a complete sentence based on a starting prompt.
