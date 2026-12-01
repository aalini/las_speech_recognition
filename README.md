# LAS Speech Recognition

An attention-based speech recognition project in PyTorch, organized from a coursework notebook into separate data, model, training, and command-line modules. The model converts sequences of acoustic features into character transcripts using a Listen, Attend and Spell architecture.

## Model

- **Listener:** one bidirectional LSTM followed by three pyramidal bidirectional LSTMs. Each pyramidal layer combines adjacent frames, reducing the sequence length by a factor of eight overall.
- **Attention:** dot-product attention over projected encoder keys and values, masking padded frames before softmax.
- **Speller:** a character embedding and two LSTM cells that predict one character at a time. Training supports teacher forcing; inference uses greedy decoding until an end-of-sequence token or the configured decoding limit.

Defaults are 40 input features per frame, encoder hidden size 256 per direction, key and value sizes 128, and a 35-token vocabulary. The vocabulary contains uppercase A–Z, a space, `-`, `'`, `.`, `_`, `+`, and padding/start/end tokens. Inputs must use this vocabulary; unsupported characters raise an error.

## Project structure

| File | Purpose |
| --- | --- |
| `dataset.py` | NumPy feature loading, transcript encoding, padding, and data loaders |
| `model.py` | Pyramidal BLSTM encoder, locked dropout, attention, and decoder |
| `train.py` | Training, masked cross entropy, evaluation, edit distance, and prediction |
| `main.py` | Command-line interface, checkpoints, and CSV export |

## Setup

Use Python 3.10 or newer with PyTorch and NumPy. From the cloned repository:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy
python main.py --help
```

The refactor was checked with Python 3.12, PyTorch 2.11.0, and NumPy 2.3.2. Commands use CUDA when available and otherwise use the CPU; pass `--device cpu` to select the CPU explicitly.

## Data

The input files follow the original NumPy dataset format:

```text
data/
├── train_new.npy
├── train_transcripts.npy
├── dev_new.npy
├── dev_transcripts.npy
└── test_new.npy
```

Each speech entry is a floating-point matrix with shape `(frames, features)`, normally `(frames, 40)`. Utterances may have different lengths and are padded within each batch. Each utterance needs at least eight frames so that all three pyramidal layers retain a time step. The pipeline consumes prepared features; it does not extract features from audio files.

Transcript files contain one entry per utterance in the same order. Entries may be strings, byte strings, or lists of byte/string words. Word lists are joined with spaces, and the encoder appends an end-of-sequence token. Transcript counts must match the corresponding speech file.

Ragged NumPy arrays are loaded with `allow_pickle=True`, so use trusted dataset files.

## Train

```bash
python main.py train \
  --train-speech data/train_new.npy \
  --train-transcripts data/train_transcripts.npy \
  --dev-speech data/dev_new.npy \
  --dev-transcripts data/dev_transcripts.npy \
  --checkpoint checkpoints/model.pth \
  --epochs 15
```

Defaults are batch size 64, Adam with learning rate `0.001`, teacher-forcing probability `0.8`, locked dropout `0.2`, gradient clipping at norm `2.0`, and seed `0`. The loss averages cross entropy over real transcript tokens, including the end token, while excluding padding.

Each epoch prints training and validation metrics and writes the latest checkpoint to `--checkpoint`, replacing the previous file at that path. Checkpoints contain model parameters, architecture settings, optimizer state, and the completed epoch number.

To resume for five additional epochs:

```bash
python main.py train \
  --train-speech data/train_new.npy \
  --train-transcripts data/train_transcripts.npy \
  --dev-speech data/dev_new.npy \
  --dev-transcripts data/dev_transcripts.npy \
  --resume checkpoints/model.pth \
  --checkpoint checkpoints/model.pth \
  --epochs 5
```

Resuming restores the saved architecture and optimizer state. The saved learning rate is retained unless `--learning-rate` is supplied.

## Evaluate

```bash
python main.py evaluate \
  --speech data/dev_new.npy \
  --transcripts data/dev_transcripts.npy \
  --checkpoint checkpoints/model.pth
```

Evaluation reports teacher-forced token loss and perplexity, average transcript edit distance, and character error rate from greedy predictions. Character error rate is total character edit distance divided by the total number of reference characters.

## Transcribe feature sequences

```bash
python main.py predict \
  --speech data/test_new.npy \
  --checkpoint checkpoints/model.pth \
  --output predictions.csv
```

The CSV has columns `Id,Predicted`, with zero-based IDs in the input file's order. Greedy decoding stops when all examples have produced an end token, or after `--max-decode-steps` (default `250`). Increase that setting when evaluating longer transcripts. Predictions are character sequences; there is no beam search or external language model.

Use `python main.py train --help` for architecture and training options, including `--input-dim`, `--hidden-dim`, `--key-size`, `--value-size`, `--dropout`, and `--teacher-forcing`.

## Original checkpoints and validation

Original notebook state dictionaries can be loaded with matching architecture flags. Their parameter names and default tensor shapes are preserved. The refactor corrects the notebook's attention padding mask, start-token initialization, and propagation of model settings, so predictions can differ even when the weights are the same.

Checks covered synthetic variable-length training and inference, padding masks, end-token handling, checkpoint compatibility, and command-line training, evaluation, prediction, and resuming. Full dataset accuracy has not been re-evaluated. Datasets, trained weights, notebooks, and generated predictions are not included in this repository.

The locked-dropout implementation is adapted from [Salesforce's AWD-LSTM language model](https://github.com/salesforce/awd-lstm-lm/blob/master/locked_dropout.py), as credited in the original notebook.
