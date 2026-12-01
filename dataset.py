"""Load the homework's NumPy speech features and character transcripts.

Dependencies: Python 3.10+, NumPy and PyTorch. Load only trusted .npy files:
ragged arrays use NumPy's pickle format. Speech arrays contain (frames, features)
matrices; transcripts contain strings or lists of byte/string words.
"""

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

LETTER_LIST = ["<pad>", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "-", "'", ".", "_", "+", " ", "<eos>", "<sos>"]
letter2index = {letter: index for index, letter in enumerate(LETTER_LIST)}
index2letter = dict(enumerate(LETTER_LIST))
PAD_INDEX = letter2index["<pad>"]
EOS_INDEX = letter2index["<eos>"]
SOS_INDEX = letter2index["<sos>"]


def transcript_text(transcript):
    """Decode a transcript, including the original lists of byte-valued words."""
    if isinstance(transcript, (str, np.str_)):
        return str(transcript)
    if isinstance(transcript, (bytes, np.bytes_)):
        return bytes(transcript).decode("utf-8")
    words = []
    for word in transcript:
        if isinstance(word, (str, np.str_)):
            words.append(str(word))
        elif isinstance(word, (bytes, np.bytes_)):
            words.append(bytes(word).decode("utf-8"))
        else:
            words.append("".join(chr(int(char)) for char in word))
    return " ".join(words)


def encode_transcript(transcript):
    text = transcript_text(transcript)
    unknown = set(text) - set(letter2index)
    if unknown:
        raise ValueError(f"Transcript contains unsupported characters: {sorted(unknown)!r}")
    return torch.tensor([letter2index[char] for char in text] + [EOS_INDEX], dtype=torch.long)


def decode_tokens(tokens):
    characters = []
    for token in tokens:
        token = int(token)
        if token == EOS_INDEX:
            break
        if token not in (PAD_INDEX, SOS_INDEX):
            characters.append(index2letter[token])
    return "".join(characters)


class SpeechDataset(Dataset):
    """Lazy tensor conversion for ragged speech arrays and optional transcripts."""

    def __init__(self, speech, transcripts=None, input_dim=40):
        self.speech = np.load(Path(speech), allow_pickle=True, encoding="bytes") if isinstance(speech, (str, Path)) else speech
        self.transcripts = np.load(Path(transcripts), allow_pickle=True, encoding="bytes") if isinstance(transcripts, (str, Path)) else transcripts
        self.input_dim = input_dim
        if len(self.speech) == 0:
            raise ValueError("Speech dataset is empty")
        if self.transcripts is not None and len(self.speech) != len(self.transcripts):
            raise ValueError("Speech and transcript counts differ")

    def __len__(self):
        return len(self.speech)

    def __getitem__(self, index):
        features = torch.as_tensor(np.asarray(self.speech[index], dtype=np.float32))
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Utterance {index} must have shape (frames, {self.input_dim})")
        if features.shape[0] < 8:
            raise ValueError(f"Utterance {index} needs at least eight frames for three pyramidal layers")
        if not torch.isfinite(features).all():
            raise ValueError(f"Utterance {index} contains non-finite features")
        targets = None if self.transcripts is None else encode_transcript(self.transcripts[index])
        return features, targets


def collate_speech(batch):
    speech, targets = zip(*batch)
    lengths = torch.tensor([len(item) for item in speech], dtype=torch.long)
    inputs = pad_sequence(speech, batch_first=True)
    if targets[0] is None:
        if any(item is not None for item in targets):
            raise ValueError("A batch cannot mix labeled and unlabeled examples")
        return inputs, None, lengths, None
    if any(item is None for item in targets):
        raise ValueError("A batch cannot mix labeled and unlabeled examples")
    target_lengths = torch.tensor([len(item) for item in targets], dtype=torch.long)
    return inputs, pad_sequence(targets, batch_first=True, padding_value=PAD_INDEX), lengths, target_lengths


def make_loader(speech, transcripts=None, *, batch_size=64, shuffle=False, num_workers=0, input_dim=40):
    return DataLoader(SpeechDataset(speech, transcripts, input_dim), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, collate_fn=collate_speech)
