"""Listen, Attend and Spell: a pyramidal BLSTM encoder and attention decoder."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

if __package__:
    from .dataset import EOS_INDEX, PAD_INDEX, SOS_INDEX
else:
    from dataset import EOS_INDEX, PAD_INDEX, SOS_INDEX


class LockedDropout(nn.Module):
    """Use one feature mask across all time steps of each utterance.

    Adapted from Salesforce's awd-lstm-lm/locked_dropout.py.
    """

    def forward(self, x, dropout=0.5):
        if not self.training or dropout == 0:
            return x
        mask = x.new_empty(x.shape[0], 1, x.shape[2]).bernoulli_(1 - dropout)
        return x * mask / (1 - dropout)


class Attention(nn.Module):
    def forward(self, query, key, value, lengths):
        energy = torch.bmm(key, query.unsqueeze(2)).squeeze(2)
        positions = torch.arange(key.shape[1], device=key.device)
        padding = positions.unsqueeze(0) >= lengths.to(key.device).unsqueeze(1)
        attention = energy.masked_fill(padding, float("-inf")).softmax(dim=1)
        return torch.bmm(attention.unsqueeze(1), value).squeeze(1), attention


class pBLSTM(nn.Module):
    """Concatenate adjacent frames, halving sequence lengths before a BLSTM."""

    def __init__(self, input_dim, hidden_dim, lock_num):
        super().__init__()
        self.blstm = nn.LSTM(input_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.locked_dropout = LockedDropout()
        self.lock_num = lock_num

    def forward(self, packed):
        output, lengths = pad_packed_sequence(packed, batch_first=True)
        steps = output.shape[1] // 2
        output = output[:, :steps * 2].reshape(output.shape[0], steps, output.shape[2] * 2)
        output = self.locked_dropout(output, self.lock_num)
        return self.blstm(pack_padded_sequence(output, lengths // 2, batch_first=True, enforce_sorted=False))


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, value_size=128, key_size=128, lock_num=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.pBLSTM1 = pBLSTM(hidden_dim * 4, hidden_dim, lock_num)
        self.pBLSTM2 = pBLSTM(hidden_dim * 4, hidden_dim, lock_num)
        self.pBLSTM3 = pBLSTM(hidden_dim * 4, hidden_dim, lock_num)
        self.key_network = nn.Linear(hidden_dim * 2, key_size)
        self.value_network = nn.Linear(hidden_dim * 2, value_size)

    def forward(self, x, lengths):
        lengths = lengths.detach().to(device="cpu", dtype=torch.long)
        if torch.any(lengths < 8) or torch.any(lengths > x.shape[1]):
            raise ValueError("Speech lengths must be between eight frames and the padded input length")
        outputs, _ = self.lstm(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
        for layer in (self.pBLSTM1, self.pBLSTM2, self.pBLSTM3):
            outputs, _ = layer(outputs)
        linear_input, linear_lengths = pad_packed_sequence(outputs, batch_first=True)
        return self.key_network(linear_input), self.value_network(linear_input), linear_lengths


class Decoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim, value_size=128, key_size=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=PAD_INDEX)
        self.lstm1 = nn.LSTMCell(hidden_dim + value_size, hidden_dim)
        self.lstm2 = nn.LSTMCell(hidden_dim, key_size)
        self.attention = Attention()
        self.character_prob = nn.Linear(key_size + value_size, vocab_size)

    def forward(self, key, values, lengths, text=None, *, teacher_forcing=0.8, max_decode_steps=250):
        if not 0 <= teacher_forcing <= 1:
            raise ValueError("teacher_forcing must be between zero and one")
        if max_decode_steps < 1:
            raise ValueError("max_decode_steps must be positive")
        batch_size = key.shape[0]
        steps = text.shape[1] if text is not None else max_decode_steps
        token = torch.full((batch_size,), SOS_INDEX, device=key.device, dtype=torch.long)
        context = values.new_zeros(batch_size, values.shape[2])
        hidden_states = [None, None]
        predictions = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=key.device)
        for step in range(steps):
            char_embed = self.embedding(token)
            hidden_states[0] = self.lstm1(torch.cat((char_embed, context), dim=1), hidden_states[0])
            hidden_states[1] = self.lstm2(hidden_states[0][0], hidden_states[1])
            output = hidden_states[1][0]
            context, attention = self.attention(output, key, values, lengths)
            prediction = self.character_prob(torch.cat((output, context), dim=1))
            predictions.append(prediction)
            token = prediction.argmax(dim=-1)
            if text is not None:
                use_target = torch.rand(batch_size, device=key.device) < teacher_forcing
                token = torch.where(use_target, text[:, step], token)
            else:
                finished |= token.eq(EOS_INDEX)
                token = torch.where(finished, EOS_INDEX, token)
                if finished.all():
                    break
        return torch.stack(predictions, dim=1), attention


class Seq2Seq(nn.Module):
    """Default dimensions match the notebook and its saved parameter names."""

    def __init__(self, input_dim=40, vocab_size=35, hidden_dim=256, value_size=128, key_size=128, lock_num=0.2):
        super().__init__()
        if not 0 <= lock_num < 1:
            raise ValueError("lock_num must be in [0, 1)")
        self.encoder = Encoder(input_dim, hidden_dim, value_size, key_size, lock_num)
        self.decoder = Decoder(vocab_size, hidden_dim * 2, value_size, key_size)

    def forward(self, speech_input, speech_len, text_input=None, *, teacher_forcing=0.8, max_decode_steps=250):
        key, value, lengths = self.encoder(speech_input, speech_len)
        return self.decoder(key, value, lengths, text_input,
                            teacher_forcing=teacher_forcing, max_decode_steps=max_decode_steps)
