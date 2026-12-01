"""Training, masked cross entropy, greedy decoding and validation metrics."""

import math
import time

import torch
from torch.nn import functional as F

if __package__:
    from .dataset import decode_tokens
else:
    from dataset import decode_tokens


def masked_loss(outputs, targets, lengths):
    """Average cross entropy over real target tokens, including EOS."""
    lengths = lengths.to(outputs.device)
    mask = torch.arange(targets.shape[1], device=outputs.device).unsqueeze(0) < lengths.unsqueeze(1)
    losses = F.cross_entropy(outputs.transpose(1, 2), targets, reduction="none")
    return losses.masked_select(mask).sum() / lengths.sum()


def edit_distance(first, second):
    """Levenshtein distance with memory proportional to the shorter string."""
    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for row, first_char in enumerate(first, 1):
        current = [row]
        for column, second_char in enumerate(second, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (first_char != second_char)))
        previous = current
    return previous[-1]


def train(model, loader, optimizer, device, *, teacher_forcing=0.8, grad_clip=2.0):
    """Train one epoch. The notebook's gradient clipping threshold is preserved."""
    model.train()
    started = time.monotonic()
    loss_sum = 0.0
    tokens = 0
    for inputs, targets, input_lengths, target_lengths in loader:
        if targets is None:
            raise ValueError("Training requires transcripts")
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs, _ = model(inputs, input_lengths, targets, teacher_forcing=teacher_forcing)
        loss = masked_loss(outputs, targets, target_lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        count = int(target_lengths.sum())
        loss_sum += loss.item() * count
        tokens += count
    if not tokens:
        raise ValueError("Training loader contains no target tokens")
    return {"loss": loss_sum / tokens, "seconds": time.monotonic() - started}


def test(model, loader, device, *, max_decode_steps=250):
    """Measure teacher-forced loss and full greedy transcript edit distance."""
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    tokens = 0
    distance_sum = 0
    characters = 0
    examples = 0
    try:
        with torch.no_grad():
            for inputs, targets, input_lengths, target_lengths in loader:
                if targets is None:
                    raise ValueError("Evaluation requires transcripts")
                inputs, targets = inputs.to(device), targets.to(device)
                outputs, _ = model(inputs, input_lengths, targets, teacher_forcing=1.0)
                count = int(target_lengths.sum())
                loss_sum += masked_loss(outputs, targets, target_lengths).item() * count
                tokens += count
                decoded, _ = model(inputs, input_lengths, max_decode_steps=max_decode_steps)
                for predicted, target in zip(decoded.argmax(-1).cpu(), targets.cpu()):
                    prediction_text, target_text = decode_tokens(predicted), decode_tokens(target)
                    distance_sum += edit_distance(prediction_text, target_text)
                    characters += len(target_text)
                    examples += 1
    finally:
        model.train(was_training)
    if not examples or not tokens:
        raise ValueError("Evaluation loader is empty")
    loss = loss_sum / tokens
    return {"loss": loss, "perplexity": math.exp(loss),
            "edit_distance": distance_sum / examples,
            "character_error_rate": distance_sum / characters if characters else None}


def predict(model, loader, device, *, max_decode_steps=250):
    """Return transcripts in loader order without changing the model's mode."""
    was_training = model.training
    model.eval()
    results = []
    try:
        with torch.no_grad():
            for inputs, _, input_lengths, _ in loader:
                outputs, _ = model(inputs.to(device), input_lengths, max_decode_steps=max_decode_steps)
                results.extend(decode_tokens(tokens) for tokens in outputs.argmax(-1).cpu())
    finally:
        model.train(was_training)
    return results
