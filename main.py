"""Train or run the speech recognition project (NumPy and PyTorch required).

Examples, from this folder::

    python main.py train --train-speech train_new.npy --train-transcripts train_transcripts.npy --dev-speech dev_new.npy --dev-transcripts dev_transcripts.npy --checkpoint model.pth
    python main.py evaluate --speech dev_new.npy --transcripts dev_transcripts.npy --checkpoint model.pth
    python main.py predict --speech test_new.npy --checkpoint model.pth --output predictions.csv

Checkpoints store architecture settings and optimizer state. ``train --resume``
continues a saved run for ``--epochs`` additional epochs, keeping its saved
learning rate unless --learning-rate is supplied. A raw notebook state
dictionary can also be loaded with the matching dimension flags. The original
250-step greedy decoding limit is configurable with --max-decode-steps.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .dataset import LETTER_LIST, make_loader
    from .model import Seq2Seq
    from .train import predict, test, train
else:
    from dataset import LETTER_LIST, make_loader
    from model import Seq2Seq
    from train import predict, test, train


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate", "predict"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--checkpoint", type=Path, required=True)
        subparser.add_argument("--batch-size", type=positive_int, default=64)
        subparser.add_argument("--num-workers", type=int, default=0)
        subparser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        subparser.add_argument("--input-dim", type=positive_int, default=40)
        subparser.add_argument("--hidden-dim", type=positive_int, default=256)
        subparser.add_argument("--value-size", type=positive_int, default=128)
        subparser.add_argument("--key-size", type=positive_int, default=128)
        subparser.add_argument("--dropout", type=float, default=0.2)
        subparser.add_argument("--max-decode-steps", type=positive_int, default=250)
        if command == "train":
            subparser.add_argument("--train-speech", type=Path, required=True)
            subparser.add_argument("--train-transcripts", type=Path, required=True)
            subparser.add_argument("--dev-speech", type=Path, required=True)
            subparser.add_argument("--dev-transcripts", type=Path, required=True)
            subparser.add_argument("--epochs", type=positive_int, default=15)
            subparser.add_argument("--learning-rate", type=float, help="default: 0.001 for a new run; saved rate when resuming")
            subparser.add_argument("--teacher-forcing", type=float, default=0.8)
            subparser.add_argument("--grad-clip", type=float, default=2.0)
            subparser.add_argument("--seed", type=int, default=0)
            subparser.add_argument("--resume", type=Path)
        else:
            subparser.add_argument("--speech", type=Path, required=True)
            if command == "evaluate":
                subparser.add_argument("--transcripts", type=Path, required=True)
            else:
                subparser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    device = torch.device(args.device)
    config = {"input_dim": args.input_dim, "hidden_dim": args.hidden_dim,
              "value_size": args.value_size, "key_size": args.key_size,
              "lock_num": args.dropout, "vocab_size": len(LETTER_LIST)}
    saved = None
    if args.command == "train":
        if (args.learning_rate is not None and args.learning_rate <= 0) or args.grad_clip <= 0 or not 0 <= args.teacher_forcing <= 1:
            parser.error("learning rate and gradient clip must be positive; teacher forcing must be in [0, 1]")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        checkpoint_path = args.resume
    else:
        checkpoint_path = args.checkpoint
    if checkpoint_path is not None:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "model_config" in saved:
            config = saved["model_config"]
            if config["vocab_size"] != len(LETTER_LIST):
                raise ValueError("Checkpoint vocabulary size does not match LETTER_LIST")
    model = Seq2Seq(**config).to(device)
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"] if "model_state_dict" in saved else saved)
    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.num_workers,
                     "input_dim": config["input_dim"]}
    if args.command == "train":
        train_loader = make_loader(args.train_speech, args.train_transcripts, shuffle=True, **loader_kwargs)
        dev_loader = make_loader(args.dev_speech, args.dev_transcripts, **loader_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate if args.learning_rate is not None else 0.001)
        first_epoch = 0
        if saved is not None and "optimizer_state_dict" in saved:
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            first_epoch = saved["epoch"]
            if args.learning_rate is not None:
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(first_epoch + 1, first_epoch + args.epochs + 1):
            training = train(model, train_loader, optimizer, device, teacher_forcing=args.teacher_forcing, grad_clip=args.grad_clip)
            validation = test(model, dev_loader, device, max_decode_steps=args.max_decode_steps)
            print(json.dumps({"epoch": epoch, "train": training, "validation": validation}), flush=True)
            torch.save({"model_state_dict": model.state_dict(), "model_config": config,
                        "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch}, args.checkpoint)
    elif args.command == "evaluate":
        loader = make_loader(args.speech, args.transcripts, **loader_kwargs)
        print(json.dumps(test(model, loader, device, max_decode_steps=args.max_decode_steps)))
    else:
        loader = make_loader(args.speech, **loader_kwargs)
        results = predict(model, loader, device, max_decode_steps=args.max_decode_steps)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("Id", "Predicted"))
            writer.writerows(enumerate(results))


if __name__ == "__main__":
    main()
