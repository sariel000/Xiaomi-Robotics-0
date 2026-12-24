#!/usr/bin/env python3
"""Export only model weights from our published complete ZeRO2 checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from mibot.robocoliseum2.inference_weights import export_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    result = export_checkpoint(args.checkpoint, args.output)
    print("INFERENCE_EXPORT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
