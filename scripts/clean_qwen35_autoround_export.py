#!/usr/bin/env python3
"""Remove AutoRound's duplicated source-checkpoint shard from a Qwen3.5 export.

AutoRound 0.14.2 may append model_extra_tensors.safetensors when the source
checkpoint uses ``model.language_model.*`` names and the converted text model
uses ``model.*`` names.  The primary quantized shards already contain the
converted weights; the extra shard is a duplicate BF16 copy.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    index_path = args.model_dir / "model.safetensors.index.json"
    extra_path = args.model_dir / "model_extra_tensors.safetensors"
    if not index_path.exists() or not extra_path.exists():
        raise FileNotFoundError("expected AutoRound index and extra tensor shard")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    extra_keys = [k for k, v in weight_map.items() if v == extra_path.name]
    print(f"extra shard: {extra_path.stat().st_size / 1e9:.3f} GB")
    print(f"indexed extra tensors: {len(extra_keys)}")
    if not args.apply:
        print("dry-run: pass --apply to remove the duplicate shard")
        return
    index["weight_map"] = {k: v for k, v in weight_map.items() if v != extra_path.name}
    # The original AutoRound metadata already describes the primary shards.
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    extra_path.unlink()
    print(f"removed {extra_path}")


if __name__ == "__main__":
    main()
