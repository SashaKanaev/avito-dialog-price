import argparse
import time
from pathlib import Path

import candidates
import extractor
import judge
import torch

WEIGHTS = Path(__file__).parent / "weights"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="test.csv или val.csv")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--bert", default="cointegrated/rubert-tiny2")
    parser.add_argument("--qwen", default="Qwen/Qwen3-4B-Instruct-2507")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Нужна видеокарта NVIDIA с поддержкой CUDA")
    if args.output.resolve() == args.data.resolve():
        parser.error("Выберите отдельный файл для результата")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    start = time.monotonic()
    chats = extractor.load_data(args.data)
    sources = extractor.extract(
        chats, args.bert, [WEIGHTS / "tiny.safetensors", WEIGHTS / "tiny2.safetensors"]
    )
    ranked = [candidates.rank(*items) for items in zip(*sources)]
    menus = [candidates.menu(items) for items in ranked]
    print(f"Qwen: {sum(map(bool, menus))}/{len(chats)} chats", flush=True)
    votes = judge.vote(chats, menus, args.qwen, WEIGHTS / "adapter")
    predictions = [
        candidates.choose(items, votes.get(i), chats[i].vertical) for i, items in enumerate(ranked)
    ]
    if any(chat.target != "NONE" for chat in chats):
        score, groups, _ = extractor.metrics(chats, predictions)
        print(f"Macro-F1 {score:.6f}", groups)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    extractor.write_output(args.output, chats, predictions)
    print(f"{args.output} ({time.monotonic() - start:.1f} s)")


if __name__ == "__main__":
    main()
