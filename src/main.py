"""
CS533 Assignment 1 - Word Embeddings, Semantic Drift, and Retrieval Across Two
Decades of News.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr

Entry point. Run from the repository root, e.g.

    python src/main.py part1
    python src/main.py part2 [--retrain]
    python src/main.py part3

Part 4 will be added as a further sub-command.
"""
import argparse
import sys
from pathlib import Path

# make `import config`, `import part1...` work regardless of the CWD
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="CS533 HW1 pipeline")
    parser.add_argument("part", choices=["part1", "part2", "part3"],
                        help="which part of the assignment to run")
    parser.add_argument("--retrain", action="store_true",
                        help="part2: retrain the Word2Vec models even if they exist")
    args = parser.parse_args()

    if args.part == "part1":
        from part1.run import run
        run()
    elif args.part == "part2":
        from part2.run import run
        run(retrain=args.retrain)
    elif args.part == "part3":
        from part3.run import run
        run()


if __name__ == "__main__":
    main()
