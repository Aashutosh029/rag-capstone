"""
Script to analyze the dev corpus in data/raw/tutorial.
Counts files, words, lines, and characters to help evaluate corpus size before chunking.
"""

import argparse
from pathlib import Path
import statistics


def analyze_corpus(corpus_dir: Path):
    if not corpus_dir.exists():
        print(f"Error: Directory '{corpus_dir}' does not exist.")
        return

    md_files = list(corpus_dir.rglob("*.md"))
    all_files = [f for f in corpus_dir.rglob("*") if f.is_file()]

    if not all_files:
        print(f"No files found in '{corpus_dir}'.")
        return

    file_stats = []

    for file_path in md_files if md_files else all_files:
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            words = content.split()
            lines = content.splitlines()
            word_count = len(words)
            line_count = len(lines)
            char_count = len(content)

            file_stats.append({
                "path": file_path.relative_to(corpus_dir),
                "words": word_count,
                "lines": line_count,
                "chars": char_count
            })
        except Exception as e:
            print(f"Warning: Could not read {file_path}: {e}")

    if not file_stats:
        print("No readable files processed.")
        return

    word_counts = [s["words"] for s in file_stats]
    line_counts = [s["lines"] for s in file_stats]
    char_counts = [s["chars"] for s in file_stats]

    total_files = len(file_stats)
    total_words = sum(word_counts)
    total_lines = sum(line_counts)
    total_chars = sum(char_counts)

    avg_words = statistics.mean(word_counts)
    median_words = statistics.median(word_counts)
    min_words = min(word_counts)
    max_words = max(word_counts)

    print("=" * 60)
    print(f" CORPUS ANALYSIS REPORT: {corpus_dir}")
    print("=" * 60)
    print(f"Total Markdown Files  : {total_files}")
    print(f"Total Words           : {total_words:,}")
    print(f"Total Lines           : {total_lines:,}")
    print(f"Total Characters      : {total_chars:,}")
    print("-" * 60)
    print(f"Average Words / File  : {avg_words:.1f}")
    print(f"Median Words / File   : {median_words:.1f}")
    print(f"Min Words in a File   : {min_words}")
    print(f"Max Words in a File   : {max_words}")
    print("=" * 60)

    # Top 5 largest files by word count
    sorted_stats = sorted(file_stats, key=lambda x: x["words"], reverse=True)
    print("\nTop 5 Largest Files (by word count):")
    for s in sorted_stats[:5]:
        print(f"  - {s['path']} ({s['words']:,} words, {s['lines']} lines)")

    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count files and words in corpus directory.")
    parser.add_argument(
        "--dir",
        type=str,
        default="data/raw/tutorial",
        help="Path to corpus directory (default: data/raw/tutorial)"
    )
    args = parser.parse_args()
    analyze_corpus(Path(args.dir))
