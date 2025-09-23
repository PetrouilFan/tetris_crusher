"""
Multiprocessing benchmark runner for the Tetris AI.

Runs many headless games in separate processes and reports summary stats
(mean, std, min, median, max) for score, lines, pieces, duration, throughput, etc.

Defaults are defined as constants at the top and can be overridden via CLI:
  --procs / --processes / --threads <int>
  --games-per-proc / --games <int>
  --per-game
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np

from tetris import TetrisGame, TetrisAI


# ==================== Constants ====================
# Default to 15 processes as requested
NUM_PROCESSES: int = 15
GAMES_PER_PROCESS: int = 2
PRINT_PER_GAME: bool = False


@dataclass
class GameResult:
    score: int
    lines: int
    pieces: int
    duration_s: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "lines": self.lines,
            "pieces": self.pieces,
            "duration_s": self.duration_s,
            "pieces_per_s": (self.pieces / self.duration_s) if self.duration_s > 0 else float("inf"),
            "lines_per_s": (self.lines / self.duration_s) if self.duration_s > 0 else float("inf"),
            "score_per_piece": (self.score / self.pieces) if self.pieces > 0 else 0.0,
        }


def play_one_game() -> GameResult:
    """Run one headless, as-fast-as-possible AI game and return metrics."""
    game = TetrisGame()
    ai = TetrisAI()
    start = time.perf_counter()

    # Instant mode: repeatedly pick best move and hard drop until game over
    while not game.game_over:
        move = ai.choose_best_move(game)
        if not move:
            break
        ai.execute_move(game, move)

    end = time.perf_counter()
    return GameResult(
        score=game.score,
        lines=game.lines_cleared,
        pieces=game.total_pieces_placed,
        duration_s=end - start,
    )


def run_benchmark(num_procs: int, games_per_proc: int, print_per_game: bool) -> List[GameResult]:
    total_games = num_procs * games_per_proc
    results: List[GameResult] = []
    futures = []
    with ProcessPoolExecutor(max_workers=num_procs) as executor:
        for _ in range(total_games):
            futures.append(executor.submit(play_one_game))
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            if print_per_game:
                d = res.as_dict()
                print(
                    f"game score={d['score']} lines={d['lines']} pieces={d['pieces']} "
                    f"dur={d['duration_s']:.3f}s pps={d['pieces_per_s']:.2f} lps={d['lines_per_s']:.2f} "
                    f"spp={d['score_per_piece']:.2f}"
                )
    return results


def summarize(results: List[GameResult]) -> None:
    if not results:
        print("No results to summarize.")
        return

    scores = np.array([r.score for r in results], dtype=np.float64)
    lines = np.array([r.lines for r in results], dtype=np.float64)
    pieces = np.array([r.pieces for r in results], dtype=np.float64)
    durations = np.array([r.duration_s for r in results], dtype=np.float64)

    pieces_per_s = pieces / np.maximum(durations, 1e-9)
    lines_per_s = lines / np.maximum(durations, 1e-9)
    score_per_piece = np.divide(scores, np.maximum(pieces, 1.0))

    def stats(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "median": float(np.median(arr)),
        }

    summary = {
        "score": stats(scores),
        "lines": stats(lines),
        "pieces": stats(pieces),
        "duration_s": stats(durations),
        "pieces_per_s": stats(pieces_per_s),
        "lines_per_s": stats(lines_per_s),
        "score_per_piece": stats(score_per_piece),
    }

    total_games = len(results)
    total_duration = float(np.sum(durations))
    print("==== Tetris AI Benchmark (multiprocessing) ====")
    print(f"games: {total_games}")
    print(f"wall time (sum of per-game times): {total_duration:.3f}s")
    for key in [
        "score",
        "lines",
        "pieces",
        "duration_s",
        "pieces_per_s",
        "lines_per_s",
        "score_per_piece",
    ]:
        s = summary[key]
        print(
            f"{key:16} mean={s['mean']:.3f} std={s['std']:.3f} min={s['min']:.3f} "
            f"median={s['median']:.3f} max={s['max']:.3f}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multiprocessing Tetris AI benchmark")
    p.add_argument("--procs", "--processes", "--threads", type=int, default=NUM_PROCESSES,
                   help="Number of processes (alias: --threads)")
    p.add_argument("--games-per-proc", "--games", type=int, default=GAMES_PER_PROCESS,
                   help="Games per process")
    p.add_argument("--per-game", action="store_true", help="Print per-game stats as they finish")
    return p.parse_args()


def main():
    args = parse_args()
    num_procs = getattr(args, 'procs', None)
    if num_procs is None:
        num_procs = NUM_PROCESSES
    games_per_proc = getattr(args, 'games_per_proc', None)
    if games_per_proc is None:
        games_per_proc = GAMES_PER_PROCESS

    t0 = time.perf_counter()
    results = run_benchmark(num_procs, games_per_proc, args.per_game)
    t1 = time.perf_counter()
    summarize(results)
    print(f"elapsed wall time: {t1 - t0:.3f}s")


if __name__ == "__main__":
    # Windows uses spawn; keep guard for subprocess safety
    try:
        import multiprocessing as mp
        mp.freeze_support()
    except Exception:
        pass
    main()
