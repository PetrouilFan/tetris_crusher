# Tetris Crusher

Minimal Tetris implementation with heuristic AI autoplay.

## Screenshot

![Tetris Crusher gameplay](assets/game.png)

## Usage

By default the program runs the AI.

```
python tetris.py              # Run AI at default fastest speed with rendering
python tetris.py --speed 25   # Run AI at slower speed (approx human baseline at 1, 25 is moderate)
python tetris.py --instant    # AI instantly hard-drops every piece
python tetris.py --no-render  # Headless AI (useful for benchmarking)
python tetris.py --instant --no-render --speed 100  # Fastest headless autoplay
```

### Human Mode
```
python tetris.py --human-mode
```
Controls:
- Left / Right arrows: move
- Up arrow: rotate
- Down arrow: soft drop
- Space: hard drop
- R: restart after game over

### Flags
- `--human-mode` : play manually (AI is default if omitted)
- `--speed <1-100>` : AI speed percentage (1 = 500ms gravity; 100 = 1ms)
- `--instant` : AI hard-drops pieces immediately
- `--no-render` : headless AI (no pygame window)

## Dependencies
Install requirements:
```
pip install -r requirements.txt
```

## Notes
The AI uses a classic weighted heuristic (lines cleared, aggregate height, holes, bumpiness). Adjust weights in `TetrisAI` for experimentation.

## Performance

The AI performance can be benchmarked using the included script:

```
python benchmark_threads.py
```

This runs multiple games in parallel and reports aggregate statistics.

### Benchmark Results

#### Original Algorithm
- Wall time (sum): 1509.030s
- Score (mean): 492,768,073
- Lines cleared (mean): 7,171
- Pieces per second (mean): 328.317
- Lines per second (mean): 134.998

#### Improved Algorithm
- Wall time (sum): 21,411.892s
- Score (mean): 1,527,206,812
- Lines cleared (mean): 12,331
- Pieces per second (mean): 31.517
- Lines per second (mean): 13.014

The improved algorithm achieves significantly higher scores and lines cleared but operates at a slower pace, prioritizing strategic placement over speed.
