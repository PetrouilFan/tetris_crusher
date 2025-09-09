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
