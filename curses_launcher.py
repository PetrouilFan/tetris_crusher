"""Interactive curses UI to launch tetris with chosen arguments.

Provides a simple numeric-selection menu for:
 1. Mode: Human / AI
 2. AI Speed (ms) (1..2000 step 1) quick presets
 3. AI Instant mode toggle
 4. Render toggle (headless for AI)
 5. Start Game
 6. Quit

Controls:
  - Up/Down arrows or k/j to move selection
  - Left/Right or h/l to change a field value
  - Numbers: when focused on numeric field (speed) you can type digits then Enter to set
  - Space/Enter toggles boolean fields / activates Start
  - q exits
"""
from __future__ import annotations
import curses
import subprocess
import sys
import shlex
from dataclasses import dataclass

PYTHON = sys.executable

@dataclass
class Config:
    mode_ai: bool = False
    speed_ms: int = 1
    instant: bool = False
    render: bool = True

    def build_cmd(self) -> list[str]:
        cmd = [PYTHON, 'tetris.py']
        if self.mode_ai:
            cmd.append('--ai')
            if self.instant:
                cmd.append('--instant')
            if not self.render:
                cmd.append('--no-render')
            if self.speed_ms != 1 or self.instant:  # allow speed choice
                cmd.extend(['--speed', str(self.speed_ms)])
        return cmd

MENU_ITEMS = [
    'Mode',
    'AI Speed (ms)',
    'Instant (AI hard drop)',
    'Render graphics',
    'Start Game',
    'Quit'
]

PRESET_SPEEDS = [1, 2, 5, 10, 25, 50, 100, 250, 500, 750, 1000, 1500, 2000]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def draw(stdscr, cfg: Config, idx: int, msg: str | None):
    stdscr.clear()
    h, w = stdscr.getmaxyx()
    title = 'Tetris Launcher (curses)'
    stdscr.addstr(0, max(0, (w - len(title)) // 2), title, curses.A_BOLD)
    stdscr.hline(1, 0, '-', w)

    values = [
        'AI' if cfg.mode_ai else 'Human',
        f'{cfg.speed_ms} (←/→ change, digits to type, presets: +/-)',
        'ON' if cfg.instant else 'OFF',
        'ON' if cfg.render else 'OFF',
        '',
        ''
    ]
    for i, item in enumerate(MENU_ITEMS):
        y = 3 + i
        marker = '>' if i == idx else ' '
        if i == idx:
            attr = curses.A_REVERSE
        else:
            attr = curses.A_NORMAL
        stdscr.addstr(y, 2, f'{marker} {item:<20} {values[i]}', attr)

    stdscr.addstr(h - 4, 2, 'Enter/Space: toggle/select | Arrows: navigate/change | q: quit', curses.A_DIM)
    stdscr.addstr(h - 3, 2, 'Speed presets with +/- ; numbers then Enter to set explicit value.', curses.A_DIM)
    stdscr.addstr(h - 2, 2, 'Command: ' + ' '.join(shlex.quote(p) for p in cfg.build_cmd())[:w-4], curses.A_DIM)
    if msg:
        stdscr.addstr(h - 1, 2, msg[:w-4], curses.A_BOLD)
    stdscr.refresh()


def run_curses(stdscr):
    curses.curs_set(0)
    stdscr.nodelay(False)
    stdscr.keypad(True)
    cfg = Config()
    idx = 0
    msg = None
    typing_speed = ''

    while True:
        draw(stdscr, cfg, idx, msg)
        msg = None
        ch = stdscr.getch()
        if ch in (ord('q'), 27):  # q or ESC
            return
        if ch in (curses.KEY_UP, ord('k')):
            idx = (idx - 1) % len(MENU_ITEMS)
        elif ch in (curses.KEY_DOWN, ord('j')):
            idx = (idx + 1) % len(MENU_ITEMS)
        elif ch in (curses.KEY_LEFT, ord('h')):
            if idx == 0:
                cfg.mode_ai = not cfg.mode_ai
            elif idx == 1:
                # choose previous preset
                current = cfg.speed_ms
                try:
                    i = PRESET_SPEEDS.index(min(PRESET_SPEEDS, key=lambda x: abs(x-current)))
                    i = max(0, i-1)
                except ValueError:
                    i = 0
                cfg.speed_ms = PRESET_SPEEDS[i]
            elif idx == 2:
                cfg.instant = not cfg.instant
            elif idx == 3:
                cfg.render = not cfg.render
        elif ch in (curses.KEY_RIGHT, ord('l')):
            if idx == 0:
                cfg.mode_ai = not cfg.mode_ai
            elif idx == 1:
                current = cfg.speed_ms
                try:
                    i = PRESET_SPEEDS.index(min(PRESET_SPEEDS, key=lambda x: abs(x-current)))
                    i = min(len(PRESET_SPEEDS)-1, i+1)
                except ValueError:
                    i = 0
                cfg.speed_ms = PRESET_SPEEDS[i]
            elif idx == 2:
                cfg.instant = not cfg.instant
            elif idx == 3:
                cfg.render = not cfg.render
        elif ch in (ord('+'),):
            if idx == 1:
                cfg.speed_ms = PRESET_SPEEDS[min(len(PRESET_SPEEDS)-1, PRESET_SPEEDS.index(min(PRESET_SPEEDS, key=lambda x: abs(x-cfg.speed_ms)))+1)]
        elif ch in (ord('-'),):
            if idx == 1:
                cfg.speed_ms = PRESET_SPEEDS[max(0, PRESET_SPEEDS.index(min(PRESET_SPEEDS, key=lambda x: abs(x-cfg.speed_ms)))-1)]
        elif ch in (ord('\n'), ord('\r'), curses.KEY_ENTER, ord(' ')):
            if idx == 0:
                cfg.mode_ai = not cfg.mode_ai
            elif idx == 1 and typing_speed:
                try:
                    val = int(typing_speed)
                    cfg.speed_ms = clamp(val, 1, 5000)
                    msg = f'Set speed to {cfg.speed_ms} ms'
                except ValueError:
                    msg = 'Invalid number'
                typing_speed = ''
            elif idx == 2:
                cfg.instant = not cfg.instant
            elif idx == 3:
                cfg.render = not cfg.render
            elif idx == 4:  # Start Game
                cmd = cfg.build_cmd()
                curses.endwin()
                print('Launching:', ' '.join(shlex.quote(p) for p in cmd))
                try:
                    subprocess.run(cmd, check=False)
                except KeyboardInterrupt:
                    pass
                # After game returns, re-init curses
                stdscr.clear()
                curses.curs_set(0)
            elif idx == 5:
                return
        elif idx == 1 and ch in range(ord('0'), ord('9')+1):
            typing_speed += chr(ch)
        elif ch in (curses.KEY_BACKSPACE, 127, 8):
            typing_speed = typing_speed[:-1]

        # Ensure consistent rules: instant implies AI mode
        if cfg.instant and not cfg.mode_ai:
            cfg.mode_ai = True
        # In human mode ignore instant setting
        if not cfg.mode_ai:
            cfg.instant = False


def main():
    curses.wrapper(run_curses)


if __name__ == '__main__':
    main()
