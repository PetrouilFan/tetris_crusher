import random
import sys
import time
import pygame
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Sequence

class TetrisGame:
    """
    A minimal Tetris game implementation optimized for both human play and AI training.
    Exposes comprehensive game state information for reinforcement learning.
    """
    
    # Tetris pieces (tetrominoes) represented as 2D arrays
    PIECES = {
        'I': [
            ['....', 'IIII', '....', '....'],
            ['..I.', '..I.', '..I.', '..I.'],
            ['....', 'IIII', '....', '....'],
            ['..I.', '..I.', '..I.', '..I.']
        ],
        'O': [
            ['OO', 'OO'],
            ['OO', 'OO'],
            ['OO', 'OO'],
            ['OO', 'OO']
        ],
        'T': [
            ['.T.', 'TTT', '...'],
            ['.T.', '.TT', '.T.'],
            ['...', 'TTT', '.T.'],
            ['.T.', 'TT.', '.T.']
        ],
        'S': [
            ['.SS', 'SS.', '...'],
            ['.S.', '.SS', '..S'],
            ['.SS', 'SS.', '...'],
            ['.S.', '.SS', '..S']
        ],
        'Z': [
            ['ZZ.', '.ZZ', '...'],
            ['..Z', '.ZZ', '.Z.'],
            ['ZZ.', '.ZZ', '...'],
            ['..Z', '.ZZ', '.Z.']
        ],
        'J': [
            ['J..', 'JJJ', '...'],
            ['.JJ', '.J.', '.J.'],
            ['...', 'JJJ', '..J'],
            ['.J.', '.J.', 'JJ.']
        ],
        'L': [
            ['..L', 'LLL', '...'],
            ['.L.', '.L.', '.LL'],
            ['...', 'LLL', 'L..'],
            ['LL.', '.L.', '.L.']
        ]
    }
    
    PIECE_COLORS = {
        'I': (0, 255, 255),    # Cyan
        'O': (255, 255, 0),    # Yellow
        'T': (128, 0, 128),    # Purple
        'S': (0, 255, 0),      # Green
        'Z': (255, 0, 0),      # Red
        'J': (0, 0, 255),      # Blue
        'L': (255, 165, 0),    # Orange
        '.': (0, 0, 0),        # Empty
        'G': (128, 128, 128)   # Ghost piece
    }
    
    def __init__(self, width: int = 10, height: int = 20):
        """
        Initialize the Tetris game.
        
        Args:
            width: Board width in blocks
            height: Board height in blocks
        """
        self.width = width
        self.height = height
        self.board = np.zeros((height, width), dtype=int)
        
        # Game state
        self.score = 0
        self.lines_cleared = 0
        self.level = 1
        self.game_over = False
        
        # Piece management
        self.piece_types = list(self.PIECES.keys())
        self.bag = []
        self.current_piece = None
        self.current_piece_type = None
        self.current_position = [0, 0]  # [row, col]
        self.current_rotation = 0
        self.next_pieces = []
        
        # Initialize pieces
        self._refill_bag()
        self.next_pieces = [self._get_next_piece() for _ in range(3)]
        self._spawn_new_piece()
        
        # Statistics for AI
        self.total_pieces_placed = 0
        self.max_height = 0
        self.holes = 0
        self.bumpiness = 0
        
    def _refill_bag(self):
        """Refill the piece bag using the 7-bag system for fair piece distribution."""
        self.bag = self.piece_types.copy()
        random.shuffle(self.bag)
    
    def _get_next_piece(self) -> str:
        """Get the next piece from the bag."""
        if not self.bag:
            self._refill_bag()
        return self.bag.pop()
    
    def _spawn_new_piece(self):
        """Spawn a new piece at the top of the board."""
        if not self.next_pieces:
            self.next_pieces = [self._get_next_piece() for _ in range(3)]
        
        self.current_piece_type = self.next_pieces.pop(0)
        self.next_pieces.append(self._get_next_piece())
        
        self.current_piece = self.PIECES[self.current_piece_type][0]
        self.current_rotation = 0
        self.current_position = [0, self.width // 2 - len(self.current_piece[0]) // 2]
        
        # Check if the new piece can be placed
        if self._check_collision(self.current_piece, self.current_position):
            self.game_over = True
    
    def _check_collision(self, piece: Optional[List[str]], position: List[int], rotation: Optional[int] = None) -> bool:
        """Check if a piece collides with the board or other pieces."""
        if piece is None:
            return True
        if rotation is not None and self.current_piece_type is not None:
            piece = self.PIECES[self.current_piece_type][rotation]
        
        row, col = position
        for i, piece_row in enumerate(piece):
            for j, cell in enumerate(piece_row):
                if cell != '.':
                    new_row, new_col = row + i, col + j
                    if (new_row >= self.height or new_col < 0 or new_col >= self.width or
                        (new_row >= 0 and self.board[new_row, new_col] != 0)):                        return True
        return False
    
    def _place_piece(self):
        """Place the current piece on the board."""
        row, col = self.current_position
        if self.current_piece is None:
            return
        for i, piece_row in enumerate(self.current_piece):
            for j, cell in enumerate(piece_row):
                if cell != '.':
                    board_row = row + i
                    if board_row >= 0:
                        self.board[board_row, col + j] = ord(cell)
        
        self.total_pieces_placed += 1        
        # Check for game over before clearing lines
        # If any piece is placed in the top few rows, check for game over
        if row <= 2:  # If piece was placed in top 3 rows
            for col_check in range(self.width):
                if self.board[0, col_check] != 0 or self.board[1, col_check] != 0:
                    self.game_over = True
                    return
        
        self._clear_lines()
        self._update_statistics()
        self._spawn_new_piece()
    
    def _clear_lines(self):
        """Clear completed lines and update score."""
        lines_cleared_count = 0
        
        # Keep checking for full lines until no more are found
        # This handles cases where clearing lines might create new full lines
        while True:
            full_lines = np.all(self.board != 0, axis=1)
            lines_to_clear = [i for i, full in enumerate(full_lines) if full]
            
            if not lines_to_clear:
                break
                
            # Remove cleared lines from bottom to top
            for line_index in reversed(lines_to_clear):
                self.board = np.delete(self.board, line_index, axis=0)
                self.board = np.insert(self.board, 0, np.zeros(self.width, dtype=int), axis=0)
            
            lines_cleared_count += len(lines_to_clear)
        
        # Update score and level
        if lines_cleared_count > 0:
            self.lines_cleared += lines_cleared_count
            # Tetris scoring system - score based on lines cleared in this turn
            line_scores = [0, 100, 300, 500, 800]
            self.score += line_scores[min(lines_cleared_count, 4)] * self.level
            self.level = self.lines_cleared // 10 + 1
    
    def _update_statistics(self):
        """Update board statistics for AI training."""
        # Calculate max height
        self.max_height = 0
        for col in range(self.width):
            for row in range(self.height):
                if self.board[row, col] != 0:
                    self.max_height = max(self.max_height, self.height - row)
                    break
        
        # Calculate holes (empty cells with filled cells above)
        self.holes = 0
        for col in range(self.width):
            filled_found = False
            for row in range(self.height):
                if self.board[row, col] != 0:
                    filled_found = True
                elif filled_found and self.board[row, col] == 0:
                    self.holes += 1
        
        # Calculate bumpiness (sum of height differences between adjacent columns)
        column_heights = []
        for col in range(self.width):
            height = 0
            for row in range(self.height):
                if self.board[row][col] != 0:
                    height = self.height - row
                    break
            column_heights.append(height)
        
        self.bumpiness = sum(abs(column_heights[i] - column_heights[i + 1]) 
                           for i in range(len(column_heights) - 1))
    
    def move_left(self) -> bool:
        """Move the current piece left."""
        new_position = [self.current_position[0], self.current_position[1] - 1]
        if not self._check_collision(self.current_piece, new_position):
            self.current_position = new_position
            return True
        return False
    
    def move_right(self) -> bool:
        """Move the current piece right."""
        new_position = [self.current_position[0], self.current_position[1] + 1]
        if not self._check_collision(self.current_piece, new_position):
            self.current_position = new_position
            return True
        return False
    
    def move_down(self) -> bool:
        """Move the current piece down. Returns False if the piece lands."""
        new_position = [self.current_position[0] + 1, self.current_position[1]]
        if not self._check_collision(self.current_piece, new_position):
            self.current_position = new_position
            return True
        else:
            self._place_piece()
            return False
    
    def rotate_clockwise(self) -> bool:
        """Rotate the current piece clockwise."""
        new_rotation = (self.current_rotation + 1) % 4
        if self.current_piece_type is None:
            return False
        new_piece = self.PIECES[self.current_piece_type][new_rotation]
        
        # Try basic rotation
        if not self._check_collision(new_piece, self.current_position, new_rotation):
            self.current_rotation = new_rotation
            self.current_piece = new_piece
            return True
        
        # Try wall kicks (simplified)
        for kick in [[-1, 0], [1, 0], [0, -1], [0, 1]]:
            kick_position = [self.current_position[0] + kick[0], self.current_position[1] + kick[1]]
            if not self._check_collision(new_piece, kick_position, new_rotation):
                self.current_rotation = new_rotation
                self.current_piece = new_piece
                self.current_position = kick_position
                return True
        
        return False
    
    def hard_drop(self):
        """Drop the piece to the bottom immediately."""
        while self.move_down():
            pass
    
    def get_ghost_position(self) -> List[int]:
        """Get the position where the current piece would land if hard dropped."""
        ghost_position = self.current_position.copy()
        while not self._check_collision(self.current_piece, [ghost_position[0] + 1, ghost_position[1]]):
            ghost_position[0] += 1
        return ghost_position
    
    def get_board_state(self) -> np.ndarray:
        """Get the current board state as a numpy array for AI training."""
        # Convert board to binary (0 for empty, 1 for filled)
        return (self.board != 0).astype(np.int8)
    
    def get_board_with_current_piece(self) -> np.ndarray:
        """Get board state including the current piece."""
        board_copy = self.board.copy()
        
        # Add current piece to the board
        if self.current_piece:
            row, col = self.current_position
            for i, piece_row in enumerate(self.current_piece):
                for j, cell in enumerate(piece_row):
                    if cell != '.' and row + i >= 0 and row + i < self.height and col + j >= 0 and col + j < self.width:
                        board_copy[row + i, col + j] = ord(cell)
        
        return (board_copy != 0).astype(np.int8)
    
    def get_game_state(self) -> Dict[str, Any]:
        """Get comprehensive game state for AI training."""
        return {
            'board': self.get_board_state(),
            'board_with_piece': self.get_board_with_current_piece(),
            'current_piece_type': self.current_piece_type,
            'current_position': self.current_position.copy(),
            'current_rotation': self.current_rotation,
            'next_pieces': self.next_pieces.copy(),
            'score': self.score,
            'lines_cleared': self.lines_cleared,
            'level': self.level,
            'total_pieces_placed': self.total_pieces_placed,
            'max_height': self.max_height,
            'holes': self.holes,
            'bumpiness': self.bumpiness,
            'game_over': self.game_over
        }
    
    def reset(self):
        """Reset the game to initial state."""
        self.__init__(self.width, self.height)


class TetrisAI:
    """Heuristic AI for Tetris following classic (Code Bullet / Dellacherie-inspired) weighted features.

    Weights (sourced from commonly referenced trained heuristic set):
        lines_cleared_weight    = 0.760666
        aggregate_height_weight = -0.510066
        holes_weight            = -0.35663
        bumpiness_weight        = -0.184483

    The AI examines every possible rotation and horizontal placement for the current piece, performs a
    simulated hard drop, scores the resulting board, and chooses the move with the highest evaluation.
    """

    def __init__(self,
                 w_lines: float = 0.760666,
                 w_height: float = -0.510066,
                 w_holes: float = -0.35663,
                 w_bumpiness: float = -0.184483,
                 w_landing: float = -0.01,
                 w_row_trans: float = -0.001,
                 w_col_trans: float = -0.001,
                 w_wells: float = -0.001,
                 w_hole_depth: float = -0.001):
        self.w_lines = w_lines
        self.w_height = w_height
        self.w_holes = w_holes
        self.w_bumpiness = w_bumpiness
        self.w_landing = w_landing
        self.w_row_trans = w_row_trans
        self.w_col_trans = w_col_trans
        self.w_wells = w_wells
        self.w_hole_depth = w_hole_depth

    # ---------- Public API ----------
    def choose_best_move(self, game: TetrisGame) -> Optional[Dict[str, float]]:
        """Return best move dict: {rotation: int, col: int} for current piece.
        Returns None if no legal move (game over)."""
        if game.game_over or game.current_piece_type is None:
            return None
        piece_type = game.current_piece_type
        best_score = -float('inf')
        best_move: Optional[Dict[str, float]] = None

        # Consider up to 4 rotations but avoid duplicate shapes (O piece or symmetric states)
        seen_rotation_shapes: List[List[str]] = []
        for rotation in range(4):
            shape = game.PIECES[piece_type][rotation]
            # Skip duplicate rotation shapes
            if any(self._shapes_equal(shape, s) for s in seen_rotation_shapes):
                continue
            seen_rotation_shapes.append(shape)

            min_col, max_col = self._valid_column_range(shape, game.width)
            for col in range(min_col, max_col + 1):
                placement = self._simulate_placement(game, piece_type, rotation, col)
                if placement is None:
                    continue
                board_after, lines_cleared, landing_row = placement
                features = self._board_features(board_after)
                landing_height = game.height - landing_row
                score = (self.w_lines * lines_cleared +
                         self.w_height * features['aggregate_height'] +
                         self.w_holes * features['holes'] +
                         self.w_bumpiness * features['bumpiness'] +
                         self.w_landing * landing_height +
                         self.w_row_trans * features['row_transitions'] +
                         self.w_col_trans * features['col_transitions'] +
                         self.w_wells * features['wells'] +
                         self.w_hole_depth * features['hole_depth'])
                # Tie-breaking preference: fewer holes, lower height
                if score > best_score or (abs(score - best_score) < 1e-9 and best_move is not None and (features['holes'] < best_move['holes'] or (features['holes'] == best_move['holes'] and features['aggregate_height'] < best_move['agg_height']))):
                    best_score = score
                    best_move = {
                        'rotation': rotation,
                        'col': col,
                        'score': score,
                        'lines': lines_cleared,
                        'holes': features['holes'],
                        'agg_height': features['aggregate_height'],
                        'bumpiness': features['bumpiness']
                    }
        return best_move

    def execute_move(self, game: TetrisGame, move: Optional[Dict[str, float]]):
        """Execute the chosen move on the live game (rotate, move horizontally, then hard drop)."""
        if not move:
            return
        target_rotation = move['rotation']
        # Rotate piece
        attempts = 0
        while game.current_rotation != target_rotation and attempts < 6:
            game.rotate_clockwise()
            attempts += 1
        # Horizontal move
        target_col = move['col']
        # Determine leftmost occupied column of current rotation to align properly
        if game.current_piece is None:
            return
        left_offset = self._left_offset(game.current_piece)
        # Current leftmost actual column
        current_left = game.current_position[1] + left_offset
        while current_left > target_col:
            if not game.move_left():
                break
            current_left = game.current_position[1] + left_offset
        while current_left < target_col:
            if not game.move_right():
                break
            current_left = game.current_position[1] + left_offset
        # Drop
        game.hard_drop()

    # ---------- Simulation Helpers ----------
    def _simulate_placement(self, game: TetrisGame, piece_type: str, rotation: int, target_col: int) -> Optional[Tuple[list, int, int]]:
        """Simulate dropping piece_type with rotation so that its leftmost occupied cell is at target_col.
        Returns (board_after, lines_cleared, landing_row) or None if invalid."""
        shape = game.PIECES[piece_type][rotation]
        board = game.board.copy()
        # Compute horizontal offsets
        left_off = self._left_offset(shape)
        right_off = self._right_offset(shape)
        shape_width = len(shape[0]) - left_off - right_off
        # Validate column fits
        if target_col < 0 or target_col + shape_width > game.width:
            return None
        # Determine initial row (start above board if needed)
        row = -self._top_empty_rows(shape)
        # Drop until collision
        while True:
            if self._collision(board, shape, row + 1, target_col - left_off, game.height, game.width):
                break
            row += 1
            if row > game.height:  # Safety
                return None
        # Final row placement
        if self._collision(board, shape, row, target_col - left_off, game.height, game.width):
            return None
        self._place_on_board(board, shape, row, target_col - left_off)
        # Count lines cleared
        full_lines = np.all(board != 0, axis=1)
        lines_to_clear = [r for r, full in enumerate(full_lines) if full]
        lines_cleared = len(lines_to_clear)
        if lines_cleared:
            for r in reversed(lines_to_clear):
                board = np.delete(board, r, axis=0)
                board = np.insert(board, 0, np.zeros(game.width, dtype=int), axis=0)
        return board, lines_cleared, row

    def _board_features(self, board: list) -> Dict[str, float]:
        """Return dict of board features."""
        height = board.shape[0]
        width = board.shape[1]
        col_heights = [0] * width
        holes = 0
        hole_depth = 0
        wells = 0
        row_transitions = 0
        col_transitions = 0
        for c in range(width):
            block_found = False
            for r in range(height):
                if board[r, c] != 0:
                    if not block_found:
                        col_heights[c] = height - r
                        block_found = True
                else:
                    if block_found:
                        holes += 1
                        hole_depth += height - r
                        # check if well
                        left_wall = c == 0 or np.any(board[r:, c-1] != 0)
                        right_wall = c == width-1 or np.any(board[r:, c+1] != 0)
                        if left_wall and right_wall:
                            wells += height - r
        aggregate_height = sum(col_heights)
        bumpiness = sum(abs(col_heights[i] - col_heights[i + 1]) for i in range(width - 1))
        # row transitions
        for r in range(height):
            row = board[r]
            for c in range(width - 1):
                if (row[c] == 0) != (row[c+1] == 0):
                    row_transitions += 1
        # col transitions
        for c in range(width):
            for r in range(height - 1):
                if (board[r, c] == 0) != (board[r+1, c] == 0):
                    col_transitions += 1
        return {
            'aggregate_height': aggregate_height,
            'holes': holes,
            'bumpiness': bumpiness,
            'row_transitions': row_transitions,
            'col_transitions': col_transitions,
            'wells': wells,
            'hole_depth': hole_depth,
        }

    # ---------- Low-level shape / collision utilities ----------
    def _valid_column_range(self, shape: Sequence[str], board_width: int) -> Tuple[int, int]:
        left_off = self._left_offset(shape)
        right_off = self._right_offset(shape)
        shape_width = len(shape[0]) - left_off - right_off
        return 0, board_width - shape_width

    def _left_offset(self, shape: Sequence[str]) -> int:
        for col in range(len(shape[0])):
            if any(row[col] != '.' for row in shape):
                return col
        return 0

    def _right_offset(self, shape: Sequence[str]) -> int:
        for col in range(len(shape[0]) - 1, -1, -1):
            if any(row[col] != '.' for row in shape):
                return len(shape[0]) - 1 - col
        return 0

    def _top_empty_rows(self, shape: Sequence[str]) -> int:
        empty = 0
        for row in shape:
            if all(c == '.' for c in row):
                empty += 1
            else:
                break
        return empty

    def _collision(self, board: list, shape: Sequence[str], row: int, col: int, height: int, width: int) -> bool:
        for r, row_str in enumerate(shape):
            for c, ch in enumerate(row_str):
                if ch == '.':
                    continue
                br = row + r
                bc = col + c
                if br >= height or bc < 0 or bc >= width:
                    return True
                if br >= 0 and board[br, bc] != 0:
                    return True
        return False

    def _place_on_board(self, board: list, shape: Sequence[str], row: int, col: int):
        for r, row_str in enumerate(shape):
            for c, ch in enumerate(row_str):
                if ch != '.':
                    br = row + r
                    if br >= 0:
                        board[br, col + c] = ord(ch)

    def _shapes_equal(self, a: Sequence[str], b: Sequence[str]) -> bool:
        return list(a) == list(b)


class TetrisRenderer:
    """Simple pygame renderer for human play."""
    
    def __init__(self, game: TetrisGame, cell_size: int = 30):
        pygame.init()
        self.game = game
        self.cell_size = cell_size
        
        # Screen dimensions
        self.board_width = game.width * cell_size
        self.board_height = game.height * cell_size
        self.info_width = 200
        self.screen_width = self.board_width + self.info_width
        self.screen_height = self.board_height
        
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        pygame.display.set_caption("Tetris")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        
        # Colors
        self.BLACK = (0, 0, 0)
        self.WHITE = (255, 255, 255)
        self.GRAY = (128, 128, 128)
    
    def draw_board(self):
        """Draw the game board."""
        # Draw board background
        pygame.draw.rect(self.screen, self.BLACK, (0, 0, self.board_width, self.board_height))
        
        # Draw placed pieces
        for row in range(self.game.height):
            for col in range(self.game.width):
                if self.game.board[row, col] != 0:
                    piece_char = chr(self.game.board[row][col])
                    color = self.game.PIECE_COLORS.get(piece_char, self.WHITE)
                    rect = pygame.Rect(col * self.cell_size, row * self.cell_size, 
                                     self.cell_size, self.cell_size)
                    pygame.draw.rect(self.screen, color, rect)
                    pygame.draw.rect(self.screen, self.WHITE, rect, 1)
        
        # Draw ghost piece
        if self.game.current_piece:
            ghost_pos = self.game.get_ghost_position()
            for i, piece_row in enumerate(self.game.current_piece):
                for j, cell in enumerate(piece_row):
                    if cell != '.':
                        row, col = ghost_pos[0] + i, ghost_pos[1] + j
                        if 0 <= row < self.game.height and 0 <= col < self.game.width:
                            rect = pygame.Rect(col * self.cell_size, row * self.cell_size,
                                             self.cell_size, self.cell_size)
                            pygame.draw.rect(self.screen, self.GRAY, rect, 2)
        
        # Draw current piece
        if self.game.current_piece:
            row, col = self.game.current_position
            if self.game.current_piece_type is None:
                color = self.WHITE
            else:
                color = self.game.PIECE_COLORS[self.game.current_piece_type]
            for i, piece_row in enumerate(self.game.current_piece):
                for j, cell in enumerate(piece_row):
                    if cell != '.':
                        piece_row_pos, piece_col_pos = row + i, col + j
                        if 0 <= piece_row_pos < self.game.height and 0 <= piece_col_pos < self.game.width:
                            rect = pygame.Rect(piece_col_pos * self.cell_size, piece_row_pos * self.cell_size,
                                             self.cell_size, self.cell_size)
                            pygame.draw.rect(self.screen, color, rect)
                            pygame.draw.rect(self.screen, self.WHITE, rect, 1)
        
        # Draw grid
        for i in range(self.game.width + 1):
            pygame.draw.line(self.screen, self.GRAY, (i * self.cell_size, 0), 
                           (i * self.cell_size, self.board_height))
        for i in range(self.game.height + 1):
            pygame.draw.line(self.screen, self.GRAY, (0, i * self.cell_size), 
                           (self.board_width, i * self.cell_size))
    
    def draw_info(self):
        """Draw game information."""
        info_x = self.board_width + 10
        y_offset = 20
        
        # Score and stats
        texts = [
            f"Score: {self.game.score}",
            f"Lines: {self.game.lines_cleared}",
            f"Level: {self.game.level}",
            f"Pieces: {self.game.total_pieces_placed}",
            f"Height: {self.game.max_height}",
            f"Holes: {self.game.holes}",
            f"Bumpiness: {self.game.bumpiness}",
            "",
            "Next pieces:"
        ]
        
        for i, text in enumerate(texts):
            surface = self.font.render(text, True, self.WHITE)
            self.screen.blit(surface, (info_x, y_offset + i * 25))
        
        # Draw next pieces
        next_y = y_offset + len(texts) * 25
        for i, piece_type in enumerate(self.game.next_pieces[:3]):
            piece = self.game.PIECES[piece_type][0]
            color = self.game.PIECE_COLORS[piece_type]
            
            for row_idx, piece_row in enumerate(piece):
                for col_idx, cell in enumerate(piece_row):
                    if cell != '.':
                        x = info_x + col_idx * 15
                        y = next_y + i * 60 + row_idx * 15
                        pygame.draw.rect(self.screen, color, (x, y, 15, 15))
                        pygame.draw.rect(self.screen, self.WHITE, (x, y, 15, 15), 1)
    
    def render(self):
        """Render the complete game state."""
        self.screen.fill(self.BLACK)
        self.draw_board()
        self.draw_info()
        
        if self.game.game_over:
            game_over_text = self.font.render("GAME OVER", True, self.WHITE)
            text_rect = game_over_text.get_rect(center=(self.screen_width // 2, self.screen_height // 2))
            self.screen.blit(game_over_text, text_rect)
        
        pygame.display.flip()


def run_human():
    game = TetrisGame()
    renderer = TetrisRenderer(game)
    drop_time = 0
    drop_speed = 500
    running = True
    while running:
        dt = renderer.clock.tick(60)
        drop_time += dt
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    game.move_left()
                elif event.key == pygame.K_RIGHT:
                    game.move_right()
                elif event.key == pygame.K_DOWN:
                    game.move_down()
                elif event.key == pygame.K_UP:
                    game.rotate_clockwise()
                elif event.key == pygame.K_SPACE:
                    game.hard_drop()
                elif event.key == pygame.K_r and game.game_over:
                    game.reset(); drop_time = 0
        if drop_time >= drop_speed and not game.game_over:
            game.move_down(); drop_time = 0
        renderer.render()
    pygame.quit()


def _speed_percent_to_ms(percent: int) -> int:
    """Map a user-facing speed percentage (1-100) to a millisecond gravity / action interval.

    Spec:
        1%   -> same as human default (500 ms between gravity drops)
        100% -> 1 ms (fastest)

    Linear interpolation is used:
        ms = 500 - (percent-1) * (499/99)  (clamped to [1, 500])
    """
    if percent < 1:
        percent = 1
    if percent > 100:
        percent = 100
    # (percent-1)/(99) in [0,1]; multiply by 499 to cover 500->1 range
    ms = 500 - (percent - 1) * (499 / 99)
    ms_int = int(round(ms))
    if ms_int < 1:
        ms_int = 1
    if ms_int > 500:
        ms_int = 500
    return ms_int


def run_ai(speed_percent: int = 100, render: bool = True, instant: bool = False):
    """Run AI autoplay.

    Args:
        speed_percent: 1-100 percentage where
            1   -> human baseline drop speed (500 ms between gravity drops)
            100 -> fastest (1 ms) effectively near-instant falling
        render: show pygame window
        instant: if True, AI hard-drops each piece immediately; interval between placements still
                 derived from percentage mapping.

    Modes:
        instant = True  -> AI instantly hard-drops every piece (converted ms interval between placements).
        instant = False -> Realtime mode: AI performs rotations/moves gradually while gravity
                           drops the piece every converted ms interval (like a human at that speed).
    """
    speed_ms = _speed_percent_to_ms(speed_percent)
    game = TetrisGame()
    renderer = TetrisRenderer(game) if render else None
    ai = TetrisAI()

    if instant:
        # Previous instant hard-drop behavior
        running = True
        last_action_time = 0.0
        time_fn = (lambda: pygame.time.get_ticks()) if render else (lambda: time.perf_counter() * 1000.0)
        while running:
            if renderer:
                renderer.clock.tick(60)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
            now = time_fn()
            if not game.game_over and (now - last_action_time) >= speed_ms:
                move = ai.choose_best_move(game)
                if move:
                    ai.execute_move(game, move)
                last_action_time = now
            if renderer:
                renderer.render()
            if game.game_over:
                if renderer:
                    pygame.time.delay(1000)
                running = False
        if renderer:
            pygame.quit()
        print(f"AI final score: {game.score} lines: {game.lines_cleared} pieces: {game.total_pieces_placed}")
        return

    # Realtime mode
    drop_speed = speed_ms  # gravity interval
    drop_time = 0
    planned_move: Optional[Dict[str, float]] = None
    last_piece_count = game.total_pieces_placed
    running = True
    while running:
        dt = 0
        if renderer:
            dt = renderer.clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
        else:
            # Headless approximate timing
            dt = 16  # ~60fps step
        drop_time += dt

        if game.game_over:
            if renderer:
                renderer.render()
                pygame.time.delay(1000)
                pygame.quit()
            print(f"AI final score: {game.score} lines: {game.lines_cleared} pieces: {game.total_pieces_placed}")
            return

        # Detect new piece spawn
        if game.total_pieces_placed != last_piece_count:
            # Last piece just locked; next piece will spawn inside _place_piece, so plan after spawn
            last_piece_count = game.total_pieces_placed
            planned_move = None

        if planned_move is None:
            planned_move = ai.choose_best_move(game)

        # Execute step towards planned move (no hard drop)
        if planned_move and game.current_piece is not None:
            target_rotation = int(planned_move['rotation'])
            if game.current_rotation != target_rotation:
                game.rotate_clockwise()
            else:
                # Align horizontally
                left_offset = ai._left_offset(game.current_piece)
                current_left = game.current_position[1] + left_offset
                target_col = int(planned_move['col'])
                if current_left > target_col:
                    game.move_left()
                elif current_left < target_col:
                    game.move_right()
                else:
                    # Optional gentle soft drop assistance
                    pass

        # Gravity drop
        if drop_time >= drop_speed:
            game.move_down()
            drop_time = 0

        if renderer:
            renderer.render()


def main():
    """Command line interface.

    New default: AI mode runs unless --human-mode is specified.

    Flags:
        --human-mode          Play manually (was previous default when no flags given)
        --speed <1-100>       AI speed percentage (default 100 = fastest)
        --instant             AI instantly hard-drops each piece (ignores gradual movement)
        --no-render           Run headless (no pygame window) for AI mode
    """
    args = sys.argv[1:]

    # Human play explicitly requested
    if '--human-mode' in args:
        run_human()
        return

    # Otherwise run AI (default)
    speed_percent = 100
    if '--speed' in args:
        try:
            idx = args.index('--speed')
            speed_percent = int(args[idx + 1])
        except Exception:
            speed_percent = 100  # fall back to default on any parsing issue
    instant = '--instant' in args
    headless = '--no-render' in args
    run_ai(speed_percent=speed_percent, render=not headless, instant=instant)


if __name__ == "__main__":
    main()
