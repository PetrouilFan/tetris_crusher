import random
import pygame
import numpy as np
from typing import List, Tuple, Optional, Dict, Any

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
        self.board = [[0 for _ in range(width)] for _ in range(height)]
        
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
    
    def _check_collision(self, piece: List[str], position: List[int], rotation: int = None) -> bool:
        """Check if a piece collides with the board or other pieces."""
        if rotation is not None:
            piece = self.PIECES[self.current_piece_type][rotation]
        
        row, col = position
        for i, piece_row in enumerate(piece):
            for j, cell in enumerate(piece_row):
                if cell != '.':
                    new_row, new_col = row + i, col + j
                    if (new_row >= self.height or new_col < 0 or new_col >= self.width or
                        (new_row >= 0 and self.board[new_row][new_col] != 0)):                        return True
        return False
    
    def _place_piece(self):
        """Place the current piece on the board."""
        row, col = self.current_position
        for i, piece_row in enumerate(self.current_piece):
            for j, cell in enumerate(piece_row):
                if cell != '.':
                    board_row = row + i
                    if board_row >= 0:
                        self.board[board_row][col + j] = ord(cell)
        
        self.total_pieces_placed += 1        
        # Check for game over before clearing lines
        # If any piece is placed in the top few rows, check for game over
        if row <= 2:  # If piece was placed in top 3 rows
            for col_check in range(self.width):
                if self.board[0][col_check] != 0 or self.board[1][col_check] != 0:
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
            lines_to_clear = []
            for i in range(self.height):
                if all(cell != 0 for cell in self.board[i]):
                    lines_to_clear.append(i)
            
            if not lines_to_clear:
                break
                
            # Remove cleared lines from bottom to top
            for line_index in reversed(lines_to_clear):
                del self.board[line_index]
                self.board.insert(0, [0] * self.width)
            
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
                if self.board[row][col] != 0:
                    self.max_height = max(self.max_height, self.height - row)
                    break
        
        # Calculate holes (empty cells with filled cells above)
        self.holes = 0
        for col in range(self.width):
            filled_found = False
            for row in range(self.height):
                if self.board[row][col] != 0:
                    filled_found = True
                elif filled_found and self.board[row][col] == 0:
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
        return np.array([[1 if cell != 0 else 0 for cell in row] for row in self.board], dtype=np.int8)
    
    def get_board_with_current_piece(self) -> np.ndarray:
        """Get board state including the current piece."""
        board_copy = [row.copy() for row in self.board]
        
        # Add current piece to the board
        if self.current_piece:
            row, col = self.current_position
            for i, piece_row in enumerate(self.current_piece):
                for j, cell in enumerate(piece_row):
                    if cell != '.' and row + i >= 0 and row + i < self.height and col + j >= 0 and col + j < self.width:
                        board_copy[row + i][col + j] = ord(cell)
        
        return np.array([[1 if cell != 0 else 0 for cell in row] for row in board_copy], dtype=np.int8)
    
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
                if self.game.board[row][col] != 0:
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


def main():
    """Main game loop for human play."""
    game = TetrisGame()
    renderer = TetrisRenderer(game)
    
    # Game timing
    drop_time = 0
    drop_speed = 500  # milliseconds
    
    running = True
    while running:
        dt = renderer.clock.tick(60)
        drop_time += dt
        
        # Handle events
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
                    game.reset()
                    drop_time = 0
        
        # Auto drop
        if drop_time >= drop_speed and not game.game_over:
            game.move_down()
            drop_time = 0
        
        # Render
        renderer.render()
    
    pygame.quit()


if __name__ == "__main__":
    main()
