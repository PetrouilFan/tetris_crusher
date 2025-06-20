"""
Tetris Environment for AI Training

This module provides a comprehensive, easy-to-use environment wrapper for training
AI agents to play Tetris. It includes:
- Gym-like interface for standard RL workflows
- Rich feature extraction and board analysis
- Multiple reward functions for different training objectives
- Action space utilities and validation
- Training utilities and episode management
"""

import numpy as np
import random
from typing import List, Tuple, Dict, Any, Optional, Union, Callable
from tetris import TetrisGame
import copy


class TetrisEnv:
    """
    Tetris Environment for AI Training
    
    Provides a gym-like interface for training reinforcement learning agents.
    Features comprehensive state representation, configurable rewards, and
    easy-to-use action space.
    """
    
    # Action constants for clarity
    ACTION_LEFT = 0
    ACTION_RIGHT = 1
    ACTION_DOWN = 2
    ACTION_ROTATE = 3
    ACTION_HARD_DROP = 4
    ACTION_HOLD = 5  # For future implementation
    
    ACTION_NAMES = {
        ACTION_LEFT: "LEFT",
        ACTION_RIGHT: "RIGHT", 
        ACTION_DOWN: "DOWN",
        ACTION_ROTATE: "ROTATE",
        ACTION_HARD_DROP: "HARD_DROP",
        ACTION_HOLD: "HOLD"
    }
    
    def __init__(self, 
                 width: int = 10, 
                 height: int = 20,
                 reward_config: Optional[Dict[str, float]] = None,
                 enable_hold: bool = False,
                 max_steps: Optional[int] = None):
        """
        Initialize the Tetris environment.
        
        Args:
            width: Board width in blocks
            height: Board height in blocks
            reward_config: Configuration for reward function weights
            enable_hold: Whether to enable piece holding (not yet implemented)
            max_steps: Maximum steps per episode (None for unlimited)
        """
        self.width = width
        self.height = height
        self.enable_hold = enable_hold
        self.max_steps = max_steps
        
        # Initialize game
        self.game = TetrisGame(width, height)
        
        # Action space (excluding hold if not enabled)
        self.action_space_size = 5 if not enable_hold else 6
        self.valid_actions = list(range(self.action_space_size))
        
        # Episode tracking
        self.episode_steps = 0
        self.episode_reward = 0
        self.episode_stats = {}
        
        # Reward configuration
        self.reward_config = reward_config or self._get_default_reward_config()
        
        # Previous state for reward calculation
        self._prev_state = None
        
    def _get_default_reward_config(self) -> Dict[str, float]:
        """Get default reward configuration."""
        return {
            'line_clear_1': 100.0,      # Single line clear
            'line_clear_2': 300.0,      # Double line clear  
            'line_clear_3': 500.0,      # Triple line clear
            'line_clear_4': 800.0,      # Tetris (4 lines)
            'piece_placed': 1.0,        # Each piece placed
            'height_penalty': -0.5,     # Per unit of max height
            'hole_penalty': -2.0,       # Per hole in board
            'bumpiness_penalty': -0.1,  # Per unit of bumpiness
            'game_over': -100.0,        # Game over penalty
            'survival_bonus': 0.1,      # Per step survived
        }
    
    def reset(self) -> Dict[str, Any]:
        """
        Reset the environment to start a new episode.
        
        Returns:
            Initial observation dictionary
        """
        self.game.reset()
        self.episode_steps = 0
        self.episode_reward = 0
        self.episode_stats = self._init_episode_stats()
        self._prev_state = self._get_state_features()
        
        return self.get_observation()
    
    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take (0-5 depending on configuration)
            
        Returns:
            observation: New state observation
            reward: Reward for this step
            done: Whether episode is finished
            info: Additional information
        """
        if action not in self.valid_actions:
            raise ValueError(f"Invalid action {action}. Valid actions: {self.valid_actions}")
        
        # Store previous state for reward calculation
        prev_lines = self.game.lines_cleared
        prev_score = self.game.score
        prev_pieces = self.game.total_pieces_placed
        
        # Execute action
        action_successful = self._execute_action(action)
        
        # Calculate reward
        reward = self._calculate_reward(prev_lines, prev_score, prev_pieces)
        
        # Update episode tracking
        self.episode_steps += 1
        self.episode_reward += reward
          # Check if episode is done
        done = bool(self.game.game_over) or (self.max_steps is not None and self.episode_steps >= self.max_steps)
        
        # Update episode stats
        self._update_episode_stats(action, action_successful, reward)
        
        # Prepare info dict
        info = {
            'action_successful': action_successful,
            'lines_cleared_this_step': self.game.lines_cleared - prev_lines,
            'pieces_placed_this_step': self.game.total_pieces_placed - prev_pieces,
            'episode_stats': self.episode_stats.copy()
        }
        
        return self.get_observation(), reward, done, info
    
    def _execute_action(self, action: int) -> bool:
        """Execute the given action and return whether it was successful."""
        if action == self.ACTION_LEFT:
            return self.game.move_left()
        elif action == self.ACTION_RIGHT:
            return self.game.move_right()
        elif action == self.ACTION_DOWN:
            return self.game.move_down()
        elif action == self.ACTION_ROTATE:
            return self.game.rotate_clockwise()
        elif action == self.ACTION_HARD_DROP:
            self.game.hard_drop()
            return True  # Hard drop always succeeds
        elif action == self.ACTION_HOLD and self.enable_hold:
            # TODO: Implement hold functionality
            return False
        else:
            return False
    
    def _calculate_reward(self, prev_lines: int, prev_score: int, prev_pieces: int) -> float:
        """Calculate reward based on game state changes."""
        reward = 0.0
        
        # Line clear rewards
        lines_cleared = self.game.lines_cleared - prev_lines
        if lines_cleared > 0:
            line_rewards = [0, 'line_clear_1', 'line_clear_2', 'line_clear_3', 'line_clear_4']
            reward_key = line_rewards[min(lines_cleared, 4)]
            reward += self.reward_config[reward_key]
        
        # Piece placement reward
        pieces_placed = self.game.total_pieces_placed - prev_pieces
        reward += pieces_placed * self.reward_config['piece_placed']
        
        # Height penalty
        reward += self.game.max_height * self.reward_config['height_penalty']
        
        # Hole penalty
        reward += self.game.holes * self.reward_config['hole_penalty']
        
        # Bumpiness penalty
        reward += self.game.bumpiness * self.reward_config['bumpiness_penalty']
        
        # Game over penalty
        if self.game.game_over:
            reward += self.reward_config['game_over']
        else:
            # Survival bonus
            reward += self.reward_config['survival_bonus']
        
        return reward
    
    def get_observation(self) -> Dict[str, Any]:
        """
        Get comprehensive observation of current game state.
        
        Returns:
            Dictionary containing various representations of the game state
        """
        return {
            # Core game state
            'board': self.get_board_state(),
            'board_with_piece': self.get_board_with_current_piece(),
            'board_features': self.get_board_features(),
            
            # Piece information
            'current_piece': self.get_current_piece_info(),
            'next_pieces': self.game.next_pieces.copy(),
            
            # Game statistics
            'score': self.game.score,
            'lines_cleared': self.game.lines_cleared,
            'level': self.game.level,
            'total_pieces': self.game.total_pieces_placed,
            
            # Board analysis
            'height': self.game.max_height,
            'holes': self.game.holes,
            'bumpiness': self.game.bumpiness,
            'column_heights': self.get_column_heights(),
            'row_transitions': self.get_row_transitions(),
            'column_transitions': self.get_column_transitions(),
            'wells': self.get_wells(),
            
            # Advanced features
            'landing_height': self.get_landing_height(),
            'eroded_piece_cells': self.get_eroded_piece_cells(),
            'board_roughness': self.get_board_roughness(),
            'deep_wells': self.get_deep_wells(),
            
            # Episode info
            'episode_steps': self.episode_steps,
            'game_over': self.game.game_over
        }
    
    def get_board_state(self) -> np.ndarray:
        """Get binary board state (0=empty, 1=filled)."""
        return self.game.get_board_state()
    
    def get_board_with_current_piece(self) -> np.ndarray:
        """Get board state including current piece."""
        return self.game.get_board_with_current_piece()
    
    def get_board_features(self) -> np.ndarray:
        """Get engineered features from the board state."""
        features = []
        
        # Basic statistics
        features.extend([
            self.game.max_height / self.height,  # Normalized height
            self.game.holes / (self.width * self.height),  # Normalized holes
            self.game.bumpiness / (self.width * self.height),  # Normalized bumpiness
        ])
        
        # Column heights (normalized)
        col_heights = self.get_column_heights()
        features.extend([h / self.height for h in col_heights])
        
        # Additional features
        features.extend([
            self.get_row_transitions() / (self.width * self.height),
            self.get_column_transitions() / (self.width * self.height),
            len(self.get_wells()) / self.width,
            self.get_board_roughness() / (self.width * self.height),
        ])
        
        return np.array(features, dtype=np.float32)
    
    def get_current_piece_info(self) -> Dict[str, Any]:
        """Get information about the current piece."""
        if not self.game.current_piece:
            return {'type': None, 'position': None, 'rotation': None}
        
        return {
            'type': self.game.current_piece_type,
            'position': self.game.current_position.copy(),
            'rotation': self.game.current_rotation,
            'ghost_position': self.game.get_ghost_position()
        }
    
    def get_column_heights(self) -> List[int]:
        """Get height of each column."""
        heights = []
        for col in range(self.width):
            height = 0
            for row in range(self.height):
                if self.game.board[row][col] != 0:
                    height = self.height - row
                    break
            heights.append(height)
        return heights
    
    def get_row_transitions(self) -> int:
        """Count horizontal transitions (empty to filled or vice versa)."""
        transitions = 0
        for row in range(self.height):
            for col in range(self.width - 1):
                curr_filled = self.game.board[row][col] != 0
                next_filled = self.game.board[row][col + 1] != 0
                if curr_filled != next_filled:
                    transitions += 1
        return transitions
    
    def get_column_transitions(self) -> int:
        """Count vertical transitions (empty to filled or vice versa)."""
        transitions = 0
        for col in range(self.width):
            for row in range(self.height - 1):
                curr_filled = self.game.board[row][col] != 0
                next_filled = self.game.board[row + 1][col] != 0
                if curr_filled != next_filled:
                    transitions += 1
        return transitions
    
    def get_wells(self) -> List[Tuple[int, int]]:
        """Find wells (empty cells surrounded by filled cells)."""
        wells = []
        for col in range(self.width):
            for row in range(self.height):
                if self.game.board[row][col] == 0:  # Empty cell
                    # Check if it's a well
                    left_blocked = col == 0 or self.game.board[row][col - 1] != 0
                    right_blocked = col == self.width - 1 or self.game.board[row][col + 1] != 0
                    if left_blocked and right_blocked:
                        wells.append((row, col))
        return wells
    
    def get_landing_height(self) -> float:
        """Get the landing height of the current piece."""
        if not self.game.current_piece:
            return 0.0
        
        ghost_pos = self.game.get_ghost_position()
        piece_height = len(self.game.current_piece)
        landing_height = self.height - ghost_pos[0] - piece_height + 1
        return max(0, landing_height)
    
    def get_eroded_piece_cells(self) -> int:
        """Get number of piece cells that would be eroded by line clears."""
        # This is an approximation - would need to simulate piece placement
        # and line clearing to get exact value
        return 0  # Placeholder
    
    def get_board_roughness(self) -> float:
        """Calculate board roughness (variance in column heights)."""
        heights = self.get_column_heights()
        if not heights:
            return 0.0
        
        mean_height = sum(heights) / len(heights)
        variance = sum((h - mean_height) ** 2 for h in heights) / len(heights)
        return variance
    
    def get_deep_wells(self) -> int:
        """Count wells deeper than 3 blocks."""
        wells = self.get_wells()
        deep_wells = 0
        
        for well_row, well_col in wells:
            depth = 0
            for row in range(well_row, self.height):
                if self.game.board[row][well_col] == 0:
                    depth += 1
                else:
                    break
            if depth >= 3:
                deep_wells += 1
        
        return deep_wells
    
    def _get_state_features(self) -> Dict[str, Any]:
        """Get current state features for comparison."""
        return {
            'height': self.game.max_height,
            'holes': self.game.holes,
            'bumpiness': self.game.bumpiness,
            'lines': self.game.lines_cleared,
            'score': self.game.score
        }
    
    def _init_episode_stats(self) -> Dict[str, Any]:
        """Initialize episode statistics tracking."""
        return {
            'actions_taken': {name: 0 for name in self.ACTION_NAMES.values()},
            'successful_actions': 0,
            'total_actions': 0,
            'max_height_reached': 0,
            'max_holes': 0,
            'total_reward': 0.0,
            'lines_cleared_breakdown': {1: 0, 2: 0, 3: 0, 4: 0}
        }
    
    def _update_episode_stats(self, action: int, successful: bool, reward: float):
        """Update episode statistics."""
        stats = self.episode_stats
        
        # Action tracking
        action_name = self.ACTION_NAMES.get(action, f"ACTION_{action}")
        stats['actions_taken'][action_name] += 1
        stats['total_actions'] += 1
        if successful:
            stats['successful_actions'] += 1
        
        # Game state tracking
        stats['max_height_reached'] = max(stats['max_height_reached'], self.game.max_height)
        stats['max_holes'] = max(stats['max_holes'], self.game.holes)
        stats['total_reward'] += reward
    
    def render_text(self) -> str:
        """Get text representation of the current game state."""
        lines = []
        lines.append(f"Score: {self.game.score} | Lines: {self.game.lines_cleared} | Level: {self.game.level}")
        lines.append(f"Height: {self.game.max_height} | Holes: {self.game.holes} | Bumpiness: {self.game.bumpiness}")
        lines.append(f"Episode Steps: {self.episode_steps} | Episode Reward: {self.episode_reward:.2f}")
        lines.append("")
        
        # Board representation
        board = self.get_board_with_current_piece()
        for row in board:
            line = "".join("█" if cell else "·" for cell in row)
            lines.append(f"|{line}|")
        
        lines.append("+" + "─" * self.width + "+")
        
        # Next pieces
        lines.append(f"Next: {', '.join(self.game.next_pieces[:3])}")
        
        if self.game.game_over:
            lines.append("GAME OVER")
        
        return "\n".join(lines)
    
    def get_valid_actions(self) -> List[int]:
        """Get list of currently valid actions."""
        # For now, all actions are always considered valid
        # Could be enhanced to check if moves are actually possible
        return self.valid_actions.copy()
    
    def simulate_action(self, action: int) -> Tuple[Dict[str, Any], float, bool]:
        """
        Simulate an action without actually executing it.
        
        Args:
            action: Action to simulate
            
        Returns:
            observation: Resulting observation
            reward: Estimated reward
            done: Whether episode would end
        """
        # Create a deep copy of the game state
        game_copy = copy.deepcopy(self.game)
        
        # Store original state
        original_game = self.game
        
        # Temporarily use the copy
        self.game = game_copy
        
        # Execute action on copy
        prev_lines = self.game.lines_cleared
        prev_score = self.game.score
        prev_pieces = self.game.total_pieces_placed
        
        self._execute_action(action)
        
        # Calculate reward and observation
        reward = self._calculate_reward(prev_lines, prev_score, prev_pieces)
        observation = self.get_observation()
        done = self.game.game_over
        
        # Restore original state
        self.game = original_game
        
        return observation, reward, done
    
    def get_action_space_info(self) -> Dict[str, Any]:
        """Get information about the action space."""
        return {
            'size': self.action_space_size,
            'actions': {i: self.ACTION_NAMES[i] for i in self.valid_actions},
            'valid_actions': self.valid_actions.copy()
        }
    
    def set_reward_config(self, config: Dict[str, float]):
        """Update reward configuration."""
        self.reward_config.update(config)
    
    def get_episode_summary(self) -> Dict[str, Any]:
        """Get summary of the current episode."""
        return {
            'final_score': self.game.score,
            'lines_cleared': self.game.lines_cleared,
            'pieces_placed': self.game.total_pieces_placed,
            'episode_steps': self.episode_steps,
            'episode_reward': self.episode_reward,
            'final_height': self.game.max_height,
            'final_holes': self.game.holes,
            'final_bumpiness': self.game.bumpiness,
            'game_over': self.game.game_over,
            'stats': self.episode_stats.copy()
        }


class TetrisTrainingUtils:
    """Utility functions for training AI agents on Tetris."""
    
    @staticmethod
    def create_random_agent() -> Callable[[Dict[str, Any]], int]:
        """Create a random agent for baseline testing."""
        def random_agent(observation):
            env = TetrisEnv()  # Temporary for action space info
            return random.choice(env.get_valid_actions())
        return random_agent
    
    @staticmethod
    def create_heuristic_agent() -> Callable[[Dict[str, Any]], int]:
        """Create a simple heuristic agent."""
        def heuristic_agent(observation):
            # Simple heuristic: avoid increasing height, prioritize line clears
            # This is a placeholder - could be much more sophisticated
            height = observation['height']
            holes = observation['holes']
            
            # Prefer hard drop if height is low, rotate if height is high
            if height < 10:
                return TetrisEnv.ACTION_HARD_DROP
            elif holes > 5:
                return TetrisEnv.ACTION_ROTATE
            else:
                return random.choice([TetrisEnv.ACTION_LEFT, TetrisEnv.ACTION_RIGHT])
        
        return heuristic_agent
    
    @staticmethod
    def run_episode(env: TetrisEnv, agent: Callable[[Dict[str, Any]], int], render: bool = False) -> Dict[str, Any]:
        """
        Run a single episode with the given agent.
        
        Args:
            env: Tetris environment
            agent: Agent function that takes observation and returns action
            render: Whether to print game state during episode
            
        Returns:
            Episode summary
        """
        observation = env.reset()
        done = False
        step_count = 0
        
        while not done:
            action = agent(observation)
            observation, reward, done, info = env.step(action)
            step_count += 1
            
            if render and step_count % 10 == 0:  # Print every 10 steps
                print(f"Step {step_count}:")
                print(env.render_text())
                print("-" * 50)
        
        return env.get_episode_summary()
    
    @staticmethod
    def evaluate_agent(env: TetrisEnv, agent: Callable[[Dict[str, Any]], int], num_episodes: int = 100) -> Dict[str, Any]:
        """
        Evaluate an agent over multiple episodes.
        
        Args:
            env: Tetris environment
            agent: Agent function
            num_episodes: Number of episodes to run
            
        Returns:
            Evaluation statistics
        """
        episodes = []
        
        for episode in range(num_episodes):
            summary = TetrisTrainingUtils.run_episode(env, agent)
            episodes.append(summary)
            
            if (episode + 1) % 10 == 0:
                print(f"Completed {episode + 1}/{num_episodes} episodes")
        
        # Calculate statistics
        scores = [ep['final_score'] for ep in episodes]
        lines = [ep['lines_cleared'] for ep in episodes]
        pieces = [ep['pieces_placed'] for ep in episodes]
        steps = [ep['episode_steps'] for ep in episodes]
        
        return {
            'num_episodes': num_episodes,
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'max_score': np.max(scores),
            'min_score': np.min(scores),
            'mean_lines': np.mean(lines),
            'mean_pieces': np.mean(pieces),
            'mean_steps': np.mean(steps),
            'episodes': episodes
        }


# Example usage and testing
if __name__ == "__main__":
    # Create environment
    env = TetrisEnv()
    
    print("Tetris Environment for AI Training")
    print("=" * 40)
    print(f"Action space size: {env.action_space_size}")
    print(f"Valid actions: {env.get_action_space_info()}")
    print()
    
    # Test random agent
    print("Testing random agent...")
    random_agent = TetrisTrainingUtils.create_random_agent()
    summary = TetrisTrainingUtils.run_episode(env, random_agent, render=False)
    
    print(f"Episode completed!")
    print(f"Final score: {summary['final_score']}")
    print(f"Lines cleared: {summary['lines_cleared']}")
    print(f"Pieces placed: {summary['pieces_placed']}")
    print(f"Episode steps: {summary['episode_steps']}")
    print()
    
    # Test observation
    obs = env.reset()
    print("Sample observation keys:")
    for key in sorted(obs.keys()):
        if isinstance(obs[key], np.ndarray):
            print(f"  {key}: array shape {obs[key].shape}")
        else:
            print(f"  {key}: {type(obs[key]).__name__}")
    
    print("\nEnvironment is ready for AI training!")
