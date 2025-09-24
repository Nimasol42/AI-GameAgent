from typing import List, Optional, Tuple
import math
import random
from copy import deepcopy
from agent_utils import get_all_valid_moves
from game import XOShiftGame

class XOShiftAgent:
    def __init__(self, depth: int = 3):
        """
        Initialize the AI agent with search depth.
        :param depth: Depth for Minimax algorithm (default: 3)
        """
        self.depth = depth
        self.player_symbol = None

    def agent_move(self, board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
        """
        Main function called by the game to get the AI's move.
        :return: (src_row, src_col, tgt_row, tgt_col)
        """
        self.player_symbol = player_symbol
        game = self._create_game_from_board(board, player_symbol)

        # 1. First check for immediate winning moves using custom validator
        winning_move = self._check_immediate_win(game)
        if winning_move:
            return winning_move

        # 2. Fall back to standard valid moves if no immediate win found
        valid_moves = get_all_valid_moves(board, player_symbol)
        if not valid_moves:
            return (0, 0, 0, 0)  # Default return when no valid moves

        # 3. Use Minimax with Alpha-Beta pruning
        best_move = None
        best_value = -math.inf
        alpha = -math.inf
        beta = math.inf

        for move in valid_moves:
            simulated_game = deepcopy(game)
            sr, sc, tr, tc = move
            if simulated_game.apply_move(sr, sc, tr, tc, player_symbol):
                move_value = self._minimax(
                    simulated_game,
                    self.depth - 1,
                    False,
                    alpha,
                    beta
                )

                if move_value > best_value:
                    best_value = move_value
                    best_move = move

                alpha = max(alpha, best_value)
                if alpha >= beta:
                    break  # Alpha-beta pruning

        return best_move if best_move else random.choice(valid_moves)

    def _minimax(self, game, depth, is_maximizing, alpha, beta):
        """
        Minimax algorithm with alpha-beta pruning.
        """
        # Terminal conditions
        if depth == 0 or game.winner or game.is_board_full():
            return self._evaluate_board(game)

        current_player = self.player_symbol if is_maximizing else self._get_opponent_symbol()
        valid_moves = get_all_valid_moves(game.board, current_player)

        if is_maximizing:
            value = -math.inf
            for move in valid_moves:
                simulated_game = deepcopy(game)
                sr, sc, tr, tc = move
                if simulated_game.apply_move(sr, sc, tr, tc, current_player):
                    value = max(
                        value,
                        self._minimax(simulated_game, depth - 1, False, alpha, beta)
                    )
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        break
            return value
        else:
            value = math.inf
            for move in valid_moves:
                simulated_game = deepcopy(game)
                sr, sc, tr, tc = move
                if simulated_game.apply_move(sr, sc, tr, tc, current_player):
                    value = min(
                        value,
                        self._minimax(simulated_game, depth - 1, True, alpha, beta)
                    )
                    beta = min(beta, value)
                    if alpha >= beta:
                        break
            return value

    def _evaluate_board(self, game):
        """
        Evaluate board position with enhanced heuristics.
        Higher scores = better for current player.
        """
        score = 0
        size = game.size
        opponent = self._get_opponent_symbol()

        # 1. Immediate win/loss detection
        if game.winner:
            return 1000 if game.winner == self.player_symbol else -1000

        # 2. Center control bonus (more important in early game)
        center = size // 2
        if game.board[center][center] == self.player_symbol:
            score += 20  # Increased from 15 to emphasize center control

        # 3. Rim control (for mobility)
        rim_positions = [
            (r, c) for r in range(size) for c in range(size)
            if r == 0 or r == size-1 or c == 0 or c == size-1
        ]
        for (r, c) in rim_positions:
            if game.board[r][c] == self.player_symbol:
                score += 8  # Increased from 5 to value rim control more
            elif game.board[r][c] == opponent:
                score -= 5

        # 4. Potential winning lines evaluation
        for line in self._get_all_lines(game):
            player_count = line.count(self.player_symbol)
            opponent_count = line.count(opponent)

            if opponent_count == 0:  # Our potential winning line
                score += (12 ** player_count)  # Increased from 10
            elif player_count == 0:  # Opponent's threat
                score -= (10 ** opponent_count)

        return score

    def _check_immediate_win(self, game):
        """
        Custom function to check for immediate winning moves.
        """
        # Get all possible valid moves using both standard and custom methods
        standard_moves = get_all_valid_moves(game.board, self.player_symbol)
        custom_moves = self._custom_valid_moves(game)

        # Combine and deduplicate moves
        all_moves = list(set(standard_moves + custom_moves))

        for move in all_moves:
            simulated_game = deepcopy(game)
            sr, sc, tr, tc = move
            if simulated_game.apply_move(sr, sc, tr, tc, self.player_symbol):
                if simulated_game.winner == self.player_symbol:
                    return move  # Return the winning move immediately

        return None

    def _custom_valid_moves(self, game):
        """
        Custom move generator to complement get_all_valid_moves.
        """
        size = game.size
        board = game.board
        valid_moves = []

        # 1. Find all rim pieces belonging to current player
        rim_pieces = [
            (r, c) for r in range(size) for c in range(size)
            if (r == 0 or r == size-1 or c == 0 or c == size-1)
            and board[r][c] == self.player_symbol
        ]

        # 2. Generate possible target positions for each rim piece
        for (sr, sc) in rim_pieces:
            # Horizontal shifts (for pieces in top/bottom rows)
            if sr == 0 or sr == size-1:
                valid_moves.append((sr, sc, sr, 0))  # Left edge
                valid_moves.append((sr, sc, sr, size-1))  # Right edge

            # Vertical shifts (for pieces in left/right columns)
            if sc == 0 or sc == size-1:
                valid_moves.append((sr, sc, 0, sc))  # Top edge
                valid_moves.append((sr, sc, size-1, sc))  # Bottom edge

        # Remove moves where source == target
        valid_moves = [m for m in valid_moves if m[:2] != m[2:]]

        return valid_moves

    def _get_all_lines(self, game):
        """Generator for all possible winning lines (rows, columns, diagonals)"""
        size = game.size
        board = game.board

        # Rows
        for r in range(size):
            yield [board[r][c] for c in range(size)]

        # Columns
        for c in range(size):
            yield [board[r][c] for r in range(size)]

        # Diagonals
        yield [board[i][i] for i in range(size)]  # Main diagonal
        yield [board[i][size-1-i] for i in range(size)]  # Anti-diagonal

    def _get_opponent_symbol(self):
        """Helper to get opponent's symbol"""
        return 'O' if self.player_symbol == 'X' else 'X'

    def _create_game_from_board(self, board, player_symbol):
        """Helper to create game instance from current board state"""
        size = len(board)
        game = XOShiftGame(size)
        game.board = [row[:] for row in board]
        
        # Set current player
        x_count = sum(row.count('X') for row in board)
        o_count = sum(row.count('O') for row in board)
        game.current_player_index = 0 if (x_count == o_count and player_symbol == 'X') or x_count < o_count else 1
        
        game.check_winner()
        return game


# The interface function expected by the game system
def agentamir_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """
    Interface function required by the game.
    Creates an agent instance and returns its move.
    """
    # Adjust depth based on board size (deeper for smaller boards)
    depth = 4 if len(board) == 3 else 3
    agent = XOShiftAgent(depth=depth)
    return agent.agent_move(board, player_symbol)