import math
from typing import List, Optional, Tuple

from agent_utils import get_all_valid_moves

# Configuration constants
SEARCH_DEPTH = 3
WIN_SCORE = 100000
IMMEDIATE_THREAT_BONUS = 10000


def apply_move_on_copy(board: List[List[Optional[str]]], move: Tuple[int, int, int, int], symbol: str) -> List[List[Optional[str]]]:
    """Apply move on board copy according to game rules."""
    new_board = [row[:] for row in board]
    src_row, src_col, tgt_row, tgt_col = move

    if src_row == tgt_row:  # Horizontal movement
        if tgt_col < src_col:  # Move left
            for col_idx in range(src_col, tgt_col, -1):
                new_board[src_row][col_idx] = new_board[src_row][col_idx - 1]
        else:  # Move right
            for col_idx in range(src_col, tgt_col):
                new_board[src_row][col_idx] = new_board[src_row][col_idx + 1]
    else:  # Vertical movement
        if tgt_row < src_row:  # Move up
            for row_idx in range(src_row, tgt_row, -1):
                new_board[row_idx][src_col] = new_board[row_idx - 1][src_col]
        else:  # Move down
            for row_idx in range(src_row, tgt_row):
                new_board[row_idx][src_col] = new_board[row_idx + 1][src_col]

    new_board[tgt_row][tgt_col] = symbol
    return new_board


def check_win_condition(board: List[List[Optional[str]]], symbol: str) -> bool:
    """Check if given symbol has won the game."""
    size = len(board)

    # Check rows
    for row in range(size):
        if all(board[row][col] == symbol for col in range(size)):
            return True

    # Check columns
    for col in range(size):
        if all(board[row][col] == symbol for row in range(size)):
            return True

    # Check main diagonal
    if all(board[i][i] == symbol for i in range(size)):
        return True

    # Check anti-diagonal
    if all(board[i][size-1-i] == symbol for i in range(size)):
        return True

    return False


def calculate_line_score(line: List[Optional[str]], my_symbol: str) -> int:
    """Calculate score for a single line (row, column, or diagonal)."""
    opponent = 'O' if my_symbol == 'X' else 'X'
    size = len(line)

    my_count = line.count(my_symbol)
    opp_count = line.count(opponent)

    # Blocked line (both symbols present)
    if my_count > 0 and opp_count > 0:
        return 0

    # My symbols in line
    if my_count > 0 and opp_count == 0:
        if my_count == size:
            return WIN_SCORE
        elif my_count == size - 1:
            return 5000 + IMMEDIATE_THREAT_BONUS
        elif my_count == size - 2:
            return 500
        else:
            return 50 * (my_count ** 2)

    # Opponent symbols in line
    if opp_count > 0 and my_count == 0:
        if opp_count == size:
            return -WIN_SCORE
        elif opp_count == size - 1:
            return -(8000 + IMMEDIATE_THREAT_BONUS)
        elif opp_count == size - 2:
            return -800
        else:
            return -75 * (opp_count ** 2)

    return 0


def evaluate_position(board: List[List[Optional[str]]], my_symbol: str) -> int:
    """Evaluate the current board position."""
    size = len(board)

    # Check immediate win/loss
    if check_win_condition(board, my_symbol):
        return WIN_SCORE

    opponent = 'O' if my_symbol == 'X' else 'X'
    if check_win_condition(board, opponent):
        return -WIN_SCORE

    # Collect all lines (rows, columns, diagonals)
    lines = []

    # Rows
    for r in range(size):
        lines.append([board[r][c] for c in range(size)])

    # Columns
    for c in range(size):
        lines.append([board[r][c] for r in range(size)])

    # Diagonals
    lines.append([board[i][i] for i in range(size)])
    lines.append([board[i][size-1-i] for i in range(size)])

    # Calculate total score
    total_score = 0
    for line in lines:
        score = calculate_line_score(line, my_symbol)
        if abs(score) >= WIN_SCORE:
            return score
        total_score += score

    return total_score


def minimax(board: List[List[Optional[str]]], depth: int, alpha: float, beta: float,
           maximizing_player: bool, my_symbol: str) -> int:
    """Minimax algorithm with alpha-beta pruning."""
    score = evaluate_position(board, my_symbol)

    # Terminal conditions
    if depth == 0 or abs(score) >= WIN_SCORE:
        return score

    if maximizing_player:
        max_eval = -math.inf
        moves = get_all_valid_moves(board, my_symbol)

        for move in moves:
            new_board = apply_move_on_copy(board, move, my_symbol)
            eval_score = minimax(new_board, depth - 1, alpha, beta, False, my_symbol)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = math.inf
        opponent = 'O' if my_symbol == 'X' else 'X'
        moves = get_all_valid_moves(board, opponent)

        for move in moves:
            new_board = apply_move_on_copy(board, move, opponent)
            eval_score = minimax(new_board, depth - 1, alpha, beta, True, my_symbol)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval


def find_winning_moves(board: List[List[Optional[str]]], moves: List[Tuple[int, int, int, int]],
                      symbol: str) -> List[Tuple[int, int, int, int]]:
    """Find all moves that result in immediate win."""
    winning_moves = []
    for move in moves:
        test_board = apply_move_on_copy(board, move, symbol)
        if check_win_condition(test_board, symbol):
            winning_moves.append(move)
    return winning_moves


def find_blocking_moves(board: List[List[Optional[str]]], moves: List[Tuple[int, int, int, int]],
                       my_symbol: str) -> List[Tuple[int, int, int, int]]:
    """Find moves that block opponent's winning opportunities."""
    opponent = 'O' if my_symbol == 'X' else 'X'

    # Find opponent's winning moves
    opponent_moves = get_all_valid_moves(board, opponent)
    opponent_winning_moves = find_winning_moves(board, opponent_moves, opponent)

    if not opponent_winning_moves:
        return []

    # Find moves that prevent opponent from winning
    blocking_moves = []
    for move in moves:
        test_board = apply_move_on_copy(board, move, my_symbol)
        new_opponent_moves = get_all_valid_moves(test_board, opponent)

        # Check if opponent can still win after this move
        can_still_win = any(
            check_win_condition(apply_move_on_copy(test_board, opp_move, opponent), opponent)
            for opp_move in new_opponent_moves
        )

        if not can_still_win:
            blocking_moves.append(move)

    return blocking_moves


def select_best_move(moves: List[Tuple[int, int, int, int]], board: List[List[Optional[str]]],
                    symbol: str) -> Tuple[int, int, int, int]:
    """Select the best move from a list based on position evaluation."""
    if len(moves) == 1:
        return moves[0]

    best_move = moves[0]
    best_score = -math.inf

    for move in moves:
        test_board = apply_move_on_copy(board, move, symbol)
        score = evaluate_position(test_board, symbol)
        if score > best_score:
            best_score = score
            best_move = move

    return best_move


def sort_moves_by_potential(moves: List[Tuple[int, int, int, int]], board: List[List[Optional[str]]],
                           symbol: str) -> List[Tuple[int, int, int, int]]:
    """Sort moves by their potential score for better pruning."""
    move_scores = []
    for move in moves:
        test_board = apply_move_on_copy(board, move, symbol)
        quick_score = evaluate_position(test_board, symbol)
        move_scores.append((move, quick_score))

    move_scores.sort(key=lambda x: x[1], reverse=True)
    return [move for move, _ in move_scores]


def agentshayan_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """Main AI agent function - returns the best move."""
    moves = get_all_valid_moves(board, player_symbol)
    if not moves:
        return (0, 0, 0, 0)

    if len(moves) == 1:
        return moves[0]

    # Priority 1: Check for immediate winning moves
    winning_moves = find_winning_moves(board, moves, player_symbol)
    if winning_moves:
        return select_best_move(winning_moves, board, player_symbol)

    # Priority 2: Block opponent's winning moves
    blocking_moves = find_blocking_moves(board, moves, player_symbol)
    if blocking_moves:
        return select_best_move(blocking_moves, board, player_symbol)

    # Priority 3: Use minimax for strategic move selection
    sorted_moves = sort_moves_by_potential(moves, board, player_symbol)

    best_move = sorted_moves[0]
    best_score = -math.inf

    for move in sorted_moves:
        new_board = apply_move_on_copy(board, move, player_symbol)
        score = minimax(new_board, SEARCH_DEPTH - 1, -math.inf, math.inf, False, player_symbol)

        if score > best_score:
            best_score = score
            best_move = move

    return best_move
