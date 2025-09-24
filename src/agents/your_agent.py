   
#ایجنت عمیق تر
    
import time
from typing import List, Optional, Tuple

from agent_utils import get_all_valid_moves

PLUS_INFINITY = float('inf')
MINUS_INFINITY = float('-inf')

def agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """
    This is the final, highly optimized agent function.
    It incorporates advanced move ordering and a more nuanced heuristic 
    to significantly improve the performance and decision-making stability.
    """
    start_time = time.time()
    valid_moves = get_all_valid_moves(board, player_symbol)

    if not valid_moves:
        return 0, 0, 0, 0
    if len(valid_moves) == 1:
        return valid_moves[0]

    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    best_move_so_far = valid_moves[0]
    
    # Iterative deepening loop
    for depth in range(1, 15):
        time_limit = 1.9
        if time.time() - start_time > time_limit:
            break

        try:
            current_best_move = find_best_move_for_depth(
                board, depth, player_symbol, opponent_symbol, start_time, time_limit
            )
            best_move_so_far = current_best_move
        except TimeoutError:
            break
            
    return best_move_so_far

def find_best_move_for_depth(board, depth, player_symbol, opponent_symbol, start_time, time_limit):
    """Finds the best move for a specific search depth using ordered moves."""
    alpha = MINUS_INFINITY
    beta = PLUS_INFINITY
    max_eval = MINUS_INFINITY
    
    # --- Move Ordering: The key optimization for alpha-beta and tie-breaking ---
    ordered_moves = order_moves(board, player_symbol)
    best_move = ordered_moves[0]

    for move in ordered_moves:
        temp_board = [row[:] for row in board]
        apply_simulated_move(temp_board, move, player_symbol)
        
        eval_score = minimax_alpha_beta(
            temp_board, depth - 1, alpha, beta, False, # It's now minimizer's turn
            player_symbol, opponent_symbol, start_time, time_limit
        )
        
        if eval_score > max_eval:
            max_eval = eval_score
            best_move = move
        
        alpha = max(alpha, eval_score)
        
    return best_move

def minimax_alpha_beta(board, depth, alpha, beta, is_maximizing, player_symbol, opponent_symbol, start_time, time_limit):
    """The core alpha-beta search algorithm."""
    if time.time() - start_time > time_limit:
        raise TimeoutError

    is_terminal, winner = check_terminal_state(board, player_symbol, opponent_symbol)
    if is_terminal:
        # Prefer faster wins and slower losses
        if winner == player_symbol: return PLUS_INFINITY - (20 - depth)
        if winner == opponent_symbol: return MINUS_INFINITY + (20 - depth)
        return 0
    
    if depth == 0:
        return evaluate_board(board, player_symbol)

    current_player = player_symbol if is_maximizing else opponent_symbol
    valid_moves = get_all_valid_moves(board, current_player)
    
    if not valid_moves:
        return 0

    if is_maximizing:
        max_eval = MINUS_INFINITY
        for move in valid_moves: # Deeper searches don't need expensive re-ordering
            temp_board = [row[:] for row in board]
            apply_simulated_move(temp_board, move, player_symbol)
            eval_score = minimax_alpha_beta(temp_board, depth - 1, alpha, beta, False, player_symbol, opponent_symbol, start_time, time_limit)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha: break
        return max_eval
    else: # Minimizing
        min_eval = PLUS_INFINITY
        for move in valid_moves:
            temp_board = [row[:] for row in board]
            apply_simulated_move(temp_board, move, opponent_symbol)
            eval_score = minimax_alpha_beta(temp_board, depth - 1, alpha, beta, True, player_symbol, opponent_symbol, start_time, time_limit)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha: break
        return min_eval

def order_moves(board: List[List[str]], player_symbol: str) -> List[Tuple]:
    """Sorts moves based on a quick heuristic score to optimize alpha-beta pruning."""
    moves = get_all_valid_moves(board, player_symbol)
    if not moves:
        return []
        
    move_scores = []
    for move in moves:
        temp_board = [row[:] for row in board]
        apply_simulated_move(temp_board, move, player_symbol)
        is_term, winner = check_terminal_state(temp_board, player_symbol, 'O' if player_symbol == 'X' else 'X')
        if is_term and winner == player_symbol:
            return [move] # This is a winning move, return it immediately as the top priority
        score = evaluate_board(temp_board, player_symbol)
        move_scores.append((score, move))
    
    move_scores.sort(key=lambda x: x[0], reverse=True)
    return [move for score, move in move_scores]

def evaluate_board(board: List[List[Optional[str]]], player_symbol: str) -> float:
    """A comprehensive heuristic considering line potential and positional value."""
    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    score = 0
    size = len(board)
    
    # Line evaluation
    lines = get_all_lines(board)
    for line in lines:
        score += evaluate_line(line, player_symbol, opponent_symbol)

    # Positional evaluation (center control is a good tie-breaker)
    if size > 3:
        for r in range(1, size - 1):
            for c in range(1, size - 1):
                if board[r][c] == player_symbol:
                    score += 10
                elif board[r][c] == opponent_symbol:
                    score -= 10
    return score

def evaluate_line(line: List[Optional[str]], player_symbol: str, opponent_symbol: str) -> float:
    my_pieces = line.count(player_symbol)
    opp_pieces = line.count(opponent_symbol)
    if my_pieces > 0 and opp_pieces > 0: return 0
    size = len(line)
    if my_pieces > 0:
        if my_pieces == size - 1: return 50000 # High score for imminent win
        return 10 ** my_pieces
    if opp_pieces > 0:
        if opp_pieces == size - 1: return -100000 # Higher penalty for imminent loss
        return -(10 ** (opp_pieces + 1))
    return 0

# --- Helper Functions ---
def get_all_lines(board: List[List[Optional[str]]]) -> List[List[Optional[str]]]:
    size = len(board)
    lines = []
    lines.extend(board) # Rows
    for c in range(size): lines.append([board[r][c] for r in range(size)]) # Columns
    lines.append([board[i][i] for i in range(size)]) # Main diagonal
    lines.append([board[i][size - 1 - i] for i in range(size)]) # Anti-diagonal
    return lines

def check_terminal_state(board: List[List[Optional[str]]], player_symbol: str, opponent_symbol: str) -> Tuple[bool, Optional[str]]:
    lines = get_all_lines(board)
    for line in lines:
        if len(set(line)) == 1 and line[0] is not None:
            return True, line[0]
    return False, None

def apply_simulated_move(board: List[List[Optional[str]]], move: Tuple, symbol: str):
    src_r, src_c, tgt_r, tgt_c = move
    if src_r == tgt_r:
        step = 1 if tgt_c > src_c else -1
        for i in range(src_c, tgt_c, step): board[src_r][i] = board[src_r][i+step]
    else:
        step = 1 if tgt_r > src_r else -1
        for i in range(src_r, tgt_r, step): board[i][src_c] = board[i+step][src_c]
    board[tgt_r][tgt_c] = symbol
    