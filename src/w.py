import random
import time
from typing import Callable, List, Optional, Tuple
from agent_shayan import agentshayan_move
from amir_agent import agentamir_move

# Import required classes and functions from the project
from game import XOShiftGame
from agent_utils import get_all_valid_moves

# Import your agent
import your_agent

# --- Opponent Agent Definitions ---

# Opponent 1: Random Agent
def random_agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """An agent that chooses a valid move randomly."""
    valid_moves = get_all_valid_moves(board, player_symbol)
    if not valid_moves:
        return 0, 0, 0, 0
    return random.choice(valid_moves)

# --- Opponent 2: Deep Agent ---
# This is a powerful opponent using the same advanced logic as your own agent.

# PLUS_INFINITY = float('inf')
# MINUS_INFINITY = float('-inf')
# import time
# from typing import List, Optional, Tuple
# from agent_utils import get_all_valid_moves

# PLUS_INFINITY = float('inf')
# MINUS_INFINITY = float('-inf')
   
# import time
# from typing import List, Optional, Tuple

# from agent_utils import get_all_valid_moves

# PLUS_INFINITY = float('inf')
# MINUS_INFINITY = float('-inf')import time
from typing import List, Optional, Tuple
from agent_utils import get_all_valid_moves

PLUS_INFINITY = float('inf')
MINUS_INFINITY = float('-inf')

def agent2_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    start_time = time.time()
    valid_moves = get_all_valid_moves(board, player_symbol)
    if not valid_moves:
        return 0, 0, 0, 0
    if len(valid_moves) == 1:
        return valid_moves[0]
    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    size = len(board)
    max_depth_cap = max(2, (size // 2) + 2)
    best_move_so_far = valid_moves[0]
    depth = 1
    while True:
        if time.time() - start_time > 1.8:
            break
        if depth > max_depth_cap:
            break
        current_best_move, _ = minimax_alpha_beta(
            board, depth, MINUS_INFINITY, PLUS_INFINITY,
            True, player_symbol, opponent_symbol, start_time
        )
        if current_best_move:
            best_move_so_far = current_best_move
        else:
            break
        depth += 1
    return best_move_so_far

def order_moves(moves: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    def key(m):
        r1, c1, r2, c2 = m
        is_row_shift = int(r1 == r2)
        manhattan = abs(r1 - r2) + abs(c1 - c2)
        return (is_row_shift, manhattan, r1, c1, r2, c2)
    return sorted(moves, key=key)

def minimax_alpha_beta(board: List[List[Optional[str]]], depth: int, alpha: float, beta: float,
                       is_maximizing_player: bool, player_symbol: str, opponent_symbol: str,
                       start_time: float) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    if time.time() - start_time > 1.95:
        return None, 0
    game_over, winner = check_terminal_state(board, player_symbol, opponent_symbol)
    if game_over:
        if winner == player_symbol:
            return None, PLUS_INFINITY
        elif winner == opponent_symbol:
            return None, MINUS_INFINITY
        else:
            return None, 0
    if depth == 0:
        return None, evaluate_board(board, player_symbol, opponent_symbol)
    current_player = player_symbol if is_maximizing_player else opponent_symbol
    valid_moves = get_all_valid_moves(board, current_player)
    if not valid_moves:
        return None, evaluate_board(board, player_symbol, opponent_symbol)
    ordered_moves = order_moves(valid_moves)
    best_move = ordered_moves[0]
    if is_maximizing_player:
        max_eval = MINUS_INFINITY
        for idx, move in enumerate(ordered_moves):
            temp_board = [row[:] for row in board]
            apply_simulated_move(temp_board, move, player_symbol)
            next_depth = depth - 1 if (idx >= 4 and depth > 1) else depth - 1
            _, current_eval = minimax_alpha_beta(
                temp_board, next_depth, alpha, beta, False,
                player_symbol, opponent_symbol, start_time
            )
            if time.time() - start_time > 1.95:
                return None, 0
            if current_eval > max_eval:
                max_eval = current_eval
                best_move = move
            if current_eval > alpha:
                alpha = current_eval
            if beta <= alpha:
                break
        return best_move, max_eval
    else:
        min_eval = PLUS_INFINITY
        for idx, move in enumerate(ordered_moves):
            temp_board = [row[:] for row in board]
            apply_simulated_move(temp_board, move, opponent_symbol)
            next_depth = depth - 1 if (idx >= 4 and depth > 1) else depth - 1
            _, current_eval = minimax_alpha_beta(
                temp_board, next_depth, alpha, beta, True,
                player_symbol, opponent_symbol, start_time
            )
            if time.time() - start_time > 1.95:
                return None, 0
            if current_eval < min_eval:
                min_eval = current_eval
                best_move = move
            if current_eval < beta:
                beta = current_eval
            if beta <= alpha:
                break
        return best_move, min_eval

def evaluate_line(line: List[Optional[str]], player_symbol: str, opponent_symbol: str) -> float:
    my_pieces = line.count(player_symbol)
    opp_pieces = line.count(opponent_symbol)
    if my_pieces > 0 and opp_pieces > 0:
        return 0
    if my_pieces == 0 and opp_pieces == 0:
        return 0
    size = len(line)
    if my_pieces > 0:
        if my_pieces == size - 1:
            return 2500.0
        return (my_pieces * my_pieces) * 6.0
    if opp_pieces > 0:
        if opp_pieces == size - 1:
            return -3200.0
        return -(opp_pieces * opp_pieces) * 7.0
    return 0.0

def evaluate_board(board: List[List[Optional[str]]], player_symbol: str, opponent_symbol: str) -> float:
    score = 0.0
    size = len(board)
    for r in range(size):
        score += evaluate_line(board[r], player_symbol, opponent_symbol)
    for c in range(size):
        col = [board[r][c] for r in range(size)]
        score += evaluate_line(col, player_symbol, opponent_symbol)
    main_diag = [board[i][i] for i in range(size)]
    score += evaluate_line(main_diag, player_symbol, opponent_symbol)
    anti_diag = [board[i][size - 1 - i] for i in range(size)]
    score += evaluate_line(anti_diag, player_symbol, opponent_symbol)
    return score

def check_terminal_state(board: List[List[Optional[str]]], player_symbol: str, opponent_symbol: str) -> Tuple[bool, Optional[str]]:
    size = len(board)
    for r in range(size):
        if all(board[r][c] == player_symbol for c in range(size)):
            return True, player_symbol
        if all(board[r][c] == opponent_symbol for c in range(size)):
            return True, opponent_symbol
    for c in range(size):
        if all(board[r][c] == player_symbol for r in range(size)):
            return True, player_symbol
        if all(board[r][c] == opponent_symbol for r in range(size)):
            return True, opponent_symbol
    if all(board[i][i] == player_symbol for i in range(size)):
        return True, player_symbol
    if all(board[i][i] == opponent_symbol for i in range(size)):
        return True, opponent_symbol
    if all(board[i][size - 1 - i] == player_symbol for i in range(size)):
        return True, player_symbol
    if all(board[i][size - 1 - i] == opponent_symbol for i in range(size)):
        return True, opponent_symbol
    return False, None

def apply_simulated_move(board: List[List[Optional[str]]], move: Tuple[int, int, int, int], symbol: str):
    src_r, src_c, tgt_r, tgt_c = move
    if src_r == tgt_r:
        if tgt_c < src_c:
            for i in range(src_c, tgt_c, -1):
                board[src_r][i] = board[src_r][i - 1]
        else:
            for i in range(src_c, tgt_c):
                board[src_r][i] = board[src_r][i + 1]
    else:
        if tgt_r < src_r:
            for i in range(src_r, tgt_r, -1):
                board[i][src_c] = board[i - 1][src_c]
        else:
            for i in range(src_r, tgt_r):
                board[i][src_c] = board[i + 1][src_c]
    board[tgt_r][tgt_c] = symbol
    

def first_agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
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
    
    
def minimax_alpha_beta(board: List[List[Optional[str]]], depth: int, alpha: float, beta: float, is_maximizing_player: bool, player_symbol: str, opponent_symbol: str, start_time: float) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """
    پیاده‌سازی الگوریتم Minimax به همراه هرس آلفا-بتا.
    """
    # بررسی اتمام زمان در هر فراخوانی بازگشتی
    if time.time() - start_time > 1.95:
        return None, 0

    # شرایط پایانی جستجو
    game_over, winner = check_terminal_state(board, player_symbol, opponent_symbol)
    if game_over:
        if winner == player_symbol:
            return None, PLUS_INFINITY
        elif winner == opponent_symbol:
            return None, MINUS_INFINITY
        else: # مساوی
            return None, 0

    if depth == 0:
        return None, evaluate_board(board, player_symbol, opponent_symbol)

    # گرفتن حرکات مجاز برای بازیکن فعلی
    current_player = player_symbol if is_maximizing_player else opponent_symbol
    valid_moves = get_all_valid_moves(board, current_player)

    best_move = valid_moves[0] if valid_moves else None

    if is_maximizing_player:
        max_eval = MINUS_INFINITY
        for move in valid_moves:
            # یک کپی از صفحه برای شبیه‌سازی حرکت ایجاد می‌کنیم
            temp_board = [row[:] for row in board]
            apply_simulated_move(temp_board, move, player_symbol)
            
            _, current_eval = minimax_alpha_beta(temp_board, depth - 1, alpha, beta, False, player_symbol, opponent_symbol, start_time)

            if time.time() - start_time > 1.95: # بررسی مجدد زمان
                return None, 0

            if current_eval > max_eval:
                max_eval = current_eval
                best_move = move
            
            alpha = max(alpha, current_eval)
            if beta <= alpha:
                break # هرس آلفا-بتا
        return best_move, max_eval
    else: # is_minimizing_player
        min_eval = PLUS_INFINITY
        for move in valid_moves:
            temp_board = [row[:] for row in board]
            apply_simulated_move(temp_board, move, opponent_symbol)

            _, current_eval = minimax_alpha_beta(temp_board, depth - 1, alpha, beta, True, player_symbol, opponent_symbol, start_time)

            if time.time() - start_time > 1.95:
                return None, 0

            if current_eval < min_eval:
                min_eval = current_eval
                best_move = move

            beta = min(beta, current_eval)
            if beta <= alpha:
                break # هرس آلفا-بتا
        return best_move, min_eval

def evaluate_line(line: List[Optional[str]], player_symbol: str, opponent_symbol: str) -> float:
    """تابع کمکی برای امتیازدهی به یک خط (سطر، ستون یا قطر)."""
    my_pieces = line.count(player_symbol)
    opp_pieces = line.count(opponent_symbol)

    if my_pieces > 0 and opp_pieces > 0:
        return 0 # خط بلاک شده است
    
    if my_pieces == 0 and opp_pieces == 0:
        return 0 # خط خالی است
        
    size = len(line)
    
    # امتیازدهی نمایی برای تشویق به ساخت خطوط
    if my_pieces > 0:
        # اولویت بسیار بالا به موقعیت‌های نزدیک به برد
        if my_pieces == size - 1:
            return 5000
        return 10 ** my_pieces
    
    if opp_pieces > 0:
        # اولویت بسیار بالا به جلوگیری از برد حریف
        if opp_pieces == size - 1:
            return -10000
        return -(10 ** opp_pieces)

    return 0


def evaluate_board(board: List[List[Optional[str]]], player_symbol: str, opponent_symbol: str) -> float:
    """
    تابع هیوریستیک اصلی.
    این تابع به یک وضعیت از صفحه امتیاز می‌دهد.
    """
    score = 0
    size = len(board)
    
    # بررسی تمام سطرها
    for r in range(size):
        score += evaluate_line(board[r], player_symbol, opponent_symbol)

    # بررسی تمام ستون‌ها
    for c in range(size):
        col = [board[r][c] for r in range(size)]
        score += evaluate_line(col, player_symbol, opponent_symbol)

    # بررسی قطر اصلی
    main_diag = [board[i][i] for i in range(size)]
    score += evaluate_line(main_diag, player_symbol, opponent_symbol)

    # بررسی قطر فرعی
    anti_diag = [board[i][size - 1 - i] for i in range(size)]
    score += evaluate_line(anti_diag, player_symbol, opponent_symbol)
    
    return score


def check_terminal_state(board: List[List[Optional[str]]], player_symbol: str, opponent_symbol: str) -> Tuple[bool, Optional[str]]:
    """بررسی می‌کند آیا بازی به پایان رسیده است."""
    size = len(board)
    
    # بررسی برد در سطرها
    for r in range(size):
        if all(board[r][c] == player_symbol for c in range(size)): return True, player_symbol
        if all(board[r][c] == opponent_symbol for c in range(size)): return True, opponent_symbol

    # بررسی برد در ستون‌ها
    for c in range(size):
        if all(board[r][c] == player_symbol for r in range(size)): return True, player_symbol
        if all(board[r][c] == opponent_symbol for r in range(size)): return True, opponent_symbol

    # بررسی برد در قطرها
    if all(board[i][i] == player_symbol for i in range(size)): return True, player_symbol
    if all(board[i][i] == opponent_symbol for i in range(size)): return True, opponent_symbol
    if all(board[i][size - 1 - i] == player_symbol for i in range(size)): return True, player_symbol
    if all(board[i][size - 1 - i] == opponent_symbol for i in range(size)): return True, opponent_symbol
    
    return False, None

def apply_simulated_move(board: List[List[Optional[str]]], move: Tuple[int, int, int, int], symbol: str):
    """
    یک نسخه ساده‌شده از اعمال حرکت برای استفاده در شبیه‌سازی.
    این تابع مستقیماً صفحه را تغییر می‌دهد.
    """
    src_r, src_c, tgt_r, tgt_c = move
    
    # اعمال شیفت در سطر
    if src_r == tgt_r:
        if tgt_c < src_c: # شیفت به راست
            for i in range(src_c, tgt_c, -1):
                board[src_r][i] = board[src_r][i-1]
        else: # شیفت به چپ
            for i in range(src_c, tgt_c):
                board[src_r][i] = board[src_r][i+1]
    # اعمال شیفت در ستون
    else:
        if tgt_r < src_r: # شیفت به بالا
            for i in range(src_r, tgt_r, -1):
                board[i][src_c] = board[i-1][src_c]
        else: # شیفت به پایین
            for i in range(src_r, tgt_r):
                board[i][src_c] = board[i+1][src_c]
    
    board[tgt_r][tgt_c] = symbol
    
def deep_evaluate_line(line: List[Optional[str]], player_symbol: str) -> float:
    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    my_pieces = line.count(player_symbol)
    opp_pieces = line.count(opponent_symbol)

    if my_pieces > 0 and opp_pieces > 0: return 0
    if my_pieces == 0 and opp_pieces == 0: return 0
    
    size = len(line)
    if my_pieces > 0:
        if my_pieces == size - 1: return 5000
        return 10 ** my_pieces
    if opp_pieces > 0:
        if opp_pieces == size - 1: return -10000
        return -(10 ** opp_pieces)
    return 0

def deep_evaluate_board(board: List[List[Optional[str]]], player_symbol: str) -> float:
    score = 0
    size = len(board)
    for r in range(size):
        score += deep_evaluate_line(board[r], player_symbol)
    for c in range(size):
        col = [board[r][c] for r in range(size)]
        score += deep_evaluate_line(col, player_symbol)
    main_diag = [board[i][i] for i in range(size)]
    score += deep_evaluate_line(main_diag, player_symbol)
    anti_diag = [board[i][size - 1 - i] for i in range(size)]
    score += deep_evaluate_line(anti_diag, player_symbol)
    return score

def deep_check_terminal_state(board: List[List[Optional[str]]], player_symbol: str, opponent_symbol: str) -> Tuple[bool, Optional[str]]:
    size = len(board)
    for r in range(size):
        if all(board[r][c] == player_symbol for c in range(size)): return True, player_symbol
        if all(board[r][c] == opponent_symbol for c in range(size)): return True, opponent_symbol
    for c in range(size):
        if all(board[r][c] == player_symbol for r in range(size)): return True, player_symbol
        if all(board[r][c] == opponent_symbol for r in range(size)): return True, opponent_symbol
    if all(board[i][i] == player_symbol for i in range(size)): return True, player_symbol
    if all(board[i][i] == opponent_symbol for i in range(size)): return True, opponent_symbol
    if all(board[i][size - 1 - i] == player_symbol for i in range(size)): return True, player_symbol
    if all(board[i][size - 1 - i] == opponent_symbol for i in range(size)): return True, opponent_symbol
    return False, None

def deep_apply_simulated_move(board: List[List[Optional[str]]], move: Tuple[int, int, int, int], symbol: str):
    src_r, src_c, tgt_r, tgt_c = move
    if src_r == tgt_r:
        if tgt_c < src_c:
            for i in range(src_c, tgt_c, -1): board[src_r][i] = board[src_r][i-1]
        else:
            for i in range(src_c, tgt_c): board[src_r][i] = board[src_r][i+1]
    else:
        if tgt_r < src_r:
            for i in range(src_r, tgt_r, -1): board[i][src_c] = board[i-1][src_c]
        else:
            for i in range(src_r, tgt_r): board[i][src_c] = board[i+1][src_c]
    board[tgt_r][tgt_c] = symbol

def deep_minimax_alpha_beta(board: List[List[Optional[str]]], depth: int, alpha: float, beta: float, is_maximizing: bool, player_symbol: str, opponent_symbol: str, start_time: float, time_limit: float) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    if time.time() - start_time > time_limit: return None, 0
    game_over, winner = deep_check_terminal_state(board, player_symbol, opponent_symbol)
    if game_over:
        if winner == player_symbol: return None, PLUS_INFINITY
        elif winner == opponent_symbol: return None, MINUS_INFINITY
        else: return None, 0
    if depth == 0:
        return None, deep_evaluate_board(board, player_symbol)

    current_player = player_symbol if is_maximizing else opponent_symbol
    valid_moves = get_all_valid_moves(board, current_player)
    best_move = valid_moves[0] if valid_moves else None

    if is_maximizing:
        max_eval = MINUS_INFINITY
        for move in valid_moves:
            temp_board = [row[:] for row in board]
            deep_apply_simulated_move(temp_board, move, player_symbol)
            _, current_eval = deep_minimax_alpha_beta(temp_board, depth - 1, alpha, beta, False, player_symbol, opponent_symbol, start_time, time_limit)
            if time.time() - start_time > time_limit: return None, 0
            if current_eval > max_eval:
                max_eval, best_move = current_eval, move
            alpha = max(alpha, current_eval)
            if beta <= alpha: break
        return best_move, max_eval
    else:
        min_eval = PLUS_INFINITY
        for move in valid_moves:
            temp_board = [row[:] for row in board]
            deep_apply_simulated_move(temp_board, move, opponent_symbol)
            _, current_eval = deep_minimax_alpha_beta(temp_board, depth - 1, alpha, beta, True, player_symbol, opponent_symbol, start_time, time_limit)
            if time.time() - start_time > time_limit: return None, 0
            if current_eval < min_eval:
                min_eval, best_move = current_eval, move
            beta = min(beta, current_eval)
            if beta <= alpha: break
        return best_move, min_eval

def deep_agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """The main function for the advanced DeepAgent opponent."""
    start_time = time.time()
    valid_moves = get_all_valid_moves(board, player_symbol)
    if not valid_moves: return 0, 0, 0, 0
    if len(valid_moves) == 1: return valid_moves[0]
    
    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    best_move_so_far = valid_moves[0]
    time_limit = 1.8 # Give a small safety margin for the 2-second limit
    
    depth = 1
    while True:
        if time.time() - start_time > time_limit: break
        
        current_best_move, _ = deep_minimax_alpha_beta(board, depth, MINUS_INFINITY, PLUS_INFINITY, True, player_symbol, opponent_symbol, start_time, time_limit)
        
        if current_best_move:
            best_move_so_far = current_best_move
        else:
             break
        depth += 1
    return best_move_so_far

# --- Evaluation Framework ---

def play_one_game(agent_x_func: Callable, agent_o_func: Callable, board_size: int) -> float:
    """Plays one game in strict mode. Returns 1.0 if X wins, 0.0 if O wins, 0.5 for a draw."""
    game = XOShiftGame(size=board_size)
    turn_count = 0
    while not game.winner:
        current_player_symbol = game.current_player
        agent_func = agent_x_func if current_player_symbol == 'X' else agent_o_func
        move = agent_func([row[:] for row in game.board], current_player_symbol)
        if not game.apply_move(move[0], move[1], move[2], move[3], current_player_symbol):
            print(f"INFO: Agent {agent_func.__module__} ({current_player_symbol}) made an illegal move and forfeits.")
            return 0.0 if current_player_symbol == 'X' else 1.0
        if game.winner:
            return 1.0 if game.winner == 'X' else 0.0
        game.switch_player()
        turn_count += 1
        if turn_count >= 250:
            return 0.5
    return 0.5

def run_evaluation():
    """Main function to run the full evaluation suite."""
    your_agent_func = your_agent.agent_move
    
    opponents = [
        {"name": "RandomAgent", "func": random_agent_move, "games": 10},
        {"name": "DeepAgent", "func": deep_agent_move, "games": 10},
        {"name": "Agentshayan", "func": agentshayan_move, "games":25},
        {"name": "Agentamir", "func": agentamir_move, "games":10}
        
    ]

    BOARD_SIZE = 5 # You can change the board size for all tests here*************************************************************************************************************************************************************************************

    overall_points = 0.0
    overall_games = 0

    print("="*40)
    print(f"Starting Evaluation Suite for 'your_agent'")
    print(f"Board Size: {BOARD_SIZE}x{BOARD_SIZE}")
    print("="*40)

    for opponent in opponents:
        opponent_name, opponent_func, games_to_play = opponent["name"], opponent["func"], opponent["games"]
        current_opponent_points = 0.0

        print(f"\n--- Testing against: {opponent_name} for {games_to_play} games ---")
        
        for i in range(games_to_play):
            if random.random() < 0.5:
                result = play_one_game(your_agent_func, opponent_func, BOARD_SIZE)
                current_opponent_points += result
                winner = "Your Agent" if result == 1.0 else (opponent_name if result == 0.0 else "Draw")
            else:
                result = play_one_game(opponent_func, your_agent_func, BOARD_SIZE)
                current_opponent_points += (1.0 - result if result != 0.5 else 0.5)
                winner = "Your Agent" if result == 0.0 else (opponent_name if result == 1.0 else "Draw")
            
            print(f"Game {i + 1}/{games_to_play}: Winner = {winner}")

        win_percentage = 100.0 * current_opponent_points / games_to_play
        print(f"--- Result against {opponent_name}: Scored {win_percentage:.2f}% of points ---")

        overall_points += current_opponent_points
        overall_games += games_to_play

    overall_win_percentage = 100.0 * overall_points / overall_games
    print("\n" + "="*40)
    print("Overall Evaluation Summary")
    print(f"Your agent's overall score across all opponents: {overall_win_percentage:.2f}%")
    print("="*40)

if __name__ == "__main__":
    run_evaluation()