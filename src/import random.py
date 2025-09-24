import random
import time
import multiprocessing
import os
import sys
from typing import Callable, List, Optional, Tuple

# این اسکریپت فرض می‌کند که فایل‌های پروژه در کنار آن قرار دارند
from game import XOShiftGame
from agent_utils import get_all_valid_moves

# ==============================================================================
# SECTION 1: OPPONENT AGENT DEFINITIONS
# ==============================================================================

# --- Opponent 1: Random Agent ---
def random_agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """An agent that chooses a valid move randomly."""
    valid_moves = get_all_valid_moves(board, player_symbol)
    return random.choice(valid_moves) if valid_moves else (0, 0, 0, 0)

# --- Opponent 2: Deep Agent (Final Boss) ---
# این یک عامل قدرتمند است که از منطق مشابه عامل شما استفاده می‌کند
# و یک حریف تمرینی عالی برای به چالش کشیدن کد شماست.
PLUS_INFINITY = float('inf')
MINUS_INFINITY = float('-inf')

def deep_agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """The main function for the advanced DeepAgent opponent."""
    start_time = time.time()
    valid_moves = get_all_valid_moves(board, player_symbol)
    if not valid_moves: return 0, 0, 0, 0
    if len(valid_moves) == 1: return valid_moves[0]
    
    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    best_move_so_far = valid_moves[0]
    
    # Iterative deepening loop
    for depth in range(1, 10):
        time_limit = 1.9
        if time.time() - start_time > time_limit:
            break
        try:
            current_best_move, _ = _deep_minimax_alpha_beta(
                board, depth, MINUS_INFINITY, PLUS_INFINITY, 
                True, player_symbol, opponent_symbol, start_time, time_limit
            )
            if current_best_move:
                best_move_so_far = current_best_move
        except TimeoutError:
            break
    return best_move_so_far

def _deep_minimax_alpha_beta(board, depth, alpha, beta, is_maximizing, player_symbol, opponent_symbol, start_time, time_limit):
    if time.time() - start_time > time_limit:
        raise TimeoutError

    is_terminal, winner = _deep_check_terminal_state(board)
    if is_terminal:
        if winner == player_symbol: return None, PLUS_INFINITY
        if winner == opponent_symbol: return None, MINUS_INFINITY
        return None, 0
    
    if depth == 0:
        return None, _deep_evaluate_board(board, player_symbol)

    current_player = player_symbol if is_maximizing else opponent_symbol
    valid_moves = get_all_valid_moves(board, current_player)
    best_move = valid_moves[0] if valid_moves else None

    if is_maximizing:
        max_eval = MINUS_INFINITY
        for move in valid_moves:
            temp_board = [row[:] for row in board]
            _deep_apply_simulated_move(temp_board, move, player_symbol)
            _, current_eval = _deep_minimax_alpha_beta(temp_board, depth - 1, alpha, beta, False, player_symbol, opponent_symbol, start_time, time_limit)
            if current_eval > max_eval:
                max_eval, best_move = current_eval, move
            alpha = max(alpha, current_eval)
            if beta <= alpha:
                break
        return best_move, max_eval
    else: # Minimizing
        min_eval = PLUS_INFINITY
        for move in valid_moves:
            temp_board = [row[:] for row in board]
            _deep_apply_simulated_move(temp_board, move, opponent_symbol)
            _, current_eval = _deep_minimax_alpha_beta(temp_board, depth - 1, alpha, beta, True, player_symbol, opponent_symbol, start_time, time_limit)
            if current_eval < min_eval:
                min_eval, best_move = current_eval, move
            beta = min(beta, current_eval)
            if beta <= alpha:
                break
        return best_move, min_eval

def _deep_evaluate_board(board, player_symbol):
    score = 0
    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    for line in _deep_get_all_lines(board):
        score += _deep_evaluate_line(line, player_symbol, opponent_symbol)
    return score

def _deep_evaluate_line(line, player_symbol, opponent_symbol):
    my_pieces, opp_pieces = line.count(player_symbol), line.count(opponent_symbol)
    if my_pieces > 0 and opp_pieces > 0: return 0
    size = len(line)
    if my_pieces > 0:
        if my_pieces == size - 1: return 50000
        return 10 ** my_pieces
    if opp_pieces > 0:
        if opp_pieces == size - 1: return -100000
        return -(10 ** (opp_pieces + 1))
    return 0

def _deep_get_all_lines(board):
    size = len(board)
    return (list(board) + 
            [[board[r][c] for r in range(size)] for c in range(size)] +
            [[board[i][i] for i in range(size)]] +
            [[board[i][size-1-i] for i in range(size)]])

def _deep_check_terminal_state(board):
    for line in _deep_get_all_lines(board):
        if len(set(line)) == 1 and line[0] is not None:
            return True, line[0]
    return False, None

def _deep_apply_simulated_move(board, move, symbol):
    src_r, src_c, tgt_r, tgt_c = move
    if src_r == tgt_r:
        step = 1 if tgt_c > src_c else -1
        for i in range(src_c, tgt_c, step): board[src_r][i] = board[src_r][i+step]
    else:
        step = 1 if tgt_r > src_r else -1
        for i in range(src_r, tgt_r, step): board[i][src_c] = board[i+step][src_c]
    board[tgt_r][tgt_c] = symbol


# ==============================================================================
# SECTION 2: EVALUATION FRAMEWORK WITH TIMEOUT
# ==============================================================================
def agent_process_wrapper(agent_module_path, is_external, board_copy, player_symbol, result_queue):
    """Wrapper function to run an agent in a separate process."""
    import importlib  # <--- این خط باید اضافه شود
    
    try:
        if is_external:
            # Dynamically import the agent module within the new process
            module = importlib.import_module(agent_module_path)
            agent_fn = getattr(module, 'agent_move')
        else:
            # This is a function defined in this script
            agent_fn = agent_module_path
            
        move = agent_fn(board_copy, player_symbol)
        result_queue.put(move)
    except Exception as e:
        result_queue.put(e)

def get_move_with_timeout(agent_identifier, is_external, game, player_symbol, config):
    """Gets a move from an agent, enforcing a strict time limit."""
    result_queue = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=agent_process_wrapper,
        args=(agent_identifier, is_external, [row[:] for row in game.board], player_symbol, result_queue)
    )
    process.start()
    try:
        result = result_queue.get(timeout=config["AGENT_TIME_LIMIT_SECONDS"])
        if isinstance(result, Exception):
            return "exception", result
        return "move", result
    except multiprocessing.queues.Empty:
        return "timeout", None
    finally:
        if process.is_alive():
            process.terminate()
            process.join(0.1)

def play_one_game(agent_x, agent_o, is_x_external, is_o_external, config):
    """Plays one game in strict mode, returning the score for Player X (1=win, 0.5=draw, 0=loss)."""
    game = XOShiftGame(size=config["BOARD_SIZE"])
    turn_count = 0
    while not game.winner and turn_count < 250:
        if game.current_player == 'X':
            agent_id, is_ext, name = agent_x, is_x_external, config["YOUR_AGENT_NAME"]
        else:
            agent_id, is_ext, name = agent_o, is_o_external, "Opponent"
        
        status, result = get_move_with_timeout(agent_id, is_ext, game, game.current_player, config)
        
        if status == "timeout":
            print(f"  - Player {game.current_player} ({name}) timed out! Forfeits.")
            return 0.0 if game.current_player == 'X' else 1.0
        if status == "exception":
            print(f"  - Player {game.current_player} ({name}) crashed: {result}! Forfeits.")
            return 0.0 if game.current_player == 'X' else 1.0
        
        move = result
        if not game.apply_move(move[0], move[1], move[2], move[3], game.current_player):
            print(f"  - Player {game.current_player} ({name}) made an illegal move! Forfeits.")
            return 0.0 if game.current_player == 'X' else 1.0
        
        if game.winner:
            break
        game.switch_player()
        turn_count += 1
        
    if game.winner == 'X': return 1.0
    if game.winner == 'O': return 0.0
    return 0.5 # Draw

def run_evaluation(config):
    """Main function to run the full evaluation suite."""
    your_agent_module_path = config["YOUR_AGENT_MODULE_PATH"]
    
    opponents = [
        {"name": "Random Agent", "func": random_agent_move, "games": config["GAMES_VS_RANDOM"]},
        {"name": "Deep Agent (Final Boss)", "func": deep_agent_move, "games": config["GAMES_VS_DEEP"]},
    ]

    print("="*50)
    print(f"Starting Evaluation for '{config['YOUR_AGENT_NAME']}'")
    print(f"Board: {config['BOARD_SIZE']}x{config['BOARD_SIZE']}, Time Limit: {config['AGENT_TIME_LIMIT_SECONDS']}s")
    print("="*50)

    overall_points, overall_games = 0, 0
    
    for opponent in opponents:
        opponent_name, opponent_func, games_to_play = opponent["name"], opponent["func"], opponent["games"]
        points = 0.0
        print(f"\n--- Testing vs: {opponent_name} ({games_to_play} games) ---")
        
        for i in range(games_to_play):
            is_your_agent_x = (i % 2 == 0)
            if is_your_agent_x:
                result = play_one_game(your_agent_module_path, opponent_func, True, False, config)
                points += result
                winner = "Your Agent" if result == 1.0 else (opponent_name if result == 0.0 else "Draw")
            else:
                result = play_one_game(opponent_func, your_agent_module_path, False, True, config)
                points += (1.0 - result)
                winner = "Your Agent" if result == 0.0 else (opponent_name if result == 1.0 else "Draw")
            print(f"  Game {i + 1}/{games_to_play}: Winner = {winner}")
        
        win_percentage = 100 * points / games_to_play
        print(f"--- Result vs {opponent_name}: Scored {win_percentage:.1f}% of points ---")
        overall_points += points
        overall_games += games_to_play

    overall_win_percentage = 100 * overall_points / overall_games
    print("\n" + "="*50)
    print("Overall Evaluation Summary")
    print(f"Your agent's overall score: {overall_win_percentage:.1f}%")
    print("="*50)

# ==============================================================================
# SECTION 3: CONFIGURATION & MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    multiprocessing.freeze_support()
    
    # --- CONFIGURATION ---
    # تمام تنظیمات تست در این بخش قرار دارد
    CONFIG = {
        "YOUR_AGENT_NAME": "My Agent",
        "YOUR_AGENT_MODULE_PATH": "your_agent", # مسیر ماژول عامل شما
        "BOARD_SIZE": 5,
        "AGENT_TIME_LIMIT_SECONDS": 2.0,
        "GAMES_VS_RANDOM": 20, # تعداد بازی مقابل عامل رندوم
        "GAMES_VS_DEEP": 4,   # تعداد بازی مقابل عامل قوی
    }
    # -------------------
    
    # این بخش برای پیدا کردن ماژول agents ضروری است
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    run_evaluation(CONFIG)