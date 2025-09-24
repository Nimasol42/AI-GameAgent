#First Agent
import time
from typing import List, Optional, Tuple
from agent_utils import get_all_valid_moves

PLUS_INFINITY = float('inf')
MINUS_INFINITY = float('-inf')

def agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    start_time = time.time()
    valid_moves = get_all_valid_moves(board, player_symbol)

    # اگر حرکتی وجود نداشته باشد، یک حرکت پیش‌فرض برمی‌گردانیم
    if not valid_moves:
        return 0, 0, 0, 0

    # اگر فقط یک حرکت ممکن باشد، همان را برمی‌گردانیم
    if len(valid_moves) == 1:
        return valid_moves[0]

    # تعیین نماد حریف
    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    
    # بهترین حرکت یافت شده در آخرین عمق تکمیل شده
    best_move_so_far = valid_moves[0]
    
    # جستجوی عمقی تکرارشونده (Iterative Deepening)
    depth = 1
    while True:
        # بررسی زمان قبل از شروع هر جستجوی جدید
        elapsed_time = time.time() - start_time
        # اگر زمان باقی‌مانده کم باشد، از بهترین حرکت یافت‌شده تاکنون استفاده می‌کنیم
        if elapsed_time > 1.8: # با حاشیه امن 0.2 ثانیه
            break

        current_best_move, _ = minimax_alpha_beta(
            board,
            depth,
            MINUS_INFINITY,
            PLUS_INFINITY,
            True, # شروع با نوبت بازیکن Max
            player_symbol,
            opponent_symbol,
            start_time
        )
        
        # اگر جستجو به دلیل اتمام زمان متوقف نشده باشد، بهترین حرکت را به‌روز می‌کنیم
        if current_best_move:
            best_move_so_far = current_best_move
        else: # اگر زمان در حین جستجو تمام شده باشد، حلقه را متوقف می‌کنیم
             break
        
        depth += 1
    
    return best_move_so_far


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
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
#Deeper Agent  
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
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
#First Agent V2
import time
from typing import List, Optional, Tuple

# از ابزارهای کمکی پروژه برای گرفتن حرکات مجاز استفاده می‌کنیم
from agent_utils import get_all_valid_moves

# تعریف مقادیر بی‌نهایت برای امتیازدهی
PLUS_INFINITY = float('inf')
MINUS_INFINITY = float('-inf')


def agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """
    عامل انتخاب حرکت با عمق‌افزایی تکرارشونده + هرس آلفا-بتا،
    به همراه تاکتیک‌های فوری و ترتیب‌دهی حرکات، در محدودیت زمانی ~2 ثانیه.
    """
    start_time = time.time()
    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    size = len(board)

    valid_moves = get_all_valid_moves(board, player_symbol)

    # اگر هیچ حرکتی وجود ندارد (در عمل نباید رخ دهد اگر بازی به‌درستی مدیریت شود)
    if not valid_moves:
        return 0, 0, 0, 0  # fallback محافظه‌کارانه

    # اگر تنها یک حرکت موجود است، همان را برمی‌گردانیم
    if len(valid_moves) == 1:
        return valid_moves[0]

    # 1) تاکتیک فوری: اگر حرکت برنده‌ی مستقیم داریم، همان را می‌زنیم
    for m in valid_moves:
        tmp = [row[:] for row in board]
        apply_simulated_move(tmp, m, player_symbol)
        over, win = check_terminal_state(tmp, player_symbol, opponent_symbol)
        if over and win == player_symbol:
            return m

    # 2) تاکتیک فوری: حذف حرکت‌هایی که به حریف اجازه‌ی برد یک‌حرکتی می‌دهند (در حد زمان)
    safe_moves = []
    time_budget_for_safety = 0.4  # بودجه زمانی کوچک برای این فیلتر
    for m in valid_moves:
        if time.time() - start_time > time_budget_for_safety:
            break  # اگر زمان رو به اتمام است، ادامه نمی‌دهیم
        tmp = [row[:] for row in board]
        apply_simulated_move(tmp, m, player_symbol)
        opp_wins = False
        opp_moves = get_all_valid_moves(tmp, opponent_symbol)
        # اگر حریف اصلاً حرکتی ندارد، این حرکت امن تلقی می‌شود
        if not opp_moves:
            safe_moves.append(m)
            continue
        for om in opp_moves:
            tt = [r[:] for r in tmp]
            apply_simulated_move(tt, om, opponent_symbol)
            over, win = check_terminal_state(tt, player_symbol, opponent_symbol)
            if over and win == opponent_symbol:
                opp_wins = True
                break
        if not opp_wins:
            safe_moves.append(m)

    # اگر فیلتر ایمنی چیزی باقی گذاشت، از آن استفاده کن
    if safe_moves:
        valid_moves = safe_moves

    # مرتب‌سازی اولیه حرکت‌های ریشه برای بهبود هرس
    def root_key(m):
        tmp = [row[:] for row in board]
        apply_simulated_move(tmp, m, player_symbol)
        return evaluate_board(tmp, player_symbol, opponent_symbol)

    valid_moves.sort(key=root_key, reverse=True)

    # بهترین حرکت تا آخرین عمق کامل
    best_move_so_far = valid_moves[0]

    # عمق‌افزایی تکرارشونده
    depth = 1
    while True:
        elapsed_time = time.time() - start_time
        # با حاشیه امن، تلاش می‌کنیم قبل از 2s متوقف شویم
        if elapsed_time > 1.6:
            break

        current_best_move, _ = minimax_alpha_beta(
            board=board,
            depth=depth,
            alpha=MINUS_INFINITY,
            beta=PLUS_INFINITY,
            is_maximizing_player=True,
            player_symbol=player_symbol,
            opponent_symbol=opponent_symbol,
            start_time=start_time
        )
        if current_best_move:
            best_move_so_far = current_best_move
        else:
            break  # زمان تمام شده یا جستجو ناقص

        depth += 1

    return best_move_so_far


def minimax_alpha_beta(
    board: List[List[Optional[str]]],
    depth: int,
    alpha: float,
    beta: float,
    is_maximizing_player: bool,
    player_symbol: str,
    opponent_symbol: str,
    start_time: float
) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """
    پیاده‌سازی الگوریتم Minimax به همراه هرس آلفا-بتا و ترتیب‌دهی حرکت‌ها.
    """
    # کنترل زمان سخت‌گیرانه
    if time.time() - start_time > 1.9:
        return None, 0.0

    # شرایط پایانی
    game_over, winner = check_terminal_state(board, player_symbol, opponent_symbol)
    if game_over:
        if winner == player_symbol:
            return None, PLUS_INFINITY
        elif winner == opponent_symbol:
            return None, MINUS_INFINITY
        else:
            return None, 0.0

    if depth == 0:
        return None, evaluate_board(board, player_symbol, opponent_symbol)

    # گرفتن حرکات مجاز برای بازیکن فعلی
    current_player = player_symbol if is_maximizing_player else opponent_symbol
    valid_moves = get_all_valid_moves(board, current_player)

    # اگر حرکتی نیست ولی بازی هم تمام اعلام نشده، وضعیت را خنثی ارزیابی می‌کنیم
    if not valid_moves:
        return None, 0.0

    # ترتیب‌دهی حرکت‌ها برای هرس بهتر
    def move_key(m):
        tmp = [row[:] for row in board]
        apply_simulated_move(tmp, m, current_player)
        return evaluate_board(tmp, player_symbol, opponent_symbol)

    valid_moves.sort(key=move_key, reverse=is_maximizing_player)

    best_move = valid_moves[0]

    if is_maximizing_player:
        max_eval = MINUS_INFINITY
        for move in valid_moves:
            # کپی صفحه و اعمال حرکت
            temp_board = [row[:] for row in board]
            apply_simulated_move(temp_board, move, current_player)

            _, current_eval = minimax_alpha_beta(
                temp_board, depth - 1, alpha, beta,
                False, player_symbol, opponent_symbol, start_time
            )

            if time.time() - start_time > 1.9:
                return None, 0.0

            if current_eval > max_eval:
                max_eval = current_eval
                best_move = move

            if current_eval > alpha:
                alpha = current_eval
            if beta <= alpha:
                break  # هرس
        return best_move, max_eval
    else:
        min_eval = PLUS_INFINITY
        for move in valid_moves:
            temp_board = [row[:] for row in board]
            apply_simulated_move(temp_board, move, current_player)

            _, current_eval = minimax_alpha_beta(
                temp_board, depth - 1, alpha, beta,
                True, player_symbol, opponent_symbol, start_time
            )

            if time.time() - start_time > 1.9:
                return None, 0.0

            if current_eval < min_eval:
                min_eval = current_eval
                best_move = move

            if current_eval < beta:
                beta = current_eval
            if beta <= alpha:
                break  # هرس
        return best_move, min_eval


def evaluate_line(line: List[Optional[str]], player_symbol: str, opponent_symbol: str) -> float:
    """
    امتیازدهی به یک خط (سطر/ستون/قطر) با اولویت‌دهی صحیح برای حالات نزدیک به برد/بلاک.
    تضمین می‌کند near-win > هر الگوی نمایی ساده.
    """
    my_pieces = line.count(player_symbol)
    opp_pieces = line.count(opponent_symbol)
    n = len(line)

    # اگر هر دو طرف در خط حضور دارند، این خط مسدود است
    if my_pieces > 0 and opp_pieces > 0:
        return 0.0

    # پایه نمایی وابسته به اندازه برای کنترل رشد اعداد
    base = 6 if n <= 4 else 5

    # برد/باخت قطعی (هرچند معمولاً قبل از این تابع، terminal بررسی می‌شود)
    if my_pieces == n:
        return 1e9
    if opp_pieces == n:
        return -1e9

    # نزدیک به برد و نزدیک به باخت با اولویت بالا
    if my_pieces == n - 1 and opp_pieces == 0:
        # بزرگ‌تر از هر base**k برای k <= n
        return float(base ** (n + 2))
    if opp_pieces == n - 1 and my_pieces == 0:
        # پنالتی شدیدتر برای بلاک فوری حریف
        return -float(base ** (n + 3))

    # حالت‌های عمومی: ساخت خط
    if my_pieces > 0 and opp_pieces == 0:
        return float(base ** my_pieces)
    if opp_pieces > 0 and my_pieces == 0:
        return -float(base ** opp_pieces)

    return 0.0


def evaluate_board(board: List[List[Optional[str]]], player_symbol: str, opponent_symbol: str) -> float:
    """
    هیوریستیک اصلی:
    - جمع ارزیابی همه‌ی سطرها، ستون‌ها و دو قطر
    - یک مؤلفه‌ی کوچک مرکزگرایی برای تشویق کنترل مرکز (بدون غلبه بر منطق خطوط)
    """
    score = 0.0
    size = len(board)

    # سطرها
    for r in range(size):
        score += evaluate_line(board[r], player_symbol, opponent_symbol)

    # ستون‌ها
    for c in range(size):
        col = [board[r][c] for r in range(size)]
        score += evaluate_line(col, player_symbol, opponent_symbol)

    # قطر اصلی
    main_diag = [board[i][i] for i in range(size)]
    score += evaluate_line(main_diag, player_symbol, opponent_symbol)

    # قطر فرعی
    anti_diag = [board[i][size - 1 - i] for i in range(size)]
    score += evaluate_line(anti_diag, player_symbol, opponent_symbol)

    # مؤلفه‌ی مرکزگرایی (کوچک)
    # وزن‌دهی معکوس فاصله منهتن از مرکز
    center = (size - 1) / 2.0
    center_weight = 0.25  # کوچک تا بر ارزیابی خطوط غالب نشود
    for r in range(size):
        for c in range(size):
            cell = board[r][c]
            if cell is None:
                continue
            dist = abs(r - center) + abs(c - center)
            bonus = (1.0 / (1.0 + dist)) * center_weight
            if cell == player_symbol:
                score += bonus
            elif cell == opponent_symbol:
                score -= bonus

    return score


def check_terminal_state(board: List[List[Optional[str]]], player_symbol: str, opponent_symbol: str) -> Tuple[bool, Optional[str]]:
    """بررسی می‌کند آیا بازی به پایان رسیده است (برد X/O)."""
    size = len(board)

    # بررسی برد در سطرها
    for r in range(size):
        if all(board[r][c] == player_symbol for c in range(size)):
            return True, player_symbol
        if all(board[r][c] == opponent_symbol for c in range(size)):
            return True, opponent_symbol

    # بررسی برد در ستون‌ها
    for c in range(size):
        if all(board[r][c] == player_symbol for r in range(size)):
            return True, player_symbol
        if all(board[r][c] == opponent_symbol for r in range(size)):
            return True, opponent_symbol

    # بررسی برد در قطرها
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
    """
    اعمال حرکت برای شبیه‌سازی (بدون اعتبارسنجی)، هم‌راستا با منطق بازی:
    - شیفت بین مبدأ و مقصد روی همان سطر/ستون
    - قرار دادن نماد بازیکن در خانه‌ی مقصد
    """
    src_r, src_c, tgt_r, tgt_c = move

    # اعمال شیفت در سطر
    if src_r == tgt_r:
        if tgt_c < src_c:  # شیفت به سمت چپِ آرایه (هدف چپ‌تر از مبدأ)
            for i in range(src_c, tgt_c, -1):
                board[src_r][i] = board[src_r][i - 1]
        else:  # شیفت به سمت راستِ آرایه (هدف راست‌تر از مبدأ)
            for i in range(src_c, tgt_c):
                board[src_r][i] = board[src_r][i + 1]
    else:
        # اعمال شیفت در ستون
        if tgt_r < src_r:  # شیفت به بالا
            for i in range(src_r, tgt_r, -1):
                board[i][src_c] = board[i - 1][src_c]
        else:  # شیفت به پایین
            for i in range(src_r, tgt_r):
                board[i][src_c] = board[i + 1][src_c]

    # قرار دادن نماد در مقصد
    board[tgt_r][tgt_c] = symbol
    
    
  
  
  
  
  
  
  
  
  
  
    
    





#Deeper AgentV2
import time
from typing import List, Optional, Tuple, Dict, Any

from agent_utils import get_all_valid_moves

PLUS_INFINITY = float('inf')
MINUS_INFINITY = float('-inf')

# ---------- Public API ----------
def agent_move(board: List[List[Optional[str]]], player_symbol: str) -> Tuple[int, int, int, int]:
    """
    Agent with iterative deepening, alpha-beta pruning, robust move ordering, and fast tactical checks.
    Returns a move tuple: (src_r, src_c, tgt_r, tgt_c).
    """
    start_time = time.time()
    time_limit = 1.90  # soft cap inside this agent; keep a safety margin under 2s

    valid_moves = get_all_valid_moves(board, player_symbol)
    if not valid_moves:
        # If the framework expects a dummy on no-move positions, return a neutral tuple
        return (0, 0, 0, 0)
    if len(valid_moves) == 1:
        return valid_moves[0]

    opponent_symbol = 'O' if player_symbol == 'X' else 'X'

    # --- Immediate tactics: win now, then avoid immediate loss if possible ---
    # 1) Direct win
    for m in valid_moves:
        tmp = clone_board(board)
        apply_simulated_move(tmp, m, player_symbol)
        over, win = check_terminal_state(tmp, player_symbol, opponent_symbol)
        if over and win == player_symbol:
            return m

    # 2) Filter out moves that allow opponent to win in one
    safe_moves = []
    for m in valid_moves:
        if time.time() - start_time > time_limit:
            break
        tmp = clone_board(board)
        apply_simulated_move(tmp, m, player_symbol)
        opp_wins = opponent_has_immediate_win(tmp, opponent_symbol, player_symbol, start_time, time_limit)
        if not opp_wins:
            safe_moves.append(m)
    if safe_moves:
        valid_moves = safe_moves

    # --- Search state shared across depths ---
    tt: Dict[Tuple[Any, int, bool], Tuple[float, Optional[Tuple[int, int, int, int]]]] = {}
    eval_cache: Dict[Tuple[Any, str], float] = {}
    killer_moves: Dict[Tuple[int, bool], Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]] = {}
    pv_move: Optional[Tuple[int, int, int, int]] = None

    best_move_so_far = valid_moves[0]

    # --- Iterative deepening ---
    max_depth_cap = 14
    for depth in range(1, max_depth_cap + 1):
        if time.time() - start_time > time_limit:
            break
        try:
            move, _ = search_root(
                board=board,
                depth=depth,
                player_symbol=player_symbol,
                opponent_symbol=opponent_symbol,
                start_time=start_time,
                time_limit=time_limit,
                tt=tt,
                eval_cache=eval_cache,
                killer_moves=killer_moves,
                pv_move=pv_move,
            )
            if move is not None:
                best_move_so_far = move
                pv_move = move  # carry principal variation suggestion to next depth
        except TimeoutError:
            break

    return best_move_so_far


# ---------- Core search ----------
def search_root(board, depth, player_symbol, opponent_symbol, start_time, time_limit,
                tt, eval_cache, killer_moves, pv_move):
    alpha = MINUS_INFINITY
    beta = PLUS_INFINITY
    best_eval = MINUS_INFINITY
    best_move = None

    # Order root moves with full info
    moves = get_all_valid_moves(board, player_symbol)
    ordered = order_moves(
        board=board,
        moves=moves,
        mover_symbol=player_symbol,
        opponent_symbol=opponent_symbol,
        eval_cache=eval_cache,
        start_time=start_time,
        time_limit=time_limit,
        allow_tactical=True,
        pv_move=pv_move,
        killer_candidates=None  # none at root
    )

    for move in ordered:
        if time.time() - start_time > time_limit:
            raise TimeoutError
        tmp = clone_board(board)
        apply_simulated_move(tmp, move, player_symbol)
        score = minimax_alpha_beta(
            board=tmp,
            depth=depth - 1,
            alpha=alpha,
            beta=beta,
            is_maximizing=False,
            player_symbol=player_symbol,
            opponent_symbol=opponent_symbol,
            start_time=start_time,
            time_limit=time_limit,
            tt=tt,
            eval_cache=eval_cache,
            killer_moves=killer_moves
        )
        if score > best_eval:
            best_eval = score
            best_move = move
        alpha = max(alpha, score)

    return best_move, best_eval


def minimax_alpha_beta(board, depth, alpha, beta, is_maximizing,
                       player_symbol, opponent_symbol,
                       start_time, time_limit,
                       tt, eval_cache, killer_moves):
    if time.time() - start_time > time_limit:
        raise TimeoutError

    over, winner = check_terminal_state(board, player_symbol, opponent_symbol)
    if over:
        # Prefer faster wins, slower losses
        if winner == player_symbol:
            return PLUS_INFINITY - (20 - depth)
        if winner == opponent_symbol:
            return MINUS_INFINITY + (20 - depth)
        return 0.0

    if depth == 0:
        return evaluate_board(board, player_symbol, eval_cache)

    node_key = (board_key(board), depth, is_maximizing)
    if node_key in tt:
        return tt[node_key][0]

    current = player_symbol if is_maximizing else opponent_symbol
    opponent = opponent_symbol if is_maximizing else player_symbol

    moves = get_all_valid_moves(board, current)
    if not moves:
        # No legal move: neutral (or could evaluate static)
        val = evaluate_board(board, player_symbol, eval_cache)
        tt[node_key] = (val, None)
        return val

    # Prepare move ordering hints
    pv_hint = tt.get((board_key(board), depth + 1, not is_maximizing), (None, None))[1]
    killers = killer_moves.get((depth, is_maximizing), (None, None))

    ordered = order_moves(
        board=board,
        moves=moves,
        mover_symbol=current,
        opponent_symbol=opponent,
        eval_cache=eval_cache,
        start_time=start_time,
        time_limit=time_limit,
        allow_tactical=(depth <= 3),        # deeper nodes: lighter ordering
        pv_move=pv_hint,
        killer_candidates=killers
    )

    best_move = None

    if is_maximizing:
        value = MINUS_INFINITY
        for m in ordered:
            if time.time() - start_time > time_limit:
                raise TimeoutError
            tmp = clone_board(board)
            apply_simulated_move(tmp, m, current)
            score = minimax_alpha_beta(tmp, depth - 1, alpha, beta, False,
                                       player_symbol, opponent_symbol,
                                       start_time, time_limit, tt, eval_cache, killer_moves)
            if score > value:
                value = score
                best_move = m
            alpha = max(alpha, value)
            if beta <= alpha:
                # record killer move
                k1, k2 = killer_moves.get((depth, is_maximizing), (None, None))
                if m != k1:
                    killer_moves[(depth, is_maximizing)] = (m, k1)
                else:
                    killer_moves[(depth, is_maximizing)] = (k1, k2)
                break
        tt[node_key] = (value, best_move)
        return value
    else:
        value = PLUS_INFINITY
        for m in ordered:
            if time.time() - start_time > time_limit:
                raise TimeoutError
            tmp = clone_board(board)
            apply_simulated_move(tmp, m, current)
            score = minimax_alpha_beta(tmp, depth - 1, alpha, beta, True,
                                       player_symbol, opponent_symbol,
                                       start_time, time_limit, tt, eval_cache, killer_moves)
            if score < value:
                value = score
                best_move = m
            beta = min(beta, value)
            if beta <= alpha:
                # record killer move
                k1, k2 = killer_moves.get((depth, is_maximizing), (None, None))
                if m != k1:
                    killer_moves[(depth, is_maximizing)] = (m, k1)
                else:
                    killer_moves[(depth, is_maximizing)] = (k1, k2)
                break
        tt[node_key] = (value, best_move)
        return value


# ---------- Move ordering ----------
def order_moves(board, moves, mover_symbol, opponent_symbol, eval_cache,
                start_time, time_limit, allow_tactical, pv_move, killer_candidates):
    """
    Orders moves with priority:
    1) PV move
    2) Killer moves
    3) Immediate win for mover
    4) Avoid letting opponent win in one (if allow_tactical)
    5) Heuristic score after move (descending if maximizing perspective for mover)
    """
    if not moves:
        return []

    mv_set = set(moves)

    # Start with PV and killers (if present in current move set)
    prioritized = []
    seen = set()

    def try_add(m):
        if m is not None and m in mv_set and m not in seen:
            prioritized.append(m)
            seen.add(m)

    try_add(pv_move)
    if killer_candidates:
        k1, k2 = killer_candidates
        try_add(k1)
        try_add(k2)

    # Compute quick features for ordering remaining moves
    rest = [m for m in moves if m not in seen]
    scored = []

    for m in rest:
        if time.time() - start_time > time_limit:
            # If time is tight, skip heavy scoring and just append
            scored.append((0, False, 0.0, m))
            continue

        tmp = clone_board(board)
        apply_simulated_move(tmp, m, mover_symbol)

        # Immediate win check
        over, win = check_terminal_state(tmp, mover_symbol, opponent_symbol)
        is_win_now = (over and win == mover_symbol)

        # Tactical safety: does opponent have an immediate win after this move?
        opp_wins_immediately = False
        if allow_tactical and not is_win_now:
            opp_wins_immediately = opponent_has_immediate_win(
                tmp, opponent_symbol, mover_symbol, start_time, time_limit
            )

        # Quick heuristic for post-move position from mover's perspective
        score = evaluate_board(tmp, mover_symbol, eval_cache)

        # Tuple fields:
        #   win_now first (True first), then safety (False first means bad), then score
        scored.append((
            1 if is_win_now else 0,
            0 if not opp_wins_immediately else -1,   # prioritize safe moves
            score,
            m
        ))

    # Sort: win_now desc, safety desc, score desc
    scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    prioritized.extend([m for _, _, _, m in scored])
    return prioritized


def opponent_has_immediate_win(board, opponent_symbol, mover_symbol, start_time, time_limit) -> bool:
    """Check if opponent has a one-move win from this board."""
    if time.time() - start_time > time_limit:
        return False
    opp_moves = get_all_valid_moves(board, opponent_symbol)
    for om in opp_moves:
        if time.time() - start_time > time_limit:
            return False
        tt = clone_board(board)
        apply_simulated_move(tt, om, opponent_symbol)
        over, win = check_terminal_state(tt, mover_symbol, opponent_symbol)
        if over and win == opponent_symbol:
            return True
    return False


# ---------- Evaluation ----------
def evaluate_board(board: List[List[Optional[str]]], player_symbol: str,
                   eval_cache: Dict[Tuple[Any, str], float]) -> float:
    """
    Heuristic combines:
    - Line potential with calibrated weights (attack > defense or vice versa if tuned)
    - Center control for tie-breaking
    - Light mobility term to favor flexible positions
    """
    key = (board_key(board), player_symbol)
    if key in eval_cache:
        return eval_cache[key]

    opponent_symbol = 'O' if player_symbol == 'X' else 'X'
    size = len(board)
    score = 0.0

    # Line evaluation: rows, cols, 2 diagonals
    lines = get_all_lines(board)
    for line in lines:
        score += evaluate_line(line, player_symbol, opponent_symbol)

    # Positional: center control
    if size >= 3:
        # weight center tiles slightly
        for r in range(1, size - 1):
            for c in range(1, size - 1):
                if board[r][c] == player_symbol:
                    score += 8
                elif board[r][c] == opponent_symbol:
                    score -= 8

    # Mobility (light)
    # Note: keep it cheap; weight is small to avoid noisy swings
    try:
        my_moves = len(get_all_valid_moves(board, player_symbol))
        opp_moves = len(get_all_valid_moves(board, opponent_symbol))
        score += 2.0 * (my_moves - opp_moves)
    except Exception:
        # If environment restricts calls here, safely ignore
        pass

    eval_cache[key] = score
    return score


def evaluate_line(line: List[Optional[str]], player_symbol: str, opponent_symbol: str) -> float:
    """
    Calibrated scoring:
    - Blocked lines (both symbols present) contribute 0.
    - Near-win (n-1) and near-loss weighted heavily to force quick wins/blocks.
    - Otherwise exponential progression with a slight defensive bias.
    """
    my_count = line.count(player_symbol)
    opp_count = line.count(opponent_symbol)
    n = len(line)

    if my_count > 0 and opp_count > 0:
        return 0.0

    # Terminal-like proximities
    if my_count == n - 1 and opp_count == 0:
        return 80000.0
    if opp_count == n - 1 and my_count == 0:
        return -100000.0

    if my_count > 0:
        # Offensive growth
        return float(7 ** my_count)
    if opp_count > 0:
        # Slightly stronger defensive growth to respect threats
        return -float(7 ** (opp_count + 1))

    return 0.0


# ---------- Helpers ----------
def get_all_lines(board: List[List[Optional[str]]]) -> List[List[Optional[str]]]:
    size = len(board)
    lines = []
    # Rows
    lines.extend(board)
    # Columns
    for c in range(size):
        lines.append([board[r][c] for r in range(size)])
    # Main diag
    lines.append([board[i][i] for i in range(size)])
    # Anti diag
    lines.append([board[i][size - 1 - i] for i in range(size)])
    return lines


def check_terminal_state(board: List[List[Optional[str]]],
                         player_symbol: str,
                         opponent_symbol: str) -> Tuple[bool, Optional[str]]:
    lines = get_all_lines(board)
    for line in lines:
        # Win if all equal and not None
        if len(set(line)) == 1 and line[0] is not None:
            return True, line[0]
    return False, None


def apply_simulated_move(board: List[List[Optional[str]]], move: Tuple[int, int, int, int], symbol: str):
    """
    Applies a shift move: slide along row or column from (src_r, src_c) to (tgt_r, tgt_c),
    then place 'symbol' at target.
    """
    src_r, src_c, tgt_r, tgt_c = move
    if src_r == tgt_r:
        step = 1 if tgt_c > src_c else -1
        for i in range(src_c, tgt_c, step):
            board[src_r][i] = board[src_r][i + step]
    else:
        step = 1 if tgt_r > src_r else -1
        for i in range(src_r, tgt_r, step):
            board[i][src_c] = board[i + step][src_c]
    board[tgt_r][tgt_c] = symbol


def clone_board(board: List[List[Optional[str]]]) -> List[List[Optional[str]]]:
    return [row[:] for row in board]


def board_key(board: List[List[Optional[str]]]) -> Tuple[Tuple[Optional[str], ...], ...]:
    return tuple(tuple(cell for cell in row) for row in board)