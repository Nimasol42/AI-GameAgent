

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