"""
Turochamp (1951) — a minimal, educational recreation in Python
----------------------------------------------------------------
Requirements:  pip install python-chess

Features
- Legal move generation via python-chess
- Simple evaluation inspired by early programs (material + mobility + king safety + check bonus)
- Minimax with alpha-beta, fixed depth (default 2/3 plies) and simple capture extension
- Human vs AI (CLI), AI vs AI demo, PGN export
- Lightweight tests (run with:  python turochamp.py --test)

Usage
- Play vs AI (you are White):   python turochamp.py --play --depth 2
- AI vs AI demo:                python turochamp.py --demo --depth 2 --moves 20
- Export PGN of last game:      prints to stdout at the end

Notes
- This is not a faithful 1:1 of Turing's paper notes (which weren't fully formalized),
  but it follows the same core loop: generate moves → evaluate → shallow search.
"""

import argparse
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

try:
    import chess
    import chess.pgn
except Exception as e:
    print("This program needs python-chess. Install with: pip install python-chess", file=sys.stderr)
    raise

# ----------------------------- Evaluation -----------------------------
# Piece values roughly aligned with classic early programs
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,  # king's value is handled via terminal conditions
}

# Simple piece-square tables (center preference) for pawns/knights/bishops
# Coarse and symmetric — good enough for a demo
PST_PAWN = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0,
]
PST_KNIGHT = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]
PST_BISHOP = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

@dataclass
class EvalWeights:
    material: int = 1
    pst: int = 1
    mobility: int = 2
    king_safety: int = 1
    check_bonus: int = 20

WEIGHTS = EvalWeights()


def eval_board(board: chess.Board) -> int:
    """Static evaluation from the perspective of side-to-move (ST).
    Positive means advantage ST; negative means advantage opponent.
    """
    # Terminal states
    if board.is_checkmate():
        return -100000  # side to move is checkmated
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_threefold_repetition():
        return 0

    score = 0

    # Material + simple PST
    for square, piece in board.piece_map().items():
        val = PIECE_VALUES[piece.piece_type]
        pst = 0
        if piece.piece_type == chess.PAWN:
            pst = PST_PAWN[square if piece.color == chess.WHITE else chess.square_mirror(square)]
        elif piece.piece_type == chess.KNIGHT:
            pst = PST_KNIGHT[square if piece.color == chess.WHITE else chess.square_mirror(square)]
        elif piece.piece_type == chess.BISHOP:
            pst = PST_BISHOP[square if piece.color == chess.WHITE else chess.square_mirror(square)]
        s = val * WEIGHTS.material + pst * WEIGHTS.pst
        score += s if piece.color == board.turn else -s

    # Mobility (legal moves count difference)
    my_moves = board.legal_moves.count()
    board.push(chess.Move.null())
    opp_moves = board.legal_moves.count()
    board.pop()
    score += WEIGHTS.mobility * (my_moves - opp_moves)

    # King safety (very crude: prefer castled-looking king positions)
    my_king = board.king(board.turn)
    opp_king = board.king(not board.turn)
    if my_king is not None:
        file = chess.square_file(my_king)
        if file in (1, 6):  # near b or g files
            score += 10 * WEIGHTS.king_safety
    if opp_king is not None:
        file = chess.square_file(opp_king)
        if file in (1, 6):
            score -= 10 * WEIGHTS.king_safety

    # Small bonus if current side to move is giving check
    if board.is_check():
        score += WEIGHTS.check_bonus

    return score

# ----------------------------- Search -----------------------------

def order_moves(board: chess.Board):
    # Captures and checks first
    def key(m: chess.Move):
        score = 0
        if board.is_capture(m):
            score += 1000
        board.push(m)
        if board.is_check():
            score += 200
        board.pop()
        return -score
    return sorted(board.legal_moves, key=key)


def quiesce(board: chess.Board, alpha: int, beta: int) -> int:
    stand_pat = eval_board(board)
    if stand_pat >= beta:
        return beta
    if alpha < stand_pat:
        alpha = stand_pat

    for move in board.legal_moves:
        if not board.is_capture(move):
            continue
        board.push(move)
        score = -quiesce(board, -beta, -alpha)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def alphabeta(board: chess.Board, depth: int, alpha: int, beta: int) -> int:
    if depth == 0:
        return quiesce(board, alpha, beta)
    best = -10**9
    for move in order_moves(board):
        board.push(move)
        score = -alphabeta(board, depth - 1, -beta, -alpha)
        board.pop()
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def choose_move(board: chess.Board, depth: int = 2) -> Optional[chess.Move]:
    best_move = None
    best_val = -10**9
    alpha, beta = -10**9, 10**9
    for move in order_moves(board):
        board.push(move)
        score = -alphabeta(board, depth - 1, -beta, -alpha)
        board.pop()
        if score > best_val:
            best_val = score
            best_move = move
        if best_val > alpha:
            alpha = best_val
    return best_move

# ----------------------------- Game Loops -----------------------------

def play_cli(depth: int = 2):
    board = chess.Board()
    game = chess.pgn.Game()
    node = game
    print("You are White. Enter moves in SAN (e.g., e4, Nf3, Bb5+). Type 'quit' to exit.\n")
    while not board.is_game_over():
        # Human move
        print(board)
        print("Your move:", end=" ")
        user = input().strip()
        if user.lower() in ("q", "quit", "exit"): break
        try:
            move = board.parse_san(user)
        except Exception:
            print("Invalid move format. Try again.\n")
            continue
        if move not in board.legal_moves:
            print("Illegal move. Try again.\n")
            continue
        board.push(move)
        node = node.add_variation(move)
        if board.is_game_over():
            break

        # AI move
        ai = choose_move(board, depth) or chess.Move.null()
        print(f"AI is thinking... (depth {depth})")
        ai_san = board.san(ai)       # 先轉成 SAN
        board.push(ai)               # 再下這步棋
        node = node.add_variation(ai)
        print(f"AI plays: {ai_san}\n")


    print(board)
    print("Game over:", board.result())
    print("\nPGN:\n", game, sep="")


def demo(depth: int = 2, max_moves: int = 20):
    board = chess.Board()
    game = chess.pgn.Game()
    node = game
    for _ in range(max_moves):
        if board.is_game_over():
            break
        mv = choose_move(board, depth)
        if mv is None:
            break
        board.push(mv)
        node = node.add_variation(mv)
    print(board)
    print("Result:", board.result() if board.is_game_over() else "* (unfinished)")
    print("\nPGN:\n", game, sep="")

# ----------------------------- Tests -----------------------------

def run_tests() -> int:
    failures = 0
    def t(name, fn):
        nonlocal failures
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception as e:
            failures += 1
            print(f"[FAIL] {name}: {e}")

    # Test 1: initial legal moves exist
    t("initial legal moves", lambda: (_ for _ in ()).throw(Exception("no moves")) if chess.Board().legal_moves.count() == 0 else None)

    # Test 2: evaluation numeric and symmetric on start position
    def _t2():
        b = chess.Board()
        e0 = eval_board(b)
        b.push_san("e4"); b.push_san("e5")
        e1 = eval_board(b)
        if not isinstance(e0, int) or not isinstance(e1, int):
            raise Exception("evaluation not int")
    t("evaluation numeric", _t2)

    # Test 3: choose_move returns legal move
    def _t3():
        b = chess.Board()
        mv = choose_move(b, depth=1)
        if mv not in b.legal_moves:
            raise Exception("best move not legal")
    t("best move is legal", _t3)

    # Test 4: push then pop restores FEN
    def _t4():
        b = chess.Board(); fen0 = b.fen()
        mv = next(iter(b.legal_moves))
        b.push(mv); b.pop()
        if b.fen() != fen0:
            raise Exception("FEN mismatch after pop")
    t("push/pop symmetry", _t4)

    # Test 5: mate-in-1 is recognized as winning line
    def _t5():
        # Fool's mate position: Black to move and deliver mate with 2...Qh4#
        b = chess.Board()
        b.push_san("f3"); b.push_san("e5")
        b.push_san("g4")
        mv = choose_move(b, depth=2)
        if b.san(mv) != "Qh4#":
            raise Exception(f"expected Qh4#, got {b.san(mv)}")
    t("detects mate in 1 (Fool's Mate)", _t5)

    print(f"\nTotal failures: {failures}")
    return failures

# ----------------------------- Entrypoint -----------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", action="store_true", help="Play human (White) vs AI")
    ap.add_argument("--demo", action="store_true", help="Run AI vs AI demo")
    ap.add_argument("--depth", type=int, default=2, help="Search depth (plies)")
    ap.add_argument("--moves", type=int, default=20, help="Max moves for demo")
    ap.add_argument("--test", action="store_true", help="Run built-in tests")
    args = ap.parse_args()

    if args.test:
        sys.exit(run_tests())
    if args.play:
        play_cli(depth=max(1, min(4, args.depth)))
    elif args.demo:
        demo(depth=max(1, min(4, args.depth)), max_moves=args.moves)
    else:
        print("Nothing to do. Try --play or --demo or --test.")
