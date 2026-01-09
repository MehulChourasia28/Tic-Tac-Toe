"""Generate perfect training data using minimax algorithm."""
import numpy as np
from game import TicTacToe
import csv
from pathlib import Path

# ============== MINIMAX (PERFECT PLAY) ==============

def minimax(board, player, memo={}):
    """Returns (score, best_move) using minimax with memoization."""
    key = (tuple(board), player)
    if key in memo:
        return memo[key]
    
    winner = check_winner_fast(board)
    if winner is not None:
        return (winner * player, None)  # Score from current player's view
    
    valid = np.where(board == 0)[0]
    if len(valid) == 0:
        return (0, None)
    
    best_score, best_move = -2, None
    for move in valid:
        board[move] = player
        score, _ = minimax(board, -player, memo)
        score = -score  # Opponent's score is negative of ours
        board[move] = 0
        
        if score > best_score:
            best_score, best_move = score, move
    
    memo[key] = (best_score, best_move)
    return best_score, best_move

def check_winner_fast(board):
    """Fast winner check. Returns 1, -1, 0 (draw), or None (ongoing)."""
    lines = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]
    for a, b, c in lines:
        s = board[a] + board[b] + board[c]
        if s == 3: return 1
        if s == -3: return -1
    return 0 if np.all(board != 0) else None

def get_all_optimal_moves(board, player):
    """Get all moves that achieve the best possible outcome."""
    valid = np.where(board == 0)[0]
    if len(valid) == 0:
        return []
    
    move_scores = []
    for move in valid:
        board[move] = player
        score, _ = minimax(board, -player)
        board[move] = 0
        move_scores.append((move, -score))
    
    best_score = max(s for _, s in move_scores)
    return [m for m, s in move_scores if s == best_score]

# ============== DATA GENERATION ==============

def generate_all_states():
    """Generate training data for ALL reachable game states."""
    print("Generating perfect play data using minimax...")
    
    X, y = [], []
    visited = set()
    
    def explore(board, player):
        key = (tuple(board), player)
        if key in visited:
            return
        visited.add(key)
        
        if check_winner_fast(board) is not None:
            return
        
        # Get optimal moves for this state
        optimal_moves = get_all_optimal_moves(board.copy(), player)
        if not optimal_moves:
            return
        
        # Create training sample (normalized to current player's view)
        norm_board = board * player
        move_probs = np.zeros(9)
        for m in optimal_moves:
            move_probs[m] = 1.0 / len(optimal_moves)
        
        X.append(norm_board.copy())
        y.append(move_probs)
        
        # Explore all possible next states
        valid = np.where(board == 0)[0]
        for move in valid:
            board[move] = player
            explore(board, -player)
            board[move] = 0
    
    # Start from empty board
    explore(np.zeros(9, dtype=np.int8), 1)
    
    return np.array(X), np.array(y)

def run_simulations(save_path="data.csv"):
    """Generate and save perfect play training data."""
    X, y = generate_all_states()
    print(f"Generated {len(X):,} samples")
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = [f'b{i}' for i in range(9)] + [f'p{i}' for i in range(9)]
        writer.writerow(header)
        for board, probs in zip(X, y):
            writer.writerow(list(board) + list(probs))
    print(f"Saved to {save_path}")
    
    return X, y

if __name__ == "__main__":
    run_simulations()