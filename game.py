"""Core Tic-Tac-Toe game logic."""
import numpy as np

class TicTacToe:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.board = np.zeros(9, dtype=np.int8)  # 0=empty, 1=X, -1=O
        self.current_player = 1
        return self.board.copy()
    
    def get_valid_moves(self):
        return np.where(self.board == 0)[0]
    
    def make_move(self, pos):
        if self.board[pos] != 0:
            return False
        self.board[pos] = self.current_player
        self.current_player *= -1
        return True
    
    def check_winner(self):
        """Returns 1 (X wins), -1 (O wins), 0 (draw), None (ongoing)."""
        lines = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # cols
            [0, 4, 8], [2, 4, 6]              # diagonals
        ]
        for line in lines:
            s = sum(self.board[line])
            if s == 3: return 1
            if s == -3: return -1
        if len(self.get_valid_moves()) == 0:
            return 0
        return None
    
    def get_state(self):
        return self.board.copy()
    
    def display(self):
        symbols = {0: '.', 1: 'X', -1: 'O'}
        print()
        for i in range(3):
            row = ' '.join(symbols[self.board[i*3 + j]] for j in range(3))
            print(f"  {row}   {i*3}|{i*3+1}|{i*3+2}")
        print()

