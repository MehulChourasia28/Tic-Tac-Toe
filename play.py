"""Play against the trained Tic-Tac-Toe AI."""
import numpy as np
import torch
from game import TicTacToe
from train import TicTacToeNet

class AIPlayer:
    def __init__(self, model_path="model.pt"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = TicTacToeNet().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
    
    def get_move(self, board, player):
        norm_board = board * player
        with torch.no_grad():
            x = torch.FloatTensor(norm_board).unsqueeze(0).to(self.device)
            probs = self.model(x).cpu().numpy()[0]
        
        valid = np.where(board == 0)[0]
        probs_valid = probs[valid]
        best_idx = np.argmax(probs_valid)
        return valid[best_idx]

def play_game(ai_player=None):
    if ai_player is None:
        ai_player = AIPlayer()
    
    game = TicTacToe()
    
    print("\n" + "="*40)
    print("TIC-TAC-TOE vs AI")
    print("="*40)
    print("You are X, AI is O")
    print("Enter position (0-8) to make a move")
    
    while True:
        game.display()
        winner = game.check_winner()
        
        if winner is not None:
            if winner == 1:
                print("You win!")
            elif winner == -1:
                print("AI wins!")
            else:
                print("It's a draw!")
            break
        
        if game.current_player == 1:  # Human (X)
            valid = game.get_valid_moves()
            while True:
                try:
                    move = int(input("Your move (0-8): "))
                    if move in valid:
                        break
                    print(f"Invalid! Choose from: {list(valid)}")
                except ValueError:
                    print("Enter a number 0-8")
        else:  # AI (O)
            move = ai_player.get_move(game.get_state(), game.current_player)
            print(f"AI plays: {move}")
        
        game.make_move(move)
    
    return winner

def main():
    print("Loading AI model...")
    try:
        ai = AIPlayer()
    except FileNotFoundError:
        print("Error: model.pt not found!")
        print("Run: python simulate.py && python train.py")
        return
    
    while True:
        play_game(ai)
        again = input("\nPlay again? (y/n): ").lower()
        if again != 'y':
            break
    print("Thanks for playing!")

if __name__ == "__main__":
    main()

