# Tic-Tac-Toe AI

Neural network trained on minimax-generated optimal moves.

## Usage

```bash
pip install -r requirements.txt
python simulate.py   # Generate training data
python train.py      # Train model
python play.py       # Play against AI
```

## Files

| File | Description |
|------|-------------|
| `game.py` | Game logic and board representation |
| `simulate.py` | Generates optimal moves for all states using minimax |
| `train.py` | Neural network (9→256→256→128→9) with BatchNorm |
| `play.py` | Interactive game — you play X, AI plays O |

## Data Format (`data.csv`)

- `b0-b8`: Board state (1 = current player, -1 = opponent, 0 = empty)
- `p0-p8`: Probability distribution over optimal moves

## Board Positions

```
0|1|2
3|4|5
6|7|8
```
