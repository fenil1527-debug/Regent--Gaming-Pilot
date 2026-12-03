"""Reference policy for the standard grayscale, 84-pixel ALE Pong playfield."""

import numpy as np


def track_ball(observation, info):
    playfield = observation[-1, 15:77]
    paddle = np.flatnonzero(playfield[:, 74] > 115)
    ball_rows, _ = np.nonzero(playfield[:, 12:73] > 140)
    if not len(ball_rows) or not len(paddle):
        return 0
    error = ball_rows.mean() - paddle.mean()
    if abs(error) < 1.0:
        return 0
    return 3 if error > 0 else 2  # ALE Pong maps LEFT to down and RIGHT to up.
