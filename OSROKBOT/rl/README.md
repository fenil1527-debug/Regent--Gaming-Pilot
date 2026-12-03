# Training game agents in Regent

The `rl` command trains a fresh Stable-Baselines3 PPO policy on an offline game. CartPole is the quick end-to-end example. Atari Pong uses the Arcade Learning Environment. OpenTTD's bus-stop demo runs a scripted company through that game's AI interface. The Rise of Kingdoms companion reads the live HUD.

```mermaid
flowchart LR
    A[Game configuration] --> B{Adapter}
    B --> C[Native Gymnasium environment]
    B --> D[Isolated screen backend]
    C --> E[Gymnasium reset and step]
    D --> E
    E --> F[Contract and reward checks]
    F --> G[PPO training rollout]
    G --> H[Fixed-seed evaluation]
    H --> I[Latest and best checkpoints]
    I --> J[Evaluation or visible replay]
    I --> G
```

## Run the pipeline

From the Regent repository on Windows, run the following commands after `.\setup.ps1`. These examples train on the CPU. With a CUDA-enabled PyTorch installation, pass `--device cuda` to train a pixel policy on the GPU.

```powershell
.\.venv\Scripts\python.exe -m pip install -r OSROKBOT/requirements-rl.txt
.\regent.ps1 rl check
.\regent.ps1 rl train --run .regent-sessions/cartpole --steps 8192
.\regent.ps1 rl evaluate --run .regent-sessions/cartpole
.\regent.ps1 rl play --run .regent-sessions/cartpole --seed 2000033
.\regent.ps1 rl train --run .regent-sessions/cartpole --resume --steps 2048
```

For visual input, pass `--config OSROKBOT/config/rl-screen-cartpole.json` on each command and use a separate run directory. This backend runs an actual CartPole instance, renders RGB pixels and applies left or right inside that instance. PPO sees the last four grayscale frames. The scripted baseline can use the engine state to check that a correct controller earns the expected reward.

For Pong, install the optional Atari dependencies and run its preflight. Its adapter uses the engine's score, skips four emulator frames per action and stacks four 84×84 frames. A ball-tracking reference policy reads those frames. The step budget below is a smoke test.

```powershell
.\.venv\Scripts\python.exe -m pip install -r OSROKBOT/requirements-atari.txt
.\regent.ps1 rl check --config OSROKBOT/config/rl-pong.json
.\regent.ps1 rl train --config OSROKBOT/config/rl-pong.json --steps 128 --run .regent-sessions/pong
```

## Connect another game

For a registered native Gymnasium game, copy a native JSON config, set its environment ID and provide a reference policy. The current trainer supports discrete actions and Box observations compatible with SB3's MLP or CNN. The reference takes `(observation, info)` and returns an action index. Set the episode limit and a minimum return advantage the reference must have over random play.

For a screen game, copy the pixel config and set `backend` to a trusted Python factory in `module:callable` form. The worker imports it in a spawned process. The importable backend owns one local game instance and exposes the following contract.

| Backend member | Contract |
| --- | --- |
| `actions` | Iterable of supported action names. The configuration maps discrete policy indices to these names in order. |
| `reset(seed)` | Start or restart the owned game, seed it where supported and return an info dictionary. |
| `ready()` | Report whether the intended target is alive and can accept an action. A foreground-only controller must verify focus. |
| `press(name)` | Apply one bounded action to the intended game. Recheck the target at dispatch. Use target-scoped, atomic inputs so a stopped worker cannot leave a held key or detached input loop. |
| `capture()` | Return a fresh grayscale or RGB uint8 image after the action has taken effect. |
| `outcome(previous, current)` | Return a finite reward, a terminal flag, a truncation flag and an info dictionary. Detect score changes and end states from the engine or validated visual evidence. Raise a `ScreenFault` when the transition cannot be read reliably. |
| `close()` | Release owned game and capture resources. Arrange for subprocesses to end if the worker crashes. |

On Windows, setting `window_title` in the screen config uses Regent's existing named-client capture in place of `capture()`. It binds the window handle and geometry at reset and can recover blank captures through Windows Graphics Capture. The backend still supplies the target-specific controller, reward and episode boundaries. The repository's existing Rise of Kingdoms OCR provides resource observations. Its live mode has no training reset or gameplay reward.

## Training and recovery

- **Preflight.** Config validation checks the adapter, its reward source, screen action names, seed partition and schedule. Gymnasium checks the underlying environment contract. Random and scripted policies then play through the full wrapped environment. Training begins only when the reference clears its configured advantage. This catches common reward wiring mistakes. A reference passing this check still leaves room for reward exploits.
- **Episodes.** Training resets draw seeds below one million. Evaluation uses fixed seeds at or above one million. A time limit bounds every episode. Lost targets, crashed workers, unresponsive calls and frozen pixel observations invalidate a screen rollout.
- **Watchdog.** The screen worker handles capture, actions and reward detection through a timed connection. On a recoverable fault the trainer disposes of the worker and retries the current chunk up to twice from the last published checkpoint. The first chunk restarts from initialization. Collection and evaluation use the screen target sequentially.
- **Stop controls.** Windows screen runs register **Ctrl+Shift+Q** and check the shared stop signal before dispatch. Creating an empty `STOP` file in the run directory also stops work. Remove that marker before a subsequent resume. External controllers must keep individual actions interruptible. A stop cannot undo an action the game has already accepted.
- **Checkpoints.** A chunk consists of complete PPO rollouts. The trainer saves weights, optimizer state and per-seed evaluation returns before atomically replacing `state.json`. One trainer can write a run at a time. `latest` is the recovery point. `best` advances only when the deterministic policy beats the random baseline and the previous best mean. Use `--checkpoint latest` to inspect an early policy. A resume restores training at a new episode boundary.
- **Transfer.** To start a changed task, use a new run directory and `--init-from <path-to-policy.zip>`. The trainer checks observation and action spaces and starts a new optimizer and evaluation history. Keep the meanings of action indices and observations compatible when transferring weights.
- **Measurement.** `evaluation.json` records every selection-seed return. For an independent performance claim, use additional seeds that were never used to select the model. Results from a short run establish that the pipeline executes, and playing strength must be measured for each game.

The screen adapter example is in [cartpole.py](cartpole.py). Native environment checks and PPO follow their upstream interfaces. [Gymnasium environment checker](https://gymnasium.farama.org/api/utils/) · [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) · [ALE Pong](https://ale.farama.org/environments/pong/)
