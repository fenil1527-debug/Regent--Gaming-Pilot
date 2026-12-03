# Regent Gaming Pilot

Regent can perform tasks in a local OpenTTD game, read resources in Rise of Kingdoms, and train policies in its strategy simulator.

## Train a game agent

Regent also trains PPO policies through Gymnasium. The included configurations cover CartPole state vectors, rendered CartPole frames, and Atari Pong. The training guide covers setup, adding a screen backend, replay, recovery and checkpoint selection. [RL architecture and commands](OSROKBOT/rl/README.md)

## Watch Regent build a passenger stop in OpenTTD

After running `.\setup.ps1` on Windows x64, run `.\regent.ps1 openttd`. The first run downloads the official OpenTTD 15.3 and OpenGFX 8.0 archives and verifies their SHA-256 checksums. Each run opens a fresh single-player world. Use `--seed 31` to play a different map.

Regent uses OpenTTD's built-in AI interface to select an empty site beside a town road and build a bus stop. It checks the station ID, facility type and tile owner before reporting success in the terminal. The game saves the world at the next calendar month and centers the map on the stop the following month. The printed session folder contains `regent.log` and `save/regent-stop.sav`. Close the game window when you finish watching.

## Windows setup

Install Python 3.11 or newer (or uv), and Tesseract OCR with English language data. Put Tesseract on PATH or use its default Windows installation directory. From the repository root, run:

```powershell
.\setup.ps1
.\regent.ps1 advise --image city.png --need food=15K
.\regent.ps1 advise --window --need wood=2K
.\regent.ps1 advise --named-window --need wood=2K --diagnose
.\regent.ps1 advise --named-window --watch
.\regent.ps1 benchmark
.\regent.ps1 autoplay --episodes 10
.\regent.ps1 companion --episodes 5
```

Setup creates a local virtual environment, installs the advisor and simulator dependencies, runs the regression suite, and checks Tesseract. Rerunning setup reuses the environment. To select an interpreter on first setup, use `.\setup.ps1 -Python 'C:\path\to\python.exe'`.

To watch the advisor on the Windows game client, open the city and run the `--watch` command above. The companion shows the captured resource bar alongside its readings. It checks again three seconds after each result. The viewer opens with **Keep on top** selected. Clear it to put other apps in front while capture continues. Keep the game restored while using other apps. Close the companion to stop capture.

Autoplay starts a hidden worker for the local strategy simulator and returns control to your terminal. The hybrid policy chooses its actions and learns across episodes. The printed session folder contains the action log and final objective count. Create an empty file named `stop` there to end the session after its current episode.

The companion opens a live simulator map, march roster and decision history. By default Regent chooses its own economic goals in one continuous city. The heading shows the chosen goal. The history shows the reserves, alternatives and expected gains that led to the choice. Pause freezes the simulation and Step advances it. March numbers match the roster, gathering timers use simulator seconds, and commander slots are currently unassigned. Use `--scripted` to replay the original assigned scenarios.

### Teach Regent to choose what to do

```powershell
.\regent.ps1 companion --seed 3 --episodes 6
.\regent.ps1 self-play --seed 3 --goals 6
```

The standing aim values city development, trained troops and food and wood reserves. The first 15,000 units of each reserve have extra value. Regent practices 480 randomly selected legal orders on varied starting cities. It measures what each order changed compared with waiting from the same starting state for the same number of ticks. It learns how much a march brings home, what an upgrade costs and at which city levels recruitment works.

At play time Regent uses the current city and its learned effects to compare sequences of up to two orders. It derives a concrete goal from the predicted change, carries out the first order, waits for its outcome and chooses again. The companion adds each completed experience to `.regent-sessions/companion-economic-effects-v2.json` for future runs. This mode covers food, wood, city upgrades, recruitment and waiting.

The headless command runs the same selector and compares a frozen practice model against an untrained selector on 32 separate starts. Each pair gets the same city, number of choices and simulated time. The printed report includes the observed state, proposed goal, projected alternatives and actual outcome.

For each decision the companion also advances an independent copy of the same simulator state, including its random generator, by one tick using Wait. A verified effect requires a policy-selected command, simulator acceptance, and a difference in the action's relevant outcome compared with waiting. Examples include a new march order, additional recruits or a city upgrade. Objective completion is measured separately. Inspect the decision receipts in the session's `events.jsonl` under `.regent-sessions`.

See [the project guide](OSROKBOT/README.md) for screenshot framing, window capture, and benchmark options.

## Test whether the planner remembers a missed event

From the repository root, run the following command. It trains on one round, exits, and starts a fresh Python process to compare the saved planner with its memory enabled and disabled.

```powershell
.\regent.ps1 memory-proof
```

Both versions see the same budget, prices, daily income, deadline and advertised rewards. On the first round the agent starts with 100 gold, buys a 60-gold upgrade and misses the 70-gold event. Replaying the same round with the gold saved verifies that the purchase caused the miss. The planner records both outcomes and uses them to estimate event completion from the gold it expects to have at entry. Income arrives before entry on the deadline. Power from either purchase lasts through day three.

The default comparison uses 256 previously unseen budgets, including cases where buying both rewards is possible, saving cannot make the event affordable, and the upgrade is worth more power. The planner has a designed feature for affordability at the deadline. This experiment measures how recorded experience affects its decisions under these rules. The printed session directory contains the observed and alternative outcomes in `training.json`, the checkpoint in `planner.json`, and every paired decision and outcome in `comparison.json`. To repeat evaluation without training, supply the existing directory:

```powershell
.\regent.ps1 memory-proof compare --session .regent-sessions\YOUR_SESSION --seed 31
```

### Resume strategy training

Autoplay saves the hybrid planner after every completed round. It stores the action values, verified and contradicted rule evidence, failure counts, replay buffers, random-generator state and the next round number. An interrupted round runs again from the last checkpoint. The agent discards that round's unfinished log entries first. The episode count is the total target across restarts.

```powershell
.\regent.ps1 autoplay --session .regent-sessions\my-run --episodes 10
.\regent.ps1 autoplay --resume .regent-sessions\my-run --episodes 20
```

Use a new directory for the first command. Resume after the previous worker exits. If you created a file named `stop` to end that run, remove it before resuming. Older autoplay sessions that contain only a log have no saved planner to reload.

For the multi-policy benchmark, supply the same checkpoint directory on each run. It saves training progress separately for every policy and seed, then reruns held-out evaluation from the restored training state. The 80-seed hybrid-versus-RL benchmark also changes which rules the planner uses. Use the paired budget experiment above to measure the contribution of opportunity-cost memory on its own.

```powershell
.\regent.ps1 benchmark --checkpoint-dir .regent-sessions\benchmark
```

### Repository review notes

The previous review flagged the hard-coded email defaults at line 11 of the published email action. The owner identified the values as test data. The local email action now reads the sender and app password from `SMTP_FROM_EMAIL` and `SMTP_APP_PASSWORD`, and the recipient from `EMAIL`. Git ignores rotated `*.jsonl.old` event logs. The prior review also flagged player names and chat in a tracked game screenshot for review before redistribution.
