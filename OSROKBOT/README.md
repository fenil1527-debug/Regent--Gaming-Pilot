
# OSROKBOT - Open Source Rise of Kingdoms Bot

## Check a Rise of Kingdoms resource budget

From `OSROKBOT`, install Tesseract on the machine and the Python dependencies below. Regent recognizes the compact Stone Age HUD by the corn, log, and gem icons. It locates the three adjacent numbers and reports food, wood, and gems. Stone and gold are marked as hidden on this layout. For another HUD, calibrate the four resource rectangles in `config/roi_maps.yaml` and pass `--layout configured`.

```powershell
python -m pip install -r requirements-advisor.txt
python main.py advise --image city.png --need food=15K --need wood=1.5K
python main.py advise --window --need wood=2K --diagnose
python main.py advise --named-window --need wood=2K
```

Use a screenshot of the entire game client area with the resource bar visible. For window capture on Windows, bring the game window named in `config/runtime_mode.yaml` to the foreground within ten seconds and keep the counters unobstructed. Regent takes three samples and uses a balance when two verified readings agree. The command prints the displayed balances and any shortages, then exits. Omit `--need` to read the counters alone. Balances abbreviated in the HUD have the same precision as the displayed text.

With `--named-window`, the game can stay behind another app. Keep the game restored with the city resource bar visible inside its window. Add `--diagnose` to see the text, confidence, and verification status for each counter in each frame.

Add `--watch` to open the desktop companion and compare each reading with its captured resource bar. When Windows supplies blank pixels for the restored window, the x64 Windows setup also supports capture through the compositor.

## Regent Phase 1 simulator

Run these commands from the `OSROKBOT` directory with Python 3.11 or newer.

```powershell
python -m pip install -r requirements-headless.txt
python -m unittest discover -s tests
python main.py benchmark --report phase1-results.json
```

The benchmark trains and evaluates the random, static heuristic, ablated RL, and hybrid policies on the bundled synthetic scenarios. It reports held-out completion, repeated mistakes, invalid actions, tail progress, resource use, and runtime. It also measures 1,000 complete episodes against the simulator's time and memory budget. Add `--require-pass` to have the command exit with an error when either acceptance check fails.

Use `--replicate` to run the same comparison on 80 separate seeds. Pass a starting seed, such as `--replicate 2000`, to choose a fresh cohort. Training and held-out evaluation use different generator seeds and scenario definitions. The paired confidence intervals use the training seed as the independent unit.

```powershell
python main.py benchmark --replicate 2000 --require-pass --report phase1-confirmation.json
```

For a Phase 1 smoke test of OCR, install the screenshot dependencies from `requirements.txt`, install Tesseract or EasyOCR, then run `python main.py path/to/screenshot.png`. The screenshot command uses the test ROI from `config/roi_maps.yaml` and prints a confidence-gated observation.

OSROKBOT is a highly customizable, open-source bot for Rise of Kingdoms. Utilizing state machines and image detection, it provides a powerful platform for automation within the game. It is designed to be scalable, working with any 16:9 ratio screen.

This bot is not intended for mainstream users as it requires setup and likely some thinkering with the project. More than anything, this project should be a fun example for developers to play with.

## Actions

- **Scout Exploration:** Scouts explore fog and structures when available.
- **Farm Barbarians:** Farms barbarians at the pre-set level with lohar (you can change the commander) or all commanders in the field.
![Farming Barbarians](Media/Readme/farmbarbs.gif)

- **Farm Resources:** Farms resources at the automaticly chosen gatherers. For this, it is recommended that you use 720p res for now.
![Farming Resources](Media/Readme/farmrss.gif)
- **Catcha Recogniztion:** Will pause when captcha is detected and email you. You can then manually solve the captcha and the bot will continue.
- **Lyceum:** Will automatically do the lyceum event.
![Lyceum](Media/Readme/lyceum.gif)
- **Lyceum Midterm:** Will automatically do the lyceum midterm and finals event.
<img src="Media/Readme/lyceumwin1.png" width="800">
<img src="Media/Readme/lyceumwin2.png" width="800">



## Features

- **Highly Customizable:** Developers can implement new actions or create new state machines using the actions and images already provided.
- **Image Detection:** Uses sophisticated image detection techniques (it's literally just match template for now lol) to identify and respond to in-game events.
- **Screen Positioning:** Works seamlessly with various screen positions and resolutions.
- **Predefined Actions:** Comes with a set of predefined actions (find and click image, manual click position, press key, send email, chatgpt, extract text from image, etc), making it easy to extend or build new functionalities.
- **Predefined State Machines:** Machine use actions in states, states points to new state depending on success result of the action. (For now it's, lyceum, lyceum midterm, farm rss, farm barbs and detect captcha).

## Getting Started

### [Quick tutorial for starting programmers](https://youtu.be/xBQC3M0O-B8)

### Prerequisites

- **Tesseract:** OSROKBOT requires [Tesseract binaries.](https://github.com/UB-Mannheim/tesseract/wiki) You must install them on your system.
- **Env:** Install Python
- **Python Libraries:** Install the required Python libraries by running (after running there may be errors related to other non installed libs, just install them for now):

  ```bash
  pip install -r requirements.txt
  ```

### Configuration

Create a `.env` file in the project root directory with the following content:

```env
OPENAI_KEY=your_openai_key
TESSERACT_PATH=your_tesseract_path
EMAIL=your_email
ANTIALIAS_METHOD=LANCZOS
```

Replace the placeholders with your actual values.

### Usage

You can create new state machines or actions using the existing framework. Feel free to screenshot your images for new state machines or different actions.
Remember to run the script as administrator.

## Development

Developers can extend OSROKBOT by implementing new actions or creating new state machines. The project provides a robust set of tools for working with images and actions.

## Support

If you need help or have any questions, please open an issue on the GitHub repository.

## License

OSROKBOT is open-source and available under the [MIT License](LICENSE).

## Acknowledgments

Special thanks to the community and contributors (me) who have helped make OSROKBOT a reality.
