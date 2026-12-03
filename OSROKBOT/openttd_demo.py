"""Run Regent's passenger-stop task in a private, windowed OpenTTD game."""

import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile


SESSIONS = Path(__file__).resolve().parents[1] / ".regent-sessions"
GAME = "openttd-releases/15.3/openttd-15.3-windows-win64.zip"
GRAPHICS = "opengfx-releases/8.0/opengfx-8.0-all.zip"
DIGESTS = {
    GAME: "61c0a6a43d81008c7ff4330fb56351bbf66a980cdad041f1d0e08b51f2eeb34c",
    GRAPHICS: "43a0c1dabf39cb865394f3a6cc36d4da5c10ecfaaf55652043104806810903be",
}


def archive_for(package):
    cache = SESSIONS / "openttd-downloads"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / Path(package).name
    if path.is_file():
        data = path.read_bytes()
        if sha256(data).hexdigest() == DIGESTS[package]:
            return ZipFile(BytesIO(data))
    request = Request("https://cdn.openttd.org/" + package, headers={"User-Agent": "Regent-OpenTTD/1.0"})
    with urlopen(request, timeout=45) as response:
        data = response.read()
    if sha256(data).hexdigest() != DIGESTS[package]:
        raise ValueError(f"Download failed checksum verification: {path.name}")
    with TemporaryDirectory(dir=cache) as temp:
        staged = Path(temp) / path.name
        staged.write_bytes(data)
        staged.replace(path)
    return ZipFile(BytesIO(data))


def main(argv):
    parser = argparse.ArgumentParser(prog="regent.ps1 openttd", description=__doc__)
    parser.add_argument("--seed", type=int, default=17, help="map generation seed")
    args = parser.parse_args(argv)
    if os.name != "nt" or not 0 <= args.seed < 2**32:
        parser.error("Use the Windows x64 demo with an unsigned 32-bit map seed.")
    session = SESSIONS / ("openttd-" + uuid4().hex)
    with archive_for(GAME) as game:
        game.extractall(session)
    folder = session / Path(GAME).stem
    with archive_for(GRAPHICS) as graphics:
        graphics.extractall(folder / "baseset")
    shutil.copytree(Path(__file__).with_name("openttd_ai"), folder / "ai" / "Regent")
    scripts = folder / "scripts"
    scripts.mkdir(exist_ok=True)
    inspect = scripts / "regent_stop.scr"
    inspect.write_text("echo Waiting-for-Regent\n", encoding="utf-8")
    (scripts / "regent_photo.scr").write_text("screenshot normal regent-stop\n", encoding="utf-8")
    (scripts / "regent_save.scr").write_text(
        "script\nsave regent-stop\nschedule on-next-calendar-month scripts/regent_stop.scr\n", encoding="utf-8"
    )
    startup = scripts / "game_start.scr"
    startup.write_text(
        "script regent.log\ndeveloper 2\ndebug_level script=4\nstart_ai Regent\n"
        "schedule on-next-calendar-month scripts/regent_save.scr\n", encoding="utf-8"
    )
    (folder / "openttd.cfg").write_text(
        "[game_creation]\nmap_x = 7\nmap_y = 7\nstarting_year = 1950\n"
        "[difficulty]\nmax_no_competitors = 0\n"
        "[misc]\nfullscreen = false\n", encoding="utf-8"
    )
    print(f"OpenTTD session: {folder}", flush=True)
    game = subprocess.Popen(
        [str(folder / "openttd.exe"), "-X", "-x", "-c", "openttd.cfg", "-g", "-G", str(args.seed),
         "-r", "960x640", "-s", "null", "-m", "null"],
        cwd=folder,
    )
    log = folder / "regent.log"
    deadline = monotonic() + 120
    while game.poll() is None and monotonic() < deadline:
        output = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        match = re.search(r"REGENT_VERIFIED company=(\d+) station=(\d+) tile=(\d+) x=(\d+) y=(\d+) town=([^\r\n]+)", output)
        if match:
            tile = match.group(3)
            # The game processes console scripts at a calendar boundary. Publish a complete script.
            staged = inspect.with_suffix(".tmp")
            # Capture on a later tick so the renderer has actually moved the viewport.
            staged.write_text(f"scrollto instant {tile}\nschedule on-next-calendar-month scripts/regent_photo.scr\n",
                              encoding="utf-8")
            staged.replace(inspect)
            # Reloading this session's save must not start an additional AI company.
            startup.write_text(f"scrollto instant {tile}\n", encoding="utf-8")
            print(match.group(0), flush=True)
            print(f"Game log: {log}", flush=True)
            return
        if "REGENT_FAILED:" in output or "Your script made an error" in output:
            raise SystemExit(f"The AI reported a failure. Inspect {log}")
        sleep(0.4)
    raise SystemExit(f"Could not verify a new bus stop. Inspect the game and {log}")
