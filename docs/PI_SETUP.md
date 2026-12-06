# Raspberry Pi 4B bring-up guide (Role A)

From a Pi still in its box to `pytest -m device` passing, the LED switching on a voice command, and bench
CSVs in `results/`. Follow the steps in order. Each step ends with a **check**: don't go on until it passes.

This guide adds detail to `docs/TEAM_TASKS.md` sections A1 to A7. It doesn't replace them.

Conventions used below:
- `laptop$` is a command on your Pop!_OS laptop. `pi$` is a command on the Pi over SSH.
- The hostname is `ee-pi` and the user is `jk`. Use different names if you like, but then change them everywhere.

---

## 0. What you need on the desk

| Item | Notes |
|---|---|
| Raspberry Pi 4B | |
| **5 V 3 A USB-C supply** | A phone charger often under-volts the Pi, and then the latency numbers mean nothing. Use the official supply if possible. |
| microSD card, 32 GB or more, A1/A2 class | |
| microSD reader for the laptop | |
| Heatsink or fan | Without one the Pi slows itself down during long benchmarks. |
| USB microphone | Any USB mic works. We record at 16 kHz mono. |
| Ethernet cable (optional, recommended) | Lets you reach the Pi without Wi-Fi (step 2, option C). |
| Later (step 9): LED or LED strip, IRLZ44N MOSFET, 220 Ω and 10 kΩ resistors, breadboard, jumpers, strip power supply | |

You don't need a monitor, keyboard or mouse. The whole setup runs over SSH ("headless").

### Using the M5 makerspace (Marcus Hall basement)

- **Get these first:** resistors, the MOSFET, a breadboard and jumpers. Also use M5's bench power supply as
  the LED strip supply while prototyping. This unblocks §9 right away.
- **Microphone:** use a **USB mic** for the pipeline. `sounddevice` sees it immediately and nothing else needs
  setting up. An I2S MEMS mic breakout (e.g. INMP441 or SPH0645) wired to the GPIO header is a good PCB/prototype
  piece, but it needs a device-tree overlay before ALSA can see it. Treat it as a stretch goal once the USB mic
  pipeline works end to end. If you do use it, it must still show up in `arecord -l` and `sounddevice`, and the
  code needs no changes.
- **Soldering and perfboard:** once the breadboard version works, move the MOSFET circuit to a small perfboard
  or a Pi HAT protoboard. It's sturdier for the demo video and makes a nicer photo for the paper.
- **Multimeter:** check the common ground and the strip voltage before you connect it to the MOSFET.
- **USB-C power meter or INA226:** ask whether M5 has one. Then energy can be measured instead of reported
  as "not measured".

### Shopping list (only what the voice pipeline needs; you already have the Pi 4B)

**Must buy:**

| # | Item | What to look for | Approx. price |
|---|---|---|---|
| 1 | USB-C power supply, 5.1 V 3 A | Official Raspberry Pi 15 W supply. No phone chargers or thin cables (they cause under-voltage and unreliable latency) | ~$8–12 |
| 2 | microSD card, 32 GB, A1 or A2 | SanDisk Extreme/Ultra or Samsung EVO, 32–64 GB | ~$8–12 |
| 3 | USB microphone | A plug-and-play USB mini mic. Must be USB (the Pi has no mic input); mono and 16 kHz are fine | ~$6–15 |
| 4 | Heatsink case or fan | Aluminium "armor" case or a fan kit. Without it the Pi slows itself down and the timings are wrong | ~$8–15 |

Total is about $30–55. Pi 4 starter kits often bundle items 1, 2 and 4 for less.

**Only if you don't have one:** a microSD card reader (if the laptop has no SD slot); an Ethernet cable, plus a USB-C
to Ethernet adapter if the laptop has no port (only needed without a hotspot or home Wi-Fi).

**Free at M5, don't buy:** LED, 220 Ω resistor, female-to-male jumpers and a small breadboard. That's the minimum for
the demo. For the full strip setup: IRLZ44N MOSFET, 10 kΩ resistor, LED strip and its supply.

**Not needed:** speaker (no spoken replies), monitor, keyboard, micro-HDMI cable (you work over SSH), mic arrays like
ReSpeaker, INA226 or USB-C power meter (energy numbers only; ask M5 first).

### Cables and ports

```
   ┌──────────────────────────────────────────────┐
   │ [40-pin GPIO header ......................]  │  ┌──────┐
   │                                              │  │USB2 ■│ black (x2)  <- mic goes here
   │                                              │  ├──────┤
   │                                              │  │USB3 ■│ blue (x2)
   │                                              │  ├──────┤
   │                                              │  │ RJ45 │ Ethernet
   └─[USB-C]─[µHDMI0]─[µHDMI1]─[3.5mm]────────────┘  └──────┘
     power   display  (2nd)    audio OUT only           (microSD slot underneath, opposite end from USB)
```

| Cable | Required? | Notes |
|---|---|---|
| USB-C 5 V 3 A supply | Yes | Never power the Pi from a laptop USB port. Plug it in last. |
| Ethernet Cat5e/6 | Recommended | Pi to laptop (§2 option C) or to a router |
| USB mic in a black USB2 port | Yes | The blue USB3 ports can interfere with 2.4 GHz Wi-Fi |
| Female-to-male jumpers | Yes, for GPIO | From the header to the breadboard |
| Micro-HDMI to HDMI cable plus a USB keyboard | Optional | Only if SSH fails and you need to see the boot screen. Use µHDMI0, next to USB-C |
| USB to TTL serial cable (3.3 V) | Optional rescue | Pin 8 (TX) to the cable's RX, pin 10 (RX) to its TX, pin 6 to GND. Add `enable_uart=1` to `config.txt` |
| 3.5 mm speaker | Optional | Playback on the Pi. The jack is output only, no mic input |

Connect in this order: SD card, Ethernet, mic, then power. Always unplug power before touching GPIO wires. GPIO is 3.3 V,
so never connect the 5 V pins (2 and 4) to a GPIO pin, and never power the LED strip from the Pi.

---

## 1. Flash the SD card (laptop)

1. Install Raspberry Pi Imager:
   ```bash
   laptop$ flatpak install -y flathub org.raspberrypi.rpi-imager
   laptop$ flatpak run org.raspberrypi.rpi-imager
   ```
2. Choose **Device:** Raspberry Pi 4. **OS:** *Raspberry Pi OS (other) → Raspberry Pi OS Lite (64-bit)*.
   Use **Lite** (no desktop). The desktop uses about 300 MB of RAM and runs in the background, which
   adds noise to the memory and latency measurements. `configs/device.yaml` expects 64-bit.
3. **Storage:** pick the SD card. Check the size so you don't overwrite the wrong disk.
4. When it asks about **OS customisation**, choose *Edit settings*:
   - General: hostname `ee-pi`, username `jk` plus a password, Wi-Fi (see step 2 for which network),
     **Wireless LAN country: US**, locale/timezone `America/New_York`.
   - Services: **Enable SSH → Allow public-key authentication only**, and paste your laptop key:
     ```bash
     laptop$ cat ~/.ssh/id_ed25519.pub
     ```
5. Write, wait for verification, then eject the card and put it in the Pi.

**Check:** Imager says "Write successful".

---

## 2. Get the Pi onto a network you can reach

**UMass eduroam won't work for this.** eduroam is WPA2-Enterprise (username and password login), which Imager
can't configure, and the campus network usually blocks device-to-device traffic anyway. Pick one of these:

| Option | When to use it | How |
|---|---|---|
| **A. Phone hotspot** | Easiest, works anywhere | Enter the hotspot SSID and password in Imager. Connect your laptop to the same hotspot. |
| **B. Home Wi-Fi** | When you work from home | Enter your home SSID and password in Imager. |
| **C. Ethernet cable to the laptop** | Works on campus with no Wi-Fi at all. Also the most stable for long benchmarks | See below |

Option C. The laptop shares its connection over the cable and acts as DHCP server for the Pi:
```bash
laptop$ nmcli device                             # find the wired interface name, e.g. enp3s0
laptop$ nmcli connection add type ethernet ifname enp3s0 con-name pi-link ipv4.method shared
laptop$ nmcli connection up pi-link
# Plug in the Pi and power it on. The Pi gets an address in 10.42.0.0/24:
laptop$ cat /var/lib/NetworkManager/dnsmasq-*.leases    # or: ip neigh show dev enp3s0
```
The Pi can then reach the internet through your laptop's Wi-Fi, so `apt` and `pip` work.

---

## 3. First boot and SSH

Power the Pi on and wait about 90 seconds. The first boot takes longer because it resizes the filesystem.

```bash
laptop$ ping -c 3 ee-pi.local          # mDNS; if it fails, use the IP from step 2
laptop$ ssh jk@ee-pi.local
```

Add a shortcut so you can just type `ssh pi`:
```bash
laptop$ cat >> ~/.ssh/config <<'EOF'

Host pi
    HostName ee-pi.local
    User jk
    ServerAliveInterval 30
EOF
```

To edit the code on the Pi from your laptop, use VS Code with the **Remote - SSH** extension and connect to `pi`.

**Check:** `ssh pi 'uname -m; cat /etc/os-release | head -2; python3 --version'` prints `aarch64`
and the Python version. **Write down the Python version.** It matters in step 5.

---

## 4. Base system setup (on the Pi)

```bash
pi$ sudo apt update && sudo apt full-upgrade -y
pi$ sudo apt install -y git unzip tmux htop python3-venv python3-pip python3-dev \
      libportaudio2 alsa-utils mosquitto mosquitto-clients \
      python3-lgpio python3-gpiozero i2c-tools
pi$ sudo systemctl enable --now mosquitto
pi$ sudo reboot
```

Why the extra packages compared with TEAM_TASKS:
- `python3-lgpio` / `python3-gpiozero` from apt: `pip install lgpio` builds from source and often fails.
  The apt versions come precompiled, and the venv in step 5 can see them.
- `alsa-utils`: gives you `arecord` and `aplay` for testing the mic without Python.
- `tmux`: long benchmarks and noise recordings keep running if your SSH connection drops.

Optional, only if you wire the INA226 energy sensor: `sudo raspi-config` → Interface Options → I2C → Enable.

**Check:** `systemctl is-active mosquitto` prints `active`.

### Hardware smoke tests (no AI, no repo code). Do these before §5.

- **T1. Power and boot:** the red LED stays on, the green LED flickers for 30–60 s.
  Red blinking or off means a power problem. Green blinking in a steady repeating pattern means an SD card problem (re-flash).
- **T2. Network:** `ping ee-pi.local` then `ssh pi`.
- **T3. Health:** `vcgencmd get_throttled` must be `0x0`. Also run `vcgencmd measure_temp`, `free -h`, `df -h /`,
  and `lsusb` (the mic should be listed).
- **T4. Mic:** `arecord -l`, then `arecord -D plughw:1,0 -f S16_LE -r 16000 -c 1 -d 5 t.wav`, then on the laptop
  `scp pi:t.wav . && aplay t.wav`.
- **T5. GPIO without Python:** wire pin 12 → 220 Ω → LED (long leg); LED short leg → pin 6 (GND), with the power off.
  Then `pinctrl set 18 op dh` (on) and `pinctrl set 18 op dl` (off). On older OS versions: `raspi-gpio set 18 op dh`.
- **T6. GPIO from Python:**
  `python3 -c "from gpiozero import PWMLED; import time; l=PWMLED(18); l.value=0.2; time.sleep(1); l.value=1; time.sleep(1); l.off()"`
- **T7. MQTT loopback:** `mosquitto_sub -t 'home/#' -v &` then `mosquitto_pub -t home/test -m hello`.
- **T8. Load test:** `sudo apt install -y stress-ng`, then
  `stress-ng --cpu 4 --timeout 120 & watch -n 2 'vcgencmd measure_temp; vcgencmd get_throttled'`.
  It must stay below about 80 °C with `0x0` throughout.

If T1 to T8 all pass, the Pi, mic, GPIO and messaging all work, and any later failure is in the software or the AI pipeline.

---

## 5. Code and Python environment (on the Pi)

```bash
pi$ git clone https://github.com/Naesh-chevy/offline-early-exit-voice-assistant.git
pi$ cd offline-early-exit-voice-assistant
pi$ python3 -m venv --system-site-packages .venv   # --system-site-packages so the apt lgpio is visible
pi$ source .venv/bin/activate
pi$ pip install --upgrade pip
pi$ pip install -r requirements-device.txt pytest
```

**Check: the TFLite runtime imports:**
```bash
pi$ python -c "from ai_edge_litert.interpreter import Interpreter; print('litert ok')"
```
If `ai-edge-litert` doesn't install, there is probably no wheel for the Pi's Python version. Tell Panashe, then
make a Python 3.11 venv with `uv` and repeat step 5 inside it:
```bash
pi$ curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
pi$ uv venv --python 3.11 --system-site-packages .venv311 && source .venv311/bin/activate
pi$ uv pip install -r requirements-device.txt pytest
```

### torch is not needed on the Pi

The runtime (pipeline, segmented encoder, policy, `bench.py`, `bench_exits.py`) imports no torch and no
tensorflow; the decision constants live in `src/encoder/decisions.py`, and `tests/test_runtime_no_torch.py`
checks this. Don't install torch on the Pi: it would add about 250 MB to the measured memory.
`tests/test_export.py` and parts of `tests/test_measure.py` need torch, so they only run on the laptop.
If you still see `No module named 'torch'`, copy the traceback into `results/pi_problems.md`.

---

## 6. Models and data (on the Pi)

All of these are git-ignored. Download them on the Pi directly; it's faster than copying them from the laptop.

```bash
pi$ cd ~/offline-early-exit-voice-assistant
pi$ R=https://github.com/Naesh-chevy/offline-early-exit-voice-assistant/releases/download

# wake word, naive fp32, segmented encoders for lambda 1/2/5/10  (~176 MB)
pi$ wget $R/v0.1-models/pi_models.zip && unzip pi_models.zip -d export && rm pi_models.zip

# labels the pipeline needs
pi$ mkdir -p data/prepared && wget -P data/prepared $R/v0.1-models/fsc_labels.json

# 200-clip FSC test subset for bench_exits.py
pi$ wget $R/v0.1-models/fsc_test_200.zip && mkdir -p data/own \
      && unzip fsc_test_200.zip -d data/own && rm fsc_test_200.zip

# QUADS prior method (8 bit is the one to benchmark; 4 bit is optional)
pi$ wget -P export $R/v0.2-quads/quads_8bit_fp32.tflite

# the device tests expect the main (lambda 10) segments directly in export/
pi$ cp export/lam10/seg*_int8.tflite export/
```

**Check:**
```bash
pi$ ls export export/lam10 data/prepared
pi$ head -3 data/own/fsc_test_200/manifest.csv
```
You should see `wakeword_int8.tflite`, `naive_fp32.tflite`, `seg1/2/3_int8.tflite` and `quads_8bit_fp32.tflite`.
Check that the manifest has the columns `path, action, object, location, text`. If the zip unpacked into an
extra nested folder, move the files up so the paths in the manifest are correct.

---

## 7. Microphone

Plug in the USB mic, then:
```bash
pi$ arecord -l                                  # note the card number of the USB mic, e.g. card 1
pi$ arecord -D plughw:1,0 -f S16_LE -r 16000 -c 1 -d 5 /tmp/test.wav     # talk for 5 s
laptop$ scp pi:/tmp/test.wav /tmp/ && aplay /tmp/test.wav                 # listen on the laptop
```
If it is too quiet, run `alsamixer -c 1`, press F4 (capture) and raise the level.

Then find the index the Python code sees:
```bash
pi$ python -c "import sounddevice as s; print(s.query_devices())"
```
If the USB mic isn't the default (`>` marker), set `mic.device_index` in `configs/device.yaml` to its number.

If `test_mic_records_one_second` fails with `PortAudioError ... Invalid sample rate`, the mic only does 48 kHz
(check `cat /proc/asound/<card>/stream0`). PortAudio does not resample, so make the ALSA default device a `plug`
that does (use the card *name* from `arecord -l`, here `Audio`, so it survives renumbering):
```bash
pi$ cat > ~/.asoundrc <<'EOF'
pcm.!default { type asym; capture.pcm "usbmic"; playback.pcm "usbspk" }
pcm.usbmic { type plug; slave.pcm "hw:CARD=Audio,DEV=0" }
pcm.usbspk { type plug; slave.pcm "hw:CARD=Audio,DEV=0" }
ctl.!default { type hw; card Audio }
EOF
```
Leave `mic.device_index: null`; sounddevice then picks `default`.

**Check:** `python -m pytest tests/test_mic.py -v` passes (plain `-m device` can't collect on the Pi, see `results/pi_problems.md`).

---

## 8. Measurement hygiene (do this every session before benchmarking)

```bash
pi$ echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
pi$ vcgencmd measure_temp          # below about 60 °C before a run
pi$ vcgencmd get_throttled         # must be throttled=0x0
```
`get_throttled` values: `0x50005` or anything with bit 0 set means under-voltage (power supply problem).
Bit 2 set means it is throttling from heat. Fix these before measuring; numbers taken that way can't be used.

The governor setting resets on reboot. If you want it permanent, add it to the systemd services (A5.2).
Run long jobs inside `tmux new -s bench` so they survive SSH drops.

**Check:** `pytest -m device -v` passes all 4 tests, OR you know exactly which one
fails and why. Write that down for the report. Don't change a test just to make it pass.

---

## 9. Wiring

**Turn the Pi off and unplug it before you wire anything.** GPIO pins are 3.3 V and have no protection.

### 9a. Test with a single LED first (no MOSFET, no strip)

```
 Pi physical pin 12 (GPIO 18) ──[220 Ω]──►|── Pi physical pin 6 (GND)
                                        LED  (long leg toward the resistor)
```
```bash
pi$ python -c "from gpiozero import PWMLED; import time; l=PWMLED(18); l.on(); time.sleep(2); l.off()"
pi$ python -m pytest -m device -v -k light
```
This proves the GPIO, gpiozero and lgpio setup works before any strip power is involved.

### 9a+. The demo board: three room LEDs and two status LEDs

Each LED goes GPIO → 220 Ω → LED long leg, LED short leg → any GND pin (6, 9, 14, 20, 25, 30, 34, 39).
**The pins are set only in `configs/device.yaml` → `actuators.gpio` (`room_led_pins`, `status_led_pins`, `led_pin`).**
The table below is the current setting. If you rewire, edit that file, restart the listener, and check with
`.venv/bin/python -m src.actuators.gpio --pins` (the demo scripts print the same table at start).

| LED | Meaning | GPIO (BCM) | Physical pin |
|---|---|---|---|
| room 1 | kitchen light on/off | 17 | 11 |
| room 2 | bedroom light on/off | 27 | 13 |
| room 3 | living room light on/off (also `led_pin`) | 18 | 12 |
| green | blinks 3× when the wake word "marvin" is heard | 22 | 15 |
| red | blinks 3× when a command is rejected (policy unsure, not a device we have, or refused by the listener) | 23 | 16 |

```bash
pi$ scripts/led_test.sh --check     # each room LED on/off, then green and red blink; then drop --check for the live demo
```
The LED listener (`python -m src.actuators.gpio`) owns all five pins. The pipeline asks it to blink with a message on
`home/indicator` (`{"event": "wake"}` or `{"event": "reject", "why": "..."}`), so stop the listener before running
`scripts/marvin_practice.sh --led` (that script drives the green LED itself).

### 9b. The real circuit: LED strip through the MOSFET (from TEAM_TASKS A2)

```
                         strip supply +12V/+5V ─────────── LED strip (+)
                                                            LED strip (−)
                                                                 │
                                                             Drain (D)
 GPIO 18 (pin 12) ──[220 Ω]──┬──────────────────────── Gate (G)  IRLZ44N
                             │                               Source (S)
                          [10 kΩ]                                │
                             │                                   │
 Pi GND (pin 6) ─────────────┴───────────────────────────────────┴──── strip supply GND
```
- The grounds must be shared: Pi GND, MOSFET source and the strip supply's minus all connect together.
- **Never** power the strip from the Pi's 5 V pin.
- IRLZ44N pins, looking at the printed side with the legs down: G, D, S (left to right).
- GPIO 24 (pin 18) is the inference marker and is only needed for the energy logger.
  INA226: SDA to pin 3, SCL to pin 5, VCC to pin 1 (3.3 V), GND to pin 9; check it with `i2cdetect -y 1` (expect `40`).

Take a photo and draw a clean diagram (draw.io or Fritzing). Both go in the paper.

---

## 10. MQTT listener and live pipeline

Once the A5.1 listener entry point exists:
```bash
pi$ python -m src.actuators.gpio &                           # listener
pi$ mosquitto_pub -t home/kitchen_lights/set -m '{"action":"on","value":null}'
pi$ mosquitto_pub -t home/kitchen_lights/set -m '{"action":"off","value":null}'
```
Live demo (A7):
```bash
pi$ python -m src.runtime.pipeline --seg_dir export/lam10
# say: "marvin ... turn on the kitchen lights"
```

---

## 11. Getting data from the Pi to the laptop

| Need | Command |
|---|---|
| Copy results back | `laptop$ rsync -av pi:offline-early-exit-voice-assistant/results/ ./results/` |
| Browse the Pi's files like a local folder | `laptop$ mkdir -p ~/pi && sshfs pi:offline-early-exit-voice-assistant ~/pi` (`sudo apt install sshfs`) |
| Listen to the Pi mic live on the laptop | `laptop$ ssh pi 'arecord -D plughw:1,0 -f S16_LE -r 16000 -c 1' \| aplay -f S16_LE -r 16000 -c 1` |
| Watch MQTT commands from the laptop | Allow LAN clients on the Pi (below), then `laptop$ mosquitto_sub -h ee-pi.local -t 'home/#' -v` |
| 1 to 2 h room noise for Role C (A5.4) | `pi$ tmux new -s noise` → `arecord -D plughw:1,0 -f S16_LE -r 16000 -c 1 -d 7200 ~/room_noise.wav` (~230 MB) |

Mosquitto 2.x only accepts connections from the Pi itself by default. To let the laptop connect (only do this
on a hotspot, home network or the direct cable, never on a public network):
```bash
pi$ printf 'listener 1883\nallow_anonymous true\n' | sudo tee /etc/mosquitto/conf.d/lan.conf
pi$ sudo systemctl restart mosquitto
```

---

## 12. Git workflow (team rules, from TEAM_TASKS)

- Write code on the laptop, push a branch, open a PR, then `git pull` on the Pi. Don't develop on `main`.
- One topic per branch: `pi-setup`, `gpio-listener`, `systemd-services`, `bench-exits`.
- Set a GitHub noreply email in this repo if you don't want your university email in commits:
  `git config user.email <id>+<user>@users.noreply.github.com` (GitHub → Settings → Emails shows it).
- No AI co-author lines in commit messages (team agreement). Disclose AI use in your own write-up instead.
- Run `python -m pytest -m "not device and not gpu"` on the laptop before every PR.
- Commit the CSVs in `results/<stamp>_<name>/`. Never type a number into a result by hand.

---

## 13. Your Role A checklist

Presentation is **Dec 9**. Working target: everything below done by **Dec 5**, which leaves Dec 6 to 8 to put
the slides together and do re-runs.

- [x] §1–4 Pi flashed, on a network, SSH works, mosquitto running (2026-12-02)
- [x] §5 venv + `ai-edge-litert` imports (2.4.1 has a cp313 aarch64 wheel, no 3.11 fallback needed)
- [x] First `python -m src.runtime.pipeline --seg_dir export/lam10` run: runs, no torch error; problems in `results/pi_problems.md`
- [x] §6 models, labels, 200-clip subset, QUADS model in place
- [x] §7 mic records (48 kHz-only mics need the `~/.asoundrc` fix in §7)
- [x] §9a single LED toggles
- [ ] §9a+ three room LEDs + green/red status LEDs wired, `scripts/led_test.sh --check` passes
- [x] A4 device tests: mic and light toggle pass; the two in `test_export.py`/`test_measure.py` can't be collected without torch (see `results/pi_problems.md`)
- [ ] A5.1 PR: `__main__` for `src/actuators/gpio.py`
- [ ] A5.4 room noise wav → Role C
- [x] A6 + A5.3 in one go: `bash src/measure/run_suite.sh pi4 configs/device.yaml` (3 sessions of every model,
      then bench_exits for λ=10 and λ=5). Then `python -m src.measure.summarize_pi4` writes the measured tables
      `results/pi4_summary.csv` and `results/pi4_exits_summary.csv` (laptop numbers next to them for comparison)
- [ ] §9b strip + MOSFET wired, photo + diagram
- [ ] A5.2 PR: systemd services in `docs/systemd/`
- [ ] A7 demo video
- [ ] A8 device results table + problems list for the paper

---

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `ssh: Could not resolve hostname ee-pi.local` | mDNS is blocked on that network. Use the IP from your router or hotspot list, or from `nmcli`/leases (option C). |
| `Permission denied (publickey)` | The key wasn't set in Imager. Re-flash, or put the card in the laptop and add the key to `/home/jk/.ssh/authorized_keys` on its root partition. |
| `throttled=0x50005` | Under-voltage. Use a proper 5 V 3 A supply and a short, thick cable. |
| `externally-managed-environment` from pip | You're outside the venv. `source .venv/bin/activate`. |
| `No module named 'torch'` | See §5 Known issue. |
| `PortAudioError` / `Invalid number of channels` | Wrong `mic.device_index`, or the mic is stereo-only: check `arecord -l`. |
| gpiozero `BadPinFactory` | lgpio isn't visible: the venv needs `--system-site-packages`, or install `python3-lgpio`. |
| LED strip doesn't light but the single LED did | Missing common ground, MOSFET pinout reversed, or strip supply off. |
| Latency differs a lot between runs | Governor not `performance`, Pi too hot, or something running in the background (`htop`). |
