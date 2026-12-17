# quantum ghostly edm generator with visualizer type beat

A standing-wave plate, and the tone that comes off it. Drive that shares a mode's phase locks in and rings. The rest is the ghost, and cancel eats it.

Each note is taken from a pair of prime mode orders already on the plate, folded into one octave of the pitch dial, then rung again an octave higher on the same clock. The pulse is a power of two of one shared bar, taken from the larger prime. Nothing is dropped onto an outside scale. The two orders of a pair are one coin: agreement swells the note, opposition ducks it, and the carrier glides onto that walker's phase.

## Run

```
pip install -r requirements.txt
python harmonics.py
```

`python app.py` is the same plate with the sound left off.

Needs a display. Sound needs libasound. The tone opens the NVIDIA HDMI output that has a monitor plugged in, as 16-bit stereo at 48 kHz. If that device is missing or already open, the picture still runs and the strip says audio off.

## Play

Drag a dial. The wheel nudges the dial under the pointer. On pitch, the wheel moves one semitone. Click the plate to strike it. Space pauses the picture and holds the tone on the frozen spectrum. M mutes. N snaps one mode and folds the discarded figure into the ghost. S saves a shot. R reseeds. Esc quits.

The demo button, or D, walks every dial slowly, each on its own period from about 46 seconds to about 210. Every 36 seconds two dials trade speeds, through every pair, so the instrument keeps generating.

## Check

```
python harmonics.py --selftest
python app.py --selftest
```
