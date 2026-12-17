# Waist Pull Editor

A desktop tool (Python / PyQt5 / OpenCV) for **narrowing the waist of a figure in an image** and for
**batch-producing a dataset of the same image at several waist-to-hip ratios**.

You describe the body once (draw the two sides of the waist, mark where the pull starts and ends, mark the
hips), tell the program the waist-to-hip ratio (WHR) you want, and it finds how hard to pull to reach it.
**Auto Dataset** then repeats that for several target ratios and writes each result as an image plus a caption
`.txt` file, ready for training.

The program has two pull methods:

| Method | Idea | When to use it |
|---|---|---|
| **Curve pull (two curves)** — default | You draw a curve along each side of the waist; the two curves are pulled toward each other along "pull lines" you define. | Almost always. It works when the body is tilted or leaning, and it gives a more natural stretch of clothing. It does not depend on the background. |
| **Box squeeze (original)** | A box is placed around the torso and everything inside is squeezed inward from both sides toward a centre line (the *circle-X*). | Straight-on, upright figures on a plain grey background. |

---

## Requirements

- Python 3 (3.8 or newer recommended)
- `PyQt5`, `opencv-python`, `numpy`

```bash
pip install PyQt5 opencv-python numpy
python waist-pull28.py
```

The window opens maximised. Use **Load image...** (PNG, JPG, JPEG, WEBP, BMP) to begin.

---

## Quick start (curve pull)

1. **Load image...**
2. **1. Draw curves** — click points along one side of the waist, from the underarms down to the hips
   (this is curve A, the blue one). Press **Enter** or double-click to finish. Then click points along the
   *other* side (curve B, the orange one), also top to bottom.
   - While you draw B, a white dashed guide shows which dot of A each new dot will be paired with.
   - Dots are paired one-to-one in the order you drew them. Extra dots stay unpaired, which is fine.
3. Check the **T** and **H** dots (see below). Drag them where you want them.
4. Check the red dashed **narrowest** line. If the program found the wrong place, use **3. Pick narrowest
   line** and click the correct pull line.
5. Set the **target waist/hip** slider (bottom of the right-hand panel).
   The dotted white line on the image already shows where each side of the body will end up.
6. Press **Auto fit WHR**. The program finds the pull strength that hits the target and renders the result.
7. **Save result...** or **Auto Dataset...**

---

## What you see on the image

| Marker | Meaning |
|---|---|
| Blue dots and curve | Curve A. Dots are numbered in the order you drew them. |
| Orange dots and curve | Curve B. |
| White dashed lines between the curves | **Pull lines**: each dot of A is pulled along its line toward its partner on B, and vice versa. |
| Pink dashed pull line | The pull line used as the reference for the falloff (the one closest to the narrowest line). |
| Red dashed line, labelled *narrowest* | The narrowest point of the waist. This is the line whose length is measured as the waist. |
| Red circle (**circle-X**) | Where the two sides meet when pulled. It sits on the narrowest line. Drag it along that line to bias the pull toward one side. |
| Black dots marked **T** | The top limit: no pull above this level (underbust, bust, underarms, wherever you put it). |
| Black dots marked **H** | The hip dots. The **hip size is the distance between the two H dots**. Each curve also stops being pulled at its H dot. |
| Dotted white curves | The **target curve**: the projected outline of the body between the T and H dots after the pull. |
| Dotted white diagonals | Underarm-to-opposite-hip diagonals; their crossing is a useful visual centre for leaning poses. |
| Green dashed line | After an Update or Auto fit: where the ends of the narrowest line ended up. |
| Green circles | Protected zones (see below). |
| Yellow and brown dots | Pancake zone (see below). |

---

## Curve pull in detail

### Drawing and editing the curves

- **1. Draw curves** starts a new set of curves (it clears the old ones).
  Left-click adds a dot, **right-click** removes the last dot, **Enter** or **double-click** finishes the
  current curve, **Esc** also ends the step.
- **Drag** any dot to move it. Everything updates live.
- **Double-click on a curve** (or on a pull line) to **insert** a new dot there.
- **Double-right-click on a dot** to **remove** it and its pull line. If no dot is close, it removes the
  nearest pull line instead.
- **Clear curves** removes everything.
- Loading a new image also clears the curves.

### Pairing

- By default dots are paired in the order drawn.
- **Auto-pair dots in order** re-pairs the two curves automatically: one-to-one, matched by how far down each
  curve a dot sits, with a bias that keeps the lines roughly parallel to the narrowest line near the waist.
  If curve B was drawn in the opposite direction to A, it is flipped.
- **2. Pair dots** lets you pair by hand: click a dot on one curve, then the dot facing it on the other.
  Right-click a dot to remove its line. **Enter** finishes.
- A dot may be paired with more than one dot on the other curve (several lines fanning out from one dot).
  The program opens such fans up slightly along the curve so the pull stays smooth.

### The narrowest line

The program measures the shortest distance between the two smooth curves and marks it with the red dashed
line. This is the waist that is measured and fitted to the target ratio.

- **3. Pick narrowest line** — click a pull line to override the automatic choice.
- **Find narrowest line** — drop your manual pick and re-run the automatic search.
- Adding a new pairing does not discard a line you picked.

### T and H dots

- **T dots** (top): the pull starts at this level. Nothing above the T line moves. By default they sit on the
  first dot of each curve. Place them lower to keep, for example, the bust or shoulders untouched.
- **H dots** (hip): by default on the last dot of each curve. The distance between them is the **hip size**
  used in the waist/hip ratio, and the pull fades to zero at each curve's H dot.
- When you drag a T or H dot close to a numbered dot it snaps onto it. A T dot and an H dot can't share a dot.
- Between T and H, the pull is strongest at the narrowest line and falls off toward both ends following the
  **Vertical falloff profile**.

### Target curve (dotted white line)

Between the T and H dots on each side, the dotted white line shows where the outline of the body will be
after the pull. In curve pull it is fitted to the **target waist/hip** slider and follows it live while you
drag the slider, so you can see the result before rendering. It also reflects every other setting that
affects the pull (falloff, circle-X position, protected zones, override curves...).

Tick/untick **Show measurement guides** to hide or show these overlays.

### Reach beyond curves and Edge hold

Hand-placed dots are rarely exactly on the silhouette, so the warp also moves the area just **outside** the
curves.

- **Reach beyond curves** (default 25 %): how far outside each curve the warp extends, as a fraction of the
  pull line's length.
- **Edge hold outside curves** (default 12 %): a band just outside the curves that moves rigidly together with
  them, so a silhouette lying slightly outside your dots is pulled as far as the dots are.

On a plain background the extra movement is invisible. If something else sits close to the waist (an arm,
an object), protect it with a **protected zone**.

### Override curve (text field above "Pancake strength")

Visible in curve pull mode. A comma-separated list of entries that fine-tune the pull. Letters pick the curve:
**B** = blue curve, **O** = orange curve. Numbers are the numbers drawn on the dots. Entries whose dots don't
exist are ignored.

| Entry | Name | Effect |
|---|---|---|
| `O7 O8` | Flatten span | The projected curve between those two dots is straightened toward the chord between them. The amount is the **Pancake strength** slider: 0 = off, 1 (slider fully right) = straight. |
| `B6 2` | Pull magnifier | The pull near blue dot 6 is 2× as strong (decimals are fine; below 1 softens it; 0 freezes that dot). The effect fades out at the neighbouring dots. |

Example: `B6 2, O7 O8, B5 B6`

Overrides apply to Auto fit and Auto Dataset as well.

### Pull strength

- **Pull strength (slider)** and **Max pull** set how hard the pull is. The effective pull saturates smoothly,
  so a very large value never turns the body inside out. In curve pull, Max pull defaults to 2.0 (the full slider
  is then about 96 % closed). It is restored to its previous value if you switch back to box squeeze.
- **Vertical falloff profile** and **Exponent**: how the pull fades with distance along the body from the
  narrowest line toward the T and H dots (Linear, Sinusoidal, Ease-in, Ease-out, Smoothstep, Power).
  The default is *Ease-in (fast)* with exponent 2.
- You normally don't touch the strength slider directly: use **Auto fit WHR**.

### Controls that are box-squeeze only

The *Center-X finder* method list, *Grey tol*, *Radial falloff*, *Iterations* and *Pull direction* are disabled
in curve pull (the curve pull does its work in a single exact pass). **Auto center x** still works: it puts the
circle-X back on the program's estimate on the narrowest line.

---

## Protected zones (green)

Up to four green circles that **stop the pull** where they sit, for example over an arm or hand next to the waist.

- Tick **Enable protected zone (green)** and set **Number of protected zones** (1–4).
- Drag the green dots into place; the **Protected zone radius** slider sets the size (shared by all zones).
- The zones are respected by the preview, Auto fit and Auto Dataset.

## Pancake zone (yellow and brown dots)

An optional extra pass, available in both methods. Two draggable dots (yellow and brown) define a diamond; the
content on the yellow half is squashed toward the line midway between the two dots.

- **Enable pancake zone (yellow + brown dots)** turns it on.
- **Pancake strength** sets the amount (0–20 in box squeeze; 0–1 in curve pull, where the same slider also
  sets the override-curve flatten strength).
- **Pancake zone edits outside guides** lets it act outside the box / curve region.
- **Show pancake zone** shows or hides its overlay.

---

## The statistics panel

- **waist/hip** — the measured waist divided by the hip size, with both lengths in pixels. After an Update or
  Auto fit it shows the ratio of the *pulled* image.
- In curve pull it also shows the pull-line count, which line is narrowest, the number of override spans in
  use, how much of the full pull the projected fit needs for the current target ("projected fit N % pull"), and a
  **waist/top** value (waist divided by the distance between the T dots).
- **target slider** — the waist/hip ratio you want (0.01–1.00, default 0.70).

If the target is higher than the image's own ratio, Auto fit sets the pull to 0 (the waist can only be narrowed).

---

## Buttons

| Button | What it does |
|---|---|
| **Load image...** | Open an image. |
| **Auto fit WHR** | Finds the pull strength at which the waist reaches the target ratio, sets the slider and renders the result. |
| **Update** | Renders the image with the current slider setting. |
| **Revert** | Shows the original image again. |
| **Preview** | Opens the result in a separate, resizable window. |
| **Debug Curves** | Writes `debug-curves.txt` next to the loaded image (or into the working directory). It lists the numbered dots, the pull lines, the settings, and the actual and projected curves point by point. Useful for bug reports. |
| **Save result...** | Saves the result as PNG or JPEG. |
| **Auto Dataset...** | Batch export, see below. |

---

## Auto Dataset

Produces the loaded image at several waist-to-hip ratios using the current settings (curves, T/H dots, narrowest
line, circle-X, falloff, protected zones, override curves, pancake zone).

For each target ratio it writes two files:

```
<save directory>/<prefix>-<trigger>.png    the fitted image
<save directory>/<prefix>-<trigger>.txt    the trigger word, a line break, then your prompt text
```

For example, `0.png` and `0.txt` give `0-whr20.png`, `0-whr20.txt`, `0-whr30.png`, ...

In the dialog:

- One field per target ratio (defaults: 0.20 → `whr20`, 0.30 → `whr30`, 0.40 → `whr40`, 0.50 → `whr50`,
  0.60 → `whr60`). **Leave a trigger word blank to skip that ratio.**
- **Prompt .txt file** (optional): the text that is appended to each caption. If a `<image name>.txt` exists next
  to the loaded image it is offered by default.
- **File name prefix** (defaults to the image's own name) and **Save to directory**.
- Targets at or above the image's own ratio are skipped (the waist can only be narrowed). The dialog reports
  what was saved and what was skipped, and can be cancelled between steps.

---

## Box squeeze (original method)

Choose **Box squeeze (original)** in *Pull method*.

- A box (white corner dots) is placed around the torso. Everything inside it is squeezed inward from the sides
  toward the **circle-X** (the red circle).
- The waist is measured where the body is narrowest. The black dots mark the waist and hip measurement points.
  The waist-to-hip ratio is computed from them.
- **Center-X finder** chooses how the circle-X is found (horizontal scan, perpendicular scan, any-to-any
  shortest line, shortest chord plus diagonal crossing, or manual). **Auto center x** runs it;
  **Grey tol** sets how different from the background a pixel must be to count as body. These finders assume
  a plain, roughly uniform background.
- **Pull direction** (horizontal, vertical or both), **Radial falloff** (cosine, linear, Gaussian) and
  **Iterations** (repeated passes) shape the squeeze.
- The vertical falloff profile, protected zones, pancake zone, Auto fit and Auto Dataset work as described
  above.

---

## Mouse and keyboard reference

| Action | Result |
|---|---|
| Left-click (while drawing) | Add a dot |
| Right-click (while drawing) | Undo the last dot |
| Enter, double-click (while drawing) | Finish the current curve |
| Esc | End the current step |
| Drag a dot | Move it (curve dots, T, H, circle-X, protected zones, pancake dots, box corners) |
| Double-click on a curve or pull line | Insert a dot |
| Double-right-click on a dot | Remove the dot and its pull line |
| Double-right-click on a pull line (no dot near) | Remove the pull line |
| Mouse wheel over a slider or spin box | Only changes it while it has keyboard focus (so scrolling the panel doesn't change values by accident) |

---

## Tips

- **Draw top to bottom on both curves.** The pairing and the T/H defaults assume that direction.
- **A few well-placed dots beat many.** Put dots where the outline changes direction; the curve between them is smooth.
- **Fix a bad narrowest line first.** The fit measures exactly that line.
- **Silhouette slightly outside the dots?** Raise *Edge hold*. **Background object being dragged along?** Lower
  *Reach*, or protect it with a green zone.
- **A sharp kink in the dotted curve?** Smooth it with a flatten span such as `O7 O8`, or soften the pull at one
  dot with a magnifier below 1, such as `B6 0.5`.
- **Something looks wrong?** Press **Debug Curves** and keep `debug-curves.txt` with your notes.

## Notes and limitations

- Auto fit can only narrow the waist; targets above the image's own ratio are skipped.
- Very strong pulls compress the body heavily (the *Max pull* cap keeps the result valid, but extreme values
  will look extreme).
- The box-squeeze finders (Center-X finder, Grey tol) rely on a plain background; the curve pull does not.
