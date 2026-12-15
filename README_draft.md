# VGP338 - Teach a Model to Animate the Next Frame 🎞️

> *Hey Guys! __Ayush Vaibhav Goyal__ (GameDevOverdose) here.*

<p align="center">
  <img src="docs/images/rollout_hardest_5models.gif" width="760"/>
  <br/>
  <em>Truth | v1 | Run A | Run A + rollout training | Run B + rollout training. Each model animates on its own from one real frame of a sprite with a new shape, a new mark and a new color, none of which any model ever trained on.</em>
</p>

**Given the current frame of a 2D sprite, can a small neural network, trained from scratch, draw the next one?**

This is the final project for my VGP338 Artificial Intelligence class (Professor Amir Jahanlou). Out of the dozens of options we were given, I chose generating the next frame of an animation. It looked like the hardest of the ones that interested me, and it touched on things we hadn't explored much in class.

> **How to read the numbers:** every model is compared against the laziest possible answer, *"repeat the last frame"*. A score of **1.0** means no better than doing nothing; **0.1** means 10× better.

**The journey at a glance**

| | Chapter | What happened |
|---|---|---|
| 0 | [The idea](#0-the-idea-) | A sprite cell, an action label, synthetic data |
| 1 | [Building the world](#1-building-a-world-i-control-) | One drawing function, things deliberately held back |
| 2 | [First model](#2-the-first-model-drew-nothing-) | It drew pure white. Fixed by predicting the *change* |
| 3 | [It memorised](#3-it-memorised-instead-of-learning-) | Great on its 11 shapes, lost on a hexagon |
| 4 | [Variety](#4-variety-beats-repetition-) | 1,065 random shapes instead of 11: the hexagon went from 0.917 to 0.176 |
| 5 | [The drift](#5-animating-on-its-own-the-drift-) | One good step ≠ a good animation |
| 6 | [Training for the real goal](#6-training-for-what-i-actually-want-) | Training on rollouts: 2.6× better animation |
| 7 | [More data](#7-more-data-and-a-new-kind-of-memorising-) | Much better, but it started memorising colors |
| 8 | [The wall bounce](#8-a-new-action-the-wall-bounce-) | The label has to carry what the picture can't |

---

# 0. The Idea 💡

<p align="center">
  <img src="docs/images/proposal_sketch.png" width="360"/>
  <br/>
  <em>My original sketch: three frames of a turning sprite, and sprites built from a shape, a mark ("identifier") and a color.</em>
</p>

Every 2D game is full of sprite-sheet animations. I kept the problem close to how a game would use it:

- **The model animates a 64×64 sprite cell in place.** Moving the sprite around the world is the engine's job.
- **The animation is a rotation**, 15° per frame, clockwise or counter-clockwise. The direction is given as an **action label**, the way a game tells an animation what to do.
- **All the data is synthetic**, so I control exactly what the model sees and, more importantly, what it *doesn't*.

# 1. Building a World I Control 🎨

One `render()` function draws every sprite: a **shape**, an off-center **mark** (so you can see the turn even on a circle) and a **color**. That gives 12 × 12 × 12 = **1,728 sprites**, each drawn through a full 24-frame turn.

<p align="center">
  <img src="docs/images/v1_shapes.png" width="330"/>
  &nbsp;
  <img src="notebooks/results/ccw_vs_cw.gif" width="330"/>
  <br/>
  <em>The 12 shapes, and the same sprite turning both ways.</em>
</p>

**Why the label matters:** clockwise is just counter-clockwise played backwards. Without the label, the model's best guess would be the *average* of both answers, a ghosted double image:

<p align="center">
  <img src="docs/images/average_of_both.png" width="420"/>
  <br/>
  <em>Input, the two possible answers, and their average. That blur will keep coming back.</em>
</p>

**Holding things back 🔒:** one shape (**hexagon**), one mark (**T**) and one color (**mint**) never appear in training. If the model really learned *rotation*, they shouldn't matter.

<details>
<summary><b>Technical details: drawing, input format, test sets</b></summary>

- Sprites are drawn at 4× size and averaged down, which gives smooth edges:

  <img src="docs/images/aliasing.png" width="420"/>

- The label is given as two extra 64×64 input planes (all 1s for the chosen direction), so every filter sees it at every pixel:

  <img src="docs/images/label_planes.png" width="420"/>

- First smoke test of the drawing code:

  <img src="docs/images/smoke_test.png" width="420"/>

| Test set | What's new to the model |
|---|---|
| `test_combo` | Nothing, just a new mix of familiar parts |
| `new_color` / `new_identifier` | Mint / the T mark |
| `new_shape` | The hexagon |
| `new_shape+identifier+color` | All three at once |

The 1,331 combos with only familiar parts were split 1,065 train / 133 val / 133 test.

<img src="docs/images/v1_sprites.png" width="420"/>
</details>

# 2. The First Model Drew Nothing ⬜

The first network stalled at **2.09**, twice as bad as doing nothing, and drew **pure white for every input**. My first guess was "dying ReLU". Looking inside the network layer by layer proved that wrong: the activations were **snowballing from about 0.05 to about 800**, which saturated the final Sigmoid. A flat Sigmoid has no slope, and with no slope there's nothing to learn from.

**The fix was to predict the change, not the frame:** I added BatchNorm, removed the Sigmoid, and had the model output *current frame + change*. The last layer starts at zero, so an untrained model *is* "repeat the last frame" (exactly **1.000**) and training can only improve on it. Result: **0.085, about 12× better than doing nothing.**

<details>
<summary><b>Technical details: architecture</b></summary>

`ResidualNextFrameNet`, about 5.6M parameters:
- **Input:** 5 channels (RGB + 2 label planes).
- **Encoder:** 4 × [Conv k4 s2 + BatchNorm + ReLU], 64 → 4 px.
- **Bottleneck:** Linear 4096 → 512 → 4096, so every output pixel can depend on every input pixel, which rotation needs.
- **Decoder:** 4 × ConvTranspose. The output is the *change* added to the input, clamped only at evaluation time.
- **Training:** MSE, Adam 1e-3, batch 128, 15 epochs. The checkpoint with the best val score is kept.
</details>

# 3. It Memorised Instead of Learning 📚

| Test set | Score |
|---|---|
| Familiar sprites | 0.083 |
| New color / new mark | 0.084 / 0.090 |
| **New shape (hexagon)** | **0.917** |

New colors and marks barely mattered. **The hexagon was almost as bad as doing nothing.** With only 11 training shapes, the model had learned *"how these 11 outlines move"*, a lookup table, not rotation.

<p align="center">
  <img src="docs/images/rollout_v1.gif" width="260"/>
  <br/>
  <em>v1 animating on its own: the hexagon (bottom) slides toward shapes it knows.</em>
</p>

# 4. Variety Beats Repetition 🎲

Rather than more of the same, I gave it shapes it couldn't memorise. **Procedural shapes:** random polygons and smooth blobs, as many as I want. Shapes the mark couldn't fit inside were thrown away and redrawn (**about half**, against my guess of 1 in 5).

**Run A** changed only one thing compared with v1: the **same 1,065 training sprites**, but **1,065 different shapes instead of 11**.

<p align="center">
  <img src="docs/images/v1_sprites.png" width="330"/>
  &nbsp;
  <img src="docs/images/runA_sprites.png" width="380"/>
  <br/>
  <em>Same amount of data. Left: v1's 11 repeating shapes. Right: Run A's random shapes.</em>
</p>

| Test set | v1 (11 shapes) | Run A (1,065 shapes) |
|---|---|---|
| Random shapes it's never seen | 0.571 | **0.129** |
| **Hexagon** | 0.917 | **0.176** |
| v1's own 11 shapes | **0.083** | 0.249 |

Run A never saw a single v1 shape, and still handled all of them. v1 still wins on its own 11: **a specialist beats a generalist, but only on its speciality.**

<details>
<summary><b>Technical details: how the shapes are made</b></summary>

Each shape is a radius for every direction, r(θ). **Polygons:** 3 to 9 corners at jittered angles, radii 0.4 to 1. **Blobs:** a circle plus up to 3 cosine waves. All are scaled so the farthest point is 1. The fit test draws the shape as a mask, shrinks it by a margin, and rejects the shape if any of the 12 marks pokes out. That keeps dents and thin parts, where a minimum radius would have turned everything into round lumps. Triangles failed 97% of the time.

<img src="docs/images/procedural_shapes.png" width="560"/>
</details>

# 5. Animating on Its Own: The Drift 🌀

Every test so far handed the model a **real** frame. In a game it has to keep going from **its own** frames. That's a **rollout**, and it's the honest test of "can it animate".

<p align="center">
  <img src="docs/images/rollout_v1_vs_runA.gif" width="420"/>
  <br/>
  <em>Truth | v1 | Run A, 48 steps from one real frame.</em>
</p>

Both fell apart. Shapes went **rounder**, Run A's **mark stopped turning**, and a **checkerboard** crept into the background. v1's hexagon ended up **worse than just holding the first frame still**. The models had only ever practised one step from *perfect* frames. A rollout feeds them their own *imperfect* ones.

> *"The error may be small but the objects are small too, so it's nothing to boast about." The marker turns, blurs into nothingness and leaves a white spot where it used to be.*

# 6. Training for What I Actually Want 🔁

**Rollout training:** each example runs **4 steps on the model's own outputs**, and every step is scored against the truth. A step that rounds a corner now gets blamed for the damage it causes later. The checkpoint is chosen by **24-step rollout error**, not one-step score.

<p align="center">
  <img src="notebooks/results/rollout_3models.gif" width="560"/>
  <br/>
  <em>Truth | v1 | Run A | Run A + rollout training.</em>
</p>

Rollout error dropped **2.6×** (0.0281 → 0.0109).

**But was it just more training?** The rollout model also got 6 extra epochs. A **control** run got the same 6 epochs with the old loss. Extra epochs explain most of the *one-step* gain, but the rollout loss still **halved** rollout error on new shapes and cut it **3×** on v1's shapes.

<details>
<summary><b>Technical details: the control run</b></summary>

| Same start, +6 epochs | One-step | Rollout (val) | Rollout (hexagon) | Rollout (v1 shapes) |
|---|---|---|---|---|
| Run A | 0.130 | 0.0281 | 0.0260 | 0.0333 |
| + 6 one-step epochs (control) | 0.117 | 0.0213 | 0.0246 | 0.0268 |
| **+ 6 rollout epochs** | **0.109** | **0.0109** | **0.0130** | **0.0094** |

Rollout error = mean MSE per step over 24 steps, for 32 sprites × 2 directions. Fine-tuned from the best one-step checkpoint at lr 3e-4. Equal epochs isn't equal computation: a rollout epoch runs the model 4× per example.
</details>

# 7. More Data, and a New Kind of Memorising 📈

**Run B:** the same recipe with **5× the shapes** (5,325), scored on exactly the same test sprites.

<p align="center">
  <img src="notebooks/results/rollout_v2_shapesB_vs_A.gif" width="560"/>
  <br/>
  <em>Truth | v1 | Run A + rollout | Run B + rollout.</em>
</p>

| | v1 | A + rollout | **B + rollout** |
|---|---|---|---|
| Rollout error, random shapes | 0.0479 | 0.0109 | **0.0034** |
| Rollout error, hexagon | 0.0399 | 0.0130 | **0.0060** |
| Rollout error, *v1's own shapes* | 0.0069 | 0.0094 | **0.0058** |

Run B even **beats v1 on v1's own shapes**, without ever having seen them.

**…but now it memorised colors.** Run B saw each of the 11 training colors about 480 times, and got **1.7–1.9× worse on mint** than on familiar colors. Watch the mint pentagon turn magenta:

<p align="center">
  <img src="docs/images/rollout_mint_5models.gif" width="760"/>
  <br/>
  <em>A mint sprite. Run B (right) has started to pull it toward colors it knows.</em>
</p>

**Run C** tried the obvious fix, a random color for every sprite, at Run A's size. It **didn't help**, because at that size there was no color memorising to fix, and the task just got slightly harder (0.130 → 0.138).

<p align="center">
  <img src="docs/images/runC_sprites.png" width="380"/>
  <br/>
  <em>Run C: every sprite gets its own color (mint still held back).</em>
</p>

**Putting A, B and C together: variety helps exactly where the model would otherwise memorise**, and *what* it memorises depends on *how much* data it has.

> *My prediction was "shapes help most, then colors, then marks". Shapes were right; colors only mattered once there was more data; marks never did.*

<details>
<summary><b>Technical details: the mint penalty and Run C</b></summary>

Mint penalty = score on mint ÷ score on the same shapes in familiar colors (1.00 = no penalty).

| | v1 | A | B | C |
|---|---|---|---|---|
| v1 shapes | 1.02 | 1.05 | **1.66** | 1.07 |
| Hexagon | 1.01 | 0.95 | **1.93** | 0.99 |

A new mark cost Run B only 1.03×, so it wasn't memorising marks.

| | Run A | Run C |
|---|---|---|
| One-step, random shapes | **0.130** | 0.138 |
| One-step, hexagon | **0.176** | 0.197 |
| Rollout error after rollout training, random shapes | **0.0109** | 0.0125 |

Run B also gets 5× the training steps per epoch, and was still improving at epoch 15.
</details>

# 8. A New Action: The Wall Bounce 🏀

A second animation: the sprite **hits a wall, squashes, overshoots into a stretch, and settles**, with a random hit strength each time. The label is which wall. It's a new model with the same architecture, trained on Run A's recipe.

**Why one frame might not be enough:** squashing *in* and springing back *out* look almost the same, but what comes next is very different. So the model takes either **1** or **2** input frames.

<p align="center">
  <img src="docs/images/bounce_in_vs_out.png" width="560"/>
  <br/>
  <em>Frame 1 (going in) and frame 3 (coming out): nearly identical pictures, different futures.</em>
</p>

The two-frame model scored **0.290** on new random shapes and **0.326** on the **hexagon** it never saw. The lesson from Run A carried straight over to a new action.

<p align="center">
  <img src="notebooks/results/rollout_bounce_1frame.gif" width="300"/>
  &nbsp;&nbsp;
  <img src="notebooks/results/rollout_bounce_2frame.gif" width="300"/>
  <br/>
  <em>Bouncing on its own. Left: 1 input frame. Right: 2 input frames.</em>
</p>

On its own, it **barely squashes**, and the outline turns into a ghost. At the moment of contact, **nothing in the picture says how hard the sprite hit**, so the model guesses the *average* squash and then feeds on its own blur. It's the same blur as the "average of both" image in chapter 1. A game engine knows the impact speed. **The action label has to carry everything the animation depends on.**

> *The 1- and 2-frame GIFs looked more identical than expected, necessitating an experiment with perhaps even more frames.*

<details>
<summary><b>Technical details: the bounce</b></summary>

- **Motion:** damped spring, width(t) = 1 − amp·e^(−0.22t)·sin(2πt/10), over 16 frames. Height = 1/width, so area is kept. The side touching the wall stays pinned. amp is random in 0.25–0.42.
- **Two-frame scores:** val 0.292, new random shapes 0.290, hexagon 0.326. The error is worst at frame 1 (the first squash) and near zero from frame 7 on.

<img src="docs/images/bounce_clips.png" width="560"/>
</details>

---

# The Whole Journey in One Chart 📊

<p align="center">
  <img src="notebooks/results/figures/summary_rollout_error.png" width="720"/>
  <br/>
  <em>Animating on its own for 24 steps (lower is better), across every test set.</em>
</p>

<details>
<summary><b>More results: one-step scores and every test set side by side</b></summary>

<img src="notebooks/results/figures/summary_one_step_ratio.png" width="720"/>

Every test set animated by all five stages (11 MB GIF): [rotation_all_cases.gif](notebooks/results/figures/rotation_all_cases.gif)
</details>

# Learnings 🧪

- **Look at the frames, not just the score.** The error is averaged over a mostly white cell, so a small number can still mean the mark has vanished.
- **A blur is the "safe" answer.** When unsure, this loss rewards averaging the possibilities. That explains the rounded shapes, the fading mark and the ghosted bounce.
- **Variety beats repetition, but only where the model would otherwise memorise.**
- **Train and choose for what you actually care about**, and **change one thing at a time** (Run A, the control run).
- **Predict first.** My wrong guesses (half the shapes rejected, not 1 in 5; Run A at 0.130, not 0.5) are where I learned the most.

> *The biggest learning was what training a model actually requires. The balancing act that goes between different parameters, dataset sizes, dataset collection or generation, etc.*

# Things to Improve 🎯

- **Sharper output:** an edge-weighted or perceptual loss against the blur, and upsample + conv instead of `ConvTranspose2d` to get rid of the checkerboard.
- **Random colors at Run B's size**, to see if they remove the mint penalty.
- **Give the bounce its hit strength** as an input, and rollout-train it.
- **A compute-matched control**, since a rollout epoch does 4× the work.
- **Walk and jump cycles**, with two input frames and everything the animation depends on in the label.

# Instructions to Run 💻

<details>
<summary><b>Setup and notebooks</b></summary>

Trained locally on an RTX 5060 Laptop GPU (about 15 s per epoch).

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install numpy matplotlib pillow ipykernel
```

Open the notebooks in VS Code, select the `.venv` kernel, and run them **in order**. Data and checkpoints aren't in the repo; the generator notebooks rebuild them.

| Notebook | What it does |
|---|---|
| `00_smoke_test` | Environment and drawing check |
| `01_rotation_v1_generator` | v1 dataset (12 shapes × 12 marks × 12 colors) |
| `02_rotation_v1_model` | Attempt 1, Attempt 2 (residual), test sets, rollout |
| `03a_rotation_v2_generator_runA` | Random shapes, Run A data |
| `03b_rotation_v2_generator_runB` | Run B data (5× more shapes) |
| `04a_rotation_v2_model_runA` | Run A, rollout training, control run |
| `04b_rotation_v2_model_runB` | Run B |
| `05_rotation_v2_runC_colors` | Run C: random colors (data + training) |
| `06_bounce_generator` | Wall-bounce data |
| `07_bounce_model` | Bounce model, 1 vs 2 input frames |

`notebooks/sprites.py` holds the shared drawing code used by 05–07.
</details>

# Links 🔗

[![Itch.io](https://img.shields.io/badge/itch.io-%23FF0B34.svg?logo=Itch.io&logoColor=white)](https://gamedevoverdose.itch.io/)  [![LinkedIn](https://img.shields.io/badge/Linkedin-%230077B5.svg?logo=linkedin&logoColor=white)](https://ca.linkedin.com/in/ayush-vaibhav-goyal)
