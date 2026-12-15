# VGP338 - Teach a Model to Animate the Next Frame 🎞️

> *Hey Guys! __Ayush Vaibhav Goyal__ (GameDevOverdose) here.*

<p align="center">
  <img src="notebooks/results/rollout_3models.gif" width="600"/>
  <br/>
  <em>Truth | v1 | Run A | Run A + rollout training: each model animating on its own from a single real frame.</em>
</p>


# Background 🖼️

> *This is the final project of my VGP338 Artificial Intelligence class, taught by Professor Amir Jahanlou. The class delved deep into the math and statistics behind what goes into the models used today, as well as different agentic use cases and practices.*

> *The final problem statement that I chose out of the dozens of options given to us, was one about generation model used to predict and generate the frame of a 'walk' cycle or even a potential 'wall-bounce'.*


# The Idea 💡

Every 2D game is full of sprite-sheet animations: a character cell that changes a little every frame. The question this project asks is simple:

**Given the current frame of a sprite, can a small neural network, trained from scratch, draw the next one?**

A few decisions shaped everything after:

- **Frames are sprite-sheet cells (64×64), animated in place.** Moving the sprite around the world is the engine's job, not the model's. The model only has to animate *the sprite itself*.
- **The animation is a rotation**, 15° per frame (24 frames per full turn), clockwise or counter-clockwise. The direction is given to the model as an *action label* (2 extra input channels), the same way a game would tell an animation which way to go.
- **The model is always compared to the laziest possible answer: "repeat the last frame".** Every score in this README is a **ratio**: the model's error divided by the do-nothing error on the same sprites. **1.0 = no better than doing nothing, 0.1 = 10× better.**

> *The statement seemed most challenging out of the options that interested me and touched on modalities that we hadn't really explored as deeply in our class, so the decision to go with it was made.*


# The Data 🎨

All the data is synthetic, drawn by one parameterized `render()` function, so I could control exactly what the model sees and, more importantly, what it **doesn't**.

- **12 shapes × 12 marks × 12 colors = 1,728 sprites**, each one rendered through a full 24-frame turn.
- The mark is placed **off-center**, otherwise, a square rotated 90° would look exactly like the original and the rotation would be invisible.
- Edges are drawn at 4× resolution and averaged down for smooth outlines.

<p align="center">
  <img src="notebooks/results/ccw_vs_cw.gif" width="300"/>
  <br/>
  <em>The same sprite turning counter-clockwise and clockwise.</em>
</p>

### Holding things back 🔒

To check whether the model learns *rotation* and not just *these particular sprites*, one shape (**hexagon**), one mark (**T**) and one color (**mint**) never appear in training. That leaves test sets for every kind of "new":

| Test set | What's new to the model |
|---|---|
| `test_combo` | Nothing, just a new mix of familiar shape, mark and color |
| `new_color` / `new_identifier` | A color / mark it has never seen |
| `new_shape` | The hexagon |
| `new_shape+identifier+color` | All three at once |

> *A 12x12x12 dataset seemed like a good enough place to start for the v1.0 of the model.*


# The Model 🧠

## Attempt 1: It Learned to Draw Nothing ⬜

The first model (`NextFrameNet`: conv encoder → fully connected bottleneck → conv decoder → Sigmoid, 5.58M parameters) got stuck from the **second epoch** at a ratio of **2.09**, twice as bad as doing nothing.

Feeding it 8 different sprites showed why: **it returned the same pure-white image for all of them.** My first guess was "dying ReLU" (neurons stuck at zero), but walking through the network layer by layer proved that wrong: no layer was dead. Instead, the activations **grew at every layer, from about 0.05 to about 800**, and the final Sigmoid was saturated. A saturated Sigmoid is flat, a flat function has no slope, and with no slope there is no gradient to learn from.

## Attempt 2: Predict the Change, Not the Frame ✅

`ResidualNextFrameNet` fixed it with three changes:

1. **BatchNorm after every layer**, so activations can't snowball.
2. **No Sigmoid. The model predicts the *change*** and adds it to the current frame. Most of a sprite cell doesn't change between frames, so "change" is mostly zero, which is a much easier thing to learn.
3. **The last layer starts at zero**, so before any training the model *is* the "repeat the last frame" baseline (ratio exactly **1.00**), and every bit of training can only improve on it.

After 15 epochs: **validation ratio 0.085, about 12× better than doing nothing.**

# Findings 🔍

## 1. It Memorised Outlines, It Didn't Learn Rotation 📚

| Test set | Ratio |
|---|---|
| Familiar combos | 0.083 |
| New color | 0.084 |
| New mark | 0.090 |
| **New shape (hexagon)** | **0.917** |

New colors and new marks were barely harder than familiar ones. **The hexagon was almost as bad as doing nothing.** Its predictions had the right color and roughly the right mark, but the outline was a smear of overlapping hexagons.

With only 11 training shapes, the model had learned **"how these 11 outlines move"**, a lookup table, not rotation as a general rule.

> *The hypothesis was that a new base shape would be the hardest for the model to rotate, since the colors generally remain static and the mark doesn't cover enough pixel area in the first place.*

## 2. Variety Beats Familiarity 🎲

The fix was to give the model so many shapes that memorising them stops being an option.

**Procedural shapes:** each shape is described as *how far out it reaches in every direction*, a radius function r(θ). Random polygons (3–9 corners with jittered radii) and smooth blobs (a circle plus a few cosine waves), as many as I want. Shapes the mark couldn't fit inside were thrown away and redrawn (**about half of them**, much more than my guess of 1 in 5; 97% of triangles failed).

**Run A** kept everything the same as v1, *including the amount of data* (1,065 training sprites), and only changed the variety: **1,065 different random shapes instead of 11.** Same model, same training, scored on the exact same test frames:

| Test set | v1 (11 shapes) | Run A (1,065 random shapes) |
|---|---|---|
| Random shapes it's never seen | 0.571 | **0.129** |
| **Hexagon** | 0.917 | **0.176** |
| v1's own 11 shapes | **0.083** | 0.249 |

The hexagon went from **0.917 to 0.176**. Run A never saw a single v1 shape, so for it *every* test set is a new-shape test, and it still does well on all of them.

The trade-off: v1 still wins on its own 11 shapes. **A specialist beats a generalist on its speciality**, but only there.

> *And that doesn't matter since the v1.0 model only learned how those specific shapes rotated, not how shapes rotated in general.*

## 3. Animating on Its Own: The Drift 🌀

Every test so far gave the model a **real** frame and asked for **one** step. In a game, it would have to keep going on its own: frame 2 from *its own* frame 1, frame 3 from *its own* frame 2, and so on. That's a **rollout**, and it's the honest test of "can it animate".

The models fell apart over 48 steps:

- **Shapes turned rounder and rounder**, and Run A's **mark stopped turning**. A round shape with a still mark is the "safe" average guess, because a circle doesn't need to rotate. v1 did the same thing with its memory: the hexagon slid toward the pentagon and star it had trained on.
- **The background picked up a faint checkerboard** (a known side effect of `ConvTranspose2d`) that built up step by step.
- **v1's hexagon rollout ended up *worse* than just holding the first frame still.**

The cause: the models were only ever trained one step away from a *perfect* frame. A rollout feeds them their own *imperfect* frames, which they had never seen.

### The fix: train on short rollouts 🔁

Each training example now runs the model **4 steps on its own outputs**, and scores every step against the true frames. A step that rounds a corner gets blamed for the bigger errors it causes 2 or 3 steps later. The best checkpoint is chosen by **24-step rollout error**, the thing I actually care about, not the one-step score.

### Was it the new loss, or just more training? ⚖️

The rollout model trained 6 more epochs than Run A, so it changed two things at once. A **control** trained the same 6 extra epochs from the same starting weights with the *old* one-step loss:

| Same start, +6 epochs | One-step ratio | Rollout error (val) | Rollout error (hexagon) | Rollout error (v1 shapes) |
|---|---|---|---|---|
| Run A | 0.130 | 0.0281 | 0.0260 | 0.0333 |
| + 6 one-step epochs (control) | 0.117 | 0.0213 | 0.0246 | 0.0268 |
| **+ 6 rollout epochs** | **0.109** | **0.0109** | **0.0130** | **0.0094** |

Extra epochs explain about 60% of the one-step gain. On rollouts, though, the rollout loss **halves** the error again on new shapes and cuts it by about **3×** on v1's shapes. The gain is real, not just extra training.

> *The issue that was felt with even the added shape dataset was that the learned rotation didn't feel much like an actual rotation at all. 2/3 of the equation, which were the colors and the identifier were clustered in the middle, and fading into nothingness.*

## 4. Run B: More Data, Same Variety 📈

Run A asked, "Does variety help, with the same amount of data?" Run B asks the opposite: **does 5× more data help, with the same variety?** 5,325 random shapes instead of 1,065, the same recipe and model, and **exactly the same validation and test sprites** as Run A. (5× the data per epoch also means 5× the training steps, which is part of what "more data" buys.)

| | v1 | Run A + rollout training | **Run B + rollout training** |
|---|---|---|---|
| One-step, random shapes | 0.582 | 0.109 | **0.047** |
| One-step, hexagon | 0.917 | 0.147 | **0.064** |
| Rollout error, random shapes | 0.0479 | 0.0109 | **0.0034** |
| Rollout error, hexagon | 0.0399 | 0.0130 | **0.0060** |
| Rollout error, v1's own shapes | 0.0069 | 0.0094 | **0.0058** |

More data helped everywhere. The highlight: in rollouts, **Run B now beats v1 on v1's own shapes**, even though it has never seen a circle or a star and v1 trained on those exact outlines. It also hadn't finished learning: its validation score was still dropping at epoch 15.

<p align="center">
  <img src="notebooks/results/rollout_v2_shapesB_vs_A.gif" width="600"/>
  <br/>
  <em>Truth | v1 | Run A + rollout training | Run B + rollout training, 48 steps from one real frame.</em>
</p>

In the GIF, Run B keeps polygon corners and the star's points sharp to about step 24. The mark still fades, and by step 48 the colors start to drift.

### …but it started memorising colors 🎨

| One-step ratio | Run A | Run B |
|---|---|---|
| v1 shapes, familiar colors | 0.249 | 0.179 |
| v1 shapes, **mint** | 0.261 | 0.297 |
| *mint penalty* | *1.05×* | ***1.66×*** |
| Hexagon, familiar colors | 0.176 | 0.094 |
| Hexagon, **mint** | 0.168 | 0.181 |
| *mint penalty* | *0.95×* | ***1.93×*** |

With 5× the data, Run B saw each of the 11 training colors about 480 times, and it got noticeably worse on the one color it never saw. It's the same memorising v1 did with shapes, now with colors. Interestingly, it **didn't** happen with marks: a new mark cost Run B only 1.03×.

> *The higher number of data helped, but it also pushed the model towards learning rotation with shapes and identifiers rather than shapes and identifiers and colors.*

## 5. Run C: Random Colors 🌈

Run C tests the obvious fix: the same as Run A (1,065 sprites, random shapes), but every sprite also gets **its own random color** (any hue except within 15° of mint, so mint stays unseen).

| | Run A | Run C (random colors) |
|---|---|---|
| One-step, random shapes | **0.130** | 0.138 |
| One-step, hexagon | **0.176** | 0.197 |
| Rollout error (after rollout training), random shapes | **0.0109** | 0.0125 |
| Rollout error (after rollout training), hexagon | **0.0130** | 0.0182 |
| Mint penalty, v1 shapes | 1.05× | 1.07× |
| Mint penalty, hexagon | 0.95× | 0.99× |

At Run A's size there was **no color memorising to fix** (the penalty was already about 1.0×), and spreading the same 1,065 sprites over 1,065 colors made the task slightly harder. The real test, random colors at Run B's size, is left for future work.

**Putting A, B and C together:** variety helps exactly where the model would otherwise memorise. With 1,065 sprites, it memorised shapes (11 of them) but not colors, so shape variety helped hugely and color variety didn't. With 5× the data it started memorising colors too. So *what* needs variety depends on *how much* data there is.

> *My original prediction was "shapes help most, then colors, then marks". Shapes were right; colors only mattered once there was more data, and marks didn't at least not with the small amount of data I had.*

## 6. A New Action: The Wall Bounce 🏀

Rotation was the only animation so far. The last experiment adds a second one: **the sprite hits a wall, squashes against it, overshoots into a stretch, and settles** (a damped spring, 16 frames, with a random hit strength). It's still animated in place: the engine moves the sprite to the wall, and the cell only does the squash. The action label is which wall: left or right.

Same recipe as Run A (1,065 random shapes), and a new model with the same architecture, trained from scratch.

**Why one frame might not be enough:** halfway through squashing *in* and halfway through springing back *out*, the sprite looks the same, but what comes next is different. So the model was built to take either **1 input frame** (just the current one, like rotation) or **2** (the current one and the one before), so it can see which way the width is changing.

| Two-frame model | One-step ratio |
|---|---|
| Random shapes (validation) | 0.294 |
| New random shapes | 0.295 |
| **Hexagon** (never trained on) | **0.321** |

It handled the hexagon almost as well as shapes from its own recipe, right away: the Run A lesson carried over. The error is worst on **the very first squash** (frame 1).

<p align="center">
  <img src="notebooks/results/rollout_bounce_2frame.gif" width="400"/>
  <br/>
  <em>Truth | two-frame model, bouncing on its own from the moment of contact.</em>
</p>

In a rollout, though, the model **barely squashes**, and the outline turns into a ghosted double line. The reason is missing information: at the moment of contact, **nothing in the picture says how hard the sprite hit.** Both input frames are identical for every clip, so the model can only guess the *average* squash, a blur of all the possible ones, and from then on it feeds on its own blur. A game engine knows the impact speed. **The action label has to carry everything the animation depends on**, not just its direction.

> *The 1- and 2-frame GIFs looked more identical than expected, necessitating an experiment with perhaps even more frames.*


# Learnings 🧪

- **The error number can flatter you.** MSE is averaged over the whole 64×64 cell, and most of the cell is white background. A small error can still mean the mark has vanished. *Always look at the frames, not just the score.*
- **Pick the checkpoint by what you actually care about.** The best one-step model isn't the best animator, so the rollout models are chosen by rollout error on held-out sprites.
- **Change one thing at a time.** Run A kept the data size the same as v1 so only variety changed, and the control run kept the epochs the same so only the loss changed. Without those, I couldn't say *what* caused any improvement.
- **My first diagnosis was wrong.** The "dying ReLU" theory sounded right, but looking inside the network proved it wasn't.
- **Variety only helps where the model would otherwise memorise**, and how much it memorises depends on how much data it has (Runs A, B and C).
- **Predict first.** Writing down a guess before every run made the surprises stick: half the shapes thrown away instead of 1 in 5, Run A's 0.130 instead of my predicted 0.5.

> *The biggest learning was what training a model actually requires. The balancing act that goes between different parameters, dataset sizes, dataset collection or generation, etc.*


# Things to Improve 🎯

- **The mark still blurs away in long rollouts**, leaving a white spot. MSE rewards a safe blur over a sharp guess that's slightly off. An edge-weighted or perceptual loss would push for sharper marks.
- **The checkerboard background** comes from `ConvTranspose2d`. Upsampling followed by a normal convolution usually avoids it.
- **Random colors at Run B's size.** Run C tested color variety at Run A's size, where there was nothing to fix. The real question is whether it removes Run B's mint penalty.
- **Give the bounce its hit strength.** An extra input channel with the impact speed (the way the wall side is given) should fix the blurry first squash, and rollout training should help the bounce the same way it helped rotation.
- **Equal epochs isn't equal work.** A rollout epoch runs the model 4 times per example, so the control matches epochs, not computation.
- **Walk and jump.** Rotation and the bounce were the warm-up. The next step is real character animations, with two input frames and every piece of information the animation depends on in the label.

> *The wall-bounce version of the model needed more refining.*


# Instructions to Run 💻

Everything runs locally (trained on an RTX 5060 Laptop GPU, about 15 s per epoch).

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install numpy matplotlib pillow ipykernel
```

Then open the notebooks in VS Code, select the `.venv` kernel, and run them **in order**. The data and checkpoints aren't in the repo; the generator notebooks rebuild them.

| Notebook | What it does |
|---|---|
| `00_smoke_test` | First check that the environment and drawing work |
| `01_rotation_v1_generator` | Draws the v1 dataset (12 shapes × 12 marks × 12 colors) |
| `02_rotation_v1_model` | Attempt 1 (stuck), Attempt 2 (residual), test sets, rollout |
| `03a_rotation_v2_generator_runA` | Random shapes, Run A data |
| `03b_rotation_v2_generator_runB` | Run B data (5× more shapes) |
| `04a_rotation_v2_model_runA` | Run A, rollout training, control run |
| `04b_rotation_v2_model_runB` | Run B |
| `05_rotation_v2_runC_colors` | Run C: random colors instead of 11 (data + training in one) |
| `06_bounce_generator` | Wall-bounce data (squash and stretch against a wall) |
| `07_bounce_model` | Bounce model, 1 input frame vs 2 |

`notebooks/sprites.py` holds the shared drawing code used by 05–07.


# Links 🔗

[![Itch.io](https://img.shields.io/badge/itch.io-%23FF0B34.svg?logo=Itch.io&logoColor=white)](https://gamedevoverdose.itch.io/)  [![LinkedIn](https://img.shields.io/badge/Linkedin-%230077B5.svg?logo=linkedin&logoColor=white)](https://ca.linkedin.com/in/ayush-vaibhav-goyal)
