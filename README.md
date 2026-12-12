# Teach a Model to Animate the Next Frame

VGP338 AI — Final Project

A small neural network, trained from scratch, that looks at the last few frames
of a sprite bouncing off walls and predicts the next frame. It is judged against
a simple baseline (repeat the last frame) on clips it has never seen.

## Structure

| Folder         | What's in it                                          | In git? |
|----------------|-------------------------------------------------------|---------|
| `notebooks/`   | The project, in numbered stages (01, 02, ...)          | Yes     |
| `results/`     | Plots and GIFs used in the report                      | Yes     |
| `data/`        | Generated sprite clips — rebuild with notebook 01      | No      |
| `checkpoints/` | Saved model weights — rebuild by training              | No      |

## Running

Notebooks are written for Google Colab. Run them in order.
Clear outputs (Edit → Clear all outputs) before committing a notebook.
