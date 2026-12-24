# Learning to move a robot arm

**A neural network learns inverse kinematics from data: given where the hand is, the joint angles and the direction to go, it answers how much each joint should turn.**

![Six random targets, the learned controller in closed loop](docs/closed-loop.gif)

*Reacher3 driven only by the network, no kinematic equations in the controller. Six random targets, tolerance 5 mm: four are reached, two get stuck. Over 1,000 random targets it gets there 64% of the time.*

## The problem

For three simulated arms, learn **dq = f(x, q, dx)** from recorded motion:

| Robot | Joints | Space | Training samples | Test samples |
|:--|--:|:--|--:|--:|
| Reacher3 | 3 | plane | 35,000 | 2,000 |
| Reacher4 | 4 | 3D | 29,691 | 2,792 |
| Reacher6 | 6 | 3D | 89,378 | 4,428 |

A small multilayer perceptron is compared with nearest neighbours, bagging, AdaBoost and support vector regression, after a search over depth, width, activation, optimiser and regularisation.

## Results

R² on the test set, in real units. Higher is better, 1 is perfect.

| Model | Reacher3 | Reacher4 | Reacher6 |
|:--|--:|--:|--:|
| **Tuned network** | **0.710** | **0.707** | **0.426** |
| First network, 64-48-32 (the one saved in `models/`) | 0.656 | 0.628 | 0.415 |
| Bagging | 0.51 | 0.46 | 0.14 |
| K-nearest neighbours, k = 5 | 0.50 | 0.45 | 0.16 |
| AdaBoost | 0.18 | 0.28 | 0.11 |

The tuned networks are wider (128-64-32, 64-32-32 and 256-256-128-64) with L2 regularisation. Six joints reach the same point in too many ways for one average answer: that is where every model stops.

## Does it work as a controller?

A good R² does not mean the arm arrives. [`src/closed_loop.py`](src/closed_loop.py) moves the joints with the predicted `dq`, computes the new position with the forward kinematics and asks again, up to 500 times:

| Cartesian step | Targets reached within 5 mm |
|--:|--:|
| 2 mm | 3.0% |
| 10 mm | 40.0% |
| 30 mm | 60.8% |
| **50 mm** | **63.9%** |
| 80 mm | 63.4% |

The best step is also the typical one in the training data (median 47 mm); a 2 mm step is smaller than 95% of them, and the arm drifts.

Of the 361 failures at 50 mm, 187 stop less than 5 cm from the target. The other 174 all end with a joint pushed against its limit: the network learned where to go, not how to get out of a corner.

## Run it

```bash
git clone https://github.com/MashaUP/NN_for_Inverse_Kinematics.git
cd NN_for_Inverse_Kinematics
pip install -r requirements.txt

python src/closed_loop.py                              # both tables above, a few seconds
python src/closed_loop.py --gif docs/closed-loop.gif   # draws the animation
```

The script reads the saved Keras weights with NumPy: TensorFlow is only needed to train again with the notebooks, one per robot, which expect to be started from `src/`.

## What is where

| Path | Content |
|:--|:--|
| `src/Reacher3.ipynb`, `Reacher4.ipynb`, `Reacher6.ipynb` | Training, model search and comparison for each arm |
| `src/closed_loop.py` | Test scores of the saved models and the closed-loop experiment |
| `data/` | Recorded motion (CSV), scaled matrices and training histories |
| `models/` | First network and scalers for each arm |
| `figures/` | Every plot of the study |
| [`Report.pdf`](Report.pdf) | The report handed in for the course |

## Corrections after the report

Checking the repository again turned up three mistakes in the report. The numbers on this page are the right ones.

- **Convergence plots.** The original loop moved the target position without using the answer of the network, so it always converged. The closed-loop table above replaces it.
- **Baseline scores.** The notebooks give 0.656 and 0.628 for the first network on Reacher3 and Reacher4; the summary tables showed lower values. One table also showed 0.9955 for Reacher6 instead of 0.4255.
- **Support vector regression.** Its strongly negative scores come from comparing scaled predictions with unscaled targets. Scored correctly it reaches 0.62 on Reacher3 (trained on 10,000 samples).

Still open: train and save the tuned networks, and repeat the closed-loop test with them.

Machine Learning course, Sapienza University of Rome, 2025/26. Data provided by the course. By [Andrea Masciarelli](https://github.com/MashaUP), code under the [MIT license](LICENSE).
