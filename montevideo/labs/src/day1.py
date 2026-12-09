# %% [markdown]
# # Day 1 — The grammar of uncertainty
#
# Everything in this course is built from three operations on a joint distribution: **factorise**,
# **marginalise**, **condition**. You will run them on the door table from the slides, then on the
# Gaussian wall, then use them to see why we write the joint in causal order, and why the robot's
# action depends on the world only through what it has seen. Last, you run them over time: the
# Kalman filter, and what happens when the model leaves something out.

# %%
import sys
from pathlib import Path

LABS = Path.cwd() if (Path.cwd() / "toyworld").exists() else Path.cwd().parent
sys.path.insert(0, str(LABS))

import matplotlib.pyplot as plt
import numpy as np

from toyworld import Gaussian, Lidar, draw, info_gain, laplace, se2, two_room_apartment
from toyworld.geometry import point_segment_distance

rng = np.random.default_rng(0)
world = two_room_apartment()

# %% [markdown]
# # Warm-up: probability with numpy, one small step at a time
#
# Four short exercises (A–D) to get used to the notebook, to Python and to `numpy` before the real
# lab begins. Each one explains the maths first, then the Python you need, then asks you to write
# two or three lines. If you already know numpy well, skip to Exercise 1.
#
# **How a notebook works.** The page is made of *cells*. Click on a code cell and press
# **Shift+Enter** to run it; its output appears below it. Cells share their variables: a name you
# create in one cell can be used in any cell you run *after* it. If you restart, run the cells again
# from the top (menu *Run → Run All Cells*).
#
# **Where you write.** In each exercise cell you will find the line `# TODO: your code here`
# followed by `...`. Replace the `...` with your code. The `check(...)` lines below it tell you
# whether your numbers are right:
#
# - `✓` means the value is correct;
# - `✗` shows what you got and what was expected;
# - `✗ ... not computed yet` means the value is still empty;
# - `NameError: name 'total' is not defined` means you have not created the variable `total` yet.
#   It is not a bug in the notebook: it is Python telling you what is still missing.
#
# Run the next cell once: it defines `check`.

# %%
def check(name, value, expected, tol=1e-3):
    """Print ✓ if value is close to expected, ✗ otherwise. Works for numbers and arrays."""
    if value is None or value is Ellipsis:
        print(f"✗ {name}: not computed yet (the function or cell still returns nothing)")
        return
    value = np.asarray(value, dtype=float)
    if value.shape == np.shape(expected) and np.allclose(value, expected, atol=tol):
        print(f"✓ {name} = {np.round(value, 3)}")
    else:
        print(f"✗ {name} = {np.round(value, 3)}   expected {np.round(expected, 3)}")


# %% [markdown]
# ## Warm-up A — a probability distribution is a list of numbers that adds to 1
#
# **The maths.** A *discrete* variable takes one of a few values. Its distribution gives each value
# a probability between 0 and 1, and the probabilities add up to 1, because the variable must take
# *some* value. For example, the robot is in one of three rooms, $R \in \{\text{kitchen},
# \text{living room}, \text{corridor}\}$.
#
# Suppose that in past runs the robot was found 12 times in the kitchen, 30 times in the living
# room and 8 times in the corridor: 50 runs in total. Turning these *counts* into probabilities is
# called **normalising**: divide each count by the total,
#
# $$p(R = \text{kitchen}) = \frac{12}{12 + 30 + 8} = \frac{12}{50} = 0.24 .$$
#
# Keep this operation in mind. Dividing by the total is also the last step of Bayes' rule, so you
# will meet it again in Exercise 1.
#
# **The Python.** A numpy *array* stores a list of numbers: `counts = np.array([12, 30, 8])`.
#
# - `counts[0]` is the first element (12). **Python counts from 0**, so `counts[1]` is 30 and
#   `counts[2]` is 8.
# - `counts.sum()` adds all the elements (50).
# - `counts / 50` divides *every* element by 50 at once, and gives a new array. No loop is needed.
#
# **Exercise A.**
# 1. Compute `total`, the sum of the counts.
# 2. Compute `p_R`, the array of the three probabilities.
# 3. Compute `p_not_kitchen`, the probability that the robot is *not* in the kitchen. There are two
#    ways: add the last two probabilities, or use $1 - p(\text{kitchen})$. Try both.

# %%
counts = np.array([12, 30, 8])      # [kitchen, living room, corridor]

# BEGIN SOLUTION
total = counts.sum()
p_R = counts / total
p_not_kitchen = 1 - p_R[0]          # or: p_R[1] + p_R[2]
# END SOLUTION

check("total", total, 50)
check("p_R", p_R, [0.24, 0.60, 0.16])
check("p_R adds to", p_R.sum(), 1.0)
check("p_not_kitchen", p_not_kitchen, 0.76)

# %% [markdown]
# ## Warm-up B — the product rule, one cell at a time
#
# **The maths.** A new two-variable example (not the door, which is Exercise 1).
# $C$: is there a cup on the table? (yes / no). $D$: does the cup detector fire? (fire / silent).
# We know two things:
#
# - the **prior** $p(C)$: there is a cup 40% of the time, $p(C) = [0.4,\ 0.6]$;
# - the **sensor model** $p(D \mid C)$, read "the probability of $D$ given $C$". If there is a cup,
#   the detector fires 80% of the time; if there is none, it still fires 10% of the time (a false
#   alarm). As a table, one row per value of $C$:
#
# | | $D$ = fire | $D$ = silent |
# |---|---|---|
# | $C$ = yes | 0.8 | 0.2 |
# | $C$ = no  | 0.1 | 0.9 |
#
# Each *row* adds to 1, because given $C$ the detector either fires or stays silent.
#
# The **joint** $p(C, D)$ gives the probability of each *pair* of values happening together. The
# **product rule** builds it:
#
# $$p(c, d) = p(d \mid c)\, p(c).$$
#
# In words: "cup *and* fire" happens when there is a cup (0.4), and then the detector fires
# (0.8 of those times): $0.4 \times 0.8 = 0.32$. The four cells of the joint add up to 1, because
# exactly one of the four pairs happens.
#
# **The Python.** A table is a 2-D array. `p_D_given_C[c, d]` is the number in row `c`, column `d`;
# for example `p_D_given_C[0, 1]` is row 0 (cup = yes), column 1 (silent): 0.2.
#
# `np.zeros((2, 2))` makes a 2×2 table filled with zeros. A `for` loop repeats the indented lines
# beneath it once for each value:
#
# ```python
# for c in range(2):        # c takes the values 0, then 1
#     for d in range(2):    # for each c, d takes the values 0, then 1
#         ...               # this line runs 4 times: (0,0), (0,1), (1,0), (1,1)
# ```
#
# Indentation (4 spaces) is how Python knows which lines are inside the loop.
#
# **Exercise B.** Fill the table `joint_CD` with the product rule, one cell at a time, inside the
# two loops. You need one line: `joint_CD[c, d] = ...`.

# %%
p_C = np.array([0.4, 0.6])                    # [cup, no cup]
p_D_given_C = np.array([[0.8, 0.2],           # row c: p(D = [fire, silent] | C = c)
                        [0.1, 0.9]])

joint_CD = np.zeros((2, 2))
for c in range(2):
    for d in range(2):
        # BEGIN SOLUTION
        joint_CD[c, d] = p_D_given_C[c, d] * p_C[c]
        # END SOLUTION

print(joint_CD)
check("joint_CD", joint_CD, [[0.32, 0.08], [0.06, 0.54]])
check("joint_CD adds to", joint_CD.sum(), 1.0)

# %% [markdown]
# ## Warm-up C — marginalise (add up) and condition (select and divide)
#
# **The maths.** The joint holds everything; the other two operations take pieces out of it.
#
# **Marginalise.** To get the distribution of $D$ alone, add the joint over every value of $C$:
#
# $$p(D = \text{fire}) = p(\text{yes}, \text{fire}) + p(\text{no}, \text{fire}) = 0.32 + 0.06 = 0.38 .$$
#
# This is "summing out" $C$: we no longer care whether there was a cup, only how often the detector
# fires.
#
# **Condition.** The detector has fired. What is the probability that there is a cup? We keep only
# the pairs where the detector fired (the *fire* column, $0.32$ and $0.06$) and normalise them as in
# Warm-up A, so that they add to 1:
#
# $$p(C = \text{yes} \mid \text{fire}) = \frac{0.32}{0.32 + 0.06} = \frac{0.32}{0.38} \approx 0.84 .$$
#
# This is Bayes' rule. It looks like a formula, but it is nothing more than *select a column, then
# divide by its sum*. The detector moved our belief in the cup from 0.40 (the prior) to 0.84.
#
# **The Python.** `.sum(axis=...)` adds along one direction of a table:
#
# - `joint_CD.sum(axis=0)` adds **down the rows** (axis 0 is the row index, $c$), and gives one
#   number per column: the marginal $p(D)$;
# - `joint_CD.sum(axis=1)` adds **across the columns** (axis 1 is the column index, $d$), and
#   gives one number per row: the marginal $p(C)$.
#
# The rule to remember: *the axis you name is the one that disappears.*
#
# `joint_CD[:, 0]` takes column 0 (all rows `:`, column `0`), the *fire* column.
#
# **Exercise C.**
# 1. Compute `p_D` by summing out $C$.
# 2. Compute `p_C_back` by summing out $D$. You should get the prior $p(C)$ back. Why?
# 3. Compute `p_C_given_fire`: take the fire column and divide it by its sum.
# 4. Compute `p_C_given_silent` the same way, with column 1.

# %%
# BEGIN SOLUTION
p_D = joint_CD.sum(axis=0)
p_C_back = joint_CD.sum(axis=1)
p_C_given_fire = joint_CD[:, 0] / joint_CD[:, 0].sum()
p_C_given_silent = joint_CD[:, 1] / joint_CD[:, 1].sum()
# END SOLUTION

check("p_D", p_D, [0.38, 0.62])
check("p_C_back", p_C_back, [0.4, 0.6])
check("p_C_given_fire", p_C_given_fire, [0.842, 0.158])
check("p_C_given_silent", p_C_given_silent, [0.129, 0.871])

# %% [markdown]
# *Question.* $p(\text{yes} \mid \text{silent}) = 0.13$ is not 0. Why can a silent detector not
# rule out the cup? Look at the sensor table.

# %% [markdown] solution
# *Answer.* When there is a cup, the detector stays silent 20% of the time, so a silent detector is
# weaker evidence than a firing one: it moves the belief from 0.40 down to 0.13, not to 0. Summing
# out $D$ gives the prior back because every row of $p(D \mid C)$ adds to 1:
# $\sum_d p(d \mid c)\,p(c) = p(c)$.

# %% [markdown]
# ## Warm-up D — a continuous variable: the Gaussian
#
# **The maths.** A distance is not one of a few values: it can be any real number. Its
# distribution is a **density** $p(s)$, a curve. A probability is then an **area** under the curve:
# $p(a < s < b)$ is the area between $a$ and $b$, and the total area is 1. (This is "adds to 1"
# again, with the sum replaced by an area.)
#
# The density used all week is the **Gaussian** (or normal) $\mathcal N(m, v)$, with mean $m$ (where
# the bell is centred) and variance $v$ (how wide it is; the standard deviation is $\sigma = \sqrt v$):
#
# $$\mathcal N(s;\, m, v) = \frac{1}{\sqrt{2\pi v}}\, \exp\!\left(-\frac{(s - m)^2}{2v}\right).$$
#
# Read it in pieces:
# - $(s - m)^2$ is the squared distance from the centre;
# - dividing by $2v$ makes the bell wide when $v$ is large;
# - $\exp(-\ldots)$ is 1 at the centre and falls towards 0 far away;
# - $1/\sqrt{2\pi v}$ is the number that makes the total area exactly 1.
#
# To compute an area on a computer we cut the axis into many thin strips of width $\Delta s$ and
# add up the strips: area $\approx \sum_i p(s_i)\,\Delta s$.
#
# **The Python.**
# - `def gauss(s, m, v):` defines a *function*: a reusable formula with inputs `s, m, v`. The
#   indented line `return ...` gives its result.
# - `np.exp`, `np.sqrt` and `np.pi` are $\exp$, $\sqrt{\ }$ and $\pi$. `x ** 2` is $x^2$.
# - Because numpy works on whole arrays, `gauss(s_grid, ...)` computes the density at *every*
#   point of `s_grid` in one call.
# - `np.linspace(0, 4, 401)` gives 401 equally spaced points from 0 to 4 m; the strip width is
#   `ds = s_grid[1] - s_grid[0]` = 0.01 m.
# - `dens[s_grid < 1.5]` keeps only the values where the condition is true.
#
# **Exercise D.** The wall of Section 2: the distance $s$ is believed to be $\mathcal N(2, 0.5^2)$.
# 1. Complete `gauss` (one line, the formula above).
# 2. Compute `dens`, the density on the grid, and `area`, the total area (should be 1).
# 3. Compute `p_closer`, the probability that the wall is closer than 1.5 m (the area to the left
#    of 1.5). It should be about 0.16: one standard deviation below the mean.

# %%
def gauss(s, m, v):
    # BEGIN SOLUTION
    return np.exp(-(s - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
    # END SOLUTION


s_grid = np.linspace(0.0, 4.0, 401)
ds = s_grid[1] - s_grid[0]
# BEGIN SOLUTION
dens = gauss(s_grid, 2.0, 0.5 ** 2)
area = dens.sum() * ds
p_closer = dens[s_grid < 1.5].sum() * ds
# END SOLUTION

check("gauss(2, 2, 0.25), the peak", gauss(2.0, 2.0, 0.25), 0.798)
check("area", area, 1.0)
check("p_closer", p_closer, 0.16, tol=0.01)

plt.figure(figsize=(6, 2.8))
plt.plot(s_grid, dens, label="p(s) = N(2, 0.5²)")
plt.fill_between(s_grid, dens, where=s_grid < 1.5, alpha=0.4, label="area = p(s < 1.5)")
plt.xlabel("distance to the wall s (m)"); plt.ylabel("density"); plt.legend()

# %% [markdown]
# *Question.* The peak of the density is 0.80. With $v = 0.1^2$ it would be about 4. Can a density
# be larger than 1? Can a probability?

# %% [markdown] solution
# *Answer.* A density can be larger than 1, because it is not itself a probability: only its *area*
# is. A narrow bell must be tall so that its area stays 1 ($1/\sqrt{2\pi \cdot 0.01} \approx 3.99$).
# A probability (an area) can never exceed 1.

# %% [markdown]
# You now have every tool the lab uses: arrays, tables, `sum(axis=...)`, selecting a column, loops,
# functions, and areas on a grid. Exercise 1 does Warm-ups B and C again on the door table, but
# without loops: numpy builds the whole table in one line.
#
# # The three operations, by hand
#
# ## 1. The door table
#
# $S$: is the door open (the state)? $O$: does the LiDAR see a gap where the door is? We store a joint over
# discrete variables as a numpy array with one axis per variable.
#
# The door is open 30% of the time: $p(S) = [0.3,\ 0.7]$ for [open, closed]. The LiDAR model
# $p(O \mid S)$ says how the reading depends on the door:
#
# | | $O$ = gap | $O$ = wall |
# |---|---|---|
# | $S$ = open   | 0.9 | 0.1 |
# | $S$ = closed | 0.2 | 0.8 |
#
# An open door shows a gap 90% of the time (sometimes a person stands in it). A closed door still
# shows a "gap" 20% of the time (a reflection, a missed return). Each row adds to 1.

# %%
p_S = np.array([0.3, 0.7])                    # [open, closed]
p_O_given_S = np.array([[0.9, 0.1],           # row s: p(O = [gap, wall] | S = s)
                        [0.2, 0.8]])

# %% [markdown]
# **Exercise 1 — factorise, marginalise, condition.** Build the joint `joint[s, o]` with the
# product rule $p(s, o) = p(o \mid s)\,p(s)$. Then compute the marginal $p(O)$ by summing out $S$,
# and the posterior $p(S \mid O = \text{gap})$ by taking the gap column and dividing it by its sum.
# (Check yourself: the joint is $0.27, 0.03, 0.14, 0.56$; $p(O=\text{gap}) = 0.41$;
# $p(\text{open} \mid \text{gap}) \approx 0.66$.)
#
# **The maths, step by step.**
# 1. *Factorise.* Each cell of the joint is "row probability of $S$" times "entry of the sensor
#    table": $p(\text{open}, \text{gap}) = 0.3 \times 0.9 = 0.27$,
#    $p(\text{closed}, \text{gap}) = 0.7 \times 0.2 = 0.14$, and so on. The four cells add to 1.
# 2. *Marginalise.* $p(O = \text{gap}) = \sum_s p(s, \text{gap}) = 0.27 + 0.14 = 0.41$: how often
#    the LiDAR sees a gap, whatever the door.
# 3. *Condition.* The LiDAR saw a gap. Keep the gap column, $(0.27, 0.14)$, and divide by its sum
#    $0.41$: $p(\text{open} \mid \text{gap}) = 0.27 / 0.41 \approx 0.66$. A gap raised the belief
#    that the door is open from 0.30 to 0.66: strong evidence, but not proof, because closed doors
#    also produce gaps sometimes.
#
# **The Python.** This is Warm-ups B and C again, on the door. You may reuse the two loops of
# Warm-up B (start with `joint = np.zeros((2, 2))`), or build the table in one line:
# `p_S[:, None]` turns the list `[0.3, 0.7]` into a column (one row per $s$), and
# `p_O_given_S * p_S[:, None]` multiplies row 0 by 0.3 and row 1 by 0.7. This automatic stretching
# of the column across the table is called *broadcasting* (cheatsheet §1). Then `joint.sum(axis=0)`
# removes the $s$ axis (Warm-up C), and `joint[:, 0]` is the gap column.
#
# Name your results `joint`, `p_O` and `p_S_given_gap`.

# %%
# BEGIN SOLUTION
joint = p_O_given_S * p_S[:, None]
p_O = joint.sum(axis=0)
p_S_given_gap = joint[:, 0] / p_O[0]
# END SOLUTION
print("joint:\n", joint, "\nsums to", joint.sum())
print("p(O) =", p_O, "  p(S | gap) =", p_S_given_gap.round(3))
check("joint", joint, [[0.27, 0.03], [0.14, 0.56]])
check("p_O", p_O, [0.41, 0.59])
check("p_S_given_gap", p_S_given_gap, [0.659, 0.341])

# %% [markdown]
# **Exercise 2 — the other factorisation (homework).** Compute $p(S \mid O)$ for both values of $O$ and
# check that $p(S \mid O)\,p(O)$ rebuilds the same joint. Bayes' rule is nothing but this identity:
# two factorisations of one joint.
#
# **The maths.** The product rule works in either order:
#
# $$p(s, o) = p(o \mid s)\,p(s) = p(s \mid o)\,p(o).$$
#
# Exercise 1 built the joint with the first form. Dividing the joint by $p(o)$ gives the second
# form's factor, $p(s \mid o) = p(s, o) / p(o)$, which is Bayes' rule. Do it for *both* columns:
# the gap column divided by 0.41, and the wall column divided by 0.59. Each column of the result
# adds to 1, because given the reading the door is either open or closed.
#
# **The Python.** You need to divide column 0 by `p_O[0]` and column 1 by `p_O[1]`. Broadcasting
# does both at once if `p_O` is laid out as a *row*: `p_O[None, :]` has shape (1, 2), and
# `joint / p_O[None, :]` divides every column by its own entry. (Compare with Exercise 1, where
# `p_S[:, None]` was a *column* that multiplied the rows.) `np.allclose(a, b)` answers `True` when
# two arrays are equal up to rounding.
#
# Name your result `p_S_given_O`; column `o` must be $p(S \mid O = o)$.

# %%
# BEGIN SOLUTION
p_S_given_O = joint / p_O[None, :]            # column o is p(S | O = o)
# END SOLUTION
print("each column of p(S|O) adds to 1:", p_S_given_O.sum(axis=0))
print("rebuilt from p(S|O) p(O):", np.allclose(p_S_given_O * p_O[None, :], joint))
check("p_S_given_O", p_S_given_O, [[0.659, 0.051], [0.341, 0.949]])

# %% [markdown]
# ## 2. The Gaussian wall
#
# $s$ is the distance to a wall, prior $\mathcal N(2, 0.5^2)$; $o$ is a range reading,
# $o \mid s \sim \mathcal N(s, 0.2^2)$. The joint over $(s, o)$ is Gaussian, with the mean and
# covariance below (built on the slides from the model).
#
# **Where the numbers come from.** Write the reading as $o = s + v$, with LiDAR noise
# $v \sim \mathcal N(0, 0.2^2)$ independent of $s$. Then:
# - the means: $\mu_s = 2$, and $\mu_o = \mu_s + 0 = 2$;
# - $\Sigma_{ss} = 0.5^2 = 0.25$, the prior variance;
# - $\Sigma_{oo} = 0.25 + 0.2^2 = 0.29$: the reading varies with the wall *and* with the noise,
#   and independent variances add;
# - $\Sigma_{so} = \Sigma_{os} = 0.25$: $s$ and $o$ move together through the shared $s$ (the
#   noise is shared with nothing).
#
# In the array, index 0 is $s$ and index 1 is $o$: `Sigma_so[0, 0]` is $\Sigma_{ss}$,
# `Sigma_so[0, 1]` is $\Sigma_{so}$, `Sigma_so[1, 1]` is $\Sigma_{oo}$.
#
# **Exercise 3 — marginalise and condition a Gaussian.**
# 1. Marginal $p(o)$: cross out the row and column of $s$. (Check: $\mathcal N(2, 0.29)$.)
# 2. Conditional $p(s \mid o = 2.6)$ in gain form: $k = \Sigma_{so}/\Sigma_{oo}$,
#    mean $\mu_s + k\,(o - \mu_o)$, variance $\Sigma_{ss} - k\,\Sigma_{os}$. (Check: $k = 0.86$,
#    $2.52 \pm 0.19$ m.)
# 3. Check it without any formula: draw a million samples of $(s, o)$, keep those with $o$ within
#    1 cm of 2.6, and compute the mean and standard deviation of their $s$.
#
# **The maths, step by step.**
# 1. For a Gaussian, marginalising is just *reading off* the entries of the variable you keep: the
#    mean of $o$ is $\mu_o = 2$ and its variance is $\Sigma_{oo} = 0.29$. No sum or integral is
#    needed. That is what makes Gaussians so convenient.
# 2. The gain $k = 0.25 / 0.29 \approx 0.86$ says how much of the surprise $o - \mu_o$ should move
#    the belief about $s$. The reading came out 0.6 m further than expected, so the mean moves
#    $0.86 \times 0.6 \approx 0.52$ m, from 2 to $2.52$. The variance shrinks from 0.25 to
#    $0.25 - 0.86 \times 0.25 \approx 0.035$, and the standard deviation is its square root, $0.19$ m.
#    The gain is close to 1 because the LiDAR (0.2 m) is much more precise than the prior (0.5 m).
# 3. Conditioning means "among all the worlds where $o = 2.6$, how is $s$ distributed?". With samples
#    you can do exactly that: generate many worlds, keep those whose reading is (almost) 2.6, and
#    look at their $s$.
#
# **The Python.**
# - Store the results as `m_o`, `v_o` (marginal mean and variance), `k`, `m_post`, `v_post`.
#   Use the variance, not the standard deviation; the printing line takes `np.sqrt(v_post)`.
# - `rng.multivariate_normal(mu_so, Sigma_so, size=1_000_000)` gives an array `samples` of shape
#   (1000000, 2): one row per world, column 0 is $s$, column 1 is $o$. `samples[:, 1]` is the
#   whole column of readings.
# - `np.abs(samples[:, 1] - o_star) < 0.01` is an array of `True`/`False`, one per row: `True`
#   where the reading is within 1 cm of 2.6. Used inside square brackets, it keeps those rows only
#   (as in Warm-up D): `samples[mask, 0]` is the $s$ of the kept rows. Call it `kept`.
# - `kept.mean()` and `kept.std()` are its mean and standard deviation.

# %%
mu_so = np.array([2.0, 2.0])
Sigma_so = np.array([[0.25, 0.25], [0.25, 0.29]])
o_star = 2.6
# BEGIN SOLUTION
m_o, v_o = mu_so[1], Sigma_so[1, 1]
k = Sigma_so[0, 1] / Sigma_so[1, 1]
m_post = mu_so[0] + k * (o_star - mu_so[1])
v_post = Sigma_so[0, 0] - k * Sigma_so[1, 0]
samples = rng.multivariate_normal(mu_so, Sigma_so, size=1_000_000)
kept = samples[np.abs(samples[:, 1] - o_star) < 0.01, 0]
# END SOLUTION
print(f"p(o) = N({m_o:.2f}, {v_o:.2f})    gain k = {k:.2f}")
print(f"formula: {m_post:.3f} ± {np.sqrt(v_post):.3f}    samples ({len(kept)} kept): {kept.mean():.3f} ± {kept.std():.3f}")
check("p(o): mean, variance", [m_o, v_o], [2.0, 0.29])
check("gain k", k, 0.862)
check("posterior mean, sd", [m_post, np.sqrt(v_post)], [2.517, 0.186])
check("samples agree with the formula", [kept.mean(), kept.std()], [m_post, np.sqrt(v_post)], tol=0.01)

# %% [markdown]
# **Exercise 4 — Bayes on a grid: the three operations in a row.** Without the Gaussian formulas:
# on a grid of $s$ values, (1) **factorise**: multiply the prior $p(s)$ by the sensor model
# $p(o = 2.6 \mid s)$; (2) **marginalise**: the area under that product is $p(o = 2.6)$;
# (3) **condition**: divide the product by the area. Plot all three, and check the area is 0.40
# and the posterior is $2.52 \pm 0.19$ m again.
#
# **The maths.** This is the door table again, with the two rows (open, closed) replaced by 2001
# candidate distances $s$, and sums replaced by areas (Warm-up D):
# 1. *Factorise.* For each candidate $s$, the joint at the reading we got is
#    $p(s)\,p(o = 2.6 \mid s)$: how plausible $s$ was before (the prior), times how well $s$
#    explains the reading (the *likelihood*). The likelihood is the sensor model read backwards:
#    $o$ is fixed at 2.6, and $s$ varies. A wall at 2.6 m explains the reading best; a wall at
#    1 m almost not at all.
# 2. *Marginalise.* Adding the product over all $s$ gives $p(o = 2.6)$, the probability of the
#    reading itself (the *evidence*). On a grid, the sum is an area: $\sum_i \text{product}_i \, \Delta s$.
# 3. *Condition.* Divide by that area, so that the posterior has area 1. It is the "select the
#    column and divide by its sum" of Exercise 1.
#
# **The Python.** `npdf(x, m, v)` below is the `gauss` of Warm-up D. Careful with the order of
# its arguments:
# - the prior is the density of $s$ with mean 2 and variance $0.5^2$: `npdf(s_grid, 2.0, 0.5 ** 2)`;
# - the likelihood is the density of the reading 2.6 when the mean is $s$: `npdf(o_star, s_grid, 0.2 ** 2)`.
#   The grid goes in the *mean* slot, because the reading is centred on the true distance.
#
# Name the results `product`, `area` (remember `ds`) and `posterior`. The posterior's mean and
# standard deviation are computed for you below.

# %%
def npdf(x, m, v):
    return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)


s_grid = np.linspace(0.0, 4.0, 2001)
ds = s_grid[1] - s_grid[0]
# BEGIN SOLUTION
product = npdf(s_grid, 2.0, 0.5 ** 2) * npdf(o_star, s_grid, 0.2 ** 2)
area = product.sum() * ds
posterior = product / area
# END SOLUTION
m_g = (s_grid * posterior).sum() * ds
sd_g = np.sqrt(((s_grid - m_g) ** 2 * posterior).sum() * ds)
print(f"area p(o=2.6) = {area:.3f}    posterior {m_g:.3f} ± {sd_g:.3f}")
check("area = p(o = 2.6)", area, 0.398)
check("posterior mean, sd", [m_g, sd_g], [2.517, 0.186])
fig, axs = plt.subplots(1, 3, figsize=(11, 2.8), sharey=True)
for ax_, y, t in zip(axs, [product, product, posterior], ["1. factorise", "2. marginalise: area", "3. condition: divide"]):
    ax_.fill_between(s_grid, y, alpha=0.4); ax_.set_title(t); ax_.set_xlabel("s (m)")

# %% [markdown]
# **Question.** For one wall this took a grid of 2001 points. How many points would a grid need for
# the robot's pose $(x, y, \theta)$ and four walls of two parameters each, at the same resolution
# per dimension? This is why step 2 is where exact inference dies.

# %% [markdown] solution
# *Answer.* 11 dimensions at 2001 points each: $2001^{11} \approx 2 \times 10^{36}$ grid points.
# The area $p(o)$ cannot be computed by brute force; Day 2 is about not computing it.

# %% [markdown]
# ## 3. Three variables, six orderings, one causal order
#
# Now the names used all week: $S$ the state (is the door open?), $O$ the observation (does the
# LiDAR see a gap?), $A$ the action (does the robot point its LiDAR towards the door, or away?).
#
# The world produces them in this order: the door is open or closed; the robot aims its LiDAR
# (at the first step it has seen nothing, so its aim cannot depend on the door); the beam returns a
# reading, made by the door *and* the aim. We use these three mechanisms only to **build one joint
# table** $p(S, O, A)$, with $2 \times 2 \times 2 = 8$ numbers. From then on we forget how it was
# built and look at the joint alone, as on the slides "The chain rule" and "Six orders, one joint".

# %%
p_S = np.array([0.3, 0.7])                    # [open, closed]
p_A = np.array([0.5, 0.5])                    # [towards the door, away]
p_O_given_SA = np.array([[[0.9, 0.1],         # [s, a, o]: open,   towards -> p(O = [gap, wall])
                          [0.5, 0.5]],        #            open,   away
                         [[0.2, 0.8],         #            closed, towards
                          [0.5, 0.5]]])       #            closed, away


def build_joint(p_S, p_A, p_O_given_SA):
    j = p_S[:, None, None] * p_A[None, :, None] * p_O_given_SA          # [s, a, o]
    return j.transpose(0, 2, 1)                                          # -> [s, o, a]


joint3 = build_joint(p_S, p_A, p_O_given_SA)
NAMES = "SOA"                                 # the name of each axis of joint3, in order
print("joint3 has shape", joint3.shape, "and adds to", joint3.sum())

# %% [markdown]
# **Two tools, given to you.** Every factor of every ordering is a conditional, and every
# conditional is a joint divided by a marginal (Exercise 1):
#
# $$p(X \mid G) = \frac{p(X, G)}{p(G)} .$$
#
# - `marginal(j, "SA")` returns $p(S, A)$: it adds the joint over every variable *not* named.
# - `conditional(j, "O", "SA")` returns $p(O \mid S, A)$ by the formula above.
#
# Variables are named by letters, so `"SA"` means "S and A", and `""` means "no variable". One
# detail makes everything simple: `keepdims=True` keeps a summed axis as a size-1 axis instead of
# deleting it, so every factor keeps the shape of the joint, `(2, 2, 2)`, with 1 where a variable
# has been summed out. Broadcasting then lines all factors up automatically, and multiplying them
# just works, whatever the order.

# %%
def marginal(j, keep):
    """p(keep): sum out every variable whose letter is not in `keep`."""
    drop = tuple(i for i, name in enumerate(NAMES) if name not in keep)
    return j.sum(axis=drop, keepdims=True)


def conditional(j, var, given):
    """p(var | given) = p(var, given) / p(given)."""
    return marginal(j, var + given) / marginal(j, given)


def label(var, given):
    """The factor's name as text, e.g. 'p(O|S,A)'."""
    return f"p({var}|{','.join(given)})" if given else f"p({var})"


print(label("O", "SA"), "has shape", conditional(joint3, "O", "SA").shape)
print(label("S", ""), "has shape", conditional(joint3, "S", "").shape, "and values", conditional(joint3, "S", "").ravel())

# %% [markdown]
# **Exercise 5 — peel the joint, in every order.** Write `peel(j, order)`, the chain rule of the
# slide "The chain rule: $N$ variables, $N$ factors". For `order = "SAO"` it must return the three
# factors of $p(S)\,p(A \mid S)\,p(O \mid S, A)$, as a list of `(label, array)` pairs.
#
# **The maths.** Peel off the *last* variable of the order: by the product rule,
#
# $$p(S, A, O) = p(O \mid S, A)\; p(S, A).$$
#
# What is left, $p(S, A)$, is a smaller joint: peel its last variable again,
# $p(S, A) = p(A \mid S)\,p(S)$, and so on until nothing is left. Each step keeps one factor:
# the peeled variable, *given everything still in front of it*. The order decides which variables
# are "in front", so each of the $3! = 6$ orders gives a different set of factors, and every set
# multiplies back to the same joint.
#
# **The Python.** For each position `i` of the order, the variable is `order[i]` and the ones in
# front of it are `order[:i]` (a *slice*: the first `i` letters; `"SAO"[:2]` is `"SA"`, and
# `"SAO"[:0]` is `""`). So the loop is:
#
# ```python
# factors = []
# for i in range(len(order)):
#     var, front = order[i], order[:i]
#     factors.append(...)          # one pair: (label(var, front), conditional(j, var, front))
# return factors
# ```
#
# The cell then runs your function on all six orders (`itertools.permutations` lists them),
# multiplies each set of factors back together and compares it with the joint. It also prints how
# many numbers each factor costs: a binary variable with $n$ binary variables in front of it needs
# $2^n$ numbers, one per combination of their values (the other value is 1 minus it).

# %%
from itertools import permutations


def peel(j, order):
    # BEGIN SOLUTION
    factors = []
    for i in range(len(order)):
        var, front = order[i], order[:i]
        factors.append((label(var, front), conditional(j, var, front)))
    return factors
    # END SOLUTION


for order in ["".join(p) for p in permutations("SAO")]:
    factors = peel(joint3, order)
    product = np.ones((1, 1, 1))
    for _, f in factors:
        product = product * f
    numbers = sum(2 ** i for i in range(len(order)))
    print(f"{order}:  {' '.join(name for name, _ in factors):24s}  rebuilds the joint: {np.allclose(product, joint3)}"
          f"   numbers: {numbers}")

# %% [markdown]
# *Question.* All six rebuild the joint, and all six cost $1 + 2 + 4 = 7$ numbers. So far nothing
# tells them apart: the chain rule holds for any joint, so on its own it simplifies nothing. What
# could make one order better than another? (Exercise 6.)

# %% [markdown]
# **Exercise 6 — which variables does each factor really need? (homework; in class if there is time).**
# The chain rule puts *every* earlier variable behind the bar, but a factor may not depend on all
# of them. Write `needed(j, var, front)`, returning the letters of `front` that $p(\text{var} \mid \text{front})$
# really depends on. Then the cell prints, for every order, the factors with the unneeded variables
# removed and the new count of numbers.
#
# **The maths.** A variable $g$ in front is *not needed* if removing it leaves the factor unchanged:
#
# $$p(\text{var} \mid \text{front}) = p(\text{var} \mid \text{front without } g)
# \quad \text{for every value.}$$
#
# For example $p(A \mid S) = p(A)$ means: knowing the door tells you nothing about the aim. We did
# not remove this by hand; it is a property of the joint, and the test finds it. Each variable
# removed halves the cost of its factor.
#
# **The Python.**
# - `front.replace(g, "")` is the text `front` with the letter `g` removed: `"SA".replace("S", "")`
#   is `"A"`.
# - `np.allclose(a, b)` compares two arrays; broadcasting lets it compare a factor of shape
#   (2, 1, 2) with one of shape (1, 1, 2).
# - Build the answer as a string: start with `keep = ""` and add a letter with `keep += g`.
#
# **Then answer, from the printout:**
# 1. Which orders get cheaper, and which do not? Compare with the slide "Six orders, one joint".
# 2. A **new policy**: the robot aims at the door 80% of the time instead of 50%. Which factors
#    change in each order? (The cell counts them; compare with the slide "Causal order: one factor
#    per mechanism".)
# 3. A **worse LiDAR**, which sees a gap with probability 0.6 / 0.4 when it looks at an open /
#    closed door. Which factors change now?

# %%
def needed(j, var, front):
    # BEGIN SOLUTION
    full = conditional(j, var, front)
    keep = ""
    for g in front:
        if not np.allclose(full, conditional(j, var, front.replace(g, ""))):
            keep += g
    return keep
    # END SOLUTION


new_policy = build_joint(p_S, np.array([0.8, 0.2]), p_O_given_SA)
worse = p_O_given_SA.copy()
worse[0, 0], worse[1, 0] = [0.6, 0.4], [0.4, 0.6]
worse_lidar = build_joint(p_S, p_A, worse)


def n_changed(order, other):
    return sum(not np.allclose(f, g) for (_, f), (_, g) in zip(peel(joint3, order), peel(other, order)))


print(f"{'order':6s} {'factors, unneeded variables removed':30s} numbers  changed by: policy  LiDAR")
for order in ["".join(p) for p in permutations("SAO")]:
    keeps = [needed(joint3, order[i], order[:i]) for i in range(len(order))]
    names = " ".join(label(order[i], keeps[i]) for i in range(len(order)))
    numbers = sum(2 ** len(k) for k in keeps)
    print(f"{order:6s} {names:30s} {numbers:4d}   {n_changed(order, new_policy):12d} {n_changed(order, worse_lidar):6d}")

# %% [markdown] solution
# *Answers.* (1) Only the two orders with the reading last, S A O and A S O, get cheaper: there
# $p(A \mid S) = p(A)$ (or $p(S \mid A) = p(S)$), because the robot aimed without seeing the door, and
# the cost falls from 7 to 6. In every other order the reading sits in front of $S$ or $A$, and once
# the reading is known the door and the aim are linked: $p(S \mid O, A)$ needs $A$, because a gap is
# strong evidence for an open door when the LiDAR looked at it (0.66) and none when it looked away
# (0.30, the prior). (2) The new policy changes one factor in the causal orders, $p(A)$. Elsewhere
# it changes two or three, except in A O S, where $A$ also comes first. (3) The worse LiDAR changes
# one factor, $p(O \mid S, A)$, in the causal orders and two or three in every other order,
# A O S included. Only in the causal orders does every change touch a single factor: each
# mechanism of the world is one factor, so changing a mechanism changes only its factor.

# %% [markdown]
# **Exercise 6, part 2 — a larger joint (homework).** Add a fourth variable: $C$, a camera that
# also looks at the door and sees it open with probability 0.7 if it is open, and 0.1 if it is
# closed. That makes $2^4 = 16$ joint values and $4! = 24$ orders. The cell below builds the joint and
# reuses your `peel` and `needed` (it just changes `NAMES`).
#
# 1. The chain rule costs $1 + 2 + 4 + 8 = 15$ numbers in every order. What is the cheapest
#    order after removing the unneeded variables, and how many orders tie for it?
# 2. Is every cheapest order causal? Look for one with the camera before the door. What does that
#    say about finding the causal order by counting numbers alone, and what test from Exercise 6
#    would tell them apart?
# 3. With $N = 20$ binary variables, the chain rule costs $2^{20} - 1 = 1\,048\,575$ numbers; with at
#    most 3 variables behind each bar, at most $20 \times 2^3 = 160$. This is why a model is written
#    with only the parents each variable really has.

# %%
p_C_given_S = np.array([[0.7, 0.3],           # row s: p(C = [sees open, sees closed] | S = s)
                        [0.1, 0.9]])
joint4 = joint3[:, :, :, None] * p_C_given_S[:, None, None, :]     # axes [s, o, a, c]
NAMES = "SOAC"

costs = {}
for order in ["".join(p) for p in permutations("SOAC")]:
    cost = sum(2 ** len(needed(joint4, order[i], order[:i])) for i in range(4))
    costs.setdefault(cost, []).append(order)
for cost in sorted(costs):
    print(f"{cost:2d} numbers: {len(costs[cost]):2d} orders, e.g. {' '.join(costs[cost][:8])}")
NAMES = "SOA"                                 # back to three variables for the rest of the notebook

# %% [markdown] solution
# *Answers.* (1) The cheapest cost 8 numbers ($p(S)\,p(A)\,p(O \mid S, A)\,p(C \mid S)$: $1 + 1 + 4 + 2$),
# and 8 orders tie. (2) No: C S A O costs 8 too, as $p(C)\,p(S \mid C)\,p(A)\,p(O \mid S, A)$,
# with the camera "causing" the door. Two variables linked by one arrow can be factorised either
# way at the same price, so counting numbers cannot find the direction of causes. The test of
# Exercise 6 can: change the camera, and in S A O C one factor changes, in C S A O two.

# %% [markdown]
# ## 4. The robot acts on what it sees, not on the world
#
# Two steps. At step 1 the robot looks at the door and gets $o_1$ (gap or wall). At step 2 it
# chooses $a_2$: it looks at the door again with a probability equal to how unsure it is,
# $1 - |2\,p(\text{open} \mid o_1) - 1|$. The sampler below runs the world forwards in causal
# order.

# %%
def run_two_steps(n):
    s = rng.random(n) < p_S[0]                                     # True = open
    gap = rng.random(n) < np.where(s, 0.9, 0.2)                    # o1, LiDAR towards the door
    belief = np.where(gap, joint[0, 0] / p_O[0], joint[0, 1] / p_O[1])   # p(open | o1), from Exercise 1
    look_again = rng.random(n) < 1 - np.abs(2 * belief - 1)        # a2
    return s, gap, look_again


s_, gap_, a2_ = run_two_steps(1_000_000)

# %% [markdown]
# **Exercise 7 — the action depends on what was seen (homework; in class if there is time).**
# From the samples, estimate
# 1. $p(a_2 = \text{look} \mid S)$ for $S$ = open and closed. Is $a_2$ independent of $S$?
# 2. $p(a_2 = \text{look} \mid S, o_1 = \text{gap})$ for $S$ = open and closed. And now?
#
# **The maths.** The chain is $S \to o_1 \to a_2$: the door produces the reading, and the reading
# (through the belief) produces the action. The robot never sees $S$ directly.
# - After a gap the robot believes $p(\text{open}) = 0.66$: unsure, so it looks again with
#   probability $1 - |2 \times 0.66 - 1| = 0.68$.
# - After a wall it believes $p(\text{open}) = 0.05$: almost sure, so it looks again with
#   probability $0.10$.
#
# Question 1 ignores $o_1$. Open doors mostly give gaps, so the robot often looks again; closed
# doors mostly give walls, so it rarely does. The action *seems* to depend on the door. Question 2
# fixes $o_1 = \text{gap}$: now the door can no longer change what the robot saw, and the two
# numbers should be equal. That is what "the robot acts on what it sees, not on the world" means.
#
# **The maths of estimating.** With a million simulated runs, a probability is a frequency:
# $p(a_2 = \text{look} \mid S = \text{open})$ is the fraction of the runs *with an open door* in
# which the robot looked again. Conditioning is again "keep the runs where the condition holds".
#
# **The Python.** `s_`, `gap_` and `a2_` are arrays of a million `True`/`False` values, one per
# run (`s_` True = open, `gap_` True = gap, `a2_` True = looked again).
# - `s_ == True` is a mask of the runs with an open door; `a2_[s_ == True]` keeps `a2_` on those runs.
# - `.mean()` of a `True`/`False` array is the fraction of `True`: the frequency we want.
# - Two conditions at once: `(s_ == True) & gap_`. Use `&`, not `and`, with arrays, and put
#   parentheses around each comparison.
# - A *list comprehension* repeats an expression for each value: `[a2_[s_ == v].mean() for v in (True, False)]`
#   gives the list `[value for open, value for closed]`.
#
# Name your two lists `by_S` and `by_S_gap`.

# %%
# BEGIN SOLUTION
by_S = [a2_[s_ == v].mean() for v in (True, False)]
by_S_gap = [a2_[(s_ == v) & gap_].mean() for v in (True, False)]
# END SOLUTION
print("p(look | S = open, closed)            :", np.round(by_S, 3))
print("p(look | S = open, closed, o1 = gap)  :", np.round(by_S_gap, 3))
check("p(look | S)", by_S, [0.627, 0.218], tol=0.005)
check("p(look | S, gap)", by_S_gap, [0.683, 0.683], tol=0.005)

# %% [markdown] solution
# Without $o_1$, the action depends on the door: 0.62 against 0.22, because an open door tends
# to produce a gap, a gap leaves the robot unsure ($p(\text{open} \mid \text{gap}) = 0.66$), and an unsure
# robot looks again; a closed door tends to produce a wall, which leaves it sure (0.05). Given
# $o_1$, both are 0.68: the door reaches the action only through what the robot has seen.

# %% [markdown]
# ## 5. Time: the Kalman filter
#
# The wall of the slides: $s$ is the distance to the wall. Each step the robot drives $a$ metres
# towards it, then reads the LiDAR. The model (frame "Gaussian and linear"):
# $s_t = s_{t-1} - a_t + w$, $w \sim \mathcal N(0, \sigma_w^2)$, and $o_t = s_t + v$, $v \sim \mathcal N(0, \sigma_v^2)$.
#
# **Exercise 8 — one step.** Write `kalman_step`: predict with the motion model, then update with
# the reading. Reproduce the slide "The effect on the belief": from $2.00 \pm 0.50$, drive 0.5 m
# with $\sigma_w = 0.2$, read $1.3$ with $\sigma_v = 0.2$. You should get $1.50 \pm 0.54$, then $1.32 \pm 0.19$.
#
# **The maths, step by step.** The belief is a Gaussian, so it is two numbers: a mean `mu` and a
# variance `var`. One step changes them twice.
# 1. *Predict (move).* The robot drives $a$ metres towards the wall, so the distance shrinks by
#    $a$: new mean $\mu - a$. The wheels are not perfect, so the uncertainty *grows*: add the
#    wheel variance, $\text{var} + \sigma_w^2$. With the numbers: $2.0 - 0.5 = 1.5$ and
#    $0.25 + 0.04 = 0.29$, i.e. $\pm 0.54$.
# 2. *Gain.* $k = \frac{\text{var}_p}{\text{var}_p + \sigma_v^2}$, a number between 0 and 1: how far
#    to move towards the reading. If the belief is vague (large $\text{var}_p$) or the LiDAR precise
#    (small $\sigma_v^2$), $k$ is near 1 and we trust the reading. Here $k = 0.29 / 0.33 = 0.88$.
# 3. *Update (read).* Move the mean a fraction $k$ of the way to the reading:
#    $\mu_p + k\,(o - \mu_p) = 1.5 + 0.88 \times (1.3 - 1.5) = 1.32$. The uncertainty *shrinks*:
#    $(1 - k)\,\text{var}_p = 0.12 \times 0.29 = 0.035$, i.e. $\pm 0.19$.
#
# This is Exercise 3's conditioning in another form: the gain $k$ plays the same role, and the
# update is the Gaussian "condition" step.
#
# **The Python.** The function receives six numbers and must return four. Inside it, create
# `mu_p`, `var_p` (after predict), `k`, and `mu_u`, `var_u` (after update), each with one line of
# arithmetic. Python can assign two names in one line: `mu_p, var_p = mu - a, var + var_w`.
# Pass *variances* to the function, not standard deviations: the call below uses `0.2**2`.

# %%
def kalman_step(mu, var, a, o, var_w, var_v):
    """One predict + update. Returns (predicted mean, predicted var, mean, var)."""
    # BEGIN SOLUTION
    mu_p, var_p = mu - a, var + var_w              # predict: move, and widen
    k = var_p / (var_p + var_v)                    # the gain
    mu_u, var_u = mu_p + k * (o - mu_p), (1 - k) * var_p   # update: pull to the reading, narrow
    # END SOLUTION
    return mu_p, var_p, mu_u, var_u


mu_p, var_p, mu_u, var_u = kalman_step(2.0, 0.5**2, 0.5, 1.3, 0.2**2, 0.2**2)
print(f"predicted {mu_p:.2f} ± {np.sqrt(var_p):.2f}   after the reading {mu_u:.2f} ± {np.sqrt(var_u):.2f}")
check("predicted mean, sd", [mu_p, np.sqrt(var_p)], [1.50, 0.539])
check("updated mean, sd", [mu_u, np.sqrt(var_u)], [1.324, 0.187])

# %% [markdown]
# **Exercise 9 — a loop, and a wheel bias (homework).** The robot starts 5 m from the wall, believing
# $4.8 \pm 0.5$, and drives 0.3 m per step for 12 steps. Its wheels err by $\sigma_w = 0.02$ m; the
# LiDAR by $\sigma_v = 0.2$ m. Run the filter and plot the true distance, the mean and a $\pm 2\sigma$ band.
# Then make the wheels drive 30% further than commanded (`bias = 1.3`), **without telling the
# model**. Is the belief still inside its band? How sure is it?
#
# **The idea.** A simulation has two parts that must be kept apart:
# - the **world**, which we invent and the robot cannot see: the true distance `s`, which moves
#   with the real (possibly biased) wheels, plus noise;
# - the **model**, the robot's belief `mu, var`, which only knows the *commanded* motion `a` and
#   the readings `o`.
#
# Each step, in this order:
# 1. the world moves: $s \leftarrow s - \text{bias} \cdot a + \text{noise}$, with noise
#    $\mathcal N(0, \sigma_w^2)$;
# 2. the LiDAR reads the world: $o = s + \text{noise}$, with noise $\mathcal N(0, \sigma_v^2)$;
# 3. the robot updates its belief with `kalman_step` from Exercise 8, using `a` (not `bias * a`)
#    and `o`.
#
# If the model is right, the true distance should stay inside the band $\mu \pm 2\sigma$ about 95%
# of the time. If the truth leaves the band, the robot is more sure than it should be.
#
# **The Python.**
# - `g.normal(0, sd)` draws one random number from $\mathcal N(0, \text{sd}^2)$. It takes the
#   *standard deviation*, so use `np.sqrt(var_w)` and `np.sqrt(var_v)`.
# - `kalman_step` returns four values; you only need the last two. Write
#   `_, _, mu, var = kalman_step(...)`: the underscore `_` is the usual name for "a value I ignore".
# - The loop `for _ in range(steps):` repeats your three lines `steps` times; the line after them
#   stores each step's values for the plot.

# %%
def run(bias, steps=12, a=0.3, var_w=0.02**2, var_v=0.2**2, seed=1):
    g = np.random.default_rng(seed)
    s, mu, var = 5.0, 4.8, 0.5**2
    S, M, V = [s], [mu], [var]
    for _ in range(steps):
        # BEGIN SOLUTION
        s = s - bias * a + g.normal(0, np.sqrt(var_w))   # the world: the wheels may be biased
        o = s + g.normal(0, np.sqrt(var_v))              # the reading
        _, _, mu, var = kalman_step(mu, var, a, o, var_w, var_v)   # the model: no bias
        # END SOLUTION
        S.append(s); M.append(mu); V.append(var)
    return np.array(S), np.array(M), np.array(V)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, bias in zip(axes, (1.0, 1.3)):
    S_, M_, V_ = run(bias)
    t = np.arange(len(S_))
    ax.plot(t, S_, "k-", label="true distance")
    ax.plot(t, M_, color="C3", label="belief mean")
    ax.fill_between(t, M_ - 2 * np.sqrt(V_), M_ + 2 * np.sqrt(V_), color="C3", alpha=0.2, label="±2σ")
    ax.set_title(f"bias = {bias}"); ax.set_xlabel("step")
    print(f"bias {bias}: final error {M_[-1] - S_[-1]:+.2f} m, belief σ {np.sqrt(V_[-1]):.2f} m, "
          f"error / σ = {(M_[-1] - S_[-1]) / np.sqrt(V_[-1]):+.1f}")
axes[0].set_ylabel("distance to the wall (m)"); axes[0].legend()

# %% [markdown] solution
# Without the bias, the truth stays inside the band, and the belief's σ narrows to about 0.07 m: the
# precise wheels carry the belief between noisy readings. With the bias, the belief stays just as
# narrow but lags the truth by several σ: the robot is **sure and wrong**. The readings pull it
# back each step, but the model trusts its wheels (σ_w = 0.02) far more than the LiDAR (σ_v = 0.2),
# so the pull is weak. The cure is not a threshold: put the bias in the state $s$, as a variable to
# estimate (Markov's warning on the slides; Day 4).
