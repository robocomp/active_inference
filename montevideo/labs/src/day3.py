# %% [markdown]
# # Day 3 — The architecture: one belief, many owners
#
# Yesterday there was one robot, one belief and one free energy. Today the belief is spread over
# processes that never talk to each other. They only read and write a shared graph.
#
# 0. **Warm-ups A–C** (in class, 20 min). The graph as a shared notebook; Day 2's update as a
#    function you will reuse; what one shared error does to two objects.
# 1. **The shared graph** (homework; run its cells anyway, section 2 needs them). Who may write what,
#    and what is left when a process dies.
# 2. **Agents that only read and write** (in class). What has to cross the boundary: a mean is not enough.
# 3. **One free energy, many owners** (in class; Exercise 7 is homework). When the sum of the agents'
#    objectives is the global one, when it is not, and what the difference costs.
# 4. **No thresholds** (in class). A range threshold against a precision that falls with range.
# 5. **The threshold that stays** (homework). A bias shared across frames, which no precision can hold.
#
# **In class: Warm-ups A–C, then Exercises 3, 4, 5, 6 and 8.** Each asks for **one or two lines**;
# everything else is written for you. Each first explains the maths, then the Python you need, and
# the `check(...)` lines print `✓` when your numbers are right. **At home: Exercises 1, 2, 7 and 9.**
#
# A cell whose exercise is not done yet prints "not done yet" and lets the notebook carry on, so
# *Run All* always reaches the end. Every exercise draws its own random numbers, so each one gives the
# same results whatever you ran before it.

# %%
import sys
from pathlib import Path

LABS = Path.cwd() if (Path.cwd() / "toyworld").exists() else Path.cwd().parent
sys.path.insert(0, str(LABS))

import matplotlib.pyplot as plt
import numpy as np

from toyworld import Graph


def check(name, value, expected, tol=1e-3):
    """Print ✓ if value is close to expected, ✗ otherwise. Works for numbers and arrays."""
    if value is None or value is Ellipsis:
        print(f"✗ {name}: not computed yet")
        return
    value = np.asarray(value, dtype=float)
    if value.shape == np.shape(expected) and np.allclose(value, expected, atol=tol):
        print(f"✓ {name} = {np.round(value, 4)}")
    else:
        print(f"✗ {name} = {np.round(value, 4)}   expected {np.round(expected, 4)}")

# %% [markdown]
# # 0. Warm-ups
#
# ## Warm-up A — the graph is a shared notebook
#
# **The idea.** On the robot, a dozen processes ("agents") never call each other. Each one reads
# what it needs from one shared graph and writes what it knows into its **own** nodes. A node is a
# belief about one thing (a room, a table, the robot), and it carries attributes such as a mean
# `mu`. Nodes hang from each other by **RT edges** (a pose: where the child is in its parent's frame),
# and the graph composes them when you ask where something is in the world.
#
# **The Python.** `toyworld.Graph` is that notebook:
# - `g.add_node(name, type, parent=..., pose=[x, y, angle], owner=..., mu=...)` creates a node;
# - `g.node("table_1")` returns the node, and `.attrs` is a dictionary of its attributes, so
#   `g.node("table_1").attrs["mu"]` reads one;
# - `g.update("table_1", mu=2.05)` writes one;
# - `g.world_pose("bottle_1")` returns `[x, y, angle]` in the world, composing every RT edge on the way.
#
# **Warm-up A.** Write three lines: read the table's `mu` into `mu_table`; write the new value
# `mu=2.05`; and ask the graph where the bottle is in the world, into `bottle_world`. (The bottle sits
# on the table, at $(0.1, 0.1)$ in the table's frame.)

# %% [markdown]
# > **Your task — Warm-up A** (three lines, in the cell below, replacing the `...` after `# TODO`):
# > 1. Create `mu_table`: the table's `mu`, read from the graph. Get the node with `wg.node("table_1")`, then its
# >    dictionary `.attrs`, then the key `"mu"`.
# > 2. Change the table's `mu` to `2.05`, with `wg.update(...)`: the node's name first, then `mu=2.05`.
# > 3. Create `bottle_world`: where the bottle is in the world, with `wg.world_pose("bottle_1")`.
# >
# > **You are done when** the cell prints three `✓`. The graph printed above the checks shows the tree: the
# > bottle hangs from the table, so its world pose is the table's pose plus $(0.1, 0.1)$.

# %%
wg = Graph()
wg.add_node("table_1", "object", parent="world", pose=[2.0, 1.0, 0.0], owner="table_concept", mu=2.0)
wg.add_node("bottle_1", "object", parent="table_1", pose=[0.1, 0.1, 0.0], owner="bottle_concept")
mu_table = bottle_world = None
# BEGIN SOLUTION
mu_table = wg.node("table_1").attrs["mu"]
wg.update("table_1", mu=2.05)
bottle_world = wg.world_pose("bottle_1")
# END SOLUTION
print(wg)
check("mu_table (read)", mu_table, 2.0)
check("table's mu after the write", wg.node("table_1").attrs["mu"], 2.05)
check("bottle in the world", bottle_world, [2.1, 1.1, 0.0])

# %% [markdown]
# ## Warm-up B — Day 2's update as a function
#
# **The maths.** A belief $\mathcal N(\mu, v)$ meets a reading $z$ with noise variance $R$. The new
# belief adds the **precisions** (one over the variances) and averages the means, each weighted by
# its precision:
#
# $$\frac{1}{v'} = \frac{1}{v} + \frac{1}{R}, \qquad \mu' = v'\Big(\frac{\mu}{v} + \frac{z}{R}\Big).$$
#
# This is the bottom of Day 2's $F$ (and the Kalman update). Every agent today does exactly this.
#
# **The Python.** Write two lines inside `fuse`: `info` is the new precision $1/v'$, and `mu_new`
# the new mean. The function returns $(\mu', v')$; the last line, `1 / info`, is written for you.
#
# The check uses Day 2's wall: prior $2.0 \pm 0.5$ m, reading $2.6 \pm 0.2$ m. You should get
# $2.517 \pm 0.186$ m.

# %% [markdown]
# > **Your task — Warm-up B** (two lines, inside `fuse`, replacing the `...`):
# > 1. `info = ...`: the new precision, one over the old variance plus one over the reading's variance.
# >    The variables are `var` and `R` (both variances, not standard deviations).
# > 2. `mu_new = ...`: the old mean over `var`, plus the reading `z` over `R`, all divided by `info`.
# >
# > Do not touch the last lines: they return `(mu_new, 1 / info)`.
# > **You are done when** the cell prints `✓ Day 2's wall: mean, sd = [2.5172 0.1857]`.
# > If you get `2.2` or `2.3` instead, check that you divided by the *variances*, not multiplied.

# %%
def fuse(mu, var, z, R):
    """Day 2's update: precisions add, means are precision-weighted. Returns (mu', var')."""
    info = mu_new = None
    # BEGIN SOLUTION
    info = 1.0 / var + 1.0 / R
    mu_new = (mu / var + z / R) / info
    # END SOLUTION
    if info is None or mu_new is None:
        return None
    return mu_new, 1.0 / info


res = fuse(2.0, 0.5 ** 2, 2.6, 0.2 ** 2)
if res is None:
    print("✗ Warm-up B: write the two lines in fuse")
else:
    check("Day 2's wall: mean, sd", [res[0], np.sqrt(res[1])], [2.517, 0.186])

# %% [markdown]
# ## Warm-up C — one error shared by two objects
#
# **The idea.** The robot sees two objects in the same frame. Where it puts them in the world uses
# its own pose, and that pose has an error $\delta$ (here 10 cm) that is **the same for both** objects
# in that frame. Each sighting also has its own small error $\varepsilon$ (5 cm):
#
# $$z_0 = \theta_0 + \delta + \varepsilon_0, \qquad z_1 = \theta_1 + \delta + \varepsilon_1 .$$
#
# **The question.** How spread is one object's position, and how spread is the **distance between
# them**, $z_1 - z_0$? In the difference, $\delta$ cancels.
#
# **The Python.** The cell simulates 10 000 frames. `np.std(x)` is the standard deviation of an
# array. Write two lines: `sd_one`, the spread of `z0`; and `sd_diff`, the spread of `z1 - z0`.

# %% [markdown]
# > **Your task — Warm-up C** (two lines, replacing the `...`):
# > 1. `sd_one = ...`: the standard deviation of the array `z0`, with `np.std`.
# > 2. `sd_diff = ...`: the standard deviation of the difference `z1 - z0`.
# >
# > **You are done when** both checks print `✓` (about 0.112 m and 0.071 m), and the scatter plot shows the
# > points lying along a diagonal: the two sightings move together. Then answer the question below the plot.

# %%
wrng = np.random.default_rng(10)
frames_c = 10_000
delta = wrng.normal(0, 0.10, frames_c)            # the robot's pose error: one per frame, shared
z0 = 1.0 + delta + wrng.normal(0, 0.05, frames_c)  # object 0, at 1.0 m
z1 = 2.5 + delta + wrng.normal(0, 0.05, frames_c)  # object 1, at 2.5 m
sd_one = sd_diff = None
# BEGIN SOLUTION
sd_one = np.std(z0)
sd_diff = np.std(z1 - z0)
# END SOLUTION
check("spread of one object (m)", sd_one, np.sqrt(0.10 ** 2 + 0.05 ** 2), tol=0.003)
check("spread of the distance (m)", sd_diff, np.sqrt(2) * 0.05, tol=0.003)
print("correlation of the two sightings:", round(float(np.corrcoef(z0, z1)[0, 1]), 2))
fig, ax = plt.subplots(figsize=(4, 4))
ax.plot(z0[:800], z1[:800], ".", ms=3, alpha=0.5)
ax.set_xlabel("$z_0$ (m)"); ax.set_ylabel("$z_1$ (m)"); ax.set_aspect("equal"); ax.set_title("they move together")

# %% [markdown]
# *Question.* Each position is uncertain to 11 cm, but the distance between the objects only to
# 7 cm. Where did the 10 cm of $\delta$ go? Keep this in mind: in Exercise 6, agents that each hold
# **one** object lose exactly this.

# %% [markdown] solution
# *Answer.* $\delta$ moves both sightings together, so it cancels in the difference: the distance
# only carries the two independent errors, $\sqrt{2}\times 5$ cm. The two positions are strongly
# correlated (0.8), and that correlation is information about the *relation* between the objects.

# %% [markdown]
# # 1. The shared graph (homework; run the cells anyway)
#
# `OwnedGraph` adds the robot's rule to the graph: **each node has one owner, and only the owner may
# change it.** That is what makes "one process per belief" true at run time. `create` and `write` are
# written for you (section 2 uses them).
#
# Two kinds of change are different kinds of belief revision:
# - **structural**: a node or edge appears or disappears (the world contains something new, or no
#   longer contains something);
# - **non-structural**: an attribute or a pose changes (something known has moved).
#
# ### Exercise 1 — ownership (homework)
#
# Complete `delete`, following `write`: refuse anyone but the owner with a `PermissionError`, then
# remove the node and log a structural change.

# %% [markdown]
# > **Your task — Exercise 1 (homework)**. In the class below, only `delete` is yours; run the cell anyway in
# > class, because section 2 uses `OwnedGraph`. Inside `delete`, following `write` just above it:
# > 1. Get the node: `n = self.node(key)`.
# > 2. If `n.owner` is not `writer`, `raise PermissionError(...)` with a message saying who may not delete what.
# > 3. Keep the name (`name = n.name`) *before* removing it, then `self.remove(key)`.
# > 4. Append `("structural", writer, name)` to `self.log`, and `return True`.
# >
# > **You are done when** the cell prints `✓ refused: bottle_concept may not delete table_1, ...`. Until then it
# > prints `Exercise 1 is homework: not done yet` and the notebook carries on.

# %%
class OwnedGraph(Graph):
    """A Graph that enforces the contract: only a node's owner may change or delete it."""

    def __init__(self):
        super().__init__()
        self.log = []                                   # (kind, writer, node name)

    def create(self, writer, name, type, parent="world", pose=None, cov=None, **attrs):
        nid = self.add_node(name, type, parent=parent, pose=pose, cov=cov, owner=writer, **attrs)
        self.log.append(("structural", writer, name))
        return nid

    def write(self, writer, key, **attrs):
        n = self.node(key)
        if n.owner != writer:
            raise PermissionError(f"{writer} may not write {n.name}, owned by {n.owner}")
        self.update(key, **attrs)
        self.log.append(("non-structural", writer, n.name))

    def write_rt(self, writer, key, pose, cov=None):
        n = self.node(key)
        if n.owner != writer:
            raise PermissionError(f"{writer} may not move {n.name}, owned by {n.owner}")
        self.set_rt(self.parent(key), key, pose, cov)
        self.log.append(("non-structural", writer, n.name))

    def delete(self, writer, key):
        # BEGIN SOLUTION
        n = self.node(key)
        if n.owner != writer:
            raise PermissionError(f"{writer} may not delete {n.name}, owned by {n.owner}")
        name = n.name
        self.remove(key)
        self.log.append(("structural", writer, name))
        return True
        # END SOLUTION


g = OwnedGraph()
g.create("room_concept", "room_1", "room", pose=[0.0, 0.0, 0.0])
g.create("table_concept", "table_1", "object", parent="room_1", pose=[2.0, 1.0, 0.0], subtype="table", mu=2.0)
g.create("bottle_concept", "bottle_1", "object", parent="room_1", pose=[2.1, 1.1, 0.0], subtype="bottle")
g.write("table_concept", "table_1", mu=2.02)
try:
    g.write("bottle_concept", "table_1", mu=9.9)
    print("✗ the bottle agent was allowed to write the table")
except PermissionError as e:
    print("refused:", e)
try:
    if g.delete("bottle_concept", "table_1") is None:
        print("Exercise 1 is homework: not done yet")
    else:
        print("✗ the bottle agent was allowed to delete the table")
except PermissionError as e:
    print("✓ refused:", e)
print(g)
print("bottle in the table's frame:", g.transform("table_1", "bottle_1"))

# %% [markdown]
# ### Exercise 2 — a belief nothing is updating (homework)
#
# The `bottle_concept` process crashes. It cannot clean up, so its node stays in the graph, looks
# like any other node, and no longer answers to any evidence. From inside any single agent this is
# indistinguishable from ordinary data.
#
# Write `sweep(g, alive)`: a survivor removes every node whose owner is not in the set `alive`.
# Nodes with no owner (the root) stay. Mind that removing a node also removes its subtree.

# %% [markdown]
# > **Your task — Exercise 2 (homework)**. Inside `sweep`, loop over the nodes and remove the dead ones:
# > 1. Loop over a *copy* of the nodes: `for n in list(g.nodes.values()):` (you remove while looping).
# > 2. Skip a node that is already gone (`n.id not in g.nodes`: removing a parent removes its subtree) and a
# >    node with no owner (the root, `n.owner == ""`).
# > 3. If `n.owner` is not in the set `alive`: append `n.name` to `removed`, then `g.remove(n.id)`.
# >
# > **You are done when** it prints `swept: ['bottle_1']` and `✓ objects left = 1.0`.

# %%
def sweep(g, alive):
    """Remove nodes whose owner is dead. Returns the names removed."""
    removed = []
    # BEGIN SOLUTION
    for n in list(g.nodes.values()):
        if n.id in g.nodes and n.owner and n.owner not in alive:
            removed.append(n.name)
            g.remove(n.id)
    # END SOLUTION
    return removed


swept = sweep(g, alive={"room_concept", "table_concept"})
if not swept:
    print("Exercise 2 is homework: not done yet")
else:
    print("swept:", swept)
    check("objects left", len(g.by_type("object")), 1)

# %% [markdown]
# # 2. Agents that only read and write (in class)
#
# A robot drives along a corridor; everything here is one coordinate, $x$. The localiser publishes
# its pose estimate, wrong by a **frame error** $\delta_t \sim \mathcal N(0, s^2)$, on the RT edge
# world → robot, *with its covariance* $s^2$. Each object agent sees its object relative to the robot,
# with noise $r$, and places the sighting in the world using the robot's published pose:
#
# $$ z_{it} = \hat x_t + \text{rel}_{it} = \theta_i + \delta_t + \varepsilon_{it}, \qquad \varepsilon_{it}\sim\mathcal N(0,r). $$
#
# The object agent never calls the localiser. It reads the edge. This is Warm-up C, with agents.
#
# ### Exercise 3 — the object agent
#
# **The maths.** The sighting $z$ is wrong by two things: the robot's pose error (variance $s^2$,
# published on the edge) and the sighting's own noise ($r$). Independent variances add, so the
# honest noise of $z$ is $R = r + s^2$. An agent that ignores the published covariance uses $R = r$.
#
# **The Python.** In `step`, reading the graph and forming `z` are written for you, and so is the
# update with your `fuse` from Warm-up B. Write **two lines**:
# 1. `R = ...`: `self.r + var_x` if `self.use_cov`, else `self.r`. In Python, a choice in one line is
#    `a if condition else b`.
# 2. Write the new belief to the agent's **own** node: `self.g.write(self.owner, self.node, mu=mu, var=var)`.

# %% [markdown]
# > **Your task — Exercise 3** (two lines in `ObjectAgent.step`, at the two `# TODO`):
# > 1. First `# TODO`: `R = ...`. If the agent uses the published covariance (`self.use_cov` is True), the noise
# >    of its sighting is `self.r + var_x`; otherwise just `self.r`. Write it in one line with
# >    `value_if_true if condition else value_if_false`.
# > 2. Second `# TODO`: write the new belief to the agent's **own** node:
# >    `self.g.write(self.owner, self.node, mu=mu, var=var)`. `mu` and `var` were computed for you by `fuse`.
# >
# > Everything else in the cell is given: read it, do not change it. It needs your `fuse` from Warm-up B.
# > **You are done when** it prints the three published means close to `[1, 2.5, 4]` and
# > `✓ published sd (cm), 20 frames = [2.5 2.5 2.5]`. If it prints "the beliefs did not move", one of the two
# > lines (or Warm-up B) is missing.

# %%
R_SIGHT, S_FRAME = 0.05 ** 2, 0.10 ** 2        # sighting noise r, frame error s^2 (m^2)
M0, P0 = 0.0, 10.0 ** 2                        # the class prior
THETA = np.array([1.0, 2.5, 4.0])              # true positions


def robot_belief(g):
    """What any agent can know about the robot: published pose and variance along x."""
    node = g.node("robot")
    return g.world_pose("robot")[0], g.rt[node.id][1].cov[0, 0]


class Localiser:
    name = "room_concept"

    def __init__(self, g, s2, rng):
        self.g, self.s2, self.rng = g, s2, rng
        g.create(self.name, "robot", "robot", pose=np.zeros(3), cov=np.eye(3) * s2)

    def step(self, x_true):
        err = self.rng.normal(0.0, np.sqrt(self.s2))
        self.g.write_rt(self.name, "robot", [x_true + err, 0.0, 0.0], np.eye(3) * self.s2)


class ObjectAgent:
    def __init__(self, g, label, r, use_cov):
        self.g, self.node, self.owner = g, label, f"{label}_concept"
        self.r, self.use_cov = r, use_cov
        g.create(self.owner, label, "object", pose=[M0, 0.0, 0.0], mu=M0, var=P0)

    def step(self, rel):
        attrs = self.g.node(self.node).attrs          # my own belief, from the graph
        x_hat, var_x = robot_belief(self.g)           # the robot's pose and its variance, from the graph
        z = x_hat + rel                               # my sighting, placed in the world
        R = None
        # BEGIN SOLUTION
        R = self.r + var_x if self.use_cov else self.r
        # END SOLUTION
        if R is None or fuse(0.0, 1.0, 0.0, 1.0) is None:
            return
        mu, var = fuse(attrs["mu"], attrs["var"], z, R)
        # BEGIN SOLUTION
        self.g.write(self.owner, self.node, mu=mu, var=var)
        # END SOLUTION


def run_trial(rng, use_cov, frames=20):
    """One run, all coordination through the graph. Returns the published (mu, var) of each object."""
    g = OwnedGraph()
    loc = Localiser(g, S_FRAME, rng)
    agents = [ObjectAgent(g, f"obj{i}", R_SIGHT, use_cov) for i in range(len(THETA))]
    for _ in range(frames):
        x_true = rng.uniform(-3.0, 8.0)
        loc.step(x_true)
        for theta, agent in zip(THETA, agents):
            agent.step(theta - x_true + rng.normal(0.0, np.sqrt(R_SIGHT)))
    attrs = [g.node(a.node).attrs for a in agents]
    return np.array([a["mu"] for a in attrs]), np.array([a["var"] for a in attrs])


mu, var = run_trial(np.random.default_rng(3), use_cov=True)
if np.allclose(var, P0):
    print("✗ Exercise 3: the beliefs did not move; write the two lines in step (and Warm-up B)")
else:
    print("published means:", np.round(mu, 3), "  true:", THETA)
    check("published sd (cm), 20 frames", np.sqrt(var) * 100, np.full(3, 100 / np.sqrt(1 / P0 + 20 / (R_SIGHT + S_FRAME))), tol=0.01)

# %% [markdown]
# ### Exercise 4 — is the published covariance needed?
#
# **The maths.** A belief claims a spread $\mathrm{var}_i$. If the claim is honest, the squared error
# divided by the claimed variance, $(\mu_i - \theta_i)^2/\mathrm{var}_i$, averages to **1** over many
# runs. This number is the NEES (normalised estimation error squared). Above 1: the belief is more
# sure than it should be.
#
# **The Python.** The loop over 2000 runs is written for you; `mu`, `var` and `THETA` are arrays of
# the three objects. Write **one line**: append this run's NEES, `(mu - THETA) ** 2 / var`, to `vals`.
#
# Before running: **how far off do you expect the agent that ignores the published covariance to be?**

# %% [markdown]
# > **Your task — Exercise 4** (one line inside the loop of `mean_nees`, at the `# TODO`):
# > - Append to the list `vals` this run's NEES: `(mu - THETA) ** 2 / var`. All three are arrays of 3 objects,
# >   so this is an array of 3 numbers; the function then averages everything.
# >
# > Before you run it, write down your guess for the agent that ignores the covariance. The cell runs 2000
# > trials twice (a few seconds). **You are done when** you get two `✓`: about **1** with the covariance and about
# > **5** without. Compare with your guess, and read the answer cell below.

# %%
def mean_nees(rng, use_cov, trials=2000):
    vals = []
    for _ in range(trials):
        mu, var = run_trial(rng, use_cov)
        # BEGIN SOLUTION
        vals.append((mu - THETA) ** 2 / var)
        # END SOLUTION
    return float(np.mean(vals)) if vals else None


NEES_USE = mean_nees(np.random.default_rng(4), True)
NEES_IGNORE = mean_nees(np.random.default_rng(4), False)
if NEES_USE is None or np.isnan(NEES_USE):
    print("✗ Exercise 4: write the line in mean_nees (it needs Exercise 3)")
else:
    print(f"NEES with the published covariance: {NEES_USE:.2f}   ignoring it: {NEES_IGNORE:.2f}"
          f"   predicted (r+s2)/r = {(R_SIGHT + S_FRAME) / R_SIGHT:.2f}")
    check("NEES using the covariance (honest = 1)", NEES_USE, 1.0, tol=0.15)
    check("NEES ignoring it (predicted 5)", NEES_IGNORE, 5.0, tol=0.5)

# %% [markdown] solution
# The agent that takes the published pose as truth is about five times over-confident in variance,
# which is exactly $(r+s^2)/r$. The covariance on the edge is what lets another process use the
# estimate as evidence rather than as ground truth: another agent needs the mean and its variance.

# %% [markdown]
# # 3. One free energy, many owners (in class; Exercise 7 at home)
#
# Stack the world's data. $z_t$ collects the sightings of one frame: all $n$ objects share that
# frame's error, so once the error is integrated out, the noise of one frame has covariance
#
# $$ C = r\,I + s^2\,\mathbf 1\mathbf 1^\top . $$
#
# The global free energy of a Gaussian belief $q(\theta)=\mathcal N(\mu,\Sigma)$ over all objects is
# written for you (`F_global`). Each agent instead minimises its *own* objective over its own object:
# Day 2's accuracy and complexity, on its own sightings alone, with $R = r + s^2$.
#
# ### Exercise 5 — write the agent's free energy
#
# $$ F_i(\mu_i,v_i) = \underbrace{\sum_t \tfrac12\Big[\frac{(z_{it}-\mu_i)^2+v_i}{R}+\ln 2\pi R\Big]}_{\text{data: one spring per sighting}}
#    + \underbrace{\mathrm{KL}\big[\mathcal N(\mu_i,v_i)\,\|\,\mathcal N(m_0,p_0)\big]}_{\text{complexity: written for you}} $$
#
# **The Python.** Write **one line**, `data = ...`: `z_i` is the array of this agent's sightings, so
# `(z_i - mu_i) ** 2` is every squared error at once, and `np.sum(...)` adds over $t$. `np.log` is $\ln$.
#
# **What to look for.** With **no** shared error ($s^2 = 0$), the cell checks that the sum of the
# three agents' $F_i$ is exactly the global $F$, for any belief.

# %% [markdown]
# > **Your task — Exercise 5** (one line inside `F_agent`, at the `# TODO`):
# > - `data = ...`: the sum over the frames of $\frac12\big[\frac{(z_{it}-\mu_i)^2+v_i}{R} + \ln 2\pi R\big]$.
# >   In Python: `0.5 * np.sum(((z_i - mu_i) ** 2 + v_i) / R + np.log(2 * np.pi * R))`; write it yourself,
# >   term by term, from the formula above. The complexity (the KL) is added for you after your line.
# >
# > **You are done when** the two printed numbers are equal and the cell prints
# > `✓ sum of the agents' F equals the global F (s2 = 0)`. If they differ, check: `np.log` of `2 * np.pi * R`
# > (not of `R` alone), and `v_i` inside the sum.

# %%
def kl_gauss_diag(mu, v, m0, p0):
    return 0.5 * ((v + (mu - m0) ** 2) / p0 - 1.0 + np.log(p0 / v))


def F_global(mu, Sigma, z, r, s2, m0=M0, p0=P0):
    """Free energy of q = N(mu, Sigma) against the true joint, frame errors integrated out."""
    n, frames = z.shape[1], z.shape[0]
    C = r * np.eye(n) + s2 * np.ones((n, n))
    Cinv, logdet = np.linalg.inv(C), np.linalg.slogdet(C)[1]
    data = 0.5 * sum((zt - mu) @ Cinv @ (zt - mu) for zt in z)
    data += 0.5 * frames * (np.trace(Cinv @ Sigma) + logdet + n * np.log(2 * np.pi))
    complexity = 0.5 * ((np.trace(Sigma) + np.sum((mu - m0) ** 2)) / p0 - n
                        + n * np.log(p0) - np.linalg.slogdet(Sigma)[1])
    return data + complexity


def F_agent(mu_i, v_i, z_i, R, m0=M0, p0=P0):
    data = None
    # BEGIN SOLUTION
    data = 0.5 * np.sum(((z_i - mu_i) ** 2 + v_i) / R + np.log(2 * np.pi * R))
    # END SOLUTION
    if data is None:
        return None
    return data + kl_gauss_diag(mu_i, v_i, m0, p0)


def sample_z(rng, r, s2, frames=20, theta=THETA):
    delta = rng.normal(0.0, np.sqrt(s2), size=(frames, 1)) if s2 > 0 else np.zeros((frames, 1))
    return theta + delta + rng.normal(0.0, np.sqrt(r), size=(frames, len(theta)))


rng5 = np.random.default_rng(5)
z0_ = sample_z(rng5, R_SIGHT, 0.0)
q_mu, q_v = THETA + rng5.normal(0, 0.1, 3), rng5.uniform(0.001, 0.1, 3)
if F_agent(q_mu[0], q_v[0], z0_[:, 0], R_SIGHT) is None:
    print("✗ Exercise 5: write the line data = ... in F_agent")
else:
    total = sum(F_agent(q_mu[i], q_v[i], z0_[:, i], R_SIGHT) for i in range(3))
    glob = F_global(q_mu, np.diag(q_v), z0_, R_SIGHT, 0.0)
    print(f"sum of the agents' F = {total:.6f}   global F = {glob:.6f}")
    check("sum of the agents' F equals the global F (s2 = 0)", total, glob, tol=1e-6)

# %% [markdown]
# With $s^2=0$ the boundary between processes costs nothing: nothing couples them. With $s^2>0$ a
# frame's error is common to all objects (Warm-up C), and the division is an **assumption**.
#
# ### Exercise 6 — what is right and what is wrong
#
# **The maths.** Each agent's best belief is Warm-up B with all its frames at once: the prior adds
# its precision $1/p_0$, and each of the $T$ frames adds $1/R$:
#
# $$ \text{info} = \frac{1}{p_0} + \frac{T}{R}, \qquad \mu_i = \frac{1}{\text{info}}\Big(\frac{m_0}{p_0} + \frac{\sum_t z_{it}}{R}\Big), \qquad v_i = \frac{1}{\text{info}} .$$
#
# The cell then compares each agent with the exact joint posterior (written for you), for one
# object and for the **relation** $\theta_0-\theta_1$. For the agents, the relation is read from two
# independent beliefs on the graph.
#
# **The Python.** Write **two lines**: `info` and `mu`. `z.shape[0]` is $T$, the number of frames,
# and `z.sum(axis=0)` adds over the frames, giving one sum per object.

# %% [markdown]
# > **Your task — Exercise 6** (two lines inside `agent_optimum`, at the `# TODO`):
# > 1. `info = ...`: the prior's precision `1 / p0` plus one `1 / R` per frame. The number of frames is
# >    `z.shape[0]`, so the second term is `z.shape[0] / R`.
# > 2. `mu = ...`: the prior mean over `p0` (`m0 / p0`), plus the sum of each object's sightings over `R`
# >    (`z.sum(axis=0) / R`), all divided by `info`. `z.sum(axis=0)` gives one sum per object.
# >
# > `exact_posterior` above it is given; do not change it. **You are done when** you see two `✓`: one object
# > 2.50 cm (agent and exact agree) and the relation 3.54 cm for the agents, against 1.58 cm exact.
# > Then explain, in one sentence, why the exact relation is sharper (think of Warm-up C).

# %%
def exact_posterior(z, r, s2, m0=M0, p0=P0):
    n, frames = z.shape[1], z.shape[0]
    C = r * np.eye(n) + s2 * np.ones((n, n))
    Cinv = np.linalg.inv(C)
    Lam = np.eye(n) / p0 + frames * Cinv
    Sigma = np.linalg.inv(Lam)
    return Sigma @ (np.full(n, m0) / p0 + Cinv @ z.sum(axis=0)), Sigma


def agent_optimum(z, r, s2, m0=M0, p0=P0):
    """Each agent alone: the mean and variance that minimise its F_i. Arrays of length n."""
    R = r + s2
    info = mu = None
    # BEGIN SOLUTION
    info = 1.0 / p0 + z.shape[0] / R
    mu = (m0 / p0 + z.sum(axis=0) / R) / info
    # END SOLUTION
    if info is None or mu is None:
        return None, None
    return mu, np.full(z.shape[1], 1.0 / info)


z = sample_z(np.random.default_rng(6), R_SIGHT, S_FRAME)
mu_x, Sig_x = exact_posterior(z, R_SIGHT, S_FRAME)
mu_a, v_a = agent_optimum(z, R_SIGHT, S_FRAME)
if mu_a is None:
    print("✗ Exercise 6: write the two lines in agent_optimum")
else:
    SD_MARG = (float(np.sqrt(Sig_x[0, 0])), float(np.sqrt(v_a[0])))
    SD_REL = (float(np.sqrt(Sig_x[0, 0] + Sig_x[1, 1] - 2 * Sig_x[0, 1])), float(np.sqrt(v_a[0] + v_a[1])))
    print(f"one object:    exact sd {SD_MARG[0] * 100:.2f} cm   agent sd {SD_MARG[1] * 100:.2f} cm")
    print(f"the relation:  exact sd {SD_REL[0] * 100:.2f} cm   agents sd {SD_REL[1] * 100:.2f} cm")
    check("one object: agent sd (cm)", SD_MARG[1] * 100, 2.50, tol=0.01)
    check("the relation: agents sd (cm)", SD_REL[1] * 100, 3.54, tol=0.01)

# %% [markdown] solution
# Each agent's marginal is essentially exact: the frame error was integrated out, so every object
# carries it. What the division loses is the **correlation** of Warm-up C. The robot knows how far the
# bottle is from the table much better than it knows where either one is, because the shared error
# cancels in the difference. Two independent beliefs cannot say that.

# %% [markdown]
# ### Exercise 7 — the price of the boundary, in nats (homework)
#
# The price of a factorised belief is $\mathrm{KL}[q\,\|\,p(\theta\mid z)]$. It should also equal the
# difference of global free energies (Day 2's identity). Check that, then plot the price against
# $s^2/r$ for $n=2,5,10$ objects. What does it depend on, and what does it not depend on?

# %% [markdown]
# > **Your task — Exercise 7 (homework)**. Inside `price`, three lines:
# > 1. The exact posterior for these data: `mu_x, Sig_x = exact_posterior(z, r, ratio * r)`.
# > 2. The agents' beliefs: `mu_a, v_a = agent_optimum(z, r, ratio * r)`.
# > 3. Return the KL from the agents' product to the exact posterior:
# >    `kl_gauss(mu_a, np.diag(v_a), mu_x, Sig_x)` (the agents' belief comes first: the KL has an order).
# >
# > **You are done when** `✓ the KL is the difference of free energies` appears, and the plot shows the price
# > growing with $s^2/r$ and with the number of objects. Then answer the question above the cell.

# %%
def kl_gauss(mu1, S1, mu2, S2):
    k, S2inv, d = len(mu1), np.linalg.inv(S2), mu2 - mu1
    return 0.5 * (np.trace(S2inv @ S1) + d @ S2inv @ d - k + np.linalg.slogdet(S2)[1] - np.linalg.slogdet(S1)[1])


def price(rng, ratio, n, r=R_SIGHT, frames=20):
    """Price in nats of the agents' product of marginals against the exact posterior."""
    theta = np.linspace(1.0, 4.0, n)
    z = sample_z(rng, r, ratio * r, frames, theta)
    # BEGIN SOLUTION
    mu_x, Sig_x = exact_posterior(z, r, ratio * r)
    mu_a, v_a = agent_optimum(z, r, ratio * r)
    return kl_gauss(mu_a, np.diag(v_a), mu_x, Sig_x)
    # END SOLUTION


rng7 = np.random.default_rng(7)
if mu_a is None or price(rng7, 1.0, 2) is None:
    print("Exercise 7 is homework: not done yet (it also needs Exercise 6)")
else:
    kl = kl_gauss(mu_a, np.diag(v_a), mu_x, Sig_x)
    dF = F_global(mu_a, np.diag(v_a), z, R_SIGHT, S_FRAME) - F_global(mu_x, Sig_x, z, R_SIGHT, S_FRAME)
    print(f"KL = {kl:.4f} nats   F(agents) - F(exact) = {dF:.4f} nats")
    check("the KL is the difference of free energies", kl, dF, tol=1e-6)
    RATIOS = np.logspace(-2, 2, 25)
    PRICES = {n: [np.mean([price(rng7, a, n) for _ in range(20)]) for a in RATIOS] for n in (2, 5, 10)}
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for n, p in PRICES.items():
        ax.semilogx(RATIOS, p, label=f"{n} objects")
    ax.set_xlabel("shared error / independent error, $s^2/r$"); ax.set_ylabel("price of the boundary (nats)")
    ax.legend(frameon=False); fig.tight_layout(); plt.show()
    PRICE_AT_4 = {n: np.mean([price(rng7, S_FRAME / R_SIGHT, n) for _ in range(40)]) for n in (2, 5, 10)}
    PRICE_FRAMES = [np.mean([price(rng7, S_FRAME / R_SIGHT, 3, frames=f) for _ in range(40)]) for f in (10, 40, 160)]
    print("price at s2/r = 4:", {k: round(float(v), 2) for k, v in PRICE_AT_4.items()})
    print("3 objects, 10/40/160 frames:", [round(float(v), 2) for v in PRICE_FRAMES])

# %% [markdown] solution
# The price grows with the shared error and with the number of objects, and it does not fall with
# more frames: more data sharpens each belief but cannot restore a correlation the factorisation
# has no place to hold. It is the information the objects carry about each other. Every boundary
# between processes is a conditional-independence assumption, and it has a price you can compute.

# %% [markdown]
# # 4. No thresholds (in class)
#
# The robot drives past an object along a straight line ($x_t$ from $-8$ to $8$ m), at lateral
# distance $\ell$, and measures $\ell$ with a noise that grows with range $\rho$:
#
# $$ \sigma(\rho) = 0.02\,\big(1+(\rho/2)^2\big)\ \text{m}. $$
#
# The classical move is a **threshold**: "ignore detections beyond $k$ metres". The alternative is to
# use every sighting, weighted by its **precision** $1/\sigma(\rho)^2$ (Warm-up B, many readings).
#
# **Exercise 8.** Write **one line in each estimator**. `y` is a table of sightings, one row per
# trial and one column per frame; `rho` is the range of each frame.
# - `gated`: the mask `m` (the frames closer than $k$) is written for you. `y[:, m]` keeps those
#   columns; average them along each row with `.mean(axis=1)`.
# - `weighted`: the precisions `w` are written for you. The weighted average of each row is
#   `(y * w).sum(axis=1) / w.sum()`.

# %% [markdown]
# > **Your task — Exercise 8** (one line in each estimator, at each `# TODO`):
# > 1. In `gated`: `est = ...`, the average of the kept columns of each row: `y[:, m].mean(axis=1)`.
# >    `m` is already the mask of the frames closer than `k`.
# > 2. In `weighted`: `est = ...`, the weighted average of each row: `(y * w).sum(axis=1) / w.sum()`.
# >    `w` is already the precision $1/\sigma(\rho)^2$ of each frame.
# >
# > **You are done when** the plot appears and both checks print `✓`: on each pass the precision beats the
# > *best* threshold. Read the printed lines: the threshold tuned on the near pass gives **300 cm** on the far
# > pass. Then answer the three questions below.

# %%
T_FRAMES, X_PATH = 41, np.linspace(-8.0, 8.0, 41)
GATES = np.linspace(1.5, 12.0, 43)


def sig_range(rho):
    return 0.02 * (1.0 + (rho / 2.0) ** 2)


def sightings(rng, lateral, trials=4000):
    rho = np.hypot(X_PATH, lateral)
    return rho, lateral + rng.normal(size=(trials, T_FRAMES)) * sig_range(rho)


def gated(y, rho, k, prior=3.0):
    m = rho < k                                       # the frames closer than k
    if not m.any():
        return np.full(len(y), prior)                 # none: fall back on the prior guess
    est = None
    # BEGIN SOLUTION
    est = y[:, m].mean(axis=1)
    # END SOLUTION
    return est


def weighted(y, rho):
    w = 1.0 / sig_range(rho) ** 2                     # the precision of each frame
    est = None
    # BEGIN SOLUTION
    est = (y * w).sum(axis=1) / w.sum()
    # END SOLUTION
    return est


rng8 = np.random.default_rng(8)
rho_t, y_t = sightings(rng8, 1.0, trials=5)
if gated(y_t, rho_t, 5.0) is None or weighted(y_t, rho_t) is None:
    print("✗ Exercise 8: write the line in gated and the line in weighted")
else:
    GATE_RMSE, WEIGHTED_RMSE = {}, {}
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for lateral in (1.0, 6.0):
        rho, y = sightings(rng8, lateral)
        GATE_RMSE[lateral] = np.array([np.sqrt(np.mean((gated(y, rho, k) - lateral) ** 2)) for k in GATES])
        WEIGHTED_RMSE[lateral] = float(np.sqrt(np.mean((weighted(y, rho) - lateral) ** 2)))
        ax.semilogy(GATES, GATE_RMSE[lateral], label=f"threshold, lateral {lateral:.0f} m")
        ax.axhline(WEIGHTED_RMSE[lateral], ls="--", color="0.4")
        best = GATES[np.argmin(GATE_RMSE[lateral])]
        print(f"lateral {lateral:.0f} m: best threshold {best:.2f} m, rmse {GATE_RMSE[lateral].min() * 100:.2f} cm;"
              f"  precision {WEIGHTED_RMSE[lateral] * 100:.2f} cm")
    ax.set_xlabel("threshold $k$ (m)"); ax.set_ylabel("rmse (m)"); ax.legend(frameon=False); fig.tight_layout(); plt.show()
    BEST_1 = float(GATES[np.argmin(GATE_RMSE[1.0])])
    CROSS = float(GATE_RMSE[6.0][np.argmin(np.abs(GATES - BEST_1))])
    print(f"the threshold tuned on the near pass, used on the far pass: rmse {CROSS * 100:.1f} cm")
    check("precision beats the best threshold, near pass", WEIGHTED_RMSE[1.0] < GATE_RMSE[1.0].min(), 1.0)
    check("precision beats the best threshold, far pass", WEIGHTED_RMSE[6.0] < GATE_RMSE[6.0].min(), 1.0)

# %% [markdown]
# Answer in the notebook:
# 1. Why is the curve U-shaped on the near pass?
# 2. Which threshold would you ship, without knowing which pass the robot will make?
# 3. What had to be known for `weighted` to work, and where would it fail?

# %% [markdown] solution
# 1. A small threshold throws away useful sightings; a large one lets in sightings that are far noisier
#    than the rest but count the same. 2. None: the best threshold on one scene returns no sightings at all
#    on the other. 3. It needs $\sigma(\rho)$, a model of how the sensor degrades. That is the
#    modelling the threshold was postponing. A wrong $\sigma(\rho)$ is a wrong model, and section 2 showed how
#    to test one with NEES; a threshold gives you nothing to test.

# %% [markdown]
# # 5. The threshold that stays (homework)
#
# Variances handle errors that average out. Now take a run of $n$ frames that all share **one bias**
# $b$ (the robot's motion smears consecutive frames in the same direction). With prior precision
# $\Lambda_0$ and frame precision $\Lambda$ multiplied by an attenuation $\alpha$, the mean is
# displaced by
#
# $$ \Delta\mu_n = \frac{n\alpha\Lambda}{\Lambda_0 + n\alpha\Lambda}\, b . $$
#
# **Exercise 9.** Complete `displacement`, then check it by running the recursive update on biased frames. Plot it
# for $\alpha = 1, 0.3, 0.05, 0$. What does attenuation change, and what does it not change?

# %% [markdown]
# > **Your task — Exercise 9 (homework)**. One line inside `displacement`:
# > - `return` the formula above: `n * alpha * lam / (lam0 + n * alpha * lam) * b`. It must work when `n` is an
# >   array (it does, with these operators).
# >
# > **You are done when** three `✓` show the formula equal to the recursion, and the plot shows every curve with
# > $\alpha > 0$ climbing to the whole bias, 3 cm. Then answer: what does a smaller $\alpha$ change, and what not?

# %%
LAM0, LAM, BIAS = 1.0 / 0.10 ** 2, 1.0 / 0.05 ** 2, 0.03
N_FRAMES = np.arange(0, 2001)
ALPHAS = (1.0, 0.3, 0.05, 0.0)


def displacement(n, alpha, lam0=LAM0, lam=LAM, b=BIAS):
    # BEGIN SOLUTION
    return n * alpha * lam / (lam0 + n * alpha * lam) * b
    # END SOLUTION


def recursive(n, alpha):
    mu, info = 0.0, LAM0
    for _ in range(n):
        gain = alpha * LAM / (info + alpha * LAM)
        mu += gain * (BIAS - mu)
        info += alpha * LAM
    return mu


if displacement(200, 1.0) is None:
    print("Exercise 9 is homework: not done yet")
else:
    for a in ALPHAS[:-1]:
        check(f"formula = recursion, alpha = {a}", displacement(200, a), recursive(200, a), tol=1e-9)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for a in ALPHAS:
        ax.semilogx(N_FRAMES[1:], displacement(N_FRAMES[1:], a) * 100, label=rf"$\alpha={a}$")
    ax.axhline(BIAS * 100, color="0.4", ls="--")
    ax.set_xlabel("biased frames $n$"); ax.set_ylabel("mean displaced (cm)"); ax.legend(frameon=False)
    fig.tight_layout(); plt.show()
    print({a: round(float(displacement(2000, a)) * 100, 2) for a in ALPHAS})

# %% [markdown] solution
# Attenuation changes the rate and not the limit: for every $\alpha>0$ the mean ends displaced by the
# whole of $b$. Only $\alpha=0$, a threshold, bounds it. So the rule is not "never a threshold": it is that a
# threshold must be declared and justified, and the justification here is that the model has no coordinate
# for a bias shared across frames.
