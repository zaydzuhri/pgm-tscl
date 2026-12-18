"""Teachers for the TSCL reproduction on decimal addition (Matiisen et al., 2017).

Same structure and interface as ../teachers.py (the LLM version), so the two can be diffed:

  distribution() -> (N,) array     the action a_t for the next round (non-negative, sums to 1)
  update(scores, train_accuracy)   observe o_t, a (N,) array of per-task validation accuracies
                                   (the first call passes o_0, measured before training)

Batch POMDP formulation (Sec 2.2 / Appendix B): the action is a distribution over the N tasks, every
example of the next round's batches draws its task from it, and the observation is the per-task
validation accuracy after the round.

Where the paper and the authors' code (github.com/tambetm/TSCL, addition/addition_rnn_teacher.py)
disagree, we follow the code, since it produced the paper's figures:
  - Window: the code uses the regression slope directly as Q, with no moving average. That is
    alpha = 1 here (Q <- 1 * slope + 0 * Q); the window configs set it.
  - Sampling: the code has a use_abs switch (the paper's Figure 3 shows both); ../teachers.py always
    takes |reward|.
  - The code starts the previous score at 0 instead of measuring o_0. An untrained Student scores 0
    on every task, so this is the same thing.

Differences from ../teachers.py: no `proportional` teacher (there is no fixed dataset to be
proportional to; every problem is freshly generated), SamplingTeacher gets use_abs, and the manual
curricula of Zaremba & Sutskever (2014) are added as baselines.

Shapes: everything is a numpy vector of shape (N,) (one entry per task), except the regression
buffers noted in _slopes.

Paper notation: Q (expected return per task), alpha (EMA learning rate), tau (Boltzmann temperature),
K (buffer/window length), D (buffer of recent rewards).
"""
import os
from collections import deque

import numpy as np


class Teacher:
    needs_scores = True

    def __init__(self, num_tasks, seed=0, **unused_kwargs):
        if unused_kwargs:
            raise TypeError(f"{type(self).__name__} got unknown kwargs: {sorted(unused_kwargs)}")
        self.num_tasks = num_tasks
        self.random_generator = np.random.default_rng(seed)

    def distribution(self) -> np.ndarray:
        raise NotImplementedError

    def update(self, scores: np.ndarray, train_accuracy: float = None) -> None:
        pass

    def state(self) -> dict:
        """Extra info to log every round."""
        return {}


# ----------------------------------------------------------------------------- baselines
class UniformTeacher(Teacher):
    """p_i = 1/N, the 'uniform sampling of subtasks' baseline ("Curriculum uniform" in Figure 3)."""
    needs_scores = False

    def distribution(self):
        return np.full(self.num_tasks, 1.0 / self.num_tasks)


def manual_curriculum(name, num_tasks):
    """The hand-designed curricula of Zaremba & Sutskever (2014), as lists of distributions over tasks.
    Same lists as the authors' addition_rnn_curriculum.py; every curriculum ends with the uniform mix.
      naive:    only task k, for k = 1..N
      mixed:    uniform over tasks 1..k
      combined: half task k, half uniform over tasks 1..k (their best curriculum)"""
    uniform = [1.0 / num_tasks] * num_tasks
    if name == "naive":
        stages = [[1.0 if task == stage else 0.0 for task in range(num_tasks)] for stage in range(num_tasks)]
        return stages + [uniform]
    if name == "mixed":
        return [[1.0 / (stage + 1) if task <= stage else 0.0 for task in range(num_tasks)] for stage in range(num_tasks)]
    if name == "combined":
        stages = [[1.0 / (2 * (stage + 1)) + (0.5 if task == stage else 0.0) if task <= stage else 0.0
                   for task in range(num_tasks)] for stage in range(num_tasks)]
        return stages + [uniform]
    raise ValueError(f"unknown manual curriculum: {name}")


class ManualCurriculumTeacher(Teacher):
    """Follows a fixed list of distributions, moving to the next one once the Student's training accuracy
    in the last round (on the current distribution) exceeds `threshold`. "Curriculum combined" in Figure 3."""
    needs_scores = False

    def __init__(self, num_tasks, seed=0, curriculum="combined", threshold=0.99, **kwargs):
        super().__init__(num_tasks, seed, **kwargs)
        self.stages = [np.array(stage) for stage in manual_curriculum(curriculum, num_tasks)]
        self.threshold = threshold
        self.stage = 0

    def distribution(self):
        return self.stages[self.stage]

    def update(self, scores, train_accuracy=None):
        if train_accuracy is not None and train_accuracy > self.threshold and self.stage < len(self.stages) - 1:
            self.stage += 1

    def state(self):
        return {"stage": self.stage}


# ----------------------------------------------------------------------------- helpers
def _argmax_random_tie(values, random_generator):
    """Index of the largest value; ties are broken at random (at the start all Q are 0)."""
    return int(random_generator.choice(np.flatnonzero(values == values.max())))


def _epsilon_greedy(values, epsilon, random_generator):
    """Distribution with (1 - epsilon) mass on the best task and epsilon spread uniformly over all tasks."""
    probs = np.full(len(values), epsilon / len(values))
    probs[_argmax_random_tie(values, random_generator)] += 1.0 - epsilon
    return probs


def _slopes(timesteps, scores):
    """Linear-regression slope of each task's learning curve.
    timesteps: shape (m,), scores: shape (m, N) -> slopes: shape (N,)."""
    timesteps = np.asarray(timesteps, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    centered_timesteps = timesteps - timesteps.mean()
    denominator = (centered_timesteps ** 2).sum()
    if denominator == 0:
        return np.zeros(scores.shape[1])
    return centered_timesteps @ (scores - scores.mean(axis=0)) / denominator


class BanditTeacher(Teacher):
    """Shared machinery for Online/Naive/Window (non-stationary bandit, Sec 3.1):
    track an expected return Q per task with an exponentially weighted moving average
        Q <- alpha * r + (1 - alpha) * Q
    and choose the distribution from Q, or |Q| with use_abs (so tasks being forgotten get practiced too),
    with either epsilon-greedy or a Boltzmann distribution."""

    def __init__(self, num_tasks, seed=0, alpha=0.1, policy="greedy", epsilon=0.1, tau=4e-4,
                 use_abs=True, **kwargs):
        super().__init__(num_tasks, seed, **kwargs)
        assert policy in ("greedy", "boltzmann")
        self.alpha = alpha
        self.policy = policy
        self.epsilon = epsilon
        self.tau = tau
        self.use_abs = use_abs
        self.Q = np.zeros(num_tasks)

    def _policy(self):
        values = np.abs(self.Q) if self.use_abs else self.Q
        if self.policy == "greedy":
            return _epsilon_greedy(values, self.epsilon, self.random_generator)
        # Boltzmann: p(a) = exp(Q(a)/tau) / sum_i exp(Q(i)/tau)
        logits = values / self.tau
        exp_logits = np.exp(logits - logits.max())
        return exp_logits / exp_logits.sum()

    def _learn(self, reward):
        self.Q = self.alpha * np.nan_to_num(np.asarray(reward, dtype=np.float64)) + (1 - self.alpha) * self.Q

    def distribution(self):
        return self._policy()

    def state(self):
        return {"Q": self.Q.tolist()}


# ----------------------------------------------------------------------------- TSCL teachers
class OnlineTeacher(BanditTeacher):
    """Algorithm 5: reward r_t = o_t - o_{t-1}."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.previous_scores = None

    def update(self, scores, train_accuracy=None):
        scores = np.asarray(scores, dtype=np.float64)
        if self.previous_scores is not None:
            self._learn(scores - self.previous_scores)
        self.previous_scores = scores


class NaiveTeacher(BanditTeacher):
    """Algorithm 6: keep the same distribution for K rounds, then use the regression slope of
    those K scores as the reward."""

    def __init__(self, *args, K=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.K = K
        self.frozen_distribution = None
        self.D = []   # scores collected under the current frozen distribution

    def distribution(self):
        if self.frozen_distribution is None:
            self.frozen_distribution = self._policy()
        return self.frozen_distribution

    def update(self, scores, train_accuracy=None):
        if self.frozen_distribution is None:  # o_0 comes before any action was taken, so skip it
            return
        self.D.append(np.asarray(scores, dtype=np.float64))
        if len(self.D) == self.K:
            self._learn(_slopes(np.arange(self.K), self.D))
            self.D = []
            self.frozen_distribution = None


class WindowTeacher(BanditTeacher):
    """Algorithm 7: FIFO buffer of the last K score vectors and the timesteps they were recorded at;
    reward = regression slope of the learning curve over that window. The authors' code uses the slope
    directly (alpha = 1); the paper's pseudocode smooths it with alpha."""

    def __init__(self, *args, K=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = deque(maxlen=K)   # (timestep, scores) pairs
        self.timestep = 0

    def update(self, scores, train_accuracy=None):
        self.window.append((self.timestep, np.asarray(scores, dtype=np.float64)))
        self.timestep += 1
        if len(self.window) >= 2:
            timesteps, past_scores = zip(*self.window)
            self._learn(_slopes(timesteps, past_scores))


class SamplingTeacher(Teacher):
    """Algorithm 8 (inspired by Thompson sampling): keep the last K rewards per task, draw one per task,
    put (1 - epsilon) mass on the task with the largest sampled reward (or |sampled reward| with use_abs)
    and mix in epsilon-uniform."""

    def __init__(self, num_tasks, seed=0, K=10, epsilon=0.1, use_abs=False, **kwargs):
        super().__init__(num_tasks, seed, **kwargs)
        self.epsilon = epsilon
        self.use_abs = use_abs
        self.D = [deque(maxlen=K) for _ in range(num_tasks)]   # recent rewards per task
        self.previous_scores = None

    def distribution(self):
        # A task with no rewards yet gets sampled reward 1, so it gets tried (as in the paper).
        sampled_rewards = np.array([self.random_generator.choice(list(rewards)) if rewards else 1.0
                                    for rewards in self.D])
        values = np.abs(sampled_rewards) if self.use_abs else sampled_rewards
        return _epsilon_greedy(values, self.epsilon, self.random_generator)

    def update(self, scores, train_accuracy=None):
        scores = np.asarray(scores, dtype=np.float64)
        if self.previous_scores is not None:
            for rewards, reward in zip(self.D, np.nan_to_num(scores - self.previous_scores)):
                rewards.append(reward)
        self.previous_scores = scores


TEACHERS = {
    "uniform": UniformTeacher,
    "manual": ManualCurriculumTeacher,
    "online": OnlineTeacher,
    "naive": NaiveTeacher,
    "window": WindowTeacher,
    "sampling": SamplingTeacher,
}


def make_kalman_teacher(num_tasks, seed=0, **kwargs):
    """The Kalman (linear-Gaussian state-space) teacher of the LLM experiments, ../pgm_teachers.py, unchanged.
    Loaded from its file path so that the parent folder's teachers.py and data.py don't shadow this folder's."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pgm_teachers.py")
    spec = importlib.util.spec_from_file_location("pgm_teachers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LinearGaussianTeacher(num_tasks, seed=seed, **kwargs)


TEACHERS["kalman"] = make_kalman_teacher


def make_teacher(name, num_tasks, seed=0, **kwargs) -> Teacher:
    return TEACHERS[name](num_tasks, seed=seed, **kwargs)
