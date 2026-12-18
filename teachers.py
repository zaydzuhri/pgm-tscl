"""Teachers for Teacher-Student Curriculum Learning (Matiisen et al., 2017).

We use the *batch* POMDP formulation (Sec 2.2 / Appendix B), the one suited to supervised learning:

  action      a_t : a probability distribution over the N task buckets; the next
                    `teacher_every` optimizer steps draw their batches from it.
  observation o_t : a vector of per-bucket scores measured after those steps
                    (per-bucket validation accuracy).
  reward      r_t : the change in scores (Online/Sampling) or the slope of the
                    per-bucket learning curve (Naive/Window).

Every teacher implements two methods:
  distribution() -> (N,) array     the action for the next round (non-negative, sums to 1)
  update(scores)                   observe o_t, a (N,) array (the first call passes o_0, measured before training)

Shapes: everything here is a numpy vector of shape (N,) (one entry per task: Q, scores, rewards,
probabilities), except the regression buffers noted in _slopes.

Baselines (no observation needed): `proportional` samples buckets by size, which is ordinary
shuffled finetuning; `uniform` gives every bucket equal mass. To add a new teacher, subclass
Teacher and register it in TEACHERS.

Paper notation kept as-is: Q (expected return per task), alpha (EMA learning rate), tau (Boltzmann
temperature), K (buffer/window length), D (buffer of recent rewards).
"""
import os
from collections import deque

import numpy as np


class Teacher:
    needs_scores = True

    def __init__(self, num_tasks, bucket_sizes, seed=0, **unused_kwargs):
        if unused_kwargs:
            raise TypeError(f"{type(self).__name__} got unknown kwargs: {sorted(unused_kwargs)}")
        self.num_tasks = num_tasks
        self.bucket_sizes = np.asarray(bucket_sizes, dtype=np.float64)
        self.random_generator = np.random.default_rng(seed)

    def distribution(self) -> np.ndarray:
        raise NotImplementedError

    def update(self, scores: np.ndarray) -> None:
        pass

    def state(self) -> dict:
        """Extra info to log every round."""
        return {}


# ----------------------------------------------------------------------------- baselines
class ProportionalTeacher(Teacher):
    """p_i ∝ |bucket_i|, which is plain i.i.d. finetuning on the whole training set."""
    needs_scores = False

    def distribution(self):
        return self.bucket_sizes / self.bucket_sizes.sum()


class UniformTeacher(Teacher):
    """p_i = 1/N, the 'uniform sampling of subtasks' baseline from the paper."""
    needs_scores = False

    def distribution(self):
        return np.full(self.num_tasks, 1.0 / self.num_tasks)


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
    and choose the distribution from |Q| (absolute value, so tasks being forgotten get practiced too)
    with either epsilon-greedy or a Boltzmann distribution."""

    def __init__(self, num_tasks, bucket_sizes, seed=0, alpha=0.1, policy="greedy", epsilon=0.1,
                 tau=4e-4, use_abs=True, **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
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
        self.Q = self.alpha * np.asarray(reward) + (1 - self.alpha) * self.Q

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

    def update(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if self.previous_scores is not None:
            self._learn(scores - self.previous_scores)
        self.previous_scores = scores


class TargetOnlineTeacher(BanditTeacher):
    """TSCL Online with a target: the reward of a round is the change in the target score w^T o (objective_weights
    w over the tasks' scores, e.g. 0 on tasks that are not part of the target), credited only to the task the round
    trained most (Graves et al. 2017 call this kind of reward target prediction gain). Q is signed, so tasks that
    make the target worse are avoided. Policy: epsilon-greedy on Q."""

    def __init__(self, *args, objective_weights=None, **kwargs):
        kwargs.setdefault("use_abs", False)
        super().__init__(*args, **kwargs)
        weights = np.ones(self.num_tasks) if objective_weights is None else np.asarray(objective_weights, dtype=np.float64)
        self.objective_weights = weights / weights.sum()                     # (N,)
        self.previous_scores = None
        self.trained_task = None

    def distribution(self):
        probs = self._policy()
        self.trained_task = int(np.argmax(probs))
        return probs

    def update(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if self.previous_scores is not None and self.trained_task is not None:
            reward = float(self.objective_weights @ (scores - self.previous_scores))
            self.Q[self.trained_task] = self.alpha * reward + (1 - self.alpha) * self.Q[self.trained_task]
        self.previous_scores = scores


class NaiveTeacher(BanditTeacher):
    """Algorithm 6: keep the same distribution for K rounds, then use the regression slope of
    those K scores as the reward."""

    def __init__(self, *args, K=5, **kwargs):
        super().__init__(*args, **kwargs)
        self.K = K
        self.frozen_distribution = None
        self.D = []   # scores collected under the current frozen distribution

    def distribution(self):
        if self.frozen_distribution is None:
            self.frozen_distribution = self._policy()
        return self.frozen_distribution

    def update(self, scores):
        if self.frozen_distribution is None:  # o_0 comes before any action was taken, so skip it
            return
        self.D.append(np.asarray(scores, dtype=np.float64))
        if len(self.D) == self.K:
            self._learn(_slopes(np.arange(self.K), self.D))
            self.D = []
            self.frozen_distribution = None


class WindowTeacher(BanditTeacher):
    """Algorithm 7: FIFO buffer of the last K score vectors and the timesteps they were recorded at;
    reward = regression slope of the learning curve over that window."""

    def __init__(self, *args, K=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = deque(maxlen=K)   # (timestep, scores) pairs
        self.timestep = 0

    def update(self, scores):
        self.window.append((self.timestep, np.asarray(scores, dtype=np.float64)))
        self.timestep += 1
        if len(self.window) >= 2:
            timesteps, past_scores = zip(*self.window)
            self._learn(_slopes(timesteps, past_scores))


class SamplingTeacher(Teacher):
    """Algorithm 8 (inspired by Thompson sampling): keep the last K rewards per task, draw one per task,
    put (1 - epsilon) mass on the task with the largest |sampled reward| and mix in epsilon-uniform."""

    def __init__(self, num_tasks, bucket_sizes, seed=0, K=10, epsilon=0.1, **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
        self.epsilon = epsilon
        self.D = [deque(maxlen=K) for _ in range(num_tasks)]   # recent rewards per task
        self.previous_scores = None

    def distribution(self):
        # A task with no rewards yet gets sampled reward 1, so it gets tried (as in the paper).
        sampled_rewards = np.array([self.random_generator.choice(list(rewards)) if rewards else 1.0
                                    for rewards in self.D])
        return _epsilon_greedy(np.abs(sampled_rewards), self.epsilon, self.random_generator)

    def update(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if self.previous_scores is not None:
            for rewards, reward in zip(self.D, scores - self.previous_scores):
                rewards.append(reward)
        self.previous_scores = scores


class FixedTeacher(Teacher):
    """A fixed mixture p given in the config (e.g. only easy or only hard levels), to measure how much
    any choice of mixture can change the result."""
    needs_scores = False

    def __init__(self, num_tasks, bucket_sizes, seed=0, probs=None, **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
        probs = np.asarray(probs, dtype=np.float64)
        assert probs.shape == (num_tasks,) and (probs >= 0).all() and probs.sum() > 0
        self.probs = probs / probs.sum()

    def distribution(self):
        return self.probs


class MovingWindowTeacher(Teacher):
    """Fixed curriculum over ordered buckets (e.g. levels 1 to 5): at training progress f in [0, 1] (round t of
    total_rounds), bucket k is sampled with probability proportional to exp(-(k - f (N - 1))^2 / (2 width^2)), so
    the window moves from the first bucket to the last. reverse=True moves it from the last to the first."""
    needs_scores = False

    def __init__(self, num_tasks, bucket_sizes, seed=0, total_rounds=100, width=1.0, reverse=False, **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
        self.total_rounds = total_rounds
        self.width = width
        self.reverse = reverse
        self.round = 0

    def distribution(self):
        progress = min(self.round / max(self.total_rounds - 1, 1), 1.0)
        self.round += 1
        center = (1 - progress if self.reverse else progress) * (self.num_tasks - 1)
        probs = np.exp(-(np.arange(self.num_tasks) - center) ** 2 / (2 * self.width ** 2))   # (N,)
        return probs / probs.sum()


class LearnabilityTeacher(Teacher):
    """Non-Bayesian learnability teacher (the ablation of the Kalman teacher with objective="learnability"):
    track each task's success rate p with an exponentially weighted moving average,
        p <- alpha * o + (1 - alpha) * p,
    and prefer tasks with a large p (1 - p), i.e. a large reward variance in GRPO. policy="greedy" puts
    1 - epsilon of the batch on the task with the largest p (1 - p) (epsilon-greedy, as in TSCL);
    policy="proportional" makes each task's probability proportional to p (1 - p), mixed with `floor`."""

    def __init__(self, num_tasks, bucket_sizes, seed=0, alpha=0.3, policy="greedy", epsilon=0.1, floor=0.02,
                 **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
        assert policy in ("greedy", "proportional")
        self.alpha = alpha
        self.policy = policy
        self.epsilon = epsilon
        self.floor = floor
        self.success_rate = None                     # (N,) EMA of the observed success rates

    def update(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if self.success_rate is None:
            self.success_rate = scores.copy()
        else:
            self.success_rate = self.alpha * scores + (1 - self.alpha) * self.success_rate

    def distribution(self):
        if self.success_rate is None:
            return np.full(self.num_tasks, 1.0 / self.num_tasks)
        learnability = np.clip(self.success_rate, 0, 1) * (1 - np.clip(self.success_rate, 0, 1))   # (N,)
        if self.policy == "greedy":
            return _epsilon_greedy(learnability, self.epsilon, self.random_generator)
        probs = learnability + 1e-12
        return (1 - self.floor) * probs / probs.sum() + self.floor / self.num_tasks

    def state(self):
        return {"success_rate": None if self.success_rate is None else self.success_rate.tolist()}


class ProblemBetaTeacher(Teacher):
    """Per-problem Beta-Bernoulli teacher for GRPO (teacher_unit="problem"), in the spirit of MoPPS (Qu et al. 2025):
    each problem i has an independent posterior Beta(alpha_i, beta_i) over its success rate, starting from Beta(1, 1).
    After a round, alpha_i += correct answers and beta_i += wrong answers; every round all posteriors are discounted
    toward the prior (alpha <- 1 + discount (alpha - 1), same for beta), because the student changes.
    Action (Thompson sampling): draw `pool_size` candidate problems uniformly at random (0 = all problems), draw a
    success rate for each from its posterior, and put the round's batch on the `round_size` candidates whose draw is
    closest to `target`, mixed with `floor`. Problems never seen are drawn from Beta(1, 1): this teacher cannot
    predict a problem it has not seen."""
    uses_counts = True

    def __init__(self, num_tasks, bucket_sizes, seed=0, discount=0.98, target=0.5, round_size=64, pool_size=256,
                 floor=0.05, **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
        self.alpha = np.ones(num_tasks)                  # (N,)
        self.beta = np.ones(num_tasks)                   # (N,)
        self.discount = discount
        self.target = target
        self.round_size = round_size
        self.pool_size = pool_size
        self.floor = floor

    def update(self, scores, counts=None, **unused):
        counts = np.asarray(counts, dtype=np.float64)                                    # (N,) answers this round
        successes = np.nan_to_num(np.asarray(scores, dtype=np.float64)) * counts       # (N,) correct answers
        self.alpha = 1 + self.discount * (self.alpha - 1) + successes
        self.beta = 1 + self.discount * (self.beta - 1) + (counts - successes)

    def distribution(self):
        candidates = (self.random_generator.choice(self.num_tasks, self.pool_size, replace=False) if self.pool_size
                      else np.arange(self.num_tasks))                                    # (P,)
        samples = self.random_generator.beta(self.alpha[candidates], self.beta[candidates])   # (P,) Thompson draws
        chosen = candidates[np.argsort(np.abs(samples - self.target))[:self.round_size]]
        probs = np.full(self.num_tasks, self.floor / self.num_tasks)
        probs[chosen] += (1 - self.floor) / self.round_size
        return probs

    def state(self):
        seen = (self.alpha + self.beta) > 2.01
        return {"problems_with_data": int(seen.sum())}


class SelfEvolvingCurriculumTeacher(Teacher):
    """SEC, Self-Evolving Curriculum (Xiaoyin Chen et al. 2025, arXiv 2505.14970): TSCL's non-stationary bandit
    adapted to GRPO. Each bucket (MATH level in the paper) is an arm with value Q(c), Q_0 = 0.
      reward  r_t(c) = mean |advantage| of the answers to this round's problems from bucket c (Eq. 3). With binary
                       rewards and GRPO's std-normalized advantages this is 2 p (1 - p) / std, largest at p = 0.5.
      update  Q_{t+1}(c) = alpha r_t(c) + (1 - alpha) Q_t(c)   (TD(0), Eq. 1; buckets with no problems this round
                       keep their value, which the paper leaves unspecified)
      action  p(c) = exp(Q_t(c) / tau) / sum_c' exp(Q_t(c') / tau)   (Boltzmann; each problem's bucket is drawn
                       from it, as in the paper)
    Paper settings for MATH: alpha = 0.2, tau = 1.0 (Qwen2.5-3B); alpha = 0.5, tau = 0.4 (7B). Q is updated after
    every GRPO step (teacher_every = 1)."""
    needs_scores = False
    uses_abs_advantages = True

    def __init__(self, num_tasks, bucket_sizes, seed=0, alpha=0.2, tau=1.0, **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
        self.alpha = alpha
        self.tau = tau
        self.values = np.zeros(num_tasks)                # (N,) Q

    def update(self, abs_advantages, **unused):
        abs_advantages = np.asarray(abs_advantages, dtype=np.float64)                 # (N,) r_t, NaN = no problems
        observed = ~np.isnan(abs_advantages)
        self.values[observed] = self.alpha * abs_advantages[observed] + (1 - self.alpha) * self.values[observed]

    def distribution(self):
        logits = self.values / self.tau
        probs = np.exp(logits - logits.max())
        return probs / probs.sum()

    def state(self):
        return {"values": np.round(self.values, 4).tolist()}


class ShortProblemsTeacher(Teacher):
    """Fixed curriculum without a model (the control for the cost-aware per-problem teachers): problem i is sampled
    with probability proportional to (1 / (prompt tokens + reference solution tokens))^power, mixed with `floor`.
    The token counts come from the problem features file; nothing is observed during training."""
    needs_scores = False

    def __init__(self, num_tasks, bucket_sizes, seed=0, features_path="", power=4.0, floor=0.05, **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
        features = np.load(os.path.expandvars(features_path))
        assert len(features["prompt_tokens"]) == num_tasks, "the features must be for the same problems, in the same order"
        tokens = (features["prompt_tokens"] + features["solution_tokens"]).astype(np.float64)   # (N,)
        probs = (tokens.mean() / tokens) ** power                                              # (N,)
        self.probs = (1 - floor) * probs / probs.sum() + floor / num_tasks

    def distribution(self):
        return self.probs


class ShortToLongTeacher(Teacher):
    """Fixed length curriculum without a model: the problems are sorted by prompt + reference solution tokens, and
    round t trains the next `round_size` problems in that order, from the shortest to the longest, then again from
    the shortest. With teacher_every = 1 and round_size = problems per step, every step trains exactly the next
    problems in the order, and every problem is trained once per pass."""
    needs_scores = False

    def __init__(self, num_tasks, bucket_sizes, seed=0, features_path="", round_size=32, **kwargs):
        super().__init__(num_tasks, bucket_sizes, seed, **kwargs)
        features = np.load(os.path.expandvars(features_path))
        assert len(features["prompt_tokens"]) == num_tasks, "the features must be for the same problems, in the same order"
        tokens = features["prompt_tokens"] + features["solution_tokens"]                     # (N,)
        self.order = np.argsort(tokens, kind="stable")                                       # (N,) shortest first
        self.round_size = round_size
        self.position = 0

    def distribution(self):
        window = self.order[np.arange(self.position, self.position + self.round_size) % self.num_tasks]
        self.position = (self.position + self.round_size) % self.num_tasks
        probs = np.zeros(self.num_tasks)
        probs[window] = 1.0 / self.round_size
        return probs

    def state(self):
        return {"position": int(self.position)}


TEACHERS = {
    "online_target": TargetOnlineTeacher,
    "moving_window": MovingWindowTeacher,
    "short_to_long": ShortToLongTeacher,
    "short_problems": ShortProblemsTeacher,
    "proportional": ProportionalTeacher,
    "sec": SelfEvolvingCurriculumTeacher,
    "problem_beta": ProblemBetaTeacher,
    "learnability": LearnabilityTeacher,
    "fixed": FixedTeacher,
    "uniform": UniformTeacher,
    "online": OnlineTeacher,
    "naive": NaiveTeacher,
    "window": WindowTeacher,
    "sampling": SamplingTeacher,
}


# Bayesian (state-space model) teachers; see pgm_teachers.py.
from pgm_teachers import GradientTransferTeacher, LinearGaussianTeacher, ProblemRegressionTeacher  # noqa: E402

TEACHERS["kalman"] = LinearGaussianTeacher
TEACHERS["problem_kalman"] = ProblemRegressionTeacher   # per-problem (train_grpo.py with bucket_by="problem")
TEACHERS["gradient_transfer"] = GradientTransferTeacher   # needs the gradient sketches of train_grpo.py


def make_teacher(name, num_tasks, bucket_sizes, seed=0, **kwargs) -> Teacher:
    return TEACHERS[name](num_tasks, bucket_sizes, seed=seed, **kwargs)
