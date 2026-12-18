"""Bayesian teachers for Teacher-Student Curriculum Learning: the TSCL POMDP solved with a belief state.

TSCL (Matiisen et al. 2017) poses curriculum learning as a POMDP whose hidden state is the Student, but
its teachers are bandit heuristics on raw score changes. Here the Teacher keeps an explicit belief over
the hidden state with a linear-Gaussian state-space model (a Gaussian dynamic Bayesian network):

    hidden scores      s_{t+1} = s_t + m_t + D_t a_t + w_t     w_t ~ N(0, q_s I)
    learning gains     b_{t+1} = b_t + u_t                     u_t ~ N(0, q_b diag(r))     b_t = (m_t, D_t)
    observed scores    y_t     = s_t + e_t                     e_t ~ N(0, R_t),  R_t diagonal

  s_t (N,)   true score of each task (e.g. minus the validation loss, or accuracy, on that task)
  a_t (N,)   the action: the distribution over tasks used for the training batches of round t
  m_t (N,)   "shared trend": how much each task's score moves in a round whatever the batch is made of
             (with dynamics="trend" this is the only gain: TSCL's learning progress, i.e. the slope of each
             task's learning curve, but filtered instead of fitted on a window)
  D_t        the part of the score change that depends on the action:
               dynamics="diag": D = diag(d), d (N,): training on task j moves task j only
               dynamics="full": D (N, N): D[i, j] = extra change of task i per round spent fully on task j;
                                off-diagonal entries are transfer (positive) or interference (negative)
             Without shared_trend, m is dropped and D alone explains every change.
  R_t        observation noise: the sampling noise of the score estimate (e.g. p(1-p)/n for an accuracy
             on n validation problems), passed in by the caller, or a constant (use_score_variances=False)

The shared trend matters: early in finetuning every task improves whatever it is trained on. Without m,
that improvement is credited to the first task tried (D[:, j] for the j that was trained), and Thompson
sampling then keeps choosing it. With m, it goes into m, and D keeps its prior uncertainty until actions
are compared. This is a hierarchical prior: every column of the change matrix m 1^T + D shares m.

Inference is exact (Kalman filter: sum-product on a linear-Gaussian chain). Uncertainty about the gains
grows between rounds either by a random walk (q_b) or by component discounting (West & Harrison): the
predicted covariance of the trend block is divided by trend_discount < 1 and that of the action block by
action_discount, which forgets old evidence at a fixed rate whatever the scale of the scores. Scores get
random-walk noise q_s. The noise levels can be fitted by EM (E-step: Rauch-Tung-Striebel smoother; M-step:
closed form; with discounting, EM fits q_s and the observation-noise scale only).

Policy: Thompson sampling. The one-step objective is J = w^T s (w = task weights; uniform weights give the
paper's "sum of all task scores"), so the expected gain of a round on task j is w^T (m + D e_j); m is the
same for every j, so the value of task j is (w^T D)_j. With dynamics="trend" the value is |m_j| (TSCL's
absolute learning progress). By default one posterior sample is drawn per round and the round goes to that
sample's best task ("single"); "matching" uses the posterior probability that each task is best as the
action. Both are mixed with a small uniform floor.

Interface (same as teachers.py): distribution() -> (N,) action; update(scores, score_variances) observes o_t.

Shapes: N tasks, K = dimension of the gains b, D = N + K state dimension, M = Monte Carlo samples.
"""
import os

import numpy as np


class LinearGaussianTeacher:
    needs_scores = True
    uses_score_variances = True   # train.py passes the sampling variance of each score to update()

    def __init__(self, num_tasks, bucket_sizes=None, seed=0, dynamics="full", shared_trend=True,
                 objective_weights=None, prior_gain_std=0.05, action_scale=1.0, transfer_scale=1.0,
                 gain_drift_std=0.005, score_drift_std=0.01, trend_discount=None, action_discount=None,
                 observation_std=0.05,
                 use_score_variances=True, em_every=0, em_iterations=5, em_window=500,
                 floor=0.02, thompson="single", num_samples=1000, use_abs=False, warmup_rounds=0,
                 control_every=0, objective="progress", action="thompson", **unused_kwargs):
        if unused_kwargs:
            raise TypeError(f"LinearGaussianTeacher got unknown kwargs: {sorted(unused_kwargs)}")
        assert dynamics in ("full", "diag", "trend")
        assert thompson in ("single", "matching")
        assert objective in ("progress", "learnability")
        assert action in ("thompson", "proportional")
        assert action == "thompson" or objective == "learnability"
        # objective="progress": value of a task = expected gain of the objective (or |learning progress| for
        #                       dynamics="trend"), as described above.
        # objective="learnability": value of task j = p_j (1 - p_j) with p_j its predicted next score (a success
        #                       rate). For GRPO this is the variance of the reward, i.e. how much gradient signal a
        #                       problem of that task gives (problems always or never solved give none).
        self.objective = objective
        # action="thompson": the action follows the `thompson` setting below. action="proportional" (learnability
        #                       only): each task's probability is proportional to its posterior expected
        #                       learnability E[p_j (1 - p_j)], so the batch mixes all tasks that still give signal.
        self.action = action
        N = num_tasks
        self.num_tasks = N
        self.dynamics = dynamics
        self.has_trend = dynamics == "trend" or shared_trend
        self.random_generator = np.random.default_rng(seed)
        # Gains b = (m, action part). relative_gain_variance (K,) scales the prior and drift variance of each
        # entry: 1 for the shared trend m, action_scale^2 for the effect of training on a task on itself,
        # (action_scale * transfer_scale)^2 for its effect on other tasks.
        relative_variances = [np.ones(N)] if self.has_trend else []
        if dynamics == "diag":
            relative_variances.append(np.full(N, action_scale ** 2))
        elif dynamics == "full":
            is_diagonal = np.eye(N).reshape(-1, order="F") > 0                 # vec(D), column-major
            relative_variances.append(np.where(is_diagonal, action_scale ** 2, (action_scale * transfer_scale) ** 2))
        self.relative_gain_variance = np.concatenate(relative_variances)       # (K,)
        self.trend_dimension = N if self.has_trend else 0
        self.gain_dimension = len(self.relative_gain_variance)                  # K
        weights = np.ones(N) if objective_weights is None else np.asarray(objective_weights, dtype=np.float64)
        self.objective_weights = weights / weights.sum()                       # (N,) w
        self.prior_gain_variance = prior_gain_std ** 2
        self.gain_drift_variance = gain_drift_std ** 2                         # q_b
        self.score_drift_variance = score_drift_std ** 2                       # q_s
        # Component discounting (West & Harrison): if set, the predicted covariance of the trend block is divided
        # by trend_discount and that of the action block by action_discount, instead of adding q_b. The trend
        # changes fast (early transient), the action effects slowly, so they get different discount factors.
        self.trend_discount = trend_discount
        self.action_discount = action_discount
        self.discounting = trend_discount is not None or action_discount is not None
        self.default_observation_variance = observation_std ** 2               # used when no R_t is given
        self.use_score_variances = use_score_variances
        self.observation_scale = 1.0                                           # R_t is multiplied by this (learned by EM)
        self.em_every = em_every
        self.em_iterations = em_iterations
        self.em_window = em_window
        self.floor = floor
        self.thompson = thompson
        self.num_samples = num_samples
        self.use_abs = use_abs
        # Identifiability of the action effects D against the shared trend m: if one task is trained for many
        # rounds, only m + D[:, j] is identified, and the split drifts. Two remedies (experimental designs):
        #   warmup_rounds: uniform actions for the first rounds (the early transient is then credited to every
        #                  task equally instead of to the first task tried);
        #   control_every: every control_every-th round is uniform (a control round, as in an A/B test), so the
        #                  trend is measured under a fixed action and each task's effect is compared against it.
        self.warmup_rounds = warmup_rounds
        self.control_every = control_every
        self.round = 0
        # History, kept so EM can refit the noise levels.
        self.observations = []          # T arrays (N,) y_t (NaN = not observed)
        self.observation_variances = [] # T arrays (N,) R_t before scaling
        self.actions = []               # T - 1 arrays (N,) a_t, the action between observation t and t + 1
        self.last_action = None
        self.mean = None                # (D,) filtered posterior mean of z_t = [s_t; b_t]
        self.covariance = None          # (D, D)

    # ------------------------------------------------------------------------- model matrices
    def _control_matrix(self, action):
        """G(a): (N, K), the score change caused by the gains b under action a (s_{t+1} = s_t + G(a) b)."""
        N = self.num_tasks
        blocks = [np.eye(N)] if self.has_trend else []                 # m: applies whatever the action
        if self.dynamics == "diag":
            blocks.append(np.diag(action))                             # d_j a_j
        elif self.dynamics == "full":
            blocks.append(np.kron(action.reshape(1, N), np.eye(N)))    # (N, N*N): G vec(D) = D a for column-major vec
        return np.concatenate(blocks, axis=1)

    def _transition(self, action):
        """F_t: (D, D) with z_{t+1} = F_t z_t + noise."""
        N, K = self.num_tasks, self.gain_dimension
        transition = np.eye(N + K)
        transition[:N, N:] = self._control_matrix(action)
        return transition

    def _predict_covariance(self, transition, covariance):
        """Covariance of z_{t+1} given data up to t. Scores always get the random-walk noise q_s. Gains get
        either random-walk noise q_b, or component discounting (each block's covariance divided by its discount
        factor; cross terms by the square root of the product)."""
        N = self.num_tasks
        predicted = transition @ covariance @ transition.T
        score_noise = np.full(N, self.score_drift_variance)
        if not self.discounting:
            return predicted + np.diag(np.concatenate([score_noise, self.gain_drift_variance * self.relative_gain_variance]))
        inflation = np.concatenate([np.ones(N),                                               # scores: noise added below
                                    np.full(self.trend_dimension, 1 / (self.trend_discount or 1.0)),
                                    np.full(self.gain_dimension - self.trend_dimension, 1 / (self.action_discount or 1.0))])
        root = np.sqrt(inflation)                                                             # (D,)
        return predicted * np.outer(root, root) + np.diag(np.concatenate([score_noise, np.zeros(self.gain_dimension)]))

    def _initial_belief(self, first_observation, first_variance):
        """Prior over z_0: scores centred on the first observation, gains centred on 0."""
        score_mean = np.nan_to_num(first_observation, nan=0.5)
        score_variance = np.where(np.isnan(first_observation), 1.0, first_variance * self.observation_scale + 1e-10)
        mean = np.concatenate([score_mean, np.zeros(self.gain_dimension)])                                       # (D,)
        covariance = np.diag(np.concatenate([score_variance, self.prior_gain_variance * self.relative_gain_variance]))  # (D, D)
        return mean, covariance

    # ------------------------------------------------------------------------- inference
    def _kalman_step(self, mean, covariance, action, observation, observation_variance):
        """One predict (with the previous action) + correct (with y_t) step. Returns the filtered belief, and
        the predicted belief and transition (needed by the smoother)."""
        transition = None
        if action is not None:
            transition = self._transition(action)
            mean = transition @ mean                                                  # (D,)
            covariance = self._predict_covariance(transition, covariance)            # (D, D)
        predicted_mean, predicted_covariance = mean, covariance
        observed = ~np.isnan(observation)                                             # (N,) bool
        if observed.any():
            rows = np.flatnonzero(observed)                                           # H selects the observed scores
            innovation = observation[rows] - mean[rows]                               # (n,)
            innovation_covariance = covariance[np.ix_(rows, rows)] + np.diag(observation_variance[rows] * self.observation_scale)
            gain = np.linalg.solve(innovation_covariance, covariance[rows, :]).T     # (D, n) Kalman gain P H^T S^-1
            mean = mean + gain @ innovation
            covariance = covariance - gain @ covariance[rows, :]
            covariance = (covariance + covariance.T) / 2
        return mean, covariance, predicted_mean, predicted_covariance, transition

    def _filter(self, observations, variances, actions):
        """Kalman filter over a history: lists of filtered and predicted beliefs, and the transitions used."""
        mean, covariance = self._initial_belief(observations[0], variances[0])
        filtered, predicted, transitions = [(mean, covariance)], [(mean, covariance)], [None]
        for index in range(1, len(observations)):
            mean, covariance, predicted_mean, predicted_covariance, transition = self._kalman_step(
                mean, covariance, actions[index - 1], observations[index], variances[index])
            filtered.append((mean, covariance))
            predicted.append((predicted_mean, predicted_covariance))
            transitions.append(transition)
        return filtered, predicted, transitions

    def _smooth(self, filtered, predicted, transitions):
        """Rauch-Tung-Striebel smoother. Returns smoothed means, covariances and lag-one cross-covariances
        Cov(z_{t+1}, z_t | all data), the sufficient statistics of EM."""
        count = len(filtered)
        smoothed_means = [None] * count
        smoothed_covariances = [None] * count
        cross_covariances = [None] * count       # entry t: Cov(z_{t+1}, z_t), for t < count - 1
        smoothed_means[-1], smoothed_covariances[-1] = filtered[-1]
        for t in range(count - 2, -1, -1):
            filtered_mean, filtered_covariance = filtered[t]
            predicted_mean, predicted_covariance = predicted[t + 1]
            transition = transitions[t + 1]
            smoother_gain = np.linalg.solve(predicted_covariance, transition @ filtered_covariance).T   # (D, D) J_t
            smoothed_means[t] = filtered_mean + smoother_gain @ (smoothed_means[t + 1] - predicted_mean)
            smoothed_covariances[t] = filtered_covariance + smoother_gain @ (smoothed_covariances[t + 1] - predicted_covariance) @ smoother_gain.T
            cross_covariances[t] = smoothed_covariances[t + 1] @ smoother_gain.T
        return smoothed_means, smoothed_covariances, cross_covariances

    def fit_noise_by_em(self):
        """EM on the last em_window observations for the observation-noise scale, and (without discounting)
        the drift variances q_s and q_b. E-step: Kalman filter + RTS smoother. M-step: expected squared residuals."""
        start = max(0, len(self.observations) - self.em_window)
        observations = self.observations[start:]
        variances = self.observation_variances[start:]
        actions = self.actions[start:]
        if len(observations) < 5:
            return
        N = self.num_tasks
        for _ in range(self.em_iterations):
            filtered, predicted, transitions = self._filter(observations, variances, actions)
            means, covariances, cross = self._smooth(filtered, predicted, transitions)
            score_residual, gain_residual = 0.0, 0.0
            for t in range(len(observations) - 1):
                transition = transitions[t + 1]
                # E[(z_{t+1} - F z_t)(z_{t+1} - F z_t)^T]
                residual_mean = means[t + 1] - transition @ means[t]
                second_moment = (np.outer(residual_mean, residual_mean) + covariances[t + 1]
                                 - transition @ cross[t].T - cross[t] @ transition.T
                                 + transition @ covariances[t] @ transition.T)
                diagonal = np.diag(second_moment)
                score_residual += diagonal[:N].sum()
                gain_residual += (diagonal[N:] / self.relative_gain_variance).sum()
            transitions_count = len(observations) - 1
            self.score_drift_variance = max(score_residual / (transitions_count * N), 1e-12)
            if not self.discounting:
                self.gain_drift_variance = max(gain_residual / (transitions_count * self.gain_dimension), 1e-14)
            observation_ratio = []
            for t, (observation, variance) in enumerate(zip(observations, variances)):
                observed = ~np.isnan(observation)
                # E[(y - s)^2] / R: how much bigger the observation noise is than R_t
                expected_squared_error = (observation[observed] - means[t][:N][observed]) ** 2 + np.diag(covariances[t])[:N][observed]
                observation_ratio.extend(expected_squared_error / variance[observed])
            self.observation_scale = max(float(np.mean(observation_ratio)), 1e-4)
        # Re-filter the whole history with the new noise levels, to get the current belief.
        filtered, _, _ = self._filter(self.observations, self.observation_variances, self.actions)
        self.mean, self.covariance = filtered[-1]

    # ------------------------------------------------------------------------- Teacher interface
    def update(self, scores, score_variances=None, train_accuracy=None):
        """Observe o_t = scores (N,), with optional sampling variances (N,) of each score estimate."""
        observation = np.asarray(scores, dtype=np.float64)
        variance = (np.full(self.num_tasks, self.default_observation_variance)
                    if score_variances is None or not self.use_score_variances
                    else np.maximum(np.asarray(score_variances, dtype=np.float64), 1e-10))
        if self.mean is None:
            self.mean, self.covariance = self._initial_belief(observation, variance)   # o_0 is already in the prior
        else:
            self.actions.append(self.last_action)
            self.mean, self.covariance, _, _, _ = self._kalman_step(self.mean, self.covariance, self.last_action,
                                                                    observation, variance)
        self.observations.append(observation)
        self.observation_variances.append(variance)
        if self.em_every and len(self.observations) % self.em_every == 0:
            self.fit_noise_by_em()

    def _task_values(self, gain_samples):
        """Value of putting the next round on each task, for M samples of the gains b: (M, K) -> (M, N)."""
        N = self.num_tasks
        trend = gain_samples[:, :self.trend_dimension]                  # (M, N) or (M, 0)
        action_part = gain_samples[:, self.trend_dimension:]
        if self.dynamics == "trend":
            return np.abs(trend) if self.use_abs else trend             # TSCL's (absolute) learning progress
        if self.dynamics == "diag":
            return action_part * self.objective_weights                 # (M, N) w_j d_j
        matrices = action_part.reshape(-1, N, N, order="F")             # (M, N, N) D[i, j]
        return np.einsum("i,mij->mj", self.objective_weights, matrices)  # (M, N) (w^T D)_j

    def distribution(self):
        N = self.num_tasks
        self.round += 1
        is_control_round = self.control_every and self.round % self.control_every == 0
        if self.mean is None or self.round <= self.warmup_rounds or is_control_round:
            self.last_action = np.full(N, 1.0 / N)
            return self.last_action
        gain_mean = self.mean[N:]                                       # (K,)
        gain_covariance = self.covariance[N:, N:]                       # (K, K)
        # "single": one draw per round; the round goes to that draw's best task (standard Thompson sampling;
        # the action changes from round to round, which is what makes the effects of different tasks
        # identifiable). "matching": the action is the posterior probability that each task is best.
        num_samples = 1 if self.thompson == "single" and self.action == "thompson" else self.num_samples
        if self.objective == "learnability":
            # Sample the predicted next scores s_{t+1} = s_t + m_t (+ D a, ignored here) from the posterior.
            predictor = np.zeros((N, len(self.mean)))                                       # (N, D)
            predictor[:, :N] = np.eye(N)
            if self.has_trend:
                predictor[:, N:2 * N] = np.eye(N)
            predicted_mean = predictor @ self.mean                                          # (N,)
            predicted_covariance = predictor @ self.covariance @ predictor.T               # (N, N)
            eigenvalues, eigenvectors = np.linalg.eigh(predicted_covariance)
            square_root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))
            score_samples = np.clip(predicted_mean + self.random_generator.standard_normal((num_samples, N)) @ square_root.T, 0, 1)  # (M, N)
            learnability = score_samples * (1 - score_samples)                              # (M, N)
            if self.action == "proportional":
                probs = learnability.mean(axis=0) + 1e-12                                   # (N,) E[p (1 - p)]
                probs = (1 - self.floor) * probs / probs.sum() + self.floor / N
                self.last_action = probs
                return probs
            best = learnability.argmax(axis=1)                                              # (M,)
        else:
            eigenvalues, eigenvectors = np.linalg.eigh(gain_covariance)
            square_root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))             # (K, K)
            gain_samples = gain_mean + self.random_generator.standard_normal((num_samples, len(gain_mean))) @ square_root.T  # (M, K)
            best = self._task_values(gain_samples).argmax(axis=1)                           # (M,)
        probs = np.bincount(best, minlength=N) / num_samples                                # (N,)
        probs = (1 - self.floor) * probs + self.floor / N
        self.last_action = probs
        return probs

    def state(self):
        """Logged every round: posterior means of the scores and of each task's value, and the noise levels."""
        N = self.num_tasks
        if self.mean is None:
            return {}
        gain_mean = self.mean[N:]
        gain_std = np.sqrt(np.clip(np.diag(self.covariance)[N:], 0, None))
        values = self._task_values(gain_mean[None, :])[0]
        fields = {"score_mean": self.mean[:N].tolist(), "task_value": values.tolist(),
                  "observation_scale": self.observation_scale}
        if self.has_trend:
            fields["trend_mean"] = gain_mean[:N].tolist()
            fields["trend_std"] = gain_std[:N].tolist()
        fields.update(q_s=self.score_drift_variance)
        if not self.discounting:
            fields.update(q_b=self.gain_drift_variance)
        return fields


def hierarchical_regression_update(X, targets, noise, weight_mean, weight_covariance, offset_mean, offset_variance):
    """One Kalman step of the hierarchical linear-Gaussian regression y_i = x_i^T w + b_i + e_i, e_i ~ N(0, noise_i),
    from the m observed problems: X (m, d) their features, targets (m,) the y_i, noise (m,) the observation noise
    variances, offset_mean and offset_variance (m,) the current Gaussian posteriors of their b_i. The posterior
    correlation between w and the b_i is ignored. Returns the new weight_mean (d,), weight_covariance (d, d),
    offset_mean (m,) and offset_variance (m,)."""
    # Update w from y - b_hat, with b_i's remaining uncertainty and the noise as observation noise.
    innovation_covariance = X @ weight_covariance @ X.T + np.diag(offset_variance + noise)           # (m, m)
    gain = np.linalg.solve(innovation_covariance, X @ weight_covariance).T                         # (d, m)
    weight_mean = weight_mean + gain @ (targets - offset_mean - X @ weight_mean)
    weight_covariance = weight_covariance - gain @ X @ weight_covariance
    weight_covariance = (weight_covariance + weight_covariance.T) / 2
    # Update each b_i from its residual (a scalar Kalman step with the prior N(b_hat, s^2)).
    residual_variance = np.einsum("md,de,me->m", X, weight_covariance, X) + noise                   # (m,)
    residual = targets - X @ weight_mean                                                            # (m,)
    offset_gain = offset_variance / (offset_variance + residual_variance)                           # (m,)
    offset_mean = offset_mean + offset_gain * (residual - offset_mean)
    offset_variance = (1 - offset_gain) * offset_variance
    return weight_mean, weight_covariance, offset_mean, offset_variance


class ProblemRegressionTeacher:
    """Per-problem teacher for GRPO: each of the N train problems is its own task, and the teacher predicts every
    problem's success rate, including problems it has never seen, from problem features.

    Hierarchical linear-Gaussian model (a Bayesian linear regression whose weights drift over training):
        p_{i,t} = x_i^T w_t + b_i                    success rate of problem i at round t
        w_{t+1} = w_t + eta_t,  eta_t ~ N(0, q^2 I)  the student changes, so the regression drifts
        b_i ~ N(0, tau^2)                            problem i's own deviation, not explained by its features
        b_i <- b_i + delta_i, delta_i ~ N(self_effect, self_effect_std^2) after each round problem i is trained on
                                                     (the action effect: training on a problem raises its success rate)
        y_{i,t} = p_{i,t} + e_{i,t}                  observed success rate of n answers, e ~ N(0, p (1 - p) / n)
    x_i: an intercept, level x subject indicators and standardized extra features (`features_path`).

    Inference: exact Kalman filtering for w (dimension d). Each observed b_i has its own Gaussian posterior,
    updated from the residual y - x^T w; the posterior correlation between w and the b_i is ignored.
    Action (action="select"): the probability of problem i is proportional to its posterior expected learnability
    E[p_i (1 - p_i)] = mu_i (1 - mu_i) - sigma_i^2 (mu_i, sigma_i^2: predictive mean and variance), raised to
    `power` (1 = proportional; larger concentrates on the most informative problems), mixed with `floor`.
    The first `warmup_rounds` rounds are uniform.

    Action (action="allocate"), as in Knapsack RL (arXiv 2509.25849): the problems are drawn at random (uniform
    distribution), and the teacher instead chooses how many answers each drawn problem gets (`allocate`), from the
    same predicted success rates.

    Cost-aware selection (cost_aware=True): a second hierarchical regression of the same form, on the same features,
    predicts the mean log length (in tokens) of a problem's answers,
        l_{i,t} = x_i^T v_t + c_i,  v drifts like w,  c_i ~ N(0, length_problem_std^2),
        observed mean log length of n answers ~ N(l_{i,t}, length_noise_std^2 / n),
    so the expected tokens of one answer to problem i are prompt_tokens_i + exp(mu + sigma^2 / 2) (log-normal mean).
    The probability of problem i is then proportional to (E[p_i (1 - p_i)] / expected tokens_i)^power: the learning
    signal per generated token, the ratio by which a greedy knapsack ranks items under a token budget.
    With use_success_model=False (an ablation), it is proportional to (1 / expected tokens_i)^power: short problems
    first, whatever their success rate.

    Selection by Thompson sampling (selection="thompson"), instead of the power rule above: draw one sample of
    (w, b) (and of (v, c) if cost_aware) from the posterior, compute every problem's sampled learnability
    p_i (1 - p_i) (divided by its sampled tokens if cost_aware), and put the round on the `round_size` problems with
    the largest values. There is no power and no uniform floor: exploration comes from the posterior uncertainty.
    """
    needs_scores = True
    uses_score_variances = True

    def __init__(self, num_tasks, bucket_sizes=None, seed=0, features_path="", extra_features=("lengths",),
                 pca_dims=0, prior_weight_std=0.3, weight_drift_std=0.01, problem_std=0.3, self_effect=0.05,
                 self_effect_std=0.05, power=1.0, floor=0.1, warmup_rounds=1, action="select", cost_aware=False,
                 prior_log_length=6.0, length_problem_std=0.3, length_noise_std=0.5, max_completion_tokens=1024,
                 use_success_model=True, selection="power", round_size=32, **unused_kwargs):
        if unused_kwargs:
            raise TypeError(f"ProblemRegressionTeacher got unknown kwargs: {sorted(unused_kwargs)}")
        features = np.load(os.path.expandvars(features_path))
        assert len(features["level"]) == num_tasks, "the features must be for the same problems, in the same order"
        N = num_tasks
        cells = [f"{level}|{subject}" for level, subject in zip(features["level"], features["subject"])]
        cell_names = sorted(set(cells))
        columns = [np.ones((N, 1)), (np.array(cells)[:, None] == np.array(cell_names)[None, :]).astype(np.float64)]
        extras = []
        if "lengths" in extra_features:
            extras += [np.log(features["prompt_tokens"]), np.log(features["solution_tokens"])]
        if "solution_loss" in extra_features:
            extras.append(features["solution_loss"])
        if extras:
            extras = np.stack(extras, axis=1).astype(np.float64)
            columns.append((extras - extras.mean(0)) / extras.std(0))
        if pca_dims:
            embedding = features["embedding"].astype(np.float64)
            centered = embedding - embedding.mean(0)
            _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
            projected = centered @ right_vectors[:pca_dims].T
            columns.append(projected / projected.std(0))
        self.features = np.hstack(columns)                                    # (N, d) x_i
        d = self.features.shape[1]
        self.num_tasks = N
        self.random_generator = np.random.default_rng(seed)
        self.weight_mean = np.zeros(d)                                        # (d,) posterior mean of w
        self.weight_mean[0] = 0.5                                             # the intercept starts at p = 0.5
        self.weight_covariance = prior_weight_std ** 2 * np.eye(d)            # (d, d)
        self.weight_drift_variance = weight_drift_std ** 2
        self.problem_variance = problem_std ** 2                              # tau^2
        self.problem_mean = np.zeros(N)                                       # (N,) posterior mean of b_i
        self.problem_posterior_variance = np.full(N, self.problem_variance)   # (N,) posterior variance of b_i
        self.self_effect = self_effect
        self.self_effect_variance = self_effect_std ** 2
        self.power = power
        self.floor = floor
        self.warmup_rounds = warmup_rounds
        assert action in ("select", "allocate")
        self.action = action
        self.round = 0
        self.observed_problems = 0
        # Cost-aware selection: the regression of the mean log answer length (v, c_i) and the prompt lengths.
        self.uses_lengths = cost_aware
        assert selection in ("power", "thompson")
        self.selection = selection
        self.round_size = round_size
        assert use_success_model or cost_aware, "without the success model the action needs the length model"
        self.use_success_model = use_success_model
        if cost_aware:
            self.prompt_tokens = features["prompt_tokens"].astype(np.float64)                 # (N,)
            self.length_weight_mean = np.zeros(d)                                             # (d,) posterior mean of v
            self.length_weight_mean[0] = prior_log_length                                     # the intercept: about 400 tokens
            self.length_weight_covariance = prior_weight_std ** 2 * np.eye(d)                 # (d, d)
            self.length_weight_covariance[0, 0] = 1.0
            self.length_problem_mean = np.zeros(N)                                            # (N,) posterior mean of c_i
            self.length_problem_variance = np.full(N, length_problem_std ** 2)                # (N,) posterior variance of c_i
            self.length_noise_variance = length_noise_std ** 2
            self.max_completion_tokens = max_completion_tokens

    def predict(self):
        """Predictive mean and variance of every problem's success rate at the next round."""
        mean = self.features @ self.weight_mean + self.problem_mean                                  # (N,)
        weight_variance = np.sum((self.features @ self.weight_covariance) * self.features, axis=1)        # (N,) x_i^T Sigma x_i
        return mean, weight_variance + self.problem_posterior_variance

    def expected_tokens(self):
        """Expected tokens (prompt and answer) of one answer to every problem, shape (N,)."""
        log_length_mean = self.features @ self.length_weight_mean + self.length_problem_mean                     # (N,)
        log_length_variance = (np.sum((self.features @ self.length_weight_covariance) * self.features, axis=1)
                               + self.length_problem_variance)                                                  # (N,)
        answer_tokens = np.minimum(np.exp(log_length_mean + log_length_variance / 2), self.max_completion_tokens)
        return self.prompt_tokens + answer_tokens

    def update(self, scores, score_variances=None, log_lengths=None, answer_counts=None, **unused):
        """scores, score_variances: each problem's observed success rate this round and its binomial variance;
        log_lengths, answer_counts (cost_aware only): the mean log length of its answers and their number.
        NaN for problems not drawn this round."""
        scores = np.asarray(scores, dtype=np.float64)
        if getattr(self, "uses_lengths", False) and log_lengths is not None:
            # The length regression: drift, then a Kalman step from the observed mean log lengths.
            self.length_weight_covariance = self.length_weight_covariance + self.weight_drift_variance * np.eye(len(self.length_weight_mean))
            measured = np.flatnonzero(~np.isnan(log_lengths))
            if len(measured):
                (self.length_weight_mean, self.length_weight_covariance, self.length_problem_mean[measured],
                 self.length_problem_variance[measured]) = hierarchical_regression_update(
                    self.features[measured], np.asarray(log_lengths, dtype=np.float64)[measured],
                    self.length_noise_variance / np.asarray(answer_counts, dtype=np.float64)[measured],
                    self.length_weight_mean, self.length_weight_covariance,
                    self.length_problem_mean[measured], self.length_problem_variance[measured])
        # Predict: the weights drift.
        self.weight_covariance = self.weight_covariance + self.weight_drift_variance * np.eye(len(self.weight_mean))
        observed = np.flatnonzero(~np.isnan(scores))
        if len(observed) == 0:
            return
        self.observed_problems += len(observed)
        X = self.features[observed]                                                                 # (m, d)
        noise = np.asarray(score_variances, dtype=np.float64)[observed]                            # (m,) binomial
        (self.weight_mean, self.weight_covariance, self.problem_mean[observed],
         self.problem_posterior_variance[observed]) = hierarchical_regression_update(
            X, scores[observed], noise, self.weight_mean, self.weight_covariance,
            self.problem_mean[observed], self.problem_posterior_variance[observed])
        # The observed answers were sampled before the update that trains on them: apply the action effect.
        self.problem_mean[observed] += self.self_effect
        self.problem_posterior_variance[observed] += self.self_effect_variance

    def distribution(self):
        self.round += 1
        N = self.num_tasks
        # (getattr: teachers pickled in checkpoints of an older version have no action)
        if getattr(self, "action", "select") == "allocate" or self.round <= self.warmup_rounds or self.observed_problems == 0:
            self.last_action = np.full(N, 1.0 / N)
            return self.last_action
        if getattr(self, "selection", "power") == "thompson":
            self.last_action = self._thompson_action()
            return self.last_action
        mean, variance = self.predict()
        clipped = np.clip(mean, 0, 1)
        learnability = np.clip(clipped * (1 - clipped) - variance, 0, None) + 1e-6               # (N,) E[p (1 - p)]
        if not getattr(self, "use_success_model", True):
            learnability = np.ones(N)                                                            # (N,) ablation: length only
        if getattr(self, "uses_lengths", False):
            tokens = self.expected_tokens()                                                       # (N,)
            learnability = learnability / (tokens / tokens.mean())                               # (N,) per token, rescaled
        probs = learnability ** self.power
        probs = (1 - self.floor) * probs / probs.sum() + self.floor / N
        self.last_action = probs
        return probs

    def _sample_regression(self, weight_mean, weight_covariance, offset_mean, offset_variance):
        """One posterior sample of x_i^T w + b_i for every problem, shape (N,)."""
        eigenvalues, eigenvectors = np.linalg.eigh(weight_covariance)
        weights = weight_mean + eigenvectors @ (np.sqrt(np.clip(eigenvalues, 0, None)) * self.random_generator.standard_normal(len(weight_mean)))
        offsets = offset_mean + np.sqrt(offset_variance) * self.random_generator.standard_normal(len(offset_mean))
        return self.features @ weights + offsets

    def _thompson_action(self):
        """Uniform over the round_size problems with the largest sampled learnability (per sampled token)."""
        success = np.clip(self._sample_regression(self.weight_mean, self.weight_covariance, self.problem_mean,
                                                  self.problem_posterior_variance), 0, 1)              # (N,) sampled p_i
        value = success * (1 - success)                                                              # (N,)
        if getattr(self, "uses_lengths", False):
            log_length = self._sample_regression(self.length_weight_mean, self.length_weight_covariance,
                                                 self.length_problem_mean, self.length_problem_variance)  # (N,)
            value = value / (self.prompt_tokens + np.minimum(np.exp(log_length), self.max_completion_tokens))
        chosen = np.argsort(-value)[:self.round_size]
        probs = np.zeros(self.num_tasks)
        probs[chosen] = 1.0 / self.round_size
        return probs

    def allocate(self, problems, total_answers, unit, min_answers, max_answers):
        """Knapsack RL's budget allocation (arXiv 2509.25849, Sec. 4, Eq. 5): split `total_answers` answers among
        the drawn `problems` to maximize
            sum_i Value(N_i, p_i),  Value(N, p) = (1 - p^N - (1 - p)^N) * p (1 - p)^2
        subject to min_answers <= N_i <= max_answers, in multiples of `unit`. The first factor is the probability
        that the N answers include both a correct and a wrong one (a nonzero GRPO gradient); the second is the
        paper's first-order estimate of how much one update raises p (largest at p = 1/3). p_i is the predicted
        success rate (the paper uses the previous epoch's success rate; we train for less than one epoch).
        Value is concave in N, so giving units one at a time to the largest marginal gain is optimal.
        Returns the number of answers per problem, shape (len(problems),)."""
        mean, _ = self.predict()
        success = np.clip(mean[np.asarray(problems)], 0.01, 0.99)                    # (M,) predicted p_i
        info_gain = success * (1 - success) ** 2                                       # (M,)

        def value(answers):                                                            # (M,) -> (M,)
            return (1 - success ** answers - (1 - success) ** answers) * info_gain

        answers = np.full(len(problems), min_answers)                                  # (M,) N_i
        for _ in range((total_answers - answers.sum()) // unit):
            gains = value(answers + unit) - value(answers)                             # (M,) marginal values
            gains[answers + unit > max_answers] = -np.inf
            answers[np.argmax(gains)] += unit
        return answers

    def state(self):
        """Logged every round (small: the per-problem quantities are summarized)."""
        mean, variance = self.predict()
        state = {"weight_mean": np.round(self.weight_mean, 4).tolist(),
                 "predicted_mean": float(mean.mean()), "predicted_std": float(np.sqrt(variance).mean()),
                 "problems_observed": int(self.observed_problems)}
        if getattr(self, "uses_lengths", False):
            tokens = self.expected_tokens()
            state.update(expected_tokens_mean=float(tokens.mean()),
                         expected_tokens_under_action=float(tokens @ getattr(self, "last_action", np.full(len(tokens), 1 / len(tokens)))))
        return state


class GradientTransferTeacher:
    """TSCL over buckets, with the transfer between buckets observed through gradients (making the POMDP more
    observable by giving the teacher a low-dimensional view of the student's weights).

    TSCL's reward, the measured learning progress of a bucket, is far too noisy here: the success rate of a bucket
    changes by about 0.1 points per step, while one measurement has a standard error of several points. Its
    first-order prediction is cheap and much less noisy: one SGD step on a problem of bucket k changes the
    objective (expected reward) of bucket j by about lr * G_j . G_k, where G_k is the expected policy gradient of a
    problem of bucket k. So D_jk = G_j . G_k plays the role of TSCL's transfer matrix (how much training on k helps j).

    Observation: a fixed random projection ("sketch") of one layer's gradient for every answer (train_grpo.py,
    `gradient_sketch_*`); a problem's sketch is the sum over its answers. Inner products of sketches approximate
    inner products of the full layer gradients.
    State-space model (a local level model per bucket and sketch coordinate, all independent):
        G_{k,t+1} = G_{k,t} + eta,   eta ~ N(0, q^2 I)                   the student changes
        m_{k,t}   = mean sketch of this round's n_k problems of bucket k, ~ N(G_{k,t}, (r^2 / n_k) I)
    r^2: the spread of single-problem sketches around their bucket mean (estimated online, pooled over buckets);
    q^2 = drift * r^2; the prior is N(0, r^2 I). Inference: Kalman filtering.
    Action: a Thompson sample of all G_k gives the predicted improvement of the whole training distribution from
    one problem of bucket k,
        I_k = G_k . sum_j w_j G_j        (w_j: the share of bucket j in the training set),
    and the probabilities are proportional to max(I_k, 0)^power, mixed with `floor`. The first `warmup_rounds`
    rounds are uniform."""
    uses_gradients = True
    needs_scores = False

    def __init__(self, num_tasks, bucket_sizes, seed=0, drift=0.001, power=1.0, floor=0.1, warmup_rounds=2,
                 spread_discount=0.9, **unused_kwargs):
        if unused_kwargs:
            raise TypeError(f"GradientTransferTeacher got unknown kwargs: {sorted(unused_kwargs)}")
        self.num_tasks = num_tasks
        self.weights = np.asarray(bucket_sizes, dtype=np.float64) / np.sum(bucket_sizes)   # (N,) w_j
        self.random_generator = np.random.default_rng(seed)
        self.drift = drift
        self.power = power
        self.floor = floor
        self.warmup_rounds = warmup_rounds
        self.spread_discount = spread_discount
        self.mean = None                       # (N, D) posterior means of G_k (D known at the first update)
        self.variance = None                   # (N,) posterior variance per coordinate (the same for all coordinates)
        self.spread = None                     # r^2, per coordinate
        self.round = 0
        self.last_improvement = np.zeros(num_tasks)

    def update_gradients(self, problem_sketches, problem_buckets):
        """problem_sketches: {problem index: (D,) sketch summed over its answers}, for this round's problems;
        problem_buckets: (number of problems,) bucket of every problem."""
        if not problem_sketches:
            return
        problems = list(problem_sketches)
        sketches = np.stack([problem_sketches[problem] for problem in problems]).astype(np.float64)   # (P, D)
        buckets = np.asarray(problem_buckets)[problems]                                              # (P,)
        D = sketches.shape[1]
        counts = np.bincount(buckets, minlength=self.num_tasks)                                     # (N,) n_k
        sums = np.zeros((self.num_tasks, D))
        np.add.at(sums, buckets, sketches)
        means = sums / np.maximum(counts, 1)[:, None]                                               # (N, D) m_k
        # r^2: pooled within-bucket variance per coordinate, smoothed over rounds.
        residuals = sketches - means[buckets]                                                       # (P, D)
        degrees = np.sum(np.maximum(counts - 1, 0))
        if degrees > 0:
            spread = np.sum(residuals ** 2) / (degrees * D)
            self.spread = spread if self.spread is None else self.spread_discount * self.spread + (1 - self.spread_discount) * spread
        if self.spread is None:
            return
        if self.mean is None:
            self.mean = np.zeros((self.num_tasks, D))
            self.variance = np.full(self.num_tasks, self.spread)
        # Predict (drift), then update the observed buckets (scalar Kalman gain, the same for every coordinate).
        self.variance = self.variance + self.drift * self.spread
        observed = counts > 0
        observation_variance = self.spread / np.maximum(counts, 1)                                  # (N,)
        gain = np.where(observed, self.variance / (self.variance + observation_variance), 0.0)       # (N,)
        self.mean = self.mean + gain[:, None] * (means - self.mean)
        self.variance = (1 - gain) * self.variance

    def transfer(self, gradients=None):
        """D_jk = G_j . G_k from the posterior means (or the given gradients), shape (N, N)."""
        gradients = self.mean if gradients is None else gradients
        return gradients @ gradients.T

    def distribution(self):
        self.round += 1
        if self.round <= self.warmup_rounds or self.mean is None:
            return np.full(self.num_tasks, 1.0 / self.num_tasks)
        # Thompson sample of every G_k from its posterior.
        sample = self.mean + np.sqrt(self.variance)[:, None] * self.random_generator.standard_normal(self.mean.shape)
        improvement = self.transfer(sample) @ self.weights                                           # (N,) I_k
        self.last_improvement = improvement
        probs = np.clip(improvement, 0, None) ** self.power + 1e-12
        return (1 - self.floor) * probs / probs.sum() + self.floor / self.num_tasks

    def state(self):
        if self.mean is None:
            return {}
        transfer = self.transfer()
        norms = np.sqrt(np.maximum(np.diag(transfer), 1e-30))
        return {"improvement_sample": np.round(self.last_improvement / max(np.abs(self.last_improvement).max(), 1e-30), 4).tolist(),
                "gradient_norm": np.round(norms / norms.max(), 4).tolist(),
                "cosine": np.round(transfer / np.outer(norms, norms), 3).tolist(),
                "posterior_std_over_spread": float(np.sqrt(self.variance.mean() / self.spread)),
                "spread": float(self.spread)}
