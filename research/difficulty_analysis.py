"""How predictable is a problem's success rate before GRPO, and how much would picking problems by the prediction help?

Inputs: per-problem correct counts out of K sampled answers (eval_vllm.py --split train --per_problem_out) and
problem features (research/problem_features.py). Reports:
1. the distribution of correct answers out of K; a problem with 0 or K correct gives GRPO no gradient
2. cross-validated R^2 of ridge regressions predicting the success rate from feature sets, next to the noise
   ceiling (the R^2 of the true success rates, given the binomial noise of K samples)
3. among the 25% of held-out problems with the largest predicted p (1 - p), the fraction with 0 < correct < K
   ("informative"), compared with all problems
    python research/difficulty_analysis.py --counts results/success_rates/<model>_train.jsonl \
        --features results/success_rates/<model>_features.npz
"""
import argparse
import json

import numpy as np


def one_hot(labels):
    values = sorted(set(labels))
    return (np.array(labels)[:, None] == np.array(values)[None, :]).astype(np.float64)    # (n, number of values)


def cross_validated_predictions(features, targets, penalty, folds=5, seed=0):
    """Ridge regression with standardized features; returns out-of-fold predictions."""
    n = len(targets)
    fold_of = np.random.default_rng(seed).permutation(n) % folds                          # (n,)
    predictions = np.zeros(n)
    for fold in range(folds):
        train, test = fold_of != fold, fold_of == fold
        mean, std = features[train].mean(0), features[train].std(0) + 1e-8
        train_features = np.hstack([(features[train] - mean) / std, np.ones((train.sum(), 1))])   # (n_train, d + 1)
        test_features = np.hstack([(features[test] - mean) / std, np.ones((test.sum(), 1))])      # (n_test, d + 1)
        regularizer = penalty * np.eye(train_features.shape[1])
        regularizer[-1, -1] = 0                                                           # no penalty on the intercept
        weights = np.linalg.solve(train_features.T @ train_features + regularizer, train_features.T @ targets[train])
        predictions[test] = test_features @ weights
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--pca_dims", type=int, default=64)
    args = parser.parse_args()

    records = [json.loads(line) for line in open(args.counts)]
    correct = np.array([record["correct"] for record in records], dtype=np.float64)        # (n,)
    samples = records[0]["samples"]
    success_rate = correct / samples                                                       # (n,)
    features = np.load(args.features)
    assert len(features["level"]) == len(records)
    level, subject = features["level"], features["subject"]

    print(f"{len(records)} problems, {samples} answers each; mean success rate {success_rate.mean():.3f}")
    informative = (correct > 0) & (correct < samples)                                      # (n,) bool
    print(f"never solved {np.mean(correct == 0):.3f}, always solved {np.mean(correct == samples):.3f}, "
          f"informative {informative.mean():.3f}")
    for value in sorted(set(level)):
        mask = level == value
        print(f"  L{value}: n={mask.sum():5d} success rate {success_rate[mask].mean():.3f}  never {np.mean(correct[mask] == 0):.3f}  "
              f"always {np.mean(correct[mask] == samples):.3f}  informative {informative[mask].mean():.3f}")

    # Noise ceiling: Var(observed rate) = Var(true rate) + E[p (1 - p)] / K, so the best possible R^2 is
    # Var(true rate) / Var(observed rate). E[p (1 - p)] is estimated without bias by p_hat (1 - p_hat) K / (K - 1).
    noise_variance = np.mean(success_rate * (1 - success_rate) * samples / (samples - 1)) / samples
    ceiling = 1 - noise_variance / success_rate.var()
    print(f"\nnoise ceiling on R^2 (binomial noise of {samples} samples): {ceiling:.3f}")

    embedding = features["embedding"].astype(np.float64)
    centered = embedding - embedding.mean(0)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    embedding_pca = centered @ right_vectors[:args.pca_dims].T                              # (n, pca_dims)
    lengths = np.log(np.stack([features["prompt_tokens"], features["solution_tokens"]], 1).astype(np.float64))
    level_subject = one_hot([f"{a}|{b}" for a, b in zip(level, subject)])
    feature_sets = {
        "level": one_hot(level),
        "level x subject": level_subject,
        "level x subject + lengths": np.hstack([level_subject, lengths]),
        "level x subject + lengths + solution loss": np.hstack([level_subject, lengths, features["solution_loss"][:, None]]),
        f"level x subject + embedding PCA {args.pca_dims}": np.hstack([level_subject, embedding_pca]),
        "all of the above": np.hstack([level_subject, lengths, features["solution_loss"][:, None], embedding_pca]),
        f"embedding (full, {embedding.shape[1]} dims) + all": np.hstack([level_subject, lengths, features["solution_loss"][:, None], embedding]),
    }
    top = int(0.25 * len(records))
    print(f"\n{'features':52s} {'R^2':>6s}  informative among top 25% by predicted p(1-p)")
    print(f"{'(all problems)':52s} {'':>6s}  {informative.mean():.3f}")
    for name, matrix in feature_sets.items():
        best = None
        for penalty in (1.0, 10.0, 100.0, 1000.0, 10000.0):
            predictions = cross_validated_predictions(matrix, success_rate, penalty)
            r_squared = 1 - np.mean((success_rate - predictions) ** 2) / success_rate.var()
            if best is None or r_squared > best[0]:
                best = (r_squared, predictions, penalty)
        r_squared, predictions, penalty = best
        clipped = np.clip(predictions, 0, 1)
        chosen = np.argsort(-(clipped * (1 - clipped)))[:top]
        print(f"{name:52s} {r_squared:6.3f}  {informative[chosen].mean():.3f}   (ridge penalty {penalty:g})")


if __name__ == "__main__":
    main()
