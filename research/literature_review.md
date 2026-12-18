# Literature review (Dec 17, 2026): curricula and data selection for LLM fine-tuning

A subagent compiled this review. It checked every paper against its arXiv abstract page or an official
venue or DOI page. Notes:
- TaskPGM: the latest arXiv version is marked withdrawn by its authors.
- Mastering Rate and Clement et al. 2015: only the claims noted below were confirmed.

## 1. Learning-progress curricula after TSCL
- Graves et al. 2017, "Automated Curriculum Learning for Neural Networks", https://arxiv.org/abs/1704.03003.
  - Method: an Exp3.S bandit over tasks, rewarded by learning progress (prediction gain or complexity gain).
  - Result: on bAbI, most signals were about equal to or worse than uniform sampling. The paper concludes
    that uniform sampling over all tasks is a surprisingly strong baseline.
- Portelas et al. 2019, ALP-GMM, https://arxiv.org/abs/1910.07224.
  - Method: a Gaussian mixture fitted over (task parameters, absolute learning progress).
  - Result: beat random task sampling on BipedalWalker variants.
- Portelas et al. 2020, "Automatic Curriculum Learning For Deep RL: A Short Survey", https://arxiv.org/abs/2003.04664.
- Kanitscheider et al. 2021, learning-progress curriculum in Minecraft, https://arxiv.org/abs/2106.14876.
  - Method: learning progress is a fast exponential moving average of success probability minus a slow one.
  - Result: items reliably obtained, out of 107:
    - absolute (bidirectional) learning progress: 82
    - one-directional learning progress: 79
    - uniform sampling: 17, or about 70 with the best exploration bonus
- Clement et al. 2015, ZPDES, "Multi-Armed Bandits for Intelligent Tutoring Systems", https://arxiv.org/abs/1310.3174.
  - Method: a bandit rewarded by learning progress, restricted to a zone of proximal development.
- Willems et al. 2020, "Mastering Rate based Curriculum Learning", https://arxiv.org/abs/2008.06456.
  - Result: the abstract reports a mastering-rate teacher significantly outperforms learning-progress teachers.

## 2. Online data mixing for language models
- Xie et al. 2023, DoReMi, https://arxiv.org/abs/2305.10429.
  - Method: offline Group DRO on a small proxy model sets the domain weights.
  - Result: +6.5 points few-shot in pretraining.
- Albalak et al. 2023, ODM, https://arxiv.org/abs/2312.02406.
  - Method: an Exp3 bandit whose reward is the training loss.
  - Result: reached the next-best method's perplexity with 19% fewer steps.
- Mayee Chen et al. 2023, Skill-it, https://arxiv.org/abs/2307.14430.
  - Method: a skills graph of how training on one skill lowers loss on another.
  - Result: 13.6% lower target-skill loss in fine-tuning.
- Mayee Chen et al. 2024, Aioli, https://arxiv.org/abs/2411.05735. This is the key negative result.
  - Result: existing mixing methods often lose to stratified sampling. Wins over stratified sampling:
    DoReMi 3/6 settings, DoGE 1/6, Skill-it 5/6.
  - Aioli itself wins 6/6, but by only 0.27 perplexity points on average.
- Jiang et al. 2024, ADO, https://arxiv.org/abs/2410.11820.
  - Method: an online power-law fit to each domain's loss.
  - Result: gains under 1 point.
- Fan et al. 2023, DoGE, https://arxiv.org/abs/2310.15393.
  - Method: weights each domain by how well its gradient aligns with the target gradient.
- Qian Liu et al. 2024, RegMix, https://arxiv.org/abs/2407.01492.
  - Method: offline regression of performance on the mixture, using proxy models.
- Luo et al. 2024, Velocitune, https://arxiv.org/abs/2411.14318.
  - Method: reweights domains by learning velocity.
  - Result: MATH 11.1 → 11.7.
- Minghao Wu et al. 2024, Mixture-of-Skills, https://arxiv.org/abs/2406.08811.
  - Method: an RL-learned mixture over SFT datasets.
  - Result: +1.0 to +2.9 average points; with Llama-3-8B, MATH 9.5 → 11.4.

## 3. Curricula for LLM math reasoning
- Xiaoyin Chen et al. 2025, SEC, https://arxiv.org/abs/2505.14970.
  - Method: TSCL-like Boltzmann bandit over the 5 MATH levels with |advantage| as reward, under GRPO.
  - Result on MATH500: 3B: 0.668 random vs 0.672 SEC; 7B: 0.774 random vs 0.761 SEC.
- Zhenting Wang et al. 2025, DUMP, https://arxiv.org/abs/2504.09710.
  - Method: UCB on the sliding-window mean |advantage|.
  - Result: gains on logic puzzles; small on math.
- Foster et al. 2025, LILO, https://arxiv.org/abs/2502.12272.
  - Method: samples questions in proportion to p(1-p), the variance of success.
  - Result: up to 3x fewer steps on MATH and GSM8K.
- Shi et al. 2025, AdaRFT, https://arxiv.org/abs/2504.05520.
  - Method: an adaptive target difficulty.
  - Result: up to 2x less RL training time.
- Jia et al. 2025, "What Makes a Good Curriculum? ...", https://arxiv.org/abs/2510.19099.
  - Setting: SFT orderings for math.
  - Result: no strategy dominates; at most a few points, often under 2 or negative on MATH.
- Dong et al. 2023, SFT data composition, https://arxiv.org/abs/2310.05492.
  - Result: the total amount of data matters more than the mixing ratio.
- Tong et al. 2024, DART-Math, https://arxiv.org/abs/2407.13690. This is the source of our training data.

## 4. Bayesian and PGM approaches
- Corbett & Anderson 1994, Bayesian Knowledge Tracing, https://doi.org/10.1007/BF01099821.
  - Model: an HMM over skill mastery.
- Rafferty et al. 2016, "Faster Teaching via POMDP Planning", https://doi.org/10.1111/cogs.12290.
- Garivier & Moulines 2008, discounted and sliding-window UCB, https://arxiv.org/abs/0805.3415.
- Raj & Kalyani 2017, discounted Thompson sampling, https://arxiv.org/abs/1707.09727.
- Granmo & Berg 2010, sibling Kalman filters for non-stationary bandits, https://doi.org/10.1007/978-3-642-13033-5_21.
- West & Harrison 1997, Bayesian Forecasting and Dynamic Models, https://link.springer.com/book/10.1007/b98971.
- Urteaga & Wiggins 2018, Sequential Monte Carlo Bandits, https://arxiv.org/abs/1808.02933.
- Srinivas et al. 2010, GP-UCB, https://arxiv.org/abs/0912.3995.
- Bogunovic et al. 2016, time-varying GP bandits, https://arxiv.org/abs/1601.06650.
- Klink et al. 2021, a probabilistic interpretation of self-paced learning, https://arxiv.org/abs/2102.13176.
- Qu et al. 2025, MoPPS, https://arxiv.org/abs/2507.04632.
  - Method: a Beta-Bernoulli posterior per prompt, with Thompson sampling toward a success rate of 0.5.
  - Result: on MATH, average 48.6 → 51.8.
- Qianli Shen et al. 2025, BOTS, https://arxiv.org/abs/2510.26374.
  - Method: Bayesian online task selection for RL fine-tuning.
  - Result: 28-50% fewer steps.
- Zhiliang Chen et al. 2025, DUET, https://arxiv.org/abs/2502.00270.
  - Method: Bayesian optimization over fine-tuning mixtures.
- Chanda et al. 2025, TaskPGM, https://arxiv.org/abs/2507.12612.
  - Method: a Markov random field over tasks for SFT mixtures.
  - Note: the latest arXiv version is withdrawn.

## 5. Per-problem difficulty prediction for RL fine-tuning (checked Dec 17, 2026, from the arXiv HTML pages)
- Yun Qu et al. 2026, GPS, "Small Generalizable Prompt Predictive Models Can Steer Efficient RL Post-Training of
  Large Reasoning Models", https://arxiv.org/abs/2602.01970.
  - Method: a small generative model with a global latent context, trained by ELBO, over fixed prompt
    embeddings (WordLlama). Its prior depends on the training history. Greedy batch selection toward p = 0.5,
    plus a diversity term.
  - Result: MATH500 86.2 → 88.0 (DeepScaleR-1.5B), up to 2x faster than uniform.
  - Closest to a Kalman-filtered regression over embeddings, but with variational inference and no Thompson sampling.
- Xinyu Zhou et al. 2026, InSight, https://arxiv.org/abs/2603.01907.
  - Method: a Beta-Bernoulli posterior per problem, discounted toward the prior. Picks the top problems by a
    weighted mutual information score.
  - Result: MATH500 with Qwen3-0.6B, random 71.30 vs InSight 71.75. Up to about 2.2x faster.
- Zhaolin Gao et al. 2025, PCL, https://arxiv.org/abs/2510.01135.
  - Method: a value model of the policy's size predicts each prompt's expected reward; picks prompts with a
    prediction near 0.5.
  - Result: MATH500 GRPO vs PCL: Qwen3-8B-Base 86.4 vs 88.2, Qwen3-1.7B-Base 73.6 vs 73.8. 12x faster than
    filtering prompts by sampling answers.
- Ilia Mahrooghi et al. 2026, Goldilocks, https://arxiv.org/abs/2602.14868.
  - Method: a Qwen3-0.6B selector predicts the reward standard deviation sqrt(p(1-p)) from question text;
    epsilon-greedy selection.
  - Result: Qwen2.5-7B on OpenMathReasoning, GRPO 48.27% vs 52.61%.
- Aya El Mir et al. 2026, "Learning to Teach: Reinforcement-Learned Curricula for LLM Post-Training", NeurIPS
  2026 poster, https://neurips.cc/virtual/2026/180787 (abstract only, no arXiv version found).
  - Method: a policy-gradient teacher over difficulty buckets for SFT, rewarded by validation improvement.
  - Result: none yet; the abstract says experiments are ongoing.
- Takeaways:
  - On small models the final-accuracy gains from problem selection are small, at most a few tenths of a point.
  - Most claims are about speed: fewer steps or rollouts to reach the same accuracy.

## 6. Compute-aware problem selection for RL fine-tuning (checked Dec 18, 2026)
- Zheng et al. 2025, GRESO, "Act Only When It Pays: Efficient Reinforcement Learning for LLM Reasoning via
  Selective Rollouts", NeurIPS 2025, https://arxiv.org/abs/2506.02177.
  - Method: skips prompts before generating answers if they gave zero reward variance in earlier epochs, skipping
    probabilistically because about 20% of them become informative again.
  - Result: up to 2.4x faster rollouts and 2.0x faster training, no loss in accuracy (self-reported).
  - Closest to our per-problem teacher's effect (fewer no-gradient problems), with a per-problem history and no
    model shared across problems.
- Siwei Chen et al. 2026, QLPO, "Quadrant-weighted Sampling for Length-aware Policy Optimization", COLM 2026,
  https://arxiv.org/abs/2607.21793 (abstract only).
  - Uses answer length, but to resample answers within a group (short correct, long incorrect), not to choose
    problems. Reports 30-70% shorter answers with the same accuracy.
- Yangyang Ren et al. 2026, MaPP, https://arxiv.org/abs/2609.34990 (abstract only).
  - A Beta posterior per prompt, used both to denoise GRPO's advantage and to score prompts for selection. No
    length or token cost.
- In this search we found no method that divides a problem's learnability by its expected token cost, as our
  cost-aware teacher does.

## Implications for this project
- RL fine-tuning: the clearest wins come from success probability near 0.5 (LILO, MoPPS, BOTS). The gains
  are mostly in speed.
- Mixing data sources toward a target: transfer-aware teachers gain about 1-3 points.
- SFT over difficulty levels of one domain: the weakest evidence. Our null result agrees with this.
- Noise: 32 val problems at 40% accuracy give a standard deviation of about 8.7 points per measurement.
  This is far larger than the true change over 50 steps.
- Gap: no paper applies a Kalman or knowledge-tracing belief over student skill to LLM SFT curricula.
