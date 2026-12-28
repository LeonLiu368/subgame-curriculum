# Automatic curriculum learning for RL agents and for RL fine-tuning of LLMs (classic work plus 2023-2026)

Scope note: the direction under review is an LLM that breaks a hard game (for example NetHack) into short, validated sub-tasks with difficulty knobs. Those sub-tasks run as an adaptive curriculum that keeps each task near a 10-40% pass rate. The learner is Qwen3.5-9B (SFT, then RL), and it is tested on the hard game and on a game that was never broken down.

Sourcing:
- Unless marked otherwise, each finding comes from the arXiv abstract page (fetched directly) or from the arXiv HTML full text (read with a fetch tool).
- "[snippet only]" means the claim came from a search-result summary and the paper itself was not opened.
- "[fetch-tool summary]" means the numbers came from a fetch tool that summarised the HTML full text. They are more reliable than snippets but should be checked against the PDF before anyone quotes them.

## Q1. Unsupervised environment design (UED) and level replay: PAIRED, PLR, Robust PLR, ACCEL, POET/Enhanced POET, minimax regret

### Takeaway
UED methods put the training levels at the agent's frontier by scoring them on regret or a proxy for it. They beat domain randomisation on zero-shot transfer in MiniGrid, BipedalWalker and Procgen. But the regret proxies in practice track success rate more than learnability. Minimax regret can stall. On the hard, open-ended games closest to this direction (NetHack, Craftax), existing UED and ACL methods have not made material progress.

### Cited Findings
**Foundations**
- **PAIRED (2020)** introduced UED. Developers give an environment with free parameters, and an adversary picks those parameters to maximise *regret*: the antagonist's return minus the protagonist's return. The paper names two failure modes it fixes. Domain randomisation "cannot generate structure or adapt the difficulty." Plain minimax adversaries produce "worst-case environments that are often unsolvable." PAIRED is reported to give higher zero-shot transfer to novel environments (the abstract gives no numbers) — [Dennis et al., arXiv 2012.02096](https://arxiv.org/abs/2012.02096)
- **Prioritized Level Replay (PLR, 2020)** replays procedurally generated levels with high estimated future learning potential, scored by TD-error. This produces "an emergent curriculum of increasingly difficult levels." On Procgen it matched the previous state of the art in test return. Combined with the previous best method, it raised the state of the art "to over 76% improvement in test return relative to standard RL baselines" — [Jiang et al., arXiv 2010.03934](https://arxiv.org/abs/2010.03934)
- **Robust PLR / PLR⊥ (Replay-Guided Adversarial Environment Design, 2021)** recasts PLR as UED inside a "Dual Curriculum Design" framework, of which PAIRED and PLR are special cases. The result runs against intuition: if the agent does *not* update its policy on uncurated random levels (it trains on less data), convergence to a minimax-regret Nash equilibrium improves. PLR⊥ also gives better out-of-distribution zero-shot transfer — [Jiang et al., arXiv 2110.02439](https://arxiv.org/abs/2110.02439)
- **ACCEL (2022)** combines regret-based replay with evolutionary *edits* to levels, so curricula "start simple but become increasingly complex" [fetch-tool summary of full text] — [Parker-Holder et al., arXiv 2203.01302](https://arxiv.org/abs/2203.01302) / [HTML](https://arxiv.org/html/2203.01302):
  - Zero-shot on MiniGrid PerfectMazeLarge (51×51): ACCEL 53% solved vs PLR 25%. Other methods fail. 80.2% probability of improvement over PLR on the aggregate maze test.
  - BipedalWalker solved rates, ACCEL vs PLR vs ALP-GMM: Stump 0.44 / 0.04 / 0.07; Hardcore 0.65 / 0.21 / 0.20; Roughness 0.73 / 0.23 / 0.13; Stairs 0.12 / 0.02 / 0.01.
  - Lava grid with 20 tiles: ACCEL 0.35 vs PLR 0.15-0.25.
  - Compute: one GPU. About 2.07B environment steps on BipedalWalker, which the paper puts at under 0.5% of POET's use. The introduction says "less than 0.05%", so the paper contradicts itself.
  - Stated limitations: larger design spaces may need explicit diversity pressure, and starting from a trivial base case is not always possible.
- **POET (2019)** pairs environment generation with agent optimisation across a population and lets solutions transfer between environments ("stepping stones"). It solves challenges that neither direct optimisation nor a direct-path curriculum can solve — [Wang et al., arXiv 1901.01753](https://arxiv.org/abs/1901.01753). **Enhanced POET (2020)** adds a domain-general novelty measure (PATA-EC), cheaper transfer heuristics, a more flexible environment encoding (CPPN), and a measure of open-endedness (ANNECS) — [Wang et al., arXiv 2003.08536](https://arxiv.org/abs/2003.08536)

**Known problems with regret-based UED**
- **Regret stagnation.** Once the agent reaches its regret bound on every level, a minimax-regret adversary keeps sampling only levels where regret cannot drop further, and "learning stagnates." The paper proposes the BLP refinement and the ReMiDi algorithm — [Beukman et al., arXiv 2402.12284](https://arxiv.org/abs/2402.12284)
- **Regret proxies track success, not learnability.** The proxies (MaxMC, positive value loss) "do not correlate with regret but with success rate," so much of the experience comes from levels the agent has already mastered. Sampling for Learnability (SFL) instead trains on levels with high p(1−p) and beats PLR, ACCEL and DR on MiniGrid, JaxNav and XLand-Minigrid under a CVaR-style adversarial evaluation — [Rutherford et al., NeurIPS 2024, arXiv 2408.15099](https://arxiv.org/abs/2408.15099). Buffer statistics [fetch-tool summary]:
  - PLR (PVL): learnability 0.01, success 0.85
  - ACCEL (MaxMC): learnability 0.01, success 0.97
  - SFL: learnability 0.22, success 0.59
  - The maximum possible learnability is 0.25.
  - Stated limitation: the paper covers only "deterministic, binary outcome domains" — [HTML](https://arxiv.org/html/2408.15099)
- **Distribution shift hurts zero-shot generalisation.** UED methods "can significantly shift the training distribution, which translates to low ZSG performance." DRED instead grounds level generation in a generative model of the real level distribution — [Garcin et al., arXiv 2402.03479](https://arxiv.org/abs/2402.03479)

**Hard games (NetHack / MiniHack / Craftax)**
- MiniHack is a sandbox built from NetHack entities and dynamics, with a description language for new levels. It is meant explicitly for problems including "unsupervised environment design" — [Samvelyan et al., arXiv 2109.13202](https://arxiv.org/abs/2109.13202)
- Craftax (a JAX Crafter with NetHack-like extensions): "existing methods including global and episodic exploration, as well as unsupervised environment design fail to make material progress on the benchmark" — [Matthews et al., arXiv 2402.16801](https://arxiv.org/abs/2402.16801)
- Syllabus has "the first examples of automatic curriculum learning in NetHack and Neural MMO" and finds "evidence that existing methods do not directly transfer to complex new environments" — [Sullivan et al., arXiv 2411.11318](https://arxiv.org/abs/2411.11318)
- Kinetix uses SFL-style procedural generation of tens of millions of 2D physics tasks to train a general agent. The agent zero-shot solves unseen human-designed environments and fine-tunes better than training from scratch — [Matthews et al., arXiv 2410.23208](https://arxiv.org/abs/2410.23208)
- LLM agents on NetHack are still near the floor. In BALROG, the best model (o1-preview) reached about 1.5% average NetHack progression on the 0-100 progression metric (1.57% in Sec. 4.1) [fetch-tool summary] — [Paglieri et al., arXiv 2411.13543](https://arxiv.org/abs/2411.13543)
- A 2026 study (CodeHack) gives NetHack LLM agents code-based skills and reports:
  - zero-shot, skills "nearly triple game progression" and cut inference cost per episode by 86%
  - in RL, a "7.2x larger average gain in dungeon level" than agents acting on primitive actions

  It works by abstracting the action space, not by a curriculum — [arXiv 2609.31076](https://arxiv.org/abs/2609.31076)

### Inferences
- Regret and learnability scoring is the right family of *selection* rules for this direction. The 2024 evidence (SFL) says to measure learnability directly as p(1−p) from repeated rollouts rather than using value-loss proxies. An LLM agent with binary sub-task verifiers fits SFL's "binary outcome" assumption well.
- Classical UED has never shown progress on full NetHack or Craftax. A decomposition-plus-curriculum result on NetHack would therefore be new, but the priors say it is hard. The Syllabus and Craftax negative results are the main counter-evidence to address.
- ACCEL's "edit a level to make it slightly harder" maps directly onto "turn a difficulty knob on an LLM-written sub-task." ACCEL is the closest classical analogue of the knob mechanism.

### Gaps
- I did not find the per-method numbers for PAIRED or PLR on MiniHack (MiniHack's UED section), or for UED on Craftax. Only the abstract-level statements above.
- I did not get exact numbers from Syllabus's NetHack ACL experiment (abstract only).
- PAIRED's zero-shot maze numbers were not extracted (abstract only).

## Q2. Learning-progress and teacher-student curricula (TSCL, ALP-GMM, Goal GAN, MAGELLAN, OMNI), coaching agents, and ZPD-style difficulty matching

### Takeaway
Learning-progress (LP) teachers pick the tasks where the student's competence is changing fastest. That covers both the steepest learning and forgetting. They beat uniform sampling and can match hand-designed curricula. The newest line (OMNI, OMNI-EPIC, MAGELLAN) uses foundation models either to judge "interestingness" or to predict LP across very large goal spaces. Even so, the LLM-agent evidence comes from small models and toy text worlds.

### Cited Findings
- **Teacher-Student Curriculum Learning (2017)** treats the teacher as a bandit over sub-tasks. It samples sub-tasks where the slope of the learning curve is highest, and it also resamples tasks whose performance is dropping (forgetting). It matched or beat hand-crafted curricula. It solved a Minecraft maze that "could not be solved at all when training directly." Learning was "an order of magnitude faster than uniform sampling of subtasks" — [Matiisen et al., arXiv 1707.00183](https://arxiv.org/abs/1707.00183)
- **ALP-GMM (2019)** treats curriculum as a continuous bandit over environment parameters. It fits a Gaussian mixture to *absolute* learning progress and is studied for robustness to the share of unlearnable environments, on parameterised BipedalWalker — [Portelas et al., arXiv 1910.07224](https://arxiv.org/abs/1910.07224)
- **Goal GAN (2017)** trains an adversarial generator to propose goals "always at the appropriate level of difficulty". The goals are those of intermediate success probability, which makes Goal GAN an early ZPD-style rule — [Florensa et al., arXiv 1705.06366](https://arxiv.org/abs/1705.06366)
- The ACL survey frames ACL as shaping learning trajectories "with tasks adapted to their capacities" for sample efficiency, exploration, generalisation and sparse rewards — [Portelas et al., arXiv 2003.04664](https://arxiv.org/abs/2003.04664)
- **OMNI (2023)** argues that LP alone leaves "countless learnable yet uninteresting tasks." It uses a foundation model as a "model of interestingness" and beats both uniform and LP-only task selection — [Zhang et al., arXiv 2306.01711](https://arxiv.org/abs/2306.01711). **OMNI-EPIC (2024)** has foundation models write the *code* for environments and reward functions for the next learnable and interesting task — [Faldor et al., arXiv 2405.15568](https://arxiv.org/abs/2405.15568)
- **MAGELLAN (2025)** has the LLM agent learn to predict its own competence (a metacognitive LP estimate) across goals, using the semantic similarity between goals [fetch-tool summary] — [Gaven et al., arXiv 2502.07709](https://arxiv.org/abs/2502.07709) / [HTML](https://arxiv.org/html/2502.07709):
  - Setting: the Little-Zoo text world, about 19.5M goals of which about 80% are impossible. The model is Flan-T5 248M.
  - With 25k goals it is the only method without expert groups to reach at least 90% success in every category.
  - Error predicting success on unseen goals (MAE): 0.11, vs 0.53 for Online-ALP and 0.09 for expert-grouped ALP.
- **EnvGen (2024)** is the closest classical-agent precedent to "LLM decomposes the game" [abstract]. An LLM is given the task description and the simulator's objectives and generates environment configurations (terrain, starting items). It then adapts them over training, using the agent's per-skill performance as feedback, to target weak skills. Results:
  - In Crafter and Heist, a small RL agent trained with EnvGen beats a GPT-4 agent.
  - It learns long-horizon tasks faster.
  - LLM-adapted environments "outperform curriculum learning approaches".
  - It needs only about 4 LLM calls in total — [Zala et al., arXiv 2403.12014](https://arxiv.org/abs/2403.12014)
- **Eurekaverse (2024)** is described as "an unsupervised environment design algorithm that uses LLMs" to write progressively harder environment code, applied to quadruped parkour. It transfers to the real world and beats human-designed courses — [Liang et al., arXiv 2411.01775](https://arxiv.org/abs/2411.01775)

### Inferences
- The ZPD idea in the direction maps onto two estimable quantities:
  - an intermediate pass rate (Goal GAN, SFL)
  - a change in pass rate (TSCL, ALP-GMM, MAGELLAN)

  TSCL's handling of forgetting (resampling tasks whose score falls) matters for a pipeline whose sub-tasks share skills with the full game.
- MAGELLAN suggests a cheap way to cover thousands of LLM-generated sub-task variants: predict per-task success from task text instead of spending rollouts on every one.
- OMNI's point applies to LLM-generated sub-tasks. A pass-rate band alone will admit trivial variants, so diversity or interestingness pressure is needed. SPADE (Q5) shows this collapse directly.

### Gaps
- I found no study of a *coaching agent* (an LLM teacher that edits tasks or gives hints in response to a learner's failures) for multi-turn game play beyond EnvGen/WebRL-style regeneration.
- No exact numbers were extracted for OMNI or OMNI-EPIC (abstract only).

## Q3. Curricula for RL on LLMs (2024-2026): difficulty filtering, online data selection, self-evolving and self-play curricula, multi-turn agent curricula

### Takeaway
In single-turn RLVR, keeping prompts of intermediate difficulty is now standard and well grounded:
- Under GRPO, a prompt solved 0% or 100% of the time gives zero gradient.
- Expected improvement is lower-bounded by the variance of success.
- The resulting gains are large (DAPO: +8 AIME points from dynamic sampling alone).

Self-play "challenger-solver" systems (Absolute Zero, R-Zero, SPICE, SQLM) generate tasks at about a 50% pass rate but degrade over iterations unless grounded. Multi-turn agent curricula are thinner: WebRL, PAPRIKA, AgentGym-RL horizon scheduling, and 2026 environment-evolution work for terminal agents.

### Cited Findings
**Difficulty filtering and online selection (single-turn RLVR)**
- **DAPO dynamic sampling** oversamples prompts and drops those whose group accuracy is 0 or 1, because a uniform group reward gives zero advantage and so zero gradient. AIME24 ablation on Qwen2.5-32B: naive GRPO 30 → +overlong filtering 36 → +clip-higher 38 → +soft overlong punishment 41 → +token-level loss 42 → **+dynamic sampling 50**, the largest single gain. The paper says fewer steps are needed despite more generation [fetch-tool summary] — [Yu et al., arXiv 2503.14476](https://arxiv.org/abs/2503.14476) / [HTML](https://arxiv.org/html/2503.14476)
- **Online Difficulty Filtering (2025)** proves that "expected policy improvement is lower-bounded by the variance of task-level success probabilities," so intermediate difficulty maximises learning. Balanced filtering gives "up to +12% gains in less than half the training steps of standard GRPO" — [Bae et al., arXiv 2504.03380](https://arxiv.org/abs/2504.03380)
- **Learning to Reason at the Frontier of Learnability (2025)** carries SFL over to LLM RL. With PPO and VinePPO on two datasets, many questions are solved by all attempts or by none. Prioritising questions with high success variance "consistently boosts training performance" (no numbers extracted; the HTML returned 404) — [Foster & Foerster, arXiv 2502.12272](https://arxiv.org/abs/2502.12272)
- **AdaRFT (2025)** adjusts target difficulty from recent reward and cuts RFT training time "by up to 2 times" when difficulty labels exist — [Shi et al., arXiv 2504.05520](https://arxiv.org/abs/2504.05520)
- **VCRL (2025)** selects by the variance of group reward ("too easy or too difficult have a lower variance") and reports gains over GRPO/DAPO/GSPO-style baselines on five math benchmarks (numbers not extracted) — [arXiv 2509.19803](https://arxiv.org/abs/2509.19803)
- **GRESO (2025)** finds strong temporal consistency: prompts that are uninformative in one epoch stay uninformative. Skipping them before rollout gives up to 2.4x faster rollout and up to 2.0x faster total training without accuracy loss — [arXiv 2506.02177](https://arxiv.org/abs/2506.02177)
- **Prompt Curriculum Learning (PCL, 2025)** uses a value model updated on-policy to predict prompt difficulty and pick intermediate prompts. It finds them 12.1x (MATH) and 16.9x (DeepScaleR) faster than rollout-based filtering — [arXiv 2510.01135](https://arxiv.org/abs/2510.01135)
- **Self-Evolving Curriculum (SEC, 2025)** treats curriculum as a non-stationary multi-armed bandit over problem categories, with absolute advantage as the reward. It improves generalisation to harder out-of-distribution problems across planning, inductive reasoning and math, and gives better skill balance in multi-domain training — [Chen et al., arXiv 2505.14970](https://arxiv.org/abs/2505.14970)
- **DUMP (2025)** runs a UCB bandit over *data distributions*, scored by mean absolute advantage, with GRPO on multi-source logic data. It improves convergence speed and final performance — [Wang et al., arXiv 2504.09710](https://arxiv.org/abs/2504.09710)
- **E2H Reasoner (2025)** schedules tasks easy to hard. "Easy tasks are important initially, [but] fading them out ... is essential in preventing overfitting." It proves that appropriately decomposed curricula need fewer samples than direct learning. It helps 1.5-3B models that fail with vanilla RL — [arXiv 2506.06632](https://arxiv.org/abs/2506.06632)
- **CLPO (2025)** rewrites hard problems into simpler ones and diversifies medium ones, with credit assigned by the downstream accuracy gain. On Qwen3-8B it beats GRPO by 10.21 and DAPO by 7.75 average points, including out-of-domain general reasoning — [arXiv 2509.25004](https://arxiv.org/abs/2509.25004)
- **SCRL (2026)** derives verifiable *subproblems* from reference reasoning chains, with the final subproblem being the original problem. It "lift[s] hard problems out of gradient dead zones." Gains over GRPO: +4.1 (Qwen3-4B-Base) and +1.9 (Qwen3-14B-Base) average points. AIME24/25 and IMO-Bench: pass@1 +3.7 and pass@64 +4.6 — [arXiv 2605.22074](https://arxiv.org/abs/2605.22074). This is the closest single-turn analogue of "decompose a hard task into verifiable sub-tasks."
- **h1 (2025)** composes short problems into long dependency chains under a curriculum of increasing complexity. It reports:
  - up to 2.06x on longer benchmarks
  - transfer to out-of-distribution Reasoning Gym and long-context tasks
  - a theoretical "exponential improvement in sample complexity over full-horizon training"

  — [arXiv 2510.07312](https://arxiv.org/abs/2510.07312)
- **Reasoning Gym (2025)** offers more than 100 procedural generators and verifiers with "adjustable complexity", including games. It is effectively a library of difficulty knobs — [arXiv 2505.24760](https://arxiv.org/abs/2505.24760)
- **When RL helps at all.** In a controlled study, RL gives real capability gains (pass@128) "only when pre-training leaves sufficient headroom and when RL data target the model's edge of competence" — [arXiv 2512.07783](https://arxiv.org/abs/2512.07783). ProRL finds that reasoning-boundary gains correlate with the base model's task competence and with training duration, using a diverse task suite — [arXiv 2505.24864](https://arxiv.org/abs/2505.24864)

**Self-play and self-generated curricula**
- **Absolute Zero (AZR, 2025)**: one model proposes code-reasoning tasks "that maximize its own learning progress," checked by a code executor. With no external data it reaches overall state of the art against zero-setting models trained on tens of thousands of curated examples — [Zhao et al., arXiv 2505.03335](https://arxiv.org/abs/2505.03335)
- **R-Zero (2025)**: a Challenger and Solver co-evolve [fetch-tool summary]. Details:
  - Challenger reward is 1 − 2|p̂ − ½|, peaking at a 50% Solver pass rate, with a BLEU-cluster repetition penalty.
  - The Solver keeps questions with |p̂ − ½| ≤ 0.25 (3-7 of 10 samples agree).
  - Abstract: +6.49 math and +7.54 general on Qwen3-4B-Base.
  - Failure mode: performance falls after several iterations (Qwen3-4B math by step: 48.06 / 48.44 / 49.12 / 46.52). Pseudo-label accuracy falls from 79.0% to 63.0% across iterations.
  - The fetch tool flagged that the abstract and the tables disagree on some gains.

  — [Huang et al., arXiv 2508.05004](https://arxiv.org/abs/2508.05004) / [HTML](https://arxiv.org/html/2508.05004)
- **SPICE (2025)**: the Challenger mines a document corpus for tasks. Gains are +8.9% on math and +9.8% on general reasoning. It finds "ungrounded self-play methods ... offer more limited benefits" — [Liu et al., arXiv 2510.24684](https://arxiv.org/abs/2510.24684)
- **Self-Questioning LMs (2025)**: the proposer is rewarded when a problem is "not too easy or too difficult," and the solver is rewarded by majority vote — [arXiv 2508.03682](https://arxiv.org/abs/2508.03682)
- **SPIRAL (2025)**: multi-turn zero-sum self-play on TicTacToe, Kuhn Poker and Simple Negotiation gives an automatic opponent curriculum. It improves 8 reasoning benchmarks by up to 10% and beats SFT on 25,000 expert game trajectories. Multi-game training is best — [arXiv 2506.24119](https://arxiv.org/abs/2506.24119)

**Multi-turn agent curricula**
- **WebRL (2024)**: a "self-evolving curriculum that generates new tasks from unsuccessful attempts," plus an outcome reward model and adaptive RL. On WebArena-Lite, Llama-3.1-8B goes from 4.8% to 42.4% and GLM-4-9B from 6.1% to 43%, against GPT-4-Turbo at 17.6% — [Qi et al., arXiv 2411.02337](https://arxiv.org/abs/2411.02337)
- **PAPRIKA (2025)**: Llama-3.1-8B-Instruct is fine-tuned on synthetic multi-turn decision tasks (twenty questions, bandits, and similar) and transfers to unseen task groups. Its curriculum samples task groups by learning potential, defined as the coefficient of variation σ/μ of reward. Over 3 rounds it beats uniform sampling by **1.4% (average) and 3.3% (pass@4)** — [Tajwar et al., arXiv 2502.17543](https://arxiv.org/abs/2502.17543) / [HTML](https://arxiv.org/html/2502.17543v2)
- **AgentGym / AgentEvol (2024)** gives diverse environments and self-evolution across them — [Xi et al., arXiv 2406.04151](https://arxiv.org/abs/2406.04151). **AgentGym-RL / ScalingInter-RL (2025)** uses a *horizon* curriculum: it caps interaction turns early and lengthens the horizon over training. It reports this is "less prone to collapse under long horizons" and matches or beats commercial models on 27 tasks — [Xi et al., arXiv 2509.08755](https://arxiv.org/abs/2509.08755)
- **RAGEN / StarPO (2025)** finds the multi-turn "Echo Trap": reward variance collapses and gradients spike. It fixes this with trajectory filtering (keeping high-variance prompts) and reports that diverse initial states help. Environments include Sokoban and FrozenLake — [Wang et al., arXiv 2504.20073](https://arxiv.org/abs/2504.20073)
- **Self-Challenging Agents (2025)**: the agent writes "Code-as-Task" problems (instruction, verifier, solution and failure tests, which filter low-quality tasks), then trains on them with RL. It more than doubles Llama-3.1-8B on M3ToolEval and TauBench — [arXiv 2506.01716](https://arxiv.org/abs/2506.01716)
- **Environment Evolution for Terminal Agents (2026)**: on-policy co-evolution "limits generalization" as models get stronger, so this work evolves environments to be harder *off-policy*, generation by generation. The difficulty axes are scenario novelty, skill rarity and execution length. Terminal-Bench 2.1 gains: +14.4 points (Qwen3.6-27B) and +18.0 points (Qwen3.6-35B-A3B) — [arXiv 2609.04128](https://arxiv.org/abs/2609.04128)
- **Multimodal environment distributions (2026)**: "simply increasing the number of multimodal environments does not always benefit." The paper proposes Ability-aware Environment Selection for diversity and a Hierarchical Difficulty Curriculum (harness weakening, then state-scale progression) — [arXiv 2608.03571](https://arxiv.org/abs/2608.03571)

### Inferences
- For the Qwen3.5-9B RL stage, DAPO-style filtering of zero- and full-pass groups is the minimum baseline. Any "ZPD curriculum" must beat *that*, not only uniform sampling. Otherwise the curriculum's contribution is confounded with the plain removal of zero-gradient groups.
- The 10-40% band sits below the variance peak that every one of these selection rules targets:
  - p(1−p) peaks at p = 0.5
  - R-Zero keeps 0.25-0.75
  - SPADE anchors at 0.4-0.6
  - SFL's selected levels average about 0.59

  Under binary rewards, p(1−p) is 0.09 at 10% versus 0.25 at 50%. A 10-40% band gives up gradient signal per rollout in exchange for pushing the frontier. That trade-off has not been tested and should be ablated against a 25-75% band.
- AgentGym-RL's horizon curriculum and the "harness weakening" curriculum are a second axis, separate from task difficulty, that matters for long multi-turn games. Both could be added as knobs.

### Gaps
- No exact numbers for VCRL, SEC or Foster & Foerster (abstracts only, or the HTML was unavailable).
- No exact numbers for WebRL's curriculum ablation (with vs without self-evolving tasks).
- I found no multi-turn *game* curriculum for LLMs on NetHack-scale games. The Sokoban/FrozenLake work (RAGEN) is about stability, not curricula.

## Q4. Evidence on whether curriculum beats a flat task mix for out-of-distribution transfer, and known failure modes

### Takeaway
Evidence for out-of-distribution benefit exists but is modest and mostly within domain:
- harder-difficulty held-out splits (SEC)
- longer horizons (h1)
- general reasoning benchmarks (CLPO, SPICE, SPADE)
- MiniGrid / BipedalWalker zero-shot (ACCEL, PLR⊥)

For multi-turn LLM agents the measured gain over uniform sampling is small (PAPRIKA: +1.4% average). The failure modes are well documented: regret stagnation, mastered-level bias, distribution shift, self-play collapse, over-reliance on easy tasks, and strategy collapse under out-of-distribution shift.

### Cited Findings
**Evidence for**
- PLR plus the prior best method: over 76% better Procgen *test* return (held-out levels) than standard RL — [arXiv 2010.03934](https://arxiv.org/abs/2010.03934)
- PLR⊥ gives better out-of-distribution zero-shot transfer than PLR and PAIRED — [arXiv 2110.02439](https://arxiv.org/abs/2110.02439)
- ACCEL zero-shot: 53% vs 25% (PLR) on a large held-out maze — [arXiv 2203.01302](https://arxiv.org/html/2203.01302)
- SEC: better generalisation to "harder, out-of-distribution test problems" — [arXiv 2505.14970](https://arxiv.org/abs/2505.14970)
- h1: curriculum on composed GSM8K transfers to out-of-distribution Reasoning Gym and long-context benchmarks — [arXiv 2510.07312](https://arxiv.org/abs/2510.07312)
- SPADE: +5.3 over the strongest fixed-environment pool on eight held-out benchmarks at 30B — [arXiv 2608.19197](https://arxiv.org/abs/2608.19197)
- EnvGen: LLM-adapted environments beat curriculum-learning baselines in Crafter — [arXiv 2403.12014](https://arxiv.org/abs/2403.12014)
- PAPRIKA, the closest multi-turn LLM evidence: curriculum vs uniform gives +1.4% average and +3.3% pass@4 on test tasks — [HTML 2502.17543v2](https://arxiv.org/html/2502.17543v2)
- SPIRAL: multi-game self-play beats single-game training, and the games teach complementary skills. This is evidence that *diversity* drives transfer — [arXiv 2506.24119](https://arxiv.org/abs/2506.24119)

**Failure modes**
- Regret stagnation under minimax regret — [arXiv 2402.12284](https://arxiv.org/abs/2402.12284)
- Mastered-level bias: PLR/ACCEL buffers have success 0.85-0.97 but learnability 0.01-0.02 — [arXiv 2408.15099](https://arxiv.org/html/2408.15099)
- Distribution shift away from the target distribution lowers zero-shot generalisation — [arXiv 2402.03479](https://arxiv.org/abs/2402.03479)
- Unsolvable adversarial levels under plain minimax — [arXiv 2012.02096](https://arxiv.org/abs/2012.02096)
- Existing ACL methods do not transfer to NetHack and Neural MMO — [arXiv 2411.11318](https://arxiv.org/abs/2411.11318). UED does not make material progress on Craftax — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801)
- Easy-task overfitting: easy tasks must be faded out — [arXiv 2506.06632](https://arxiv.org/abs/2506.06632)
- Self-play degradation: R-Zero declines after a few iterations and pseudo-label accuracy falls — [HTML 2508.05004](https://arxiv.org/html/2508.05004). Ungrounded self-play has limited benefit — [SPICE, arXiv 2510.24684](https://arxiv.org/abs/2510.24684)
- Generator mode collapse: with no corpus grounding, SPADE's diversity fell to 0.04 from 0.68 (Vendi/nn), and it emitted the same RotatingMazeEnv 41 times in steps 290-312 [fetch-tool summary] — [HTML 2608.19197](https://arxiv.org/html/2608.19197)
- Strategy collapse under out-of-distribution shift: RLVR learns step-by-step derivation in distribution but "abandons derivation and collapses to ineffective brute-force enumeration" out of distribution. Co-training on *related but not harder* tasks restores it — [arXiv 2611.03627](https://arxiv.org/abs/2611.03627)
- The multi-turn "Echo Trap": reward-variance cliffs and gradient spikes — [arXiv 2504.20073](https://arxiv.org/abs/2504.20073)
- Bigger pools are not always better: more multimodal environments did not always help — [arXiv 2608.03571](https://arxiv.org/abs/2608.03571)
- RL brings no capability gain if the data are off the edge of competence or pre-training leaves no headroom — [arXiv 2512.07783](https://arxiv.org/abs/2512.07783)
- Reward exploitation: an RL agent trained on an LLM-derived reward (Motif) in NetHack reportedly bypassed the dungeon challenge via a hallucination-based shortcut [snippet only; from a search summary citing "AI Finds A Way"] — [arXiv 2608.23875](https://arxiv.org/abs/2608.23875)
- Naive curricula can degrade performance in social-dilemma games (Madmoun & Lahlou) [snippet only, cited inside a survey] — [arXiv 2512.08545](https://arxiv.org/pdf/2512.08545)

### Inferences
- I found no study that cleanly tests "curriculum vs flat mix of the *same* sub-tasks" for *transfer to a held-out game* with an LLM agent. The nearest results (PAPRIKA, SPIRAL) suggest that task diversity matters at least as much as ordering, and that ordering adds only a few points.
- The 2611.03627 result fits this direction: auxiliary sub-tasks may help held-out transfer by shaping *strategy*, not because they are graded stepping stones. That argues for ablating the curriculum (ordering and selection) separately from the decomposition (task content).
- The direction should plan for these failure modes up front:
  - pass-rate drift as sub-task verifiers get gamed
  - LLM generator collapse into near-duplicate sub-tasks
  - forgetting of earlier sub-tasks (TSCL's reason for resampling falling-performance tasks; COvolve's equilibrium meta-policy)
  - a sub-task distribution that drifts away from the real game (the DRED argument)

### Gaps
- I found no controlled "curriculum vs uniform vs DAPO filtering only" comparison on multi-turn game agents with held-out-game evaluation.
- The Stanford CS224R report (Countdown, Qwen2.5-0.5B, out-of-distribution performance non-monotonic over training) was seen only in a snippet and has no confirmed flat-mix baseline [snippet only] — [CS224R report](http://cs224r.stanford.edu/projects/pdfs/Louis%20de%20Germay%20de%20Cirfontaine%20Arthur%20Gontier%20submission_416269959/CS224R_Final_Report.pdf)

## Q5. Is there work combining LLM-generated tasks with UED-style regret or learning-progress selection for LLM agents?

### Takeaway
Yes, since 2025-2026, but only for *open-ended or abstract* task generation, not for decomposing one specified hard game:
- **SPADE (Aug 2026)**: an RL-trained LLM designer writes multi-turn Gym-style environments and is rewarded by hint-based regret plus a pass-rate band.
- **COvolve (2026)**: LLM-generated environments and policies in a zero-sum game with a Nash meta-policy.
- **Terminal-agent environment evolution (2026)**.
- Earlier: Eurekaverse (LLM UED for robots), OMNI-EPIC, EnvGen (LLM environment adaptation for small RL agents), MAGELLAN (LP for LLM agents).

None of these has the setup under review: LLM decomposition of a named hard game into validated sub-tasks with knobs, ZPD-band selection, an SFT→RL LLM agent, and evaluation on a game that was never decomposed.

### Cited Findings
- **SPADE** — [arXiv 2608.19197](https://arxiv.org/abs/2608.19197) / [HTML](https://arxiv.org/html/2608.19197) [method and numbers are fetch-tool summary]:
  - A single LLM is both an Environment Designer, writing full stateful multi-turn environments with `reset()/step()`, rewards and verification code, and a Reasoning Agent.
  - Designer reward = mean return *with* a privileged hint minus mean return *without* it, floored at 0, weighted 0.4, plus a 0.6-weighted anchor that pays environments with win rate in [0.4, 0.6].
  - Games setting: six cognitive-skill categories (math, logical deduction, spatial, pattern, optimisation, causal), grounded on a 15k-document corpus.
  - Held-out suite averages, base → SPADE: Qwen3-4B-Instruct-2507 38.9 → 44.1; Qwen3-8B 49.8 → 55.5; Qwen3-30B-A3B 50.2 → 58.3. The best fixed-environment baseline (RLVE) is 53.0 at 30B.
  - A static pool generated by GPT-5.5 scores 53.0.
  - Ablations (full SPADE 58.3): no corpus 53.5; no environment memory 53.2; no designer training and no memory 40.5 (below base); EMA learning-potential selection 55.9; two skills instead of six 53.7.
  - Tool use: +5.7 BFCL-v4 multi-turn and +13.9 ACEBench-Agent.
  - Its related-work section says classical UED works over "small, fixed design spaces." It also says prior LLM self-play (SPIRAL, SPICE, AZR, R-Zero) makes single tasks with sparse terminal rewards and can collapse. SPADE did not run those systems as baselines.
- **COvolve**: LLMs generate both environments and policies as Python code in a two-player zero-sum game. It computes the mixed-strategy Nash equilibrium to get a meta-policy that "does not forget to solve previously seen environments." Domains: urban driving, symbolic mazes, geometric navigation — [arXiv 2603.28386](https://arxiv.org/abs/2603.28386)
- **Environment Evolution for Terminal Agents**: off-policy, generation-by-generation hardening of environments. Terminal-Bench 2.1: +14.4 and +18.0 points — [arXiv 2609.04128](https://arxiv.org/abs/2609.04128)
- **Eurekaverse**: explicitly "an unsupervised environment design algorithm that uses LLMs" (code-generated environments) — [arXiv 2411.01775](https://arxiv.org/abs/2411.01775)
- **OMNI-EPIC**: foundation models write environment and reward code for the next learnable and interesting task — [arXiv 2405.15568](https://arxiv.org/abs/2405.15568)
- **EnvGen**: an LLM decomposes a game's objectives into training environment configurations and re-adapts them from per-skill performance. The learner is a small RL agent, not an LLM — [arXiv 2403.12014](https://arxiv.org/abs/2403.12014)
- **WebRL**: LLM-generated tasks derived from failures, for an LLM web agent — [arXiv 2411.02337](https://arxiv.org/abs/2411.02337). **Self-Challenging Agents**: self-generated Code-as-Task with verifier-based filtering — [arXiv 2506.01716](https://arxiv.org/abs/2506.01716)
- **MAGELLAN**: learned learning progress over a large goal space for an LLM agent (Flan-T5 248M) — [arXiv 2502.07709](https://arxiv.org/abs/2502.07709)
- **PAPRIKA**: learning-potential (coefficient of variation) selection over LLM-generated multi-turn task groups — [arXiv 2502.17543](https://arxiv.org/abs/2502.17543)
- Other 2025 non-LLM generators were named in search results but not opened [snippet only]: TRACED (transition-aware regret / co-learnability) and ADD (a regret-guided diffusion environment generator).
- A NeurIPS 2026 benchmark, "Benchmarking Long-Horizon Agents with Checkpointed Exploration in NetHack", reports harness methods (Continual Harness, Prime-agent-explore) that beat earlier LLM results under fog of war. This is harness work, not a curriculum [snippet only] — [NeurIPS 2026](https://neurips.cc/virtual/2026/161943)

### Inferences
- The open gap is narrower than "nobody combines LLM task generation with UED." It is the following:
  - *target-anchored* decomposition: sub-tasks are derived from and validated against one specified hard game, unlike SPADE/OMNI-EPIC's open-ended or corpus-grounded generation
  - an explicit difficulty knob per sub-task, ACCEL-style editing, rather than generating each environment anew
  - a multi-turn LLM agent trained with SFT→RL
  - evaluation on (a) the full source game, (b) an unseen game never decomposed
  - a clean ablation against a flat mix and against DAPO-style filtering alone
- SPADE is the strongest competitor and the obvious baseline. Its results also imply that this direction's selection rule should consider a regret-like signal, for example a hint-gap, rather than only a pass-rate band. SPADE's hint-based regret beat EMA learning potential by 2.4 points.
- From EnvGen, DRED and SPADE together, grounding matters:
  - EnvGen grounds in the game's objectives
  - DRED grounds in the real level distribution
  - SPADE grounds in a corpus

  This direction's grounding in a real game is a plausible advantage. It should be measured, for example as the share of the full game's skill tree covered by sub-tasks.
- Things worth chasing:
  1. Replace the fixed 10-40% band with p(1−p) (SFL / Foster & Foerster) or hint-gap regret (SPADE), and compare.
  2. Add diversity or novelty pressure and a forgetting check (OMNI, TSCL, COvolve).
  3. Add a horizon or harness curriculum axis (AgentGym-RL, 2608.03571).
  4. Report NetHack progress on the BALROG progression metric, where the frontier-model baseline is about 1.5%, plus the Syllabus/Craftax-style negative controls.

### Gaps
- I could not confirm whether any 2026 paper evaluates an LLM-generated curriculum for NetHack or MiniHack with a held-out-game test. None turned up in searches.
- SPADE's games-setting details beyond the categories (for example, whether any environment resembles a roguelike), and its "margin grows with model scale" figures for games, were only partly extracted. The second half of the HTML was not read.
- TRACED and ADD were not verified.
- Details of the NeurIPS 2026 NetHack checkpointed-exploration benchmark were not verified.
