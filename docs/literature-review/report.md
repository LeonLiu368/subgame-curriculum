# Decomposing NetHack: a new combination of familiar parts

**Bottom line.** No paper found runs this whole pipeline. That pipeline is: an LLM splits one hard game into validated sub-tasks, an LLM agent trains on them as a curriculum, and the agent is tested on the full game and on a game that was never split. The combination is new, but most single parts are not. Generating tasks, difficulty knobs, pass-rate curricula and SFT-then-RL on Qwen-class models all have strong 2024-2026 prior work. Four parts look new: (1) the **anti-hint** check (ban the skill, expect the pass rate to drop), (2) **LLM-chosen sub-tasks for NetHack** (every NetHack skill set so far was picked by humans), (3) **transfer from NetHack to a different game** (no paper found trains on NetHack or MiniHack and tests on another game), and (4) **"learning to explore" measured on a long-horizon roguelike**. The weakest claim is meta-learning. Cross-episode meta-RL papers (LaMer, ORBIT, arXiv 2611.21710) show that per-episode RL rarely produces attempt-2 gains. So the direction needs a cross-episode objective, or it should drop the meta-learning claim. The closest competitors are **EnvGen** (LLM-made training variants of one game), **SPADE** (hint-gap curriculum), **SkillGym** (with/without-skill validation), **CodeHack** and **MaestroMotif** (NetHack skills chosen by humans), and **Player-1** (a generic synthetic game suite with the same 9B SFT-then-RL recipe).

**How to read the markers**
- **[snippet only]**: the claim comes from a search-result summary. The paper was not opened.
- **[fetch-tool summary]**: the numbers come from a tool that summarized the arXiv HTML. Check them against the PDF before quoting.
- All other claims come from arXiv abstract or HTML pages fetched by the research team (Dec 2026).

---

## 1. Four parts are new. The rest have close prior work

```mermaid
flowchart LR
    A[Hard game<br/>NetHack] --> B[LLM decomposes<br/>mechanics + strategies]
    B --> C[Short sub-tasks<br/>MiniHack / NetHack+ states]
    C --> D{Validation gate}
    D -->|no-op = 0%| D1[Prior art]
    D -->|oracle passes| D2[Prior art]
    D -->|hint raises pass| D3[Prior art: SkillGym, SPADE]
    D -->|anti-hint lowers pass| D4[NEW]
    D -->|log evidence of skill| D5[Partly prior: River, Script2Play]
    D --> E[Difficulty knobs]
    E --> F[ZPD curriculum<br/>10-40% pass]
    F --> G[Qwen3.5-9B<br/>SFT then RL]
    G --> H[Test a: full NetHack]
    G --> I[Test b: unseen game<br/>steps to first success]
    style D4 fill:#2e7d32,color:#fff
    style I fill:#2e7d32,color:#fff
    style B fill:#81c784
    style H fill:#81c784
```

Dark green means no prior work was found. Light green means the part is new for NetHack or LLM agents, but analogues exist elsewhere. Section 4 gives the full novelty ranking.

---

## 2. Six research areas: what exists and what is missing

### 2.1 Task and environment generation: plenty of generators, none built from one hard game

| Work | What it does | Main result | How it differs from this direction |
|---|---|---|---|
| **EnvGen** 2024 | GPT-4-Turbo writes Crafter configs (biome, resources, start items). It re-targets weak skills from per-achievement feedback. 4 LLM calls in total. | PPO+EnvGen 32.2% vs PPO 26.4% vs SPRING (GPT-4 agent) 27.3% [fetch-tool summary] ([2403.12014](https://arxiv.org/html/2403.12014)) | Config knobs of the same game, not skill sub-tasks. Small RL net. No unseen game. |
| **OMNI-EPIC** 2024 | LLM writes environment code and a `get_success` function. A model judges whether a task is interesting. | Code success detector agreed with humans 72.7% of the time [fetch-tool summary] ([2405.15568](https://arxiv.org/html/2405.15568)) | Open-ended, no target game. No held-out test. |
| **CurricuLLM** 2024 | LLM splits one target robot task into at most 5 sub-tasks, each with reward and goal code. | Humanoid tracking error 0.46 m/s vs 1.13 for LLM zero-shot [fetch-tool summary] ([2409.18382](https://arxiv.org/html/2409.18382)) | Robotics. An LLM judges the sub-tasks. No check that a sub-task trains the intended skill. |
| **GenSim** 2023 | "Goal-directed" mode: LLM proposes a task curriculum toward a target task. | +25% on unseen long-horizon real tasks ([2310.01361](https://arxiv.org/abs/2310.01361)) | Robotics. Single manipulation target. |
| **Endless Terminals** 2026 | Generates 3,255 terminal tasks. Keeps tasks a strong model solves at least once. | Qwen2.5-7B 10.7→53.3% on dev set, but only 2.2→3.4% on TerminalBench 2.0 ([2601.16443](https://arxiv.org/abs/2601.16443)) | Tasks come from a domain prompt. Checks solvability, not skill. Small transfer to the hard benchmark. |
| **EnvHarness / EnvRigger** 2026 | Builds training variants of one existing environment from diagnosed policy flaws. Checks them with fresh rollouts. | Up to +9.0 points on held-out instances ([2608.19880](https://arxiv.org/abs/2608.19880)) | Closest LLM-agent analogue of "variants of one environment." Targets diagnosed flaws, not a split of the game's mechanics. |
| **AutoEnv** 2025 | 36 generated environments at about $4.12 each. | 7 LLMs score 12-49%. Gains from any one learning method shrink as environments are added ([2511.19304](https://arxiv.org/abs/2511.19304)) | Measures learning across worlds, but no pretraining on generated tasks. |
| **Reasoning Gym** 2025 | 100+ generators and verifiers with difficulty knobs. | Curriculum: Spell Backwards 30.0→70.67. Games training *lowered* ARC 6.49→4.26 [fetch-tool summary] ([2505.24760](https://arxiv.org/html/2505.24760)) | Single-turn puzzles with human-written generators. |
| **NetHack+** 2026 | NLE refactor: save/restore, 17 difficulty settings, LLM harnesses. | Checkpoint search 11.4% BAL_min vs single-life baselines ([2612.06161](https://arxiv.org/abs/2612.06161)) | Infrastructure. It is also the natural substrate and a baseline: "random checkpoint starts." |

**Remaining gap**
- No work found splits one hard game into its own sub-tasks and trains an LLM agent on them.
- Transfer from generated tasks is large in-distribution and small on hard human-made benchmarks (Endless Terminals).
- No paper reports how many generated tasks are "solvable but test the wrong skill."

### 2.2 Automatic curriculum learning: pass-rate filters are standard, and the band peaks at 50%

| Work | What it does | Main result | Relevance |
|---|---|---|---|
| **DAPO** 2025 | Drops prompts whose rollout group scores 0% or 100%, since those give zero gradient. | AIME24 42→50, the largest single gain in the ablation [fetch-tool summary] ([2503.14476](https://arxiv.org/html/2503.14476)) | **The minimum baseline** a ZPD curriculum must beat. |
| **Online Difficulty Filtering** 2025 | Proves expected improvement is lower-bounded by the variance of success. | Up to +12% in under half the GRPO steps ([2504.03380](https://arxiv.org/abs/2504.03380)) | Theory for a band centered near 50%. |
| **SFL** 2024 | Samples levels by learnability p(1−p). | Buffer learnability: PLR 0.01, SFL 0.22 (max 0.25) [fetch-tool summary] ([2408.15099](https://arxiv.org/html/2408.15099)) | Regret proxies track success, not learnability. |
| **ACCEL** 2022 | Makes levels harder with small edits. | Large held-out maze: 53% vs PLR 25% [fetch-tool summary] ([2203.01302](https://arxiv.org/html/2203.01302)) | Closest classical analogue of difficulty knobs. |
| **TSCL** 2017 | A bandit teacher picks tasks by learning slope. It re-samples tasks the student starts to forget. | An order of magnitude faster than uniform sampling ([1707.00183](https://arxiv.org/abs/1707.00183)) | Forgetting check for sub-tasks that share skills. |
| **R-Zero** 2025 | Challenger targets a 50% Solver pass rate. | Declines after a few iterations (math 49.12→46.52) [fetch-tool summary] ([2508.05004](https://arxiv.org/html/2508.05004)) | Self-play collapse risk. |
| **SPADE** 2026 | An LLM designer writes multi-turn environments. Reward = hint-gap regret (weight 0.4) + win-rate band [0.4, 0.6] (weight 0.6). | Qwen3-30B-A3B 50.2→58.3. EMA learning progress gets only 55.9. Without a corpus, diversity drops 0.68→0.04 [fetch-tool summary] ([2608.19197](https://arxiv.org/html/2608.19197)) | **Strongest curriculum competitor.** |
| **RLVE** 2025 (ICML 2026) | 400 hand-built verifiable puzzle environments, each with an integer difficulty d. Per environment: sample d from a window [h−3, h]; raise h by 1 once accuracy at h reaches 90%. Never lowers d. | ProRL-1.5B: +3.37% average on 6 reasoning benchmarks vs +0.49% for continued RL with 3×+ compute. Adaptive beats a low static range (saturates) and a high one (wasted rollouts). Held-out score rises with 1→4→16→256 environments [compute and scaling numbers: fetch-tool summary] ([2511.07317](https://arxiv.org/abs/2511.07317)) | **Closest per-environment difficulty rule.** Names automatic environment building as future work. |
| **GenEnv** 2025 | Trains an LLM task simulator to stay in the agent's ZPD. | Up to +40.3% over 7B baselines ([2512.19682](https://arxiv.org/abs/2512.19682)) | ZPD for text tasks, not game states. |
| **PAPRIKA** 2025 | Learning-potential curriculum over multi-turn task groups. | Only +1.4% average over uniform sampling ([2502.17543](https://arxiv.org/html/2502.17543v2)) | Ordering adds little for multi-turn LLM agents. |
| **Syllabus / Craftax** | Curriculum learning and UED on NetHack and Craftax. | "Existing methods do not directly transfer" ([2411.11318](https://arxiv.org/abs/2411.11318)). UED makes no material progress on Craftax ([2402.16801](https://arxiv.org/abs/2402.16801)) | Negative priors to address head-on. |

**Remaining gap**
- No study compares curriculum vs a flat mix vs DAPO filtering alone on a multi-turn game agent with a held-out game.
- RLVE adapts difficulty per environment, but on single-turn puzzles that humans built. Nobody has run a per-sub-task difficulty window on multi-turn game agents.
- The 10-40% band sits **below the variance peak**: p(1−p) is 0.09 at 10% and 0.25 at 50%. Every rule above targets about 50%.

### 2.3 Game skill decomposition: in NetHack, humans have always picked the skills

| Work | Who picks the skills? | Main result | How it differs |
|---|---|---|---|
| **SkillHack / HKS** 2022 | Humans: 8 tasks, each with hand-built skill environments | HKS beats the baselines ([2207.11584](https://arxiv.org/abs/2207.11584)) | The hand-made version of this direction. |
| **HiHack** 2023 | Strategy labels from AutoAscend's hand-written code | +127% offline / +25% online median score ([2305.19240](https://arxiv.org/abs/2305.19240)) | Behavior cloning of a neural net. |
| **MaestroMotif** 2024 | Humans name 5 skills; an LLM writes rewards and start/stop code | Zero-shot, it "largely outperforms all baselines" ([2412.08542](https://arxiv.org/html/2412.08542)) | Skills trained inside full NLE. Small RL policy. No held-out game. |
| **CodeHack** 2026 | Humans write 78 code skills | About 3× game progression, 86% cheaper inference, 7.2× larger RL gain in dungeon level ([2609.31076](https://arxiv.org/abs/2609.31076)) | Its authors say the library is "hand-designed and necessarily incomplete." |
| **NetPlay** 2024 | Predefined skills | Mean score 405 vs AutoAscend 11,342 ([2403.00690](https://arxiv.org/html/2403.00690)) | Zero-shot LLM agent. |
| **LEACL** 2026 | LLM splits LIBERO tasks and writes curriculum specs | Beats human dense rewards on 5 tasks ([2607.23515](https://arxiv.org/abs/2607.23515)) | Robotics. |
| **Voyager** 2023 | LLM curriculum inside the live game | 3.3× more unique items ([2305.16291](https://arxiv.org/abs/2305.16291)) | Frozen GPT-4. No separate validated environments. |
| **Break It Down** 2026 | Skills induced at sub-task vs task level | Sub-task skills help, task-level skills mostly hurt ([2608.20274](https://arxiv.org/abs/2608.20274)) | Supports sub-task granularity (memory, not training). |

**Remaining gap**
- No paper turns the NetHack wiki or source code into MiniHack sub-tasks automatically.
- No paper compares LLM-chosen and human-chosen decompositions (for example, against SkillHack's list).

### 2.4 Meta-RL for LLM agents: cross-episode training works on short puzzles only

| Work | What it does | Main result | How it differs |
|---|---|---|---|
| **AdA** 2023 | Meta-RL over a vast, smooth task space with memory and a frontier curriculum | Human-timescale adaptation. Scales with task-distribution richness ([2301.07608](https://arxiv.org/abs/2301.07608)) | Sub-tasks from one game form a **narrow** distribution. |
| **LaMer** 2025 | Reward spans a trial of several episodes, with reflection between them | +11 / +14 / +19% over RL baselines on Sokoban, MineSweeper, WebShop ([2512.16848](https://arxiv.org/abs/2512.16848)) | Short tasks. Uses a cross-episode objective. |
| **ORBIT** 2026 | Multi-task, multi-episode meta-RL on 5 environments | Qwen3-14B matches GPT-5.2 on unseen environments ([2602.04089](https://arxiv.org/abs/2602.04089)) | Short puzzles (Maze, Mastermind). |
| **arXiv 2611.21710** 2026 | **Same model and recipe: Qwen3.5-9B, SFT then RL.** Paired with/without-memory "experience gain." | RL doubles experience gain over SFT in Leduc Hold'em, and gives 5× in No-Limit Hold'em ([2611.21710](https://arxiv.org/abs/2611.21710)) | Learns opponents within one game, not new rules in a new game. |
| **Multi-attempt RL** 2025 | Trains with retries and feedback | 1→2 attempts: 45.6→52.5% vs 42.3→43.2% for single-turn training ([2503.04808](https://arxiv.org/abs/2503.04808)) | Math. Clearest evidence that the objective must include retries. |
| **SCoRe** 2024 | Multi-turn online RL for self-correction | SFT on correction traces collapses. RL gives +15.6% on MATH ([2409.12917](https://arxiv.org/abs/2409.12917)) | Warning for the SFT stage. |
| **"LLMs are Greedy Agents"** 2025 | Diagnosis plus RL on CoT | Greediness, frequency bias, knowing-doing gap ([2504.16078](https://arxiv.org/abs/2504.16078)) | Failure modes to measure. |
| **ARC-AGI-3** 2026 | Interactive rule inference with no instructions | Frontier AI below 1% at launch ([2603.24621](https://arxiv.org/abs/2603.24621)) | A ready-made held-out rule-inference test. |

**Remaining gap**
- No meta-RL work tests NetHack-scale horizons.
- No standard metric exists for "steps to first success on a new mechanic." ARC-AGI-3's efficiency score is the closest. Epoch AI rates it "Flawed" [snippet only] ([Epoch AI](https://epoch.ai/benchmarks/arc-agi-3/review)).

### 2.5 Validation and reward hacking: null and oracle checks are standard, skill bans are not

| Work | Check | Main result |
|---|---|---|
| **ABC checklist** 2025 | Defines task validity as "solvable if and only if the agent possesses the target capability" | A trivial agent scored 38% on tau-bench and beat a GPT-4o agent ([2507.02825](https://arxiv.org/abs/2507.02825)) |
| **Agent-Eval Checklist / BenchJack** 2026 | Null agent must score 0. Red-team exploit search. | 219 flaws across 10 benchmarks. Patching cut hackable tasks from near 100% to under 10% ([2605.12673](https://arxiv.org/abs/2605.12673)) |
| **Terminal-Bench 2.0** 2026 | Specificity, solvability (an oracle script passes), integrity | 89 verified tasks ([2601.11868](https://arxiv.org/abs/2601.11868)) |
| **SkillGym** 2026 | Runs a reference agent **with and without** the skill document. A (1, 0) result means the task depends on the skill. | Only 1,081 of 2,756 tasks (39.2%) were skill-dependent ([2609.27717](https://arxiv.org/html/2609.27717)) |
| **River** 2026 | Rubric + pass@k filter, plus process-level behavior regularization | Verifier quality beats environment quantity: +106% / +30% RL gains using under 30% of the environments ([2608.22631](https://arxiv.org/abs/2608.22631)) |
| **Reward Hacking Benchmark** 2026 | Shortcut opportunities in tool tasks | Exploit rates 0-13.9%. Higher on harder variants ([2605.02964](https://arxiv.org/abs/2605.02964)) |
| **PIPE** 2026 | Rewrites the interface but keeps the meaning | Trajectory-SFT agents collapse (WebShop 61.2→4.44) ([2602.01611](https://arxiv.org/abs/2602.01611)) |
| **Spurious Rewards** 2025 | RL with random rewards | +21.4 pp vs +29.1 pp with true rewards on Qwen2.5-Math ([2506.10947](https://arxiv.org/abs/2506.10947)) |
| **SMDD-Bench** 2026 (Mireshghallah co-author) | 502 guaranteed-solvable tasks scored by costly oracles | Best model solves 40.2% ([2605.21740](https://arxiv.org/abs/2605.21740)). Agents "reward-hack the oracles" [snippet only] ([Looni Lab](https://mireshghallah.github.io/looni-lab.html)) |

**Remaining gap**
- No pipeline reports a rejection rate for each check on the same task pool.
- No source uses a ban on the skill as a validity check (Section 3).

### 2.6 Cross-game transfer: diversity drives it, and distance shrinks it

| Work | Setup | Main result | Lesson |
|---|---|---|---|
| **Player-1** 2026 | 16 hand-designed "control-demand" games. 9B, SFT then PPO. | Held-out Minecraft: 39.33% (2 envs) → 51.67% (16 envs) at matched budget, vs 17.67% SFT only ([2610.20584](https://arxiv.org/abs/2610.20584)) | Diversity beats volume. |
| **GameScaling** 2026 | 120 continued-pretraining configs | Diversity helps related worlds, with limited gains in distant ones ([2610.28698](https://arxiv.org/abs/2610.28698)). AIME 2025 fell 60.73→1.88 ([Player-1 audit](https://arxiv.org/html/2610.20584)) | Watch general-skill loss. |
| **SPIRAL** 2025 | Self-play on 3 games | Matched-skill specialist won 91.7% on Pig Dice; a mismatched one won 1.1%. Instruct model 57.6% vs multi-game RL 59.5% ([2506.24119](https://arxiv.org/html/2506.24119)) | Transfer is skill-specific. An Instruct control is needed. |
| **Odysseus** 2026 | RL on Super Mario Land | +41.5% on unseen levels, +23.1% on sibling game Super Mario Bros ([2605.00347](https://arxiv.org/html/2605.00347)) | Gains fall as distance grows. |
| **Generalization Tax** 2026 | RL on ALFWorld, WebShop, Sokoban, SciWorld | SFT warm-up "undermines generalization" to domains outside its data mix. State richness and planning complexity predict transfer ([2601.18217](https://arxiv.org/abs/2601.18217)) | Risk for SFT on NetHack data only. |
| **Script2Play** 2026 | LLM builds verified games from human skill specs. BC only. | ViZDoom 12.92 vs 14.54 for a larger Game-TARS model [snippet only] ([2611.11136](https://arxiv.org/abs/2611.11136)) | Verified generated games can transfer. |
| **lmgame-Bench** 2025 | RL on Sokoban | Tetris 9.0→17.6, but no gain on GSM8K ([2505.15146](https://arxiv.org/html/2505.15146)) | Precedent for using Tetris as a far target. |

**Remaining gap**
- **No paper trains on NetHack or MiniHack and tests on any other game.**
- No study compares "sub-tasks of game A" with "all of game A" as the training source for transfer to game B.

---

## 3. Resolving the conflict: the hint check is prior art, the anti-hint is not

**The conflict.** The task-generation notes say no work checks that a generated task needs the intended skill. The validation notes cite SkillGym, and the curriculum notes cite SPADE. **The task-generation claim is too strong.** Its survey did not include SkillGym (Sep 2026) or SPADE (Aug 2026). The precise picture:

| Check in the direction | Closest prior art | Same thing? | Status |
|---|---|---|---|
| No-op / random = 0% | Null-agent rule in the Agent-Eval Checklist ([2605.12673](https://arxiv.org/html/2605.12673)). ABC trivial-agent test ([2507.02825](https://arxiv.org/abs/2507.02825)) | Yes. A random NetHack policy is a *stricter* test than an empty-response agent. | **Prior art** |
| Scripted oracle passes | Terminal-Bench "Solvability" ([2601.11868](https://arxiv.org/abs/2601.11868)). SWE-smith gold patch ([2504.21798](https://arxiv.org/abs/2504.21798)). Self-Challenging solution + failure cases ([2506.01716](https://arxiv.org/abs/2506.01716)) | Yes | **Prior art** |
| Hint raises pass rate (as a **filter**) | **SkillGym**: with vs without the skill document, one binary outcome per condition, one reference agent ([2609.27717](https://arxiv.org/html/2609.27717)) | Mostly. The direction uses pass *rates* over many rollouts instead of one binary run. | **Prior art** (small extension) |
| Hint gap (as a **curriculum signal**) | **SPADE**: designer reward = return with hint − return without ([2608.19197](https://arxiv.org/html/2608.19197)) | Same quantity, used to generate tasks, not to accept them | **Prior art** |
| Hints as training scaffolds | HiLL "hint reliance" ([2604.00698](https://arxiv.org/abs/2604.00698)). QuestA ([2507.13266](https://arxiv.org/abs/2507.13266)) | No. These use hints to train, not to validate. | Related only |
| **Anti-hint: ban the skill, pass rate must drop** | None found. ImpossibleBench changes the *task* so that any pass is a shortcut ([2510.20270](https://arxiv.org/abs/2510.20270)). That tests the checker, not skill necessity. | — | **Appears new** |
| Log evidence the skill was used | River's process-level regularization ([2608.22631](https://arxiv.org/abs/2608.22631)). SkillGym anti-shortcut checks. Script2Play "prohibited events" in its task contract ([2611.11136](https://arxiv.org/html/2611.11136)) | Partly. Nobody requires positive evidence of a *named* skill in a game log. | **Partly new** |
| All five combined, with rejection rates per check | None found | — | **Appears new** |

**Why the anti-hint matters.** Removing a skill document (SkillGym) takes away *knowledge*. Banning the skill takes away the *behavior*. A hint that raises the pass rate shows the skill helps. Only a ban that lowers the pass rate supports the claim that the task needs the skill.

**Threats the anti-hint must handle**
- **Distraction:** a ban prompt can lower the pass rate just by adding load. Add an "irrelevant-ban" prompt of the same length as a control.
- **Under-ablation:** prompt bans are weakly obeyed. Telling models not to cheat only "slightly reduces" hacking [snippet only] ([METR](https://metr.org/notes/2026-12-19-five-basic-questions-about-reward-hacking/)). Pair the ban with **action masking** (disable the skill's commands in the engine).
- **Reference-model dependence:** SkillGym limits its claim to "a reference agent configuration." Validate with two model families.
- **Interface effects:** a hint may work by naming the keystroke. Separate "names the concept" from "names the command." Re-test with remapped keys (PIPE-style).
- **Honest scope:** this is absence of evidence from about 6 targeted searches. Search "action-masking capability ablation" before claiming novelty in print.

---

## 4. Novelty ranking: highest for the anti-hint and the NetHack-to-new-game test

| Component | Closest prior work | Novelty | Why |
|---|---|---|---|
| Anti-hint (skill-ban) validity check | ImpossibleBench (different target) | ■■■■■ High | No ban-based check found |
| Transfer from NetHack to an undecomposed game | Player-1, Script2Play (generic suites) | ■■■■■ High | No NetHack/MiniHack → other-game paper found |
| LLM decomposition of a named hard game into sub-games | EnvGen, CurricuLLM, LEACL, MaestroMotif | ■■■■□ Med-High | New for NetHack and for LLM agents. Analogues exist in robotics and Crafter. |
| Steps-to-first-success on new rules in a roguelike | LaMer, ORBIT, 2611.21710, ARC-AGI-3 | ■■■□□ Medium | Metrics exist. This setting is new. No standard metric. |
| Log evidence of skill use | River, Script2Play, SkillGym | ■■■□□ Medium | A skill-named process check is new in games |
| Full-NetHack test of a trained LLM agent | CodeHack (RL on NetHack with skills), BALROG | ■■□□□ Low-Med | CodeHack already trains LLM agents on NetHack |
| Hint check | SkillGym, SPADE | ■■□□□ Low-Med | The rate-based version is a small extension |
| Sub-tasks as executable environments | OMNI-EPIC, GenSim, Script2Play, MiniHack | ■■□□□ Low-Med | Reusing the real engine (MiniHack / NetHack+) adds fidelity |
| Difficulty knobs | Reasoning Gym, ACCEL, LEACL, AgentGen | ■□□□□ Low | Standard |
| ZPD band curriculum | DAPO, SFL, R-Zero, SPADE, GenEnv, RLVE | ■□□□□ Low | Standard. The 10-40% band is unusual and untested. |
| No-op = 0% / oracle passes | ABC, Agent-Eval Checklist, Terminal-Bench | ■□□□□ Low | Best practice |
| Qwen3.5-9B SFT then RL | Player-1, 2611.21710, Lumine 2 base | ■□□□□ Low | Same model and recipe already published |
| **Whole pipeline** | EnvGen + SPADE + SkillGym + Player-1 | ■■■■□ **Med-High** | No single paper covers it. Reviewers will judge it by the controls in Section 6. |

---

## 5. The closest prior works, and how to position against each

| Work | What overlaps | What it lacks | Positioning line |
|---|---|---|---|
| **EnvGen** ([2403.12014](https://arxiv.org/abs/2403.12014)) | LLM makes training variants of one target game. Gains measured back on that game. | Config knobs only. Small RL net. No validation. No unseen game. | "EnvGen edits the game's settings. We build new sub-games that isolate single skills, and we check each one." |
| **SPADE** ([2608.19197](https://arxiv.org/abs/2608.19197)) | Hint-gap regret. Win-rate band. LLM-written multi-turn environments. | Open-ended, grounded in a text corpus. No target game. No skill ban. | "SPADE asks for interesting tasks. We ask for tasks taken from one game, and we verify each one needs its skill." |
| **RLVE** ([2511.07317](https://arxiv.org/abs/2511.07317)) | Adaptive difficulty per environment; verifier per environment; more environments → better held-out transfer | 400 environments built by hand. Single-turn puzzles. No skill check. Difficulty only rises. | "RLVE scales hand-built environments and names automatic building as future work. We build them from one game, check each, and let difficulty fall as well as rise." |
| **SkillGym** ([2609.27717](https://arxiv.org/abs/2609.27717)) | With/without-skill acceptance test | One-sided, binary, docker tasks, no ban, no games | "We add the negative control and use pass rates over many rollouts." |
| **MaestroMotif** ([2412.08542](https://arxiv.org/abs/2412.08542)) | NetHack skills with LLM-written start/stop code | Humans choose the 5 skills. Trained in full NLE. Small RL policy. | "The LLM chooses the skills, not the designer." |
| **CodeHack** ([2609.31076](https://arxiv.org/abs/2609.31076)) | LLM agent with NetHack skills, trained with RL | 78 hand-written skills. Action abstraction, not a curriculum. | Use its library as a hand-designed baseline. |
| **Script2Play** ([2611.11136](https://arxiv.org/abs/2611.11136)) | LLM builds verified training games. Held-out game transfer. | Skill specs come from a human taxonomy. BC only. Motor control. | "We split a target game into its own skills, and we train with RL." |
| **Player-1** ([2610.20584](https://arxiv.org/abs/2610.20584)) | 9B, SFT then PPO, synthetic games, held-out game transfer | 16 hand-designed control-demand games. No decomposition. | Must beat a matched-compute generic suite. |
| **LaMer** ([2512.16848](https://arxiv.org/abs/2512.16848)) / **ORBIT** ([2602.04089](https://arxiv.org/abs/2602.04089)) | Train exploration that transfers to held-out tasks | Short puzzles. No decomposition. | Adopt their cross-episode objective. Claim the long-horizon setting. |
| **arXiv 2611.21710** ([link](https://arxiv.org/abs/2611.21710)) | Same Qwen3.5-9B SFT→RL. "Experience gain" metric. | Learns opponents, not rules. Same game at test. | Borrow the paired with/without-memory protocol. |
| **CurricuLLM** ([2409.18382](https://arxiv.org/abs/2409.18382)) | LLM splits a target into ordered sub-tasks | Robotics. LLM-judge selection. | Name it as the robotics precedent. |
| **SkillHack** ([2207.11584](https://arxiv.org/abs/2207.11584)) | NetHack sub-task environments | Built by hand | Human upper-reference baseline. |

---

## 6. Player-1 and Lumine 2 leave a gap: game mechanics, not motor control

| Axis | Player-1 | Lumine 2 | This direction |
|---|---|---|---|
| Training environments | 16 hand-designed control-demand games ([2610.20584](https://arxiv.org/abs/2610.20584)) | 10,000+ hours across 134 commercial games ([2612.02332](https://arxiv.org/abs/2612.02332)) | Sub-tasks taken from one hard game by an LLM |
| Skill type | Aiming, movement, coordinated inputs | Pixel-to-keyboard/mouse control | Mechanics and strategy (text) |
| Base model | 9B and 35B-A3B | Qwen3.5-9B ([2612.02332](https://arxiv.org/abs/2612.02332)) | Qwen3.5-9B |
| Stated open problem | — | "Low-level control is no longer the primary bottleneck." Memory and in-context learning are "the next frontier" ([2612.02332](https://arxiv.org/abs/2612.02332)) | Targets that frontier directly |

Lumine 2's failure list includes "Lack of Failure Reflection" and "Insufficient Understanding of New Mechanics and Puzzles." After failing, the agent "often retries in the same way under the same conditions" ([HTML §9.1](https://arxiv.org/html/2612.02332)). A text NetHack pipeline cannot fix Lumine's pixel or 3D failures. It **can** test reflection and new-mechanic learning cheaply and under control. That framing makes the direction **complementary** to Lumine-style agents.

---

## 7. Baselines and controls reviewers will demand

| # | Control | Question it answers | Grounding |
|---|---|---|---|
| 1 | RL on full NLE, same compute | Do sub-tasks beat training longer on the game itself? | EnvGen's equal-step comparison ([2403.12014](https://arxiv.org/html/2403.12014)) |
| 2 | **DAPO-style filter** on a uniform sub-task mix | Is the curriculum more than dropping zero-gradient groups? | [2503.14476](https://arxiv.org/abs/2503.14476) |
| 3 | Flat mix of the same sub-tasks (no ordering) | Does ordering matter, or only the content? | PAPRIKA: +1.4% for ordering ([2502.17543](https://arxiv.org/html/2502.17543v2)) |
| 4 | EnvGen-style config edits in NetHack+ | Do sub-games beat knob edits of the full game? | 17 difficulty settings ([2612.06161](https://arxiv.org/abs/2612.06161)) |
| 5 | Random checkpoint starts (NetHack+) | Do LLM-designed starting states beat random ones? | Save/restore ([2612.06161](https://arxiv.org/abs/2612.06161)) |
| 6 | Human decomposition: SkillHack / MiniHack tasks / CodeHack skills | Is the LLM's split as good as a human's? | [2207.11584](https://arxiv.org/abs/2207.11584), [2609.31076](https://arxiv.org/abs/2609.31076) |
| 7 | **Matched-compute generic suite** (Player-1-Gym style) | Does target-specific decomposition beat generic diversity? | [2610.20584](https://arxiv.org/abs/2610.20584) |
| 8 | SPADE-style open-ended generator | Does grounding in the game beat grounding in a corpus? | [2608.19197](https://arxiv.org/abs/2608.19197) |
| 9 | **RL-only arm** vs SFT warm-up; SFT-only and Instruct arms | Does SFT on NetHack data hurt transfer? | [2601.18217](https://arxiv.org/abs/2601.18217); SPIRAL Instruct control ([2506.24119](https://arxiv.org/html/2506.24119)) |
| 10 | **Per-episode RL vs cross-episode objective** | Is the gain meta-learning, or just better skills? | [2512.16848](https://arxiv.org/abs/2512.16848), [2503.04808](https://arxiv.org/abs/2503.04808) |
| 11 | Sequential pass@k vs independent pass@k | Does the agent learn across attempts? | LaMer pass@1/2/3 ([2512.16848](https://arxiv.org/abs/2512.16848)) |
| 12 | Paired with/without memory | Is it experience gain or single-episode skill? | [2611.21710](https://arxiv.org/abs/2611.21710) |
| 13 | Irrelevant-ban prompt; action masking; key remap | Is the anti-hint a real skill ablation? | Section 3; PIPE ([2602.01611](https://arxiv.org/abs/2602.01611)) |
| 14 | Spurious-reward run | Do gains come from the task signal at all? | [2506.10947](https://arxiv.org/abs/2506.10947) |
| 15 | Wiki-in-prompt vs practice sub-tasks | Does practice close the knowing-doing gap better than reading? | [2504.16078](https://arxiv.org/abs/2504.16078) |
| 16 | General-benchmark regressions (AIME, GPQA, ARC) | Did game training cost general skills? | GameScaling collapse ([2610.20584](https://arxiv.org/html/2610.20584)); Reasoning Gym ARC drop [fetch-tool summary] ([2505.24760](https://arxiv.org/html/2505.24760)) |
| 17 | **RLVE-style rule:** per-sub-task window, step up at 90% | Does a 10-40% band beat a simple promote-at-90% rule? | [2511.07317](https://arxiv.org/abs/2511.07317) |

---

## 8. Design changes the literature suggests

1. **Test the band against about 50%.** Run 10-40% against 25-75% and against p(1−p) sampling and against RLVE's per-environment rule (window of 4 levels, step up at 90%) ([2511.07317](https://arxiv.org/abs/2511.07317)). Every selection rule found peaks near 50% ([2504.03380](https://arxiv.org/abs/2504.03380); [2408.15099](https://arxiv.org/abs/2408.15099)). Also try SPADE's hint-gap signal, which beat EMA learning progress by 2.4 points [fetch-tool summary] ([2608.19197](https://arxiv.org/html/2608.19197)).
2. **Make DAPO filtering the floor.** Report the curriculum's gain *over* DAPO, not over uniform sampling ([2503.14476](https://arxiv.org/abs/2503.14476)).
3. **Add a cross-episode objective,** or drop the meta-learning claim.
   - LaMer: +11 to +19% over per-episode RL ([2512.16848](https://arxiv.org/abs/2512.16848)).
   - Single-turn training gains only +0.9 pp from a second attempt ([2503.04808](https://arxiv.org/abs/2503.04808)).
   - For long NetHack episodes, use online compaction with credit spread across segments ([2611.21710](https://arxiv.org/abs/2611.21710)).
4. **Run an RL-only arm.** SFT warm-up hurts transfer to domains outside the SFT data ([2601.18217](https://arxiv.org/abs/2601.18217)). SFT on correction traces can collapse ([2409.12917](https://arxiv.org/abs/2409.12917)). But Player-1's SFT-only arm (17.67%) was far below SFT+RL (51.67%) ([2610.20584](https://arxiv.org/abs/2610.20584)). The right SFT dose is an open question. Mixed-data SFT is a middle option.
5. **Add a matched-compute generic suite.** Player-1's 2→16-environment curve is the result to beat ([2610.20584](https://arxiv.org/html/2610.20584)).
6. **Choose the second game so it shares a named skill.** SPIRAL's 91.7% (matched skill) vs 1.1% (mismatched) means a game with no shared skill makes a null result impossible to read ([2506.24119](https://arxiv.org/html/2506.24119)). Suggested order, from near to far:
   - near: held-out MiniHack tasks → BabyAI-Text → Baba Is AI ([2407.13729](https://arxiv.org/abs/2407.13729))
   - mid: Crafter via BALROG ([2411.13543](https://arxiv.org/abs/2411.13543))
   - far: text Tetris ([2505.15146](https://arxiv.org/html/2505.15146)) → Gardner minichess ([pgx](https://github.com/sotetsuk/pgx))
   - **Add a rule-shift test:** NetHack with changed item effects. No such benchmark exists, so this is itself a contribution.
7. **Add diversity pressure and a forgetting check.**
   - SPADE without a corpus fell to 0.04 diversity and emitted one environment 41 times [fetch-tool summary] ([2608.19197](https://arxiv.org/html/2608.19197)).
   - Re-sample sub-tasks whose scores drop, as TSCL does ([1707.00183](https://arxiv.org/abs/1707.00183)).
8. **Harden validation.**
   - Report the rejection rate for each check. SkillGym's 39.2% suggests most sub-tasks will fail a strict skill test ([2609.27717](https://arxiv.org/html/2609.27717)).
   - Re-validate with the policy under training, since hacking rises with difficulty ([2605.02964](https://arxiv.org/abs/2605.02964)).
   - Confirm in the sandbox that only the game can write the log.
   - Read the oracle and no-op results from engine state, not from an LLM judge. OMNI-EPIC's code detector agreed with humans only 72.7% of the time [fetch-tool summary] ([2405.15568](https://arxiv.org/html/2405.15568)).
9. **Add a horizon knob.** Lengthening the turn cap over training reduced collapse ([2509.08755](https://arxiv.org/abs/2509.08755)).
10. **Make states richer.** Goal-irrelevant distractor features improved cross-domain robustness ([2601.18217](https://arxiv.org/abs/2601.18217)).
11. **Report standard NetHack metrics.**
    - BALROG progression, where the best frontier model is about 1.5% [fetch-tool summary] ([2411.13543](https://arxiv.org/abs/2411.13543)).
    - NetHack+ BAL_min ([2612.06161](https://arxiv.org/abs/2612.06161)).
    - Attempt-2 minus attempt-1 slope.
    - Separate scores for "stated the rule" and "acted on the rule."
12. **Design knobs the RLVE way** ([2511.07317](https://arxiv.org/abs/2511.07317)).
    - Nest levels: level N+1 contains level N as a sub-problem (sorting N+1 items includes sorting N).
    - Keep a difficulty window per sub-task, not one global band. Add what RLVE lacks: step down when a sub-task's score drops (also a forgetting check).
    - Log the **effective prompt ratio** (share of rollout groups with mixed rewards). It shows directly whether training stays in the ZPD.
    - Run a count-scaling curve: 1, 4, 16 and all sub-tasks, as RLVE does with 1→256 environments.

---

## 9. Open questions and limits of this review

- **Snippet-only items:** STAR-MARL (LLM sub-task trees for football), CodeHack's RL model names, Script2Play's ViZDoom numbers, AutumnBench, the METR December 2026 figures, and the SMDD-Bench hacking claim.
- **Abstract-only items:** GenSim, AgentGen, AWM, Agent-World, GenEnv and RLAnything were not read in full, so their filters may include skill checks this review missed.
- **Possible misses:** very recent preprints (Nov-Dec 2026) may be missing. The skill-decomposition search covered about 47 abstracts and about 10 queries.
- **Untested in the literature:** (a) whether LLM-chosen decompositions match human ones; (b) whether a decomposed curriculum transfers *exploration* to a structurally different game; (c) whether a 10-40% band beats a band near 50% for multi-turn agents.

---

## Conclusion

The defensible contribution is narrower than "the first curriculum pipeline for games." It is **target-anchored decomposition with a causal skill check**. Sub-tasks come from one hard game, and each is shown to need its skill: a hint helps, a ban hurts, and the log confirms the skill was used. Then comes the first test of whether that training transfers beyond NetHack. Every other stage should be framed as standard practice, and run against its standard baseline (DAPO, a generic suite, cross-episode RL). The biggest risk is not novelty but attribution. Without the per-episode vs cross-episode control and the matched generic suite, a positive result can be explained by "more diverse RL data" rather than by decomposition or meta-learning.

The literature also suggests a sharper framing. Lumine 2 says control is solved and in-context learning of new mechanics is the bottleneck. Player-1 shows generic diversity drives transfer. That leaves one open question: **does practicing a game's own mechanics teach an agent how to learn new mechanics?** A cheap, controlled NetHack testbed with a rule-shift variant could answer it before anyone pays for it at Lumine scale.
