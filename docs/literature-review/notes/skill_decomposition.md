# Skill / Sub-task Decomposition of Games and Tasks for Agent Training (focus 2022-2026)

Scope note: the direction being reviewed is an automatic pipeline. An LLM decomposes a hard game (e.g. NetHack) into short trainable sub-tasks with program-checked pass criteria. Each sub-task is validated, the set is run as a curriculum, an LLM agent (Qwen3.5-9B, SFT then RL) is trained on it, and the agent is tested on the full hard game and on a new game that was never decomposed.

Method: abstracts were pulled from arxiv.org/abs pages for about 47 papers. For SkillHack, MaestroMotif, EnvGen, NetPlay, CodeHack, Script2Play and Player-1, the full text (arXiv HTML or PDF) was read for numbers. Anything taken only from search-engine summaries is marked **[snippet only]**. openreview.net and export.arxiv.org were blocked by the network proxy, so STAR-MARL could not be read.

---

## Q1. Skill-based RL and skill agents in NetHack / MiniHack

### Takeaway
In NetHack, skills have been either **hand-designed** or **chosen by humans and then given LLM-written rewards**:
- SkillHack: hand-built skill environments.
- HiHack: AutoAscend's hand-coded strategies.
- NetPlay and CodeHack: hand-written skill code.
- MaestroMotif: an LLM writes the rewards, but the authors chose the 5 skills.

Every one of these shows that skills help a lot. None of them has an LLM decompose NetHack into separate, verified sub-environments by itself.

### Cited Findings
- **MiniHack (2021)** is a sandbox for building custom RL environments from NetHack's full set of entities and dynamics. Levels are written in a human-readable description language or through a Python interface. It is the substrate that SkillHack and the later NetHack sub-task work build on. — [Samvelyan et al., arXiv 2109.13202](https://arxiv.org/abs/2109.13202)
- **SkillHack + Hierarchical Kickstarting (HKS), CoLLAs 2022.**
  - SkillHack has "8 unique task environments, each of which has an associated set of skill acquisition environments for mastering the individual skills necessary for completing each task," covering navigation, combat and item manipulation. — [Matthews, Samvelyan, Parker-Holder et al., arXiv 2207.11584](https://arxiv.org/abs/2207.11584)
  - Example tasks are compositions of named skills. BATTLE = PickUp sword, Wield, Fight. MEDUSA = PickUp + PutOn towel (blindfold), open door, NavigateBlind. SEA MONSTERS = TakeOff, PickUp, Wear armour. Skill environments include TakeOff, PickUp and NavigateWater. — [arXiv 2207.11584 (Table 1, Fig. 2)](https://arxiv.org/pdf/2207.11584)
  - Skill experts are pretrained with RL in the skill environments. Baselines are vanilla RL, RND, the Options Framework (frozen experts plus a policy over options) and Kickstarting, all trained for 2×10^8 steps over at least 3 seeds. — [arXiv 2207.11584](https://arxiv.org/pdf/2207.11584)
  - Results: HKS "outperforms other baselines on the overall suite of SkillHack tasks," but "there is still significant room for methods to improve." The authors argue that predefined skills are a useful inductive bias. — [arXiv 2207.11584](https://arxiv.org/abs/2207.11584)
  - How it differs from the direction: the decomposition is **entirely hand-designed** by researchers, the students are small RL nets rather than LLMs, and tasks are small MiniHack levels, not full NetHack. There is no held-out game.
- **"NetHack is Hard to Hack" / HiHack (NeurIPS 2023).**
  - The authors instrumented AutoAscend, the winning symbolic agent of the NeurIPS 2021 NetHack Challenge, to log its internal strategy selection. This gave one of the largest NetHack demonstration datasets, with hierarchical strategy labels. — [Piterbarg, Pinto, Fergus, arXiv 2305.19240](https://arxiv.org/abs/2305.19240)
  - Symbolic agents beat neural ones by more than 4× in median score at the 2021 challenge.
  - The hierarchical neural agent improved on prior fully neural policies by 127% offline and 25% online in median score. Still, "mere scaling is insufficient to bridge the performance gap" with symbolic agents or top humans. — [arXiv 2305.19240](https://arxiv.org/abs/2305.19240)
  - How it differs: the skill decomposition comes from a **hand-coded expert's strategy labels**, not from an LLM. Training is behaviour cloning plus RL of a neural net.
- **NetPlay (IEEE CoG 2024)**, the first LLM zero-shot NetHack agent.
  - It "prompts the LLM to choose from predefined skills," and it interrupts running skills on important game events. It struggles with ambiguous task descriptions and lacks explicit feedback. — [Jeurissen, Perez-Liebana, Gow, arXiv 2403.00690](https://arxiv.org/abs/2403.00690)
  - Full-game mean score (± s.e.): NetPlay unguided 284.85 ± 222.10, NetPlay guided 405.00 ± 216.38, a simple handcrafted agent 250.24 ± 159.17, AutoAscend 11,341.94 ± 11,625.39. Mean depth: 2.60, 2.00, 2.35 and 4.01 respectively. — [arXiv 2403.00690 (results table)](https://arxiv.org/html/2403.00690)
- **LuckyMera (2023)** is a modular NetHack framework built from "skills" that can be hard-coded or neural RL. It can save trajectories as datasets, and its baseline agent reaches state-of-the-art full-game performance. — [Quarantiello et al., arXiv 2307.08532](https://arxiv.org/abs/2307.08532)
- **Motif (ICLR 2024).**
  - Motif elicits LLM preferences over pairs of NetHack event captions and turns them into an intrinsic reward for RL.
  - Trained only on that intrinsic reward, the agent scores higher than one trained directly on game score.
  - Combined with the environment reward, it "makes progress on tasks where no advancements have ever been made without demonstrations." — [Klissarov et al., arXiv 2310.00166](https://arxiv.org/abs/2310.00166)
  - How it differs: there is no decomposition. It is a single shaped reward.
- **MaestroMotif (ICLR 2025)**, the closest NetHack work.
  - Skills are designed from natural-language descriptions. An LLM's preference feedback (via Motif) produces each skill's reward. An LLM coder (Llama 3.1 405B) writes the Python **initiation and termination functions**, a train-time policy over skills, and at deployment a code policy that composes skills for new tasks. — [Klissarov, Henaff, Raileanu et al., arXiv 2412.08542](https://arxiv.org/abs/2412.08542); [full text](https://arxiv.org/html/2412.08542)
  - The skills are **chosen by humans**: "Playing the role of agent designers, we choose and describe the following skills: the Discoverer, the Descender, the Ascender, the Merchant and the Worshipper." Llama 3.1 70B annotates preferences, partly over the Dungeons and Data dataset. — [arXiv 2412.08542 full text](https://arxiv.org/html/2412.08542)
  - The evaluation suite covers navigation, interaction and composite tasks, e.g. Gnomish Mines, Delphi, Minetown, Transactions, Price Identified, BUC Identified. MaestroMotif zero-shot "largely outperforms all baselines," including task-specific RL with privileged task-reward-plus-score. — [arXiv 2412.08542 full text](https://arxiv.org/html/2412.08542)
  - How it differs:
    - The human picks the skill list.
    - The skills are trained **inside full NLE**, not in generated sub-environments.
    - Pass criteria are LLM-written termination functions plus preference rewards, not validated, program-checked sub-task environments.
    - The agent is a small RL policy, not a fine-tuned LLM.
    - There is no held-out game.
- **Skill Set Optimization (SSO, ICML 2024).**
  - SSO extracts common high-reward subtrajectories and turns them into in-context "skills" (a subgoal plus instructions) for an LLM actor. It prunes skills that stop producing reward.
  - It beats baselines by 40% on a custom MiniHack task (key → door → levitation → cross lava) and the previous SOTA on ScienceWorld by 35%. — [Nottingham et al., arXiv 2402.03244](https://arxiv.org/abs/2402.03244)
  - How it differs: skills are mined from experience and used in-context. There is no weight training and no sub-environment generation.
- **CodeHack: "Up and Down the Abstraction Ladder" (Sep 2026).**
  - A library of code-based NetHack skills with natural-language descriptions. NetHack experiments use "a curated repertoire of 78 skills." MiniHack uses subsets plus 7 extra skills (lava crossing, levitation). — [Cupiał, Tuyls, Wołczyk et al., arXiv 2609.31076](https://arxiv.org/abs/2609.31076); [full text](https://arxiv.org/html/2609.31076)
  - Compared with primitive actions, zero-shot skills "nearly triple game progression" and cut inference cost per episode by 86%. In RL, skill-based agents achieve "a 7.2x larger average gain in dungeon level over the same training budget." — [arXiv 2609.31076](https://arxiv.org/abs/2609.31076)
  - Per a search summary, the RL runs train Llama-3.1-8B-Instruct and Qwen-3.5-4B with PPO. **[snippet only for the model names]** — [arXiv 2609.31076](https://arxiv.org/pdf/2609.31076)
  - The authors say: "The skill library is hand-designed and necessarily incomplete," and the current results "do not come close to solving NetHack." — [arXiv 2609.31076 full text](https://arxiv.org/html/2609.31076)
- **BALROG (2024)** benchmarks LLMs and VLMs on games including full NLE. Models "struggle significantly with more challenging tasks," and vision input often hurts. — [Paglieri et al., arXiv 2411.13543](https://arxiv.org/abs/2411.13543)
  - BALROG also includes a NetHack-wiki-graded knowledge questionnaire. Agents often eat rotten food or ascend the level-1 stairs early (a "knowing vs. doing" gap). **[snippet only]** — [arXiv 2411.13543](https://arxiv.org/pdf/2411.13543)

### Inferences
- The NetHack line shows a consistent pattern: skills are a large win (SkillHack/HKS, HiHack, CodeHack's ~3× progression and 7.2× RL gain, MaestroMotif), but **the skill inventory always comes from humans**.
- Automating "which skills and sub-tasks exist, and how do we check them" is the unclaimed step. The direction's contribution would be replacing SkillHack's hand-built skill environments and CodeHack's hand-written 78-skill list with LLM-generated, validated sub-environments.
- CodeHack (2026) is the most direct recent competitor on the "LLM agent + NetHack skills + RL" axis. It is a natural baseline: a hand-designed skill library versus an auto-generated sub-task curriculum.
- The BALROG knowing-vs-doing gap suggests that wiki-derived mechanics turned into *practice* sub-tasks, rather than just prompt context, target a documented weakness. This is an inference, not tested.

### Gaps
- The numbers in SkillHack's per-task results table and the exact count of skill environments were not extracted from the PDF; only the qualitative "HKS outperforms" claim was verified.
- MaestroMotif's Table 1 success rates did not parse from the HTML. Only the qualitative claims were verified.
- Whether CodeHack's RL agents trained on skills transfer to any non-NetHack game: not checked.

---

## Q2. Option / skill discovery foundations (brief)

### Takeaway
Classic unsupervised skill discovery and option learning find skills from reward or diversity signals, with no semantic prior. The repeated criticism, voiced by the LLM-era papers below, is that the skills they find are often not meaningful in large environments.

### Cited Findings
- Agentic Skill Discovery's motivation: "existing skill discovery techniques with reinforcement learning acquire skills by an exhaustive exploration but often yield non-meaningful behaviors." The same paper notes that top-down decomposition and bottom-up combination both need an initial skill library. — [Zhao, Weber, Wermter, arXiv 2405.15019](https://arxiv.org/abs/2405.15019)
- ELLM makes the same point for exploration: novelty-based intrinsic motivation "offer[s] limited benefits in large environments where most discovered novelty is irrelevant for downstream tasks." — [Du et al., arXiv 2302.06692](https://arxiv.org/abs/2302.06692)
- SkillHack lists the sources skills can come from: they "be hand coded with some heuristic policy, or be trained with RL on a set of skill-specific environments." It cites diversity-based discovery (Eysenbach et al., 2018, i.e. DIAYN) as another option. — [arXiv 2207.11584](https://arxiv.org/pdf/2207.11584)
- Options in SkillHack use the standard (I, π, β) tuple: initiation set, policy and termination (Sutton et al., 1999). MaestroMotif keeps this formalism, with LLM-written initiation and termination code. — [arXiv 2207.11584](https://arxiv.org/pdf/2207.11584); [arXiv 2412.08542](https://arxiv.org/html/2412.08542)

### Inferences
- The direction's "program-checked pass criteria" are effectively LLM-written termination conditions (β) for options, defined in standalone environments. That links the direction to the options literature, and the related-work section can say so.

### Gaps
- The primary DIAYN (arXiv 1802.06070), option-critic (arXiv 1609.05140) and deep skill chaining papers were not fetched this session. They are cited here only through secondary mentions.

---

## Q3. LLM-proposed subgoals, skills, curricula and rewards

### Takeaway
LLMs have been used to propose subgoals (ELLM, LgTS), build skill graphs or libraries (Plan4MC, Voyager, DEPS), write rewards (Eureka, Text2Reward, Auto MC-Reward), and generate task or environment curricula (OMNI/OMNI-EPIC, GenSim, RoboGen, CurricuLLM, EnvGen, Eurekaverse).

Only a few take a **given target task** and decompose it into separately trainable sub-tasks that are checked and then used for transfer back: CurricuLLM, GenSim in goal-directed mode, EnvGen, and LEACL. None of them does this for a hard game with an LLM policy and a held-out game.

### Cited Findings

**Subgoal proposal / exploration**
- **ELLM (ICML 2023)** rewards an RL agent for achieving goals an LLM suggests from a description of the current state. It is evaluated in Crafter and Housekeep, gives better coverage of common-sense behaviours, and "usually match[es] or improve[s]" downstream performance. — [Du et al., arXiv 2302.06692](https://arxiv.org/abs/2302.06692)
  - EnvGen reports ELLM uses about 5M LLM calls. — [arXiv 2403.12014](https://arxiv.org/html/2403.12014)
- **LgTS (2023)**: an LLM outputs a *graph* of sub-goals. An RL Teacher-Student algorithm learns policies for them without known dynamics. Tested on gridworld DoorKey and a search-and-rescue domain. — [Shukla et al., arXiv 2310.09454](https://arxiv.org/abs/2310.09454)

**Minecraft tech-tree decomposition and skill libraries**
- **MineDojo (NeurIPS 2022)** provides thousands of open-ended tasks plus an internet-scale knowledge base (YouTube, wiki, Reddit), and a video-language model used as a learned reward. — [Fan et al., arXiv 2206.08853](https://arxiv.org/abs/2206.08853)
- **DEPS (NeurIPS 2023)**: an LLM planner with describe/explain error correction and a trainable goal *selector* that ranks parallel sub-goals by estimated steps. It is the "first zero-shot multi-task agent" to robustly do 70+ Minecraft tasks, at "nearly double the overall performances." — [Wang et al., arXiv 2302.01560](https://arxiv.org/abs/2302.01560)
- **Plan4MC (2023)** learns three types of fine-grained basic skills with RL and intrinsic rewards. An LLM builds a **skill graph** of skill relationships, and a search walks the graph. It solves 40 Minecraft tasks, many needing more than 10 sequential skills, without demonstrations. — [Yuan et al., arXiv 2303.16563](https://arxiv.org/abs/2303.16563)
  - How it differs: the skill *types* are human-defined. The LLM only orders and relates them.
- **Voyager (2023)**: an automatic curriculum, a code skill library and self-verification with GPT-4 as a black box, with no fine-tuning. It gets 3.3× more unique items and unlocks tech-tree milestones up to 15.3× faster, and the skill library transfers to a new Minecraft world. — [Wang et al., arXiv 2305.16291](https://arxiv.org/abs/2305.16291)
  - How it differs: skills are prompts/code for a frozen LLM, not training sub-tasks. Self-verification is done by an LLM, not a program.
- **Code as Policies (2022)**: LLMs write hierarchical robot policy code that calls perception and control APIs, recursively defining undefined functions. — [Liang et al., arXiv 2209.07753](https://arxiv.org/abs/2209.07753)
- **ADaPT (2023)** decomposes recursively "as needed" when the executor LLM fails. Gains are up to +28.3% on ALFWorld, +27% on WebShop and +33% on TextCraft. — [Prasad et al., arXiv 2311.05772](https://arxiv.org/abs/2311.05772)
  - How it differs: the decomposition happens at inference time and there is no training curriculum.

**Reading the game's documentation** (overlaps Q4)
- **SPRING (NeurIPS 2023)**: GPT-4 reads the Crafter paper's LaTeX source and reasons over a DAG of game questions. With no training, it beats RL baselines trained for 1M steps. — [Wu et al., arXiv 2305.15486](https://arxiv.org/abs/2305.15486)
  - EnvGen reports SPRING's Crafter score as 27.3%, using about 2.7K LLM calls on average. — [arXiv 2403.12014](https://arxiv.org/html/2403.12014)

**LLM-written rewards for sub-skills**
- **Eureka (ICLR 2024)**: evolutionary search over LLM-written reward code. It beats human-expert rewards on 83% of 29 environments, with an average normalized improvement of 52%. Its curriculum of rewards enabled pen spinning. — [Ma et al., arXiv 2310.12931](https://arxiv.org/abs/2310.12931)
- **Text2Reward (ICLR 2024)**: LLM-written shaped dense reward code. It matches or beats expert rewards on 13 of 17 manipulation tasks, and learns six novel locomotion behaviours at more than 94% success. — [Xie et al., arXiv 2309.11489](https://arxiv.org/abs/2309.11489)
- **Auto MC-Reward (CVPR 2024)**: in Minecraft, an LLM Reward Designer, a Reward Critic that checks the code, and a Trajectory Analyzer that suggests fixes. This improves diamond-obtaining with lava avoidance. — [Li et al., arXiv 2312.09238](https://arxiv.org/abs/2312.09238)

**Open-ended task generation**
- **OMNI (ICLR 2024)** uses a foundation model as a "model of interestingness" to choose tasks that are both learnable and interesting. It beats uniform sampling and learning-progress-only selection. — [Zhang, Lehman, Stanley, Clune, arXiv 2306.01711](https://arxiv.org/abs/2306.01711)
- **OMNI-EPIC (2024)**: foundation models write *code* for both environments and reward functions for the next learnable and interesting task, adapting to the RL agent's progress. — [Faldor et al., arXiv 2405.15568](https://arxiv.org/abs/2405.15568)
  - How it differs: it is open-ended rather than decomposing a target. Success is judged by code-defined rewards, and there is no target game to transfer back to.

**Target-task → sub-task curricula** (closest structure to the direction)
- **CurricuLLM (ICRA 2025)**, three steps:
  - (1) The LLM generates a sequence of subtasks in natural language toward a target task.
  - (2) It translates each into executable reward code **and goal-distribution code**.
  - (3) It evaluates trained policies from trajectory rollouts against the subtask description.
  - Tested on manipulation, navigation and locomotion, with a real humanoid. — [Ryu et al., arXiv 2409.18382](https://arxiv.org/abs/2409.18382)
  - How it differs: robotics, not games. Subtasks share one simulator, the policy is a small RL net, and there is no held-out domain.
- **GenSim (ICLR 2024)**, "goal-directed generation": "a target task is given to the LLM and the LLM proposes a task curriculum to solve the target task." The LLM writes simulation programs and expert demos, expanding a benchmark about 10× to more than 100 tasks. Multitask policies pretrained on GPT-4-generated tasks transfer better to unseen long-horizon real tasks (+25%). — [Wang et al., arXiv 2310.01361](https://arxiv.org/abs/2310.01361)
- **RoboGen (ICML 2024)**: propose → generate scene → **decompose into sub-tasks** → pick a learning method (RL, motion planning or trajectory optimization) → generate supervision → learn. — [Wang et al., arXiv 2311.01455](https://arxiv.org/abs/2311.01455)
- **Agentic Skill Discovery (2024)**: an LLM proposes tasks. For each, it samples reward **and success-determination functions** for RL, and a VLM independently verifies the learned behaviours. The skill library grows from zero skills. — [Zhao et al., arXiv 2405.15019](https://arxiv.org/abs/2405.15019)
- **Eurekaverse (CoRL 2024)**: LLM-coded environment curriculum for quadruped parkour, with sim-to-real transfer. It beats human-designed courses. — [Liang et al., arXiv 2411.01775](https://arxiv.org/abs/2411.01775)
- **LEACL (IROS 2026)**: the LLM decomposes long-horizon LIBERO manipulation tasks into subtasks *and* generates the ACL specifications (parameter spaces, difficulty measures) for each, using only sparse rewards. It beats human-designed dense rewards asymptotically on 5 tasks. — [Heravi et al., arXiv 2607.23515](https://arxiv.org/abs/2607.23515)
- **STAR-MARL**: LLMs decompose a multi-agent game target task (5v5 football) into a tree of sub-tasks, with separate decomposition, refinement and rule-reasoning LLMs, recursing until no sub-task needs breakdown. **[snippet only; openreview blocked, full text not read; venue/date unverified]** — [OpenReview PDF](https://openreview.net/pdf/741b382172509de0185feed9255357946fa1520e.pdf)

**Verified self-generated tasks for LLM agents**
- **Self-Challenging Agents (2025)**: the LLM generates "Code-as-Task" problems, each with an instruction, a **verification function**, and solution plus failure cases that serve as tests. Low-quality tasks are filtered out, then the model trains on them with RL. Llama-3.1-8B-Instruct improves more than 2× on M3ToolEval and TauBench. — [Zhou, Levine, Weston et al., arXiv 2506.01716](https://arxiv.org/abs/2506.01716)
- **AgentGen (KDD 2025)**: an LLM synthesizes environments and planning tasks, with Bi-Evol making easier and harder variants. Instruction-tuned Llama-3.1-8B beats GPT-3.5 on AgentBoard. — [Hu et al., arXiv 2408.00764](https://arxiv.org/abs/2408.00764)
- **SKILL0 (Apr 2026)**: a training-time curriculum that starts with full skill context and gradually withdraws it to internalize skills into weights. Gains over standard RL: +9.7% ALFWorld, +6.6% Search-QA, +10.1% WebShop. — [Lu et al., arXiv 2604.02268](https://arxiv.org/abs/2604.02268)

### Inferences
- The ingredients of the direction already exist separately:
  - target-to-subtask decomposition (CurricuLLM, GenSim goal-directed, LEACL, STAR-MARL);
  - code-defined success checks (CurricuLLM's goal code, Agentic Skill Discovery's success functions, Self-Challenging's verification functions with pass/fail tests);
  - LLM-coded environments (OMNI-EPIC, GenSim, Eurekaverse).
- What is new is combining them for a *hard game* with an *LLM policy* and a *held-out-game* test.
- Self-Challenging's "verification function + solution + failure cases" filter is a close template for the direction's "validate each sub-task" step: a sub-task is accepted only if a reference solution passes and known failures fail.
- Reviewers will likely ask how this differs from CurricuLLM/GenSim applied to games. The answer has to rest on three things: separate executable sub-games rather than reward or goal variants in one simulator, mechanics grounded in a game wiki or code, and transfer to an undecomposed game.

### Gaps
- No primary source was found that applies the CurricuLLM/GenSim target-decomposition pattern to NetHack or another roguelike.
- The STAR-MARL details are unverified (blocked host).

---

## Q4. Extracting mechanics from game rules, manuals, papers, wikis or code

### Takeaway
LLMs can read manuals and papers to shape rewards or plans (Read and Reap, SPRING), use wiki-scale knowledge (MineDojo), and turn rules into executable code (GameCWM, PlayTrain, WorldCoder, Script2Play's offline rule model). No work was found that turns a game's wiki or source into a *curriculum of trainable sub-games*.

### Cited Findings
- **Read and Reward (NeurIPS 2023)**: a QA-extraction module summarizes Atari developer manuals, and a reasoning module assigns auxiliary rewards when object-agent interactions match the manual. Multiple RL algorithms gain in performance and speed. — [Wu et al., arXiv 2302.04449](https://arxiv.org/abs/2302.04449)
- **SPRING** reads the Crafter paper's LaTeX as game context (see Q3). — [arXiv 2305.15486](https://arxiv.org/abs/2305.15486)
- **MineDojo** has an internet-scale knowledge base that includes Minecraft wiki pages. — [arXiv 2206.08853](https://arxiv.org/abs/2206.08853)
- **NetPlay** found the LLM agent "performs best with detailed context information," pointing to the need for dynamic context in complex games. — [arXiv 2403.00690](https://arxiv.org/abs/2403.00690)
- **Distilling Game Code World Model generation (May 2026)**:
  - A dataset of 30 games, plus a verification framework that checks generated code against structural and semantic game properties.
  - SFT followed by RLVR teaches Qwen2.5-3B to translate game rules into Python environments (rules, legal actions, transitions, observations, rewards).
  - SFT raises syntactic correctness, and RLVR improves execution-level rule adherence. — [Serapio et al., arXiv 2605.24375](https://arxiv.org/abs/2605.24375)
- **PlayTrain (Sep 2026)**: an LLM generates self-contained JavaScript games from a minimal prompt, including clones of Atari and ProcGen games and modified variants (new test sets, procedural generation, dynamics). An RL pipeline trains on them at more than 1M agent-decisions per second on one GPU node. — [Truong, Ying, Gershman et al., arXiv 2609.09059](https://arxiv.org/abs/2609.09059)
- **Octax (Oct 2025)**: JAX CHIP-8 arcade environments whose modular design supports generating new environments with LLMs. — [Radji et al., arXiv 2510.01764](https://arxiv.org/abs/2510.01764)
- **WorldCoder (NeurIPS 2024)**: an agent writes a Python world model from interaction and transfers knowledge across environments by editing the code. — [Tang, Key, Ellis, arXiv 2402.12275](https://arxiv.org/abs/2402.12275)

### Inferences
- The GameCWM verification framework and PlayTrain's game cloning show that rules → executable environment, with automated checks, now works even for small models. The direction's "decompose NetHack into sub-games" could reuse NetHack's own engine through MiniHack's description language, which makes sub-games faithful to the real mechanics by construction. That is an advantage over writing sub-games from scratch.
- There is a reported knowing-vs-doing gap (BALROG, snippet only). It suggests a key test of the direction: does turning wiki mechanics into practice sub-tasks close the gap better than putting the same wiki text in the prompt?

### Gaps
- No paper was found that uses the **NetHack wiki** (or NetHack source) to automatically produce MiniHack curricula. The search found BALROG, NetPlay, Motif, diff history and CodeHack, none of which does this.
- Manual-reading work uses the documents for reward or planning context, not to define separate training environments.

---

## Q5. 2025-2026 work that auto-generates sub-games/environments for a target and tests transfer

### Takeaway
The 2025-2026 trend is LLM coding agents building verified training games, and transfer *across* games is now commonly shown: Script2Play, Player-1, the social-deduction environments paper, SPIRAL, ViGaL, PhantomEnvironments, Kinetix.

**EnvGen (2024) remains the only verified case found where an LLM generates training sub-environments *for a specific target game* and the gain is measured back on that game.** It uses a small RL agent and config-level variants, not an LLM agent with verified sub-games.

### Cited Findings
- **EnvGen (COLM 2024).**
  - Method: the LLM gets the task description and the simulator's objectives, then generates environment configurations (terrain, starting items, etc.). A small RL agent trains on a mix of original and generated environments, and the LLM adapts the environments based on per-achievement success in the *original* game. — [Zala, Cho, Lin, Yoon, Bansal, arXiv 2403.12014](https://arxiv.org/abs/2403.12014)
  - Crafter results: a 4M-parameter PPO agent with EnvGen scores **32.2%**, versus 26.4% for training only in Crafter with the same step budget (1.96M steps). SPRING (GPT-4 agent) scores 27.3%, and MuZero+SPR (150M pretraining steps) 16.4%.
  - It uses only 4 LLM calls in total, against about 2.7K for SPRING and 5M for ELLM.
  - LLM ablation: GPT-4-Turbo 29.9%, Deepseek Coder 33B 26.3%, GPT-3.5-Turbo 21.5%. — [arXiv 2403.12014 full text](https://arxiv.org/html/2403.12014)
  - How it differs:
    - The sub-environments are *parameter configs of the same simulator*, not new mechanic-isolating sub-games with their own pass checks.
    - There is no separate validation of each sub-task.
    - The student is a small RL net.
    - Crafter and Heist are each studied as a target. There is no "train on decomposition of game A, test on undecomposed game B."
- **Script2Play: "From Game Generation to Game Playing" (Roblox / Penn State, Nov 2026).**
  - An LLM coding agent builds executable games in Roblox and Minecraft from a **natural-language skill specification** (e.g. navigation, dynamic obstacle avoidance, moving-target aiming, combat, object interaction). Each spec includes "a task contract defining the instructed target, completion condition, and prohibited events." — [Liu, Wu, Ma et al., arXiv 2611.11136](https://arxiv.org/abs/2611.11136); [full text](https://arxiv.org/html/2611.11136)
  - The agent also writes a scripted teacher, a task verifier, and an offline Python implementation of the game rules for auditing. "Only rollouts that complete the instructed task and pass verification" enter training. — [arXiv 2611.11136 full text](https://arxiv.org/html/2611.11136)
  - A 4B VLM is trained with **behaviour cloning only** (no RL) on 150.3 hours of synthetic gameplay. It is evaluated on OpenHA (Minecraft) and zero-shot on OmniGameArena (UE5) and ViZDoom. — [arXiv 2611.11136](https://arxiv.org/abs/2611.11136)
  - On ViZDoom it scores 12.92, without ViZDoom data or target-game RL, versus 14.54 for zero-shot Game-TARS MoE-mini, which is described as larger and trained on more data. **[snippet only]** — [arXiv 2611.11136](https://arxiv.org/pdf/2611.11136)
  - How it differs: the skill specs are a **human-chosen generic skill taxonomy**, not an LLM decomposition of a given target game. It uses BC from privileged scripted experts rather than SFT→RL, and covers motor and visual control rather than roguelike strategy.
  - This is the closest 2026 match on "LLM-built, verifier-checked training games + held-out game transfer."
- **Player-1 (Tencent ARC, Oct/Nov 2026).**
  - Player-1-Gym is "sixteen synthetic 2D and 3D environments designed around recurring control demands shared across games," such as "precise aiming, sustained movement, and coordinated inputs." Rewards are programmatically verifiable, and observations and control dynamics are randomized.
  - Training: SFT on 6,044 curated trajectories (Player-1-Data), then multi-environment PPO. — [Ouyang et al., arXiv 2610.20584](https://arxiv.org/abs/2610.20584); [full text](https://arxiv.org/html/2610.20584)
  - Results: on MineDojo-300, Player-1-9B gains +27.8 pp over its SFT policy and Player-1-35B-A3B gains +17.7 pp. Player-1-9B reaches 38.33% versus 23.29% for the best baseline, with further gains on ViZDoom-10 and GameWorld. Cross-game transfer scales with synthetic environment diversity. — [arXiv 2610.20584](https://arxiv.org/abs/2610.20584)
  - Player-1 cites EnvGen. Its environments are hand-designed around shared control demands, not decomposed from a target game. — [arXiv 2610.20584 full text](https://arxiv.org/html/2610.20584)
- **Social Deduction Games for LLM Social Skills (Dec 2026)**: a coding agent compiles natural-language game descriptions plus one shared pseudo-code template into executable social games, and a weaker model trains with GRPO against a stronger partner. **Mixed-game training** improves unseen ToMBench Persuasion, LLM-Coordination Overcooked and MAgIC, "whereas single-game training transfers less consistently." — [Li, Xu, Lyu et al., arXiv 2612.36107](https://arxiv.org/abs/2612.36107)
- **SPIRAL (2025)**: multi-turn self-play RL on zero-sum games (TicTacToe, Kuhn Poker, Simple Negotiation) improves 8 reasoning benchmarks by up to 10%, beating SFT on 25,000 expert game trajectories. Multi-game training is best. — [Liu et al., arXiv 2506.24119](https://arxiv.org/abs/2506.24119)
- **ViGaL "Play to Generalize" (2025)**: RL on simple arcade games such as Snake improves a 7B MLLM on MathVista, MMMU and VSI-Bench. The authors frame this as designing "surrogate tasks for RL post-training." — [Xie et al., arXiv 2506.08011](https://arxiv.org/abs/2506.08011)
- **PhantomEnvironments (Sep 2026)**: purely rule-generated (no LLM) fictional-world search environments train agents that transfer to real multi-hop search benchmarks. Hop count drives transfer more than other complexity factors. — [Kabra et al., arXiv 2609.40221](https://arxiv.org/abs/2609.40221)
- **Kinetix (ICLR 2025)**: tens of millions of procedurally generated 2D physics tasks train a general RL agent that zero-shot solves unseen human-designed environments and fine-tunes better than tabula rasa. — [Matthews et al., arXiv 2410.23208](https://arxiv.org/abs/2410.23208)
- **CAST (Jul 2026)**: game solvers act as turn-level teachers for LLM agents on puzzle games (Sokoban, Minesweeper), with zero-shot tests on ALFWorld and WebShop. **[snippet only]** — [arXiv 2607.25308](https://arxiv.org/abs/2607.25308)
- **Echo (Apr 2026)**: transfer-oriented memory for Minecraft MLLM agents, decomposing knowledge into structure, attribute, process, function and interaction. It gives a 1.3-1.7× speed-up on object unlocking. This is in-context rather than training. — [Li et al., arXiv 2604.05533](https://arxiv.org/abs/2604.05533)

### Inferences
- Two 2026 results back the direction's held-out-game test:
  - diversity of training environments drives cross-game transfer (Player-1's scaling analysis, the social-deduction paper's mixed vs. single game);
  - verifier-filtered generated games can train transferable policies (Script2Play).
- They also raise a risk. If many diverse *generic* environments transfer, reviewers will ask whether *target-specific decomposition* beats an equal-compute generic suite. The direction should include a matched-budget "generic synthetic suite" baseline (Player-1-Gym style), not only a "train on the full game" baseline.
- EnvGen's +5.8 pp (32.2 vs 26.4) on Crafter at equal steps is the clearest prior evidence that LLM-targeted training environments beat simply training longer on the target game.

### Gaps
- No 2025-2026 paper was found that (a) takes one hard game, (b) has an LLM decompose it into separate executable sub-games with program-checked pass criteria, (c) validates them, (d) trains an LLM agent with SFT→RL, and (e) reports both full-game transfer and a held-out undecomposed game. This is based on about 10 searches and about 47 abstracts. Absence cannot be proven, and very recent (Nov-Dec 2026) preprints may be missing.
- Script2Play's per-benchmark tables and its exact skill-category list were not fully extracted.

---

## Q6. Closest prior work to "LLM automatically decomposes a given hard game into trainable, verified sub-tasks"

### Takeaway
No single paper does the whole pipeline. The closest works, ranked by how much of it they cover:
1. **EnvGen**: LLM-generated training environments for a specific target game, with transfer measured back on that game.
2. **MaestroMotif**: LLM-designed, code-terminated skills in NetHack, but the skill list is chosen by humans.
3. **CurricuLLM / GenSim goal-directed / LEACL**: LLM decomposes a target task into code-specified subtasks, but in robotics.
4. **Script2Play**: an LLM coding agent builds verifier-checked training games, with held-out-game transfer, but from a generic skill taxonomy and with BC only.
5. **SkillHack**: the hand-built version of exactly the NetHack decomposition the direction would automate.

### Cited Findings

| Work | Who decomposes? | Sub-task form | Pass check / validation | Student | Back-transfer to target? | Held-out game? |
|---|---|---|---|---|---|---|
| SkillHack/HKS 2022 [2207.11584](https://arxiv.org/abs/2207.11584) | Humans | 8 tasks + per-skill MiniHack envs | Env reward | Small RL net | To the 8 MiniHack tasks (not full NetHack) | No |
| HiHack 2023 [2305.19240](https://arxiv.org/abs/2305.19240) | Hand-coded AutoAscend strategies | Strategy labels | None (BC labels) | Neural BC+RL | Full NetHack (+127% offline / +25% online median) | No |
| MaestroMotif 2024 [2412.08542](https://arxiv.org/abs/2412.08542) | Humans name 5 skills; LLM writes rewards + init/term code | Skills in full NLE | LLM-coded termination | Small RL net | NLE task suite | No |
| CodeHack 2026 [2609.31076](https://arxiv.org/abs/2609.31076) | Humans (78 hand-designed code skills) | Callable skills | n/a | LLM (zero-shot/SFT/RL) | Full NetHack (~3× progression) | No (MiniHack subsets only) |
| EnvGen 2024 [2403.12014](https://arxiv.org/abs/2403.12014) | LLM, from target game's task description and objectives | Env configs of same simulator | Per-achievement success in original game used as feedback | 4M PPO | Crafter 32.2% vs 26.4% | No |
| CurricuLLM 2024 [2409.18382](https://arxiv.org/abs/2409.18382) | LLM, from target task | Subtask reward + goal-distribution code | Rollout evaluation vs. description | RL policy | Target robot task | No |
| GenSim 2023 [2310.01361](https://arxiv.org/abs/2310.01361) | LLM, goal-directed mode from target task | New simulation task programs + demos | Generated programs | Multitask policy | Unseen real tasks (+25%) | Partly (unseen tasks) |
| LEACL 2026 [2607.23515](https://arxiv.org/abs/2607.23515) | LLM | Subtasks + ACL specs | Sparse success | RL | LIBERO long-horizon | No |
| STAR-MARL [OpenReview](https://openreview.net/pdf/741b382172509de0185feed9255357946fa1520e.pdf) **[snippet only]** | LLM (sub-task tree) | Sub-task tree | Unverified | MARL | Football (unverified) | Unverified |
| Script2Play 2026 [2611.11136](https://arxiv.org/abs/2611.11136) | Humans give skill specs; LLM builds games | New executable games | Task verifier + offline rule model; verified rollouts only | 4B VLM, BC only | n/a (no single target) | Yes (ViZDoom, OmniGameArena) |
| Player-1 2026 [2610.20584](https://arxiv.org/abs/2610.20584) | Humans (16 envs, shared control demands) | Synthetic games | Programmatic rewards | 9B / 35B-A3B, SFT→PPO | n/a | Yes (MineDojo-300, ViZDoom-10, GameWorld) |
| Self-Challenging 2025 [2506.01716](https://arxiv.org/abs/2506.01716) | LLM self-generates | Code-as-Task | Verification fn + solution + failure-case tests | 8B LLM, RL | Tool-use benchmarks | n/a |

### Inferences
- The unclaimed combination: **the LLM picks the sub-tasks from the target game itself** (not humans, not a generic taxonomy), **the sub-tasks are separate executable environments with program-checked pass criteria and solvability validation**, **the student is an LLM trained SFT→RL**, and **evaluation covers both the full hard game and an undecomposed held-out game**.
- Baselines the direction should plan for:
  - SkillHack-style hand decomposition (human upper reference);
  - CodeHack's hand skill library;
  - EnvGen-style config variants;
  - a Player-1-style generic synthetic suite at matched compute;
  - training directly on full NLE with the same budget.
- Suggested verification design: borrow Self-Challenging's "reference solution passes, known failures fail" filter and Script2Play's "offline rule model + verifier + only verified rollouts" audit.

### Gaps
- Direct comparisons do not exist. Nobody has run, for example, EnvGen-style generation on NetHack or MaestroMotif with LLM-chosen skills.
- Whether LLM-chosen decompositions match or beat human ones (SkillHack's skill list) is untested in the literature found.
