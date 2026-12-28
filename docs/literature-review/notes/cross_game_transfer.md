# Cross-game transfer: training on games or sub-games, testing on new, unseen games (2022-2026)

Scope: RL agents and LLM/VLM agents. Context: a Qwen3.5-9B agent is trained (SFT, then RL) on verified sub-tasks decomposed from NetHack/MiniHack. It is then tested on (a) full NetHack and (b) a second game that was never decomposed.

Source notes: every arXiv number below comes from the paper's arXiv abstract page or arXiv HTML full text, fetched on 2026-12-28, unless the line says otherwise. Lines marked [SNIPPET] rest only on search-engine summaries and were not checked against the primary text.

## 1. Multi-game RL and embodied-agent transfer (Gato, MGDT, AdA, SIMA/SIMA 2, Game-TARS, NitroGen, Lumine, GameScaling, Player-1)

### Takeaway
Large multi-game agents show positive transfer to held-out games. The gain is largest for games that share an interface and mechanics, and much smaller for "distant" games. In every controlled study found, diversity of training environments, not volume of data, drives transfer. For "distant" worlds, imitation and continued pretraining (CPT) alone plateau.

### Cited Findings
- **Multi-Game Decision Transformer (2022):** one transformer trained offline plays up to 46 Atari games at close to human level. The authors report scaling with model size and "rapid adaptation to new games via fine-tuning". Transfer here means fine-tuning on held-out games, not zero-shot. — [Lee et al., arXiv 2205.15241](https://arxiv.org/abs/2205.15241)
- **Gato (2022):** one network with one set of weights plays Atari, captions images, chats and stacks blocks. The abstract makes no strong claim of zero-shot transfer to new games. — [Reed et al., arXiv 2205.06175](https://arxiv.org/abs/2205.06175)
- **AdA / XLand 2 (2023):** meta-RL over a "vast, smooth and diverse task distribution", with an auto-curriculum that "prioritises tasks at the frontier of an agent's capabilities". The agent adapts to held-out 3D task dynamics at human timescale. The authors show scaling with network size, memory length and "richness of the training task distribution". — [Adaptive Agent Team, arXiv 2301.07608](https://arxiv.org/abs/2301.07608)
- **SIMA 1 (2024):** the multi-environment agent beats environment-specialized agents by a 67% average relative improvement. Zero-shot agents trained on N-1 environments do generic navigation and colour-based object grabbing in the held-out game. On Goat Simulator 3, where the encoders were not visually fine-tuned, the zero-shot agent "performs comparably to the environment-specialized one". The zero-shot and specialized agents are good at different skills, and zero-shot agents miss game-specific skills. — [SIMA Team, arXiv 2404.10179](https://arxiv.org/abs/2404.10179)
- **SIMA 2 (Dec 2025):** quantitative tests on two fully held-out environments, ASKA and a MineDojo subset, with "new visuals, menus, and game mechanics". SIMA 2 beats SIMA 1 on both. — [SIMA 2, arXiv 2512.04797](https://arxiv.org/html/2512.04797v1). [SNIPPET] The gain is ">10 pp in both". Naive human first-time baselines are about 19% (MineDojo, 16 tasks) and about 32% (ASKA, 25 tasks). — [DeepMind SIMA 2 blog](https://deepmind.google/blog/sima-2-an-agent-that-plays-reasons-and-learns-with-you-in-virtual-3d-worlds/), [Moonlight review](https://www.themoonlight.io/review/sima-2-a-generalist-embodied-agent-for-virtual-worlds)
- **Game-TARS (Oct 2025):** pretrained on more than 500B tokens with a unified native keyboard and mouse action space. The authors report "close to the generality of fresh humans in unseen web 3D games" and about 2x the prior SOTA success on open-world Minecraft. They also report that scaling sustains gains "when scaled to cross-game and multimodal data". — [arXiv 2510.23691](https://arxiv.org/abs/2510.23691)
- **NitroGen (CVPR 2026 oral):** behaviour cloning on 40k hours across more than 1,000 games. Fine-tuning on unseen games gives "up to 52% relative improvement in task success rates over models trained from scratch". — [arXiv 2601.02427](https://arxiv.org/html/2601.02427v1). [SNIPPET] The average gain across dataset sizes is about 10% relative. The 52% figure comes from the low-data (30h) regime. — [nitrogen.minedojo.org](https://nitrogen.minedojo.org/)
- **Lumine (Nov 2025):** trained only in Genshin Impact. With zero-shot transfer and no fine-tuning, it completes 100-minute missions in Wuthering Waves and the full five-hour first chapter of Honkai: Star Rail. Both games are in the same genre and share UI conventions. — [arXiv 2511.08892](https://arxiv.org/abs/2511.08892)
- **Lumine 2 (Dec 2026):** a Qwen3.5-9B base, trained on more than 10,000 hours across 134 games. It completes Cyberpunk 2077 (23.7 h), Spider-Man 2 (about 23 h), and the unseen Phantom Liberty expansion. It makes progress in unseen Honkai: Star Rail and Phantom Blade Zero. The authors conclude that "low-level control is no longer the primary bottleneck" and point to multimodal memory and in-context learning instead. — [arXiv 2612.02332](https://arxiv.org/abs/2612.02332)
- **Lumine 2, generalist vs specialist (Table 3):** the authors trained a single-game specialist from Qwen3.5-9B for 3 epochs on one game, picking games with little similar-genre data in the mixture: Black Myth: Wukong melee and Forza Horizon 5 driving. The Wukong specialist "struggles to win boss fights reliably, even with about 118 hours" of data. The 12k generalist checkpoint "never falls" in driving, while the faster model falls in 60% of episodes. — [arXiv 2612.02332 HTML §7.2](https://arxiv.org/html/2612.02332)
- **GameScaling (Oct 2026):** 120 CPT configurations (0.8B to 27B parameters, 50 to 1,600 h of data, 5 mixtures from Minecraft-only to multi-world). Findings: "diversity improves transfer to related worlds with limited gains in distant worlds". Larger models "generalize worse to distant worlds under single-world training". Training shows an early "interface phase" with broad cross-world benefit, then a "world phase" in which gains narrow to in-corpus and related worlds. The authors say CPT alone is insufficient for distant worlds. Unseen near and distant evaluation sets: OmniGameArena and GameWorld. — [arXiv 2610.28698](https://arxiv.org/abs/2610.28698)
- **GameScaling, side effect on general skills:** per Player-1's capability audit, the GameScaling-9B checkpoints lose almost all of their general reasoning. AIME 2025 drops from 60.73 (base) to 1.88 (GS-S1) and 0.21 (GS-S3). GPQA-Diamond drops from 66.41 to 40.40 and 28.03. Player-1's own SFT+RL checkpoint keeps or slightly improves these scores (AIME 2025: 61.67). — [Player-1, arXiv 2610.20584 HTML](https://arxiv.org/html/2610.20584)
- **Player-1 (Oct 2026):** RL with PPO over 16 synthetic "control-demand" environments. Under a matched budget of 25,600 episodes and 100 RL steps, held-out Minecraft success rises monotonically from 39.33% with 2 environments to 51.67% with 16, against 17.67% for SFT only. The authors conclude that "cross-game generalization is driven by environment diversity rather than sample volume alone". MineDojo-300 success: +27.8 pp (9B) and +17.7 pp (35B-A3B) over SFT. The 9B model reaches 38.33% against 23.29% for the best baseline. — [arXiv 2610.20584](https://arxiv.org/abs/2610.20584)
- **Odysseus (May 2026):** PPO with a turn-level critic, RL on 5 levels of Super Mario Land (100+ turns). Relative improvement over the base VLM: 32.2% on in-game off-policy states, 41.5% on unseen levels, and 23.1% on all 32 levels of the unseen game Super Mario Bros. The source and target games share a franchise and mechanics. — [arXiv 2605.00347 HTML](https://arxiv.org/html/2605.00347)

### Inferences
- The size of transfer drops steadily with distance: about 41% on unseen levels of the same game, 23% on a sibling game (Odysseus), and "limited" on distant worlds (GameScaling). A NetHack-to-Tetris or NetHack-to-chess jump is a distant transfer by these standards. Expect small zero-shot effects.
- Player-1's 2-vs-16 environment result is the clearest controlled evidence that many small, diverse environments beat a few at matched compute. A curriculum of decomposed NetHack sub-tasks only counts as "diverse" if the sub-tasks differ in control demands and state structure, not only in goals inside one engine.
- SIMA 1 found that zero-shot agents transfer generic skills but miss game-specific ones. This matches the expectation that decomposed sub-skills from NetHack (navigation, item use) will transfer to a new game only where that game reuses the same primitives.

### Gaps
- IMPALA and Procgen generalization are pre-2022 and were not fetched. Exact MGDT held-out fine-tuning numbers and the XLand 1 held-out numbers were not extracted.
- Exact SIMA 2 held-out percentages were not confirmed in the fetched HTML; they are in Fig. 10 of arXiv 2512.04797.
- No held-out game numbers were found for Open-P2P.
- No study found isolates "decomposed sub-tasks of game A" against "the whole game A" as the RL training source for transfer to game B.

## 2. LLM/VLM game RL transfer to unseen games (lmgame-Bench, ViGaL, Game-RL, SPIRAL, RAGEN, GEM/TextArena, text games)

### Takeaway
Text and visual game RL on LLMs reliably transfers to games with similar structure. Gains: +8 to +20 pp in lmgame-Bench, and the win rates of SPIRAL's specialists on similar-skill games. Transfer to unrelated games or to math/code is weak or negative. Multi-game training beats single-game specialists on average, but not on every target.

### Cited Findings
- **lmgame-Bench (RL on a single game, Qwen-7B-Instruct, Table 4):**
  - Sokoban training: Tetris (1 piece type) rises from 9.0 to 17.6 ("up to 8% zero-shot improvement on Tetris"). Blocksworld 1D rises from 17.9 to 32.7, and 2D from 9.0 to 29.5. WebShop rises from 7.0 to 19.1. GSM8K is flat (89.5 to 89.0) and BIRD falls (25.0 to 17.5).
  - Tetris training: Sokoban rises from 11.3 to 13.3, and Blocksworld 1D/2D rise to 21.5 and 15.2.
  - The authors state that neither game transfers to GSM8K or BIRD. Note: the column alignment of the flattened HTML table was inferred.
  - — [arXiv 2505.15146 HTML](https://arxiv.org/html/2505.15146)
- **lmgame-Bench (training on a mixture):** an agent trained on a Sokoban and GSM8K mixture lands between the two single-domain agents and plateaus earlier on GSM8K. — [arXiv 2505.15146 HTML](https://arxiv.org/html/2505.15146)
- **SPIRAL (self-play RL on TicTacToe, Kuhn Poker and Simple Negotiation, Qwen3-4B-Base):**
  - Head-to-head between specialists, each specialist wins most on the out-of-distribution game that shares its skill. The TicTacToe specialist wins 56.0% on Snake (spatial). The Poker specialist wins 91.7% on Pig Dice (probabilistic). The Negotiation specialist wins 55.8% on Truth and Deception.
  - Mismatched pairs collapse: the Negotiation specialist wins 1.1% on Pig Dice.
  - Against Gemini-2.0-Flash, the multi-game model averages 59.5% against 52.9% for the best specialist. On the unseen games it scores Snake 31.6%, Pig Dice 99.8%, and Truth and Deception 84.0%.
  - The base model averages 18.7%. The Instruct model averages 57.6%, so most of the OOD-game gain over the base model is matched by plain instruction tuning.
  - Math and reasoning: up to +10.5 pp (34.0% to 44.5%).
  - Without role-conditioned advantage estimation (RAE), models suffer "thinking collapse" after about 200 steps.
  - — [arXiv 2506.24119 HTML](https://arxiv.org/html/2506.24119)
- **ViGaL (Qwen2.5-VL-7B, RL on Snake and Rotation):**
  - The model shows "significant cumulative reward improvement" on 7 out-of-distribution Atari games (Atari-GPT benchmark).
  - Training on both games lifts the reasoning-benchmark average to 63.1%. Different games help different subfields: Snake helps CLEVR+, and Rotation helps geometry.
  - — [arXiv 2506.08011 HTML](https://arxiv.org/html/2506.08011)
- **Game-RL / GameQA:** Code2Logic produces 30 games and 158 tasks with "controllable difficulty gradation". RL on GameQA alone improves several VLMs on 7 vision-language benchmarks. This is transfer to benchmarks, not to new games. — [arXiv 2505.13886](https://arxiv.org/abs/2505.13886)
- **RAGEN / StarPO:** multi-turn agent RL shows an "Echo Trap" (reward-variance cliffs). Rollouts benefit from "diverse initial states". Without "fine-grained, reasoning-aware reward signals", reasoning "hardly emerge[s]". The abstract makes no explicit cross-game transfer claim. — [arXiv 2504.20073](https://arxiv.org/abs/2504.20073)
- **GEM:** a Gym-style framework with 24 environments and ReBN baselines. It supports dense per-turn rewards and follows on from TextArena; its README lists games such as `game:Sudoku-v0-easy` and `GuessTheNumber`. — [arXiv 2510.01051](https://arxiv.org/abs/2510.01051), [GEM README](https://github.com/axon-rl/gem)
- **TextArena:** more than 57 competitive text games for training and evaluation. — [arXiv 2504.11442](https://arxiv.org/abs/2504.11442)
- **AgentGym-RL:** ScalingInter-RL gradually lengthens the interaction horizon, which reduces collapse on long horizons. It covers 27 tasks. — [arXiv 2509.08755](https://arxiv.org/abs/2509.08755)
- **TALES:** Jericho, TextWorld, ALFWorld and ScienceWorld in canonical form. Top LLM agents score below 25% on human-written games within 100 steps. This is an evaluation benchmark, not a transfer study. — [arXiv 2504.14128](https://arxiv.org/abs/2504.14128)
- **GLAM (BabyAI-Text, FLAN-T5, online RL):** studies how functional grounding helps generalization in a textual BabyAI. — [arXiv 2302.02662](https://arxiv.org/abs/2302.02662)

### Inferences
- SPIRAL's specialist matrix (91.7% matched vs 1.1% mismatched) is the strongest evidence that transfer is skill-specific. The second game should be chosen so that it shares a named skill with the NetHack sub-task curriculum. Choosing a game that shares nothing makes a null result uninterpretable.
- The SPIRAL Instruct baseline (57.6%) nearly matches the multi-game RL model (59.5%) on average. Any transfer claim therefore needs an instruction-tuned or SFT-only control, not just the base model.

### Gaps
- No primary 2025-2026 paper was found that trains on a set of text-adventure games (TextWorld or Jericho) and reports held-out text-game transfer numbers. Search snippets point to arXiv 2510.01132, a multi-turn RL guide covering TextWorld and ALFWorld, but its text was not fetched.
- Balatro and Pokémon LLM agents, and papers that train on BALROG, were not covered in this pass.

## 3. Many small games vs one big game; structural predictors of transfer

### Takeaway
Evidence favours many diverse environments over one. The best measured predictors of out-of-domain transfer are state information richness and planning complexity, not realism or surface similarity. SFT warm-up keeps in-domain skills from being forgotten but cuts transfer to domains outside the SFT mix. Keeping step-by-step thinking on during RL helps preserve generalization.

### Cited Findings
- **Paying Less Generalization Tax (Jan 2026):** RL on ALFWorld, WebShop, Sokoban and SciWorld. Training-domain properties and results:

  | Training domain | State richness (chars) | Planning complexity (trajectory length) | OOD rank score (lower is better) |
  |---|---|---|---|
  | Sokoban | 3114 | 44.0 | 7 (1st) on Ckpt V1 and V2; 5 (2nd) on V2 |
  | SciWorld | 2851 | 43.5 | 3 (1st) on V2 |
  | WebShop | 3063 | 33.9 | — |
  | ALFWorld | 1572 | 42.0 | 10, 8 (4th) |

  "Domain realism and text-level similarity are not the primary factors". Sokoban gives stronger SciWorld generalization than ALFWorld does. — [arXiv 2601.18217 HTML](https://arxiv.org/html/2601.18217)
- **Generalization Tax, Table 2 (Ckpt V2):**
  - ALFWorld RL raises ALFWorld from 21.9 to 60.6. Sokoban OOD falls from 14.1 to 9.8, and SciWorld falls from 18.0 to 10.0.
  - Sokoban RL raises Sokoban to 35.7 and keeps WebShop (34.0 vs base 38.3).
  - Ckpt V1: ALFWorld RL drops WebShop from 34.4 to 15.2.
  - Summary: RL "often leads to performance drops in OOD environments".
  - — [arXiv 2601.18217 HTML](https://arxiv.org/html/2601.18217)
- **Generalization Tax, interventions:** adding goal-irrelevant distractor features to states, which raises state richness without changing the task, improves cross-domain robustness. SFT warm-up or mid-training "undermines generalization to domains that are not included in the mid-training datamix". Step-by-step thinking during RL "plays a crucial role in preserving generalization". — [arXiv 2601.18217](https://arxiv.org/abs/2601.18217)
- **Diversity over volume:**
  - Player-1: success rises monotonically with environment count at a fixed episode budget (39.33% with 2 environments to 51.67% with 16). — [arXiv 2610.20584](https://arxiv.org/html/2610.20584)
  - GameScaling: diversity helps related worlds, with limited gains in distant ones. — [arXiv 2610.28698](https://arxiv.org/abs/2610.28698)
  - SPIRAL: multi-game beats the best specialist (59.5% vs 52.9%). — [arXiv 2506.24119](https://arxiv.org/html/2506.24119)
  - ViGaL: Snake and Rotation together beat either alone. — [arXiv 2506.08011](https://arxiv.org/html/2506.08011)
  - AdA: performance scales with task-distribution richness, and an auto-curriculum targets the capability frontier. — [arXiv 2301.07608](https://arxiv.org/abs/2301.07608)
- **Lumine 2:** a single-game specialist underperforms the 134-game generalist on that specialist's own game, even with about 118 h of data. — [arXiv 2612.02332](https://arxiv.org/html/2612.02332)

### Inferences
- **Direct risk for the plan:** the plan is SFT, then RL, on NetHack sub-tasks. Generalization Tax predicts that SFT on NetHack-only data will hurt transfer to the second game. Recommended control: an RL-only arm, or SFT on mixed data. Tension: Player-1 reports that RL without SFT plateaus around 16.7%, so SFT may be needed for the in-domain game but costly for transfer.
- NetHack and MiniHack states are text-rich (map plus messages plus inventory) and need long planning. On the Generalization Tax axes, NetHack sub-tasks are a promising source domain. Sub-tasks cut too small, with short horizons and sparse states, may lose that advantage.
- Distractor-based state randomization is a cheap intervention to add to MiniHack sub-tasks.

### Gaps
- No paper found directly measures planning depth against transfer to a new game in a game-to-game setting. Generalization Tax measures agentic domains, of which only Sokoban is a game.

## 4. Candidate second games: text interfaces and difficulty knobs

### Takeaway
BALROG already provides unified text wrappers for BabyAI, Crafter, TextWorld, Baba Is AI, MiniHack and NetHack. That makes these the lowest-friction second games, and it allows the same harness to be used for source and target. Tetris has text versions (lmgame-Bench and others). Small chess variants are available as Gardner 5x5 minichess in pgx, but no maintained 4x4 text environment was found.

### Cited Findings
- **BALROG:** "a range of existing reinforcement learning environments with varying levels of difficulty", including the NetHack Learning Environment. The paper also finds that VLMs often do worse when given visual rather than text observations. — [arXiv 2411.13543](https://arxiv.org/abs/2411.13543). The full environment list (BabyAI, Crafter, TextWorld, Baba Is AI, MiniHack, NLE) is from the paper body and the [BALROG repo](https://github.com/balrog-ai/BALROG); it was not re-extracted in this session because the README fetch did not list environments.
- **Baba Is AI:** a rule-manipulation grid benchmark. GPT-4o and Gemini-1.5 "fail dramatically when generalization requires that the rules of the game must be manipulated and combined". — [arXiv 2407.13729](https://arxiv.org/abs/2407.13729)
- **BabyAI-Text:** used for LLM online RL in GLAM. — [arXiv 2302.02662](https://arxiv.org/abs/2302.02662)
- **Tetris:**
  - lmgame-Bench has a text Tetris with piece-type knobs ("1 type", "2 types"), already used as a transfer target from Sokoban. — [arXiv 2505.15146](https://arxiv.org/html/2505.15146)
  - [SNIPPET] There is a text 10x20 ASCII Tetris with next-piece and hole and height statistics (arXiv 2604.20987), and an OpenEnv Tetris on Hugging Face. — [search result: arXiv 2604.20987](https://arxiv.org/pdf/2604.20987), [HF Space](https://huggingface.co/spaces/VortexedSquirrel/tetris-env/blob/main/README.md)
  - gym-tetris is NES and pixel-based, not text. — [gym-tetris](https://github.com/Kautenja/gym-tetris)
- **Chess variants:** pgx provides JAX `gardner_chess` (5x5 minichess), `animal_shogi` and full `chess`. A text rendering would have to be written. — [pgx README](https://github.com/sotetsuk/pgx). TextArena lists more than 57 text games. Its README did not mention chess, so chess availability there is unverified. — [arXiv 2504.11442](https://arxiv.org/abs/2504.11442)
- **Text adventures:** TALES ships TextWorld, Jericho, ALFWorld and ScienceWorld in canonical form. — [arXiv 2504.14128](https://arxiv.org/abs/2504.14128)

### Inferences
Ranking for testing transfer from NetHack-style sub-tasks:

1. **MiniHack held-out tasks, then BabyAI-Text and Baba Is AI (near transfer).** All are grid-based, use the same BALROG text harness, and have procedural difficulty knobs: BabyAI levels and Baba Is AI rule combinations. They share navigation and object-interaction skills with NetHack, so per SPIRAL a null result would be informative. Baba Is AI adds a rule-composition test that NetHack does not train.
2. **Crafter, text version via BALROG (mid transfer).** It shares survival, resource and crafting structure with NetHack but has different mechanics, and it is scored by achievements. It is the best "new game, related skills" target.
3. **Tetris, text (far transfer, spatial).** It has proven knobs (piece types, board size, and gravity or speed in some implementations) and an existing positive transfer precedent from Sokoban (+8 pp). It shares little with NetHack beyond spatial reasoning, so expect small effects.
4. **Minichess, via pgx Gardner 5x5 (far transfer, adversarial).** It needs a custom text wrapper and an opponent. Transfer is likely only for lookahead and search skills.
5. **TextWorld (far transfer, language).** The modality is similar but the skills are different: parser commands and narrative. Generalization Tax suggests that surface text similarity does not predict transfer.

### Gaps
- No maintained 4x4 chess (Silverman) text environment was found.
- The configurable gravity and speed knobs of a text Tetris were not verified in a primary repo.
- No paper found trains on NetHack or MiniHack and tests on any other game. This specific transfer direction appears to have no prior work, which is a gap the proposed study would fill.
