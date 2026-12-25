# modular_MAS: a multi-agent system for hypothesis-driven research in physics

`modular_MAS` searches for closed-form physical laws with a team of Large Language
Model (LLM) agents. The agents read the literature, propose hypotheses, criticise them
and refine them. They never decide what is correct: every hypothesis is graded by a
**deterministic evaluator**, and ranking, deduplication and termination are plain code.

The engine knows no physics. Each research problem is a plugin:

| plugin | `--problem` | what is searched for | ground truth |
|---|---|---|---|
| [`headon`](modular_MAS/headon/README.md) | `headon` | the closed-form spacetime metric of two black holes in a head-on collision | post-Newtonian expansion of general relativity, exact one-body metric |
| [`turb`](modular_MAS/turb/README.md) | `turb` | an algebraic Reynolds-stress closure for turbulent channel flow | direct numerical simulations |
| [`spinchain`](modular_MAS/spinchain/README.md) | `spinchain`, `spinchain_bench` | integrable nearest-neighbour spin-chain Hamiltonians | Reshetikhin condition, catalogue of known models |

## How a campaign works

A campaign is a sequence of rounds, orchestrated with LangGraph:

```mermaid
flowchart LR
    R[Retrieve] --> S[Seed] --> L[Librarian]
    L --> G[Generate] --> E[Evaluate] --> P[Proximity]
    P --> C[Reflect] --> V[Evolve] --> K[Rank] --> M[Meta-review] --> U[Supervisor]
    U -- next round --> L
    U -- stop --> Z([Report])
```

| node | LLM | role |
|---|---|---|
| Retrieve | yes | once: downloads papers from arXiv through an MCP server and indexes them |
| Seed | no | once: places the plugin's starting hypotheses in the pool |
| Librarian | yes | selects the passages the other agents read in this round |
| Generate | yes | proposes new hypotheses, each slot with a different brief |
| Evaluate | no | grades every new hypothesis: pass/fail gates and a score (lower is better) |
| Proximity | no | removes hypotheses that are numerically the same physics, and caps the pool |
| Reflect | yes | writes a critique of each new hypothesis (advice, not a verdict) |
| Evolve | yes | edits promising hypotheses, measuring trial variants with the evaluator first |
| Rank | no | orders the pool |
| Meta-review | yes | summarises the round for the next one |
| Supervisor | no | saves a checkpoint, detects plateaus, stops or loops |

The result is the *champion*, the best-ranked hypothesis of the final pool. Passing every
gate is necessary, not sufficient, for a discovery: read the plugin's README before
claiming one.

## Repository layout

```text
├── vllm.slurm              # serve an open model with vLLM and run a campaign on one GPU node
├── requirements.txt
└── modular_MAS/
    ├── run.py              # command-line entry point and registry of the problems
    ├── CONFIGURATION.md    # example of a campaign described in prose
    ├── core/               # the engine
    │   ├── problem.py          # the plugin contract
    │   ├── orchestrator.py     # the graph, checkpoints, plateau detector, report
    │   ├── agents.py           # the LLM roles and their prompts
    │   ├── init_agent.py       # translates CONFIGURATION.md into settings
    │   ├── tools.py            # evaluator tools of the Evolve agent
    │   ├── notebook.py         # the Librarian's literature notebook
    │   ├── rag.py              # paper index and retrieval
    │   ├── arxiv_mcp_server.py # arXiv search and download
    │   ├── hypothesis.py, ranking.py, proximity.py
    │   └── llm.py              # LLM backends and per-call telemetry
    ├── headon/
    ├── turb/
    └── spinchain/
```

## Installation

Python 3.11 or later.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Literature retrieval also needs a running [Ollama](https://ollama.com) server with the
embedding model:

```bash
ollama pull nomic-embed-text
```

Use `--skip-retrieve` to run without literature.

### LLM backends

| `--backend` | model served by | needs |
|---|---|---|
| `ollama` | a local Ollama server | - |
| `vllm` | your own vLLM server | `VLLM_BASE_URL` (default `http://localhost:8000/v1`) |
| `nim` | NVIDIA NIM (the default) | `NIM_API_KEY` |
| `openrouter` | OpenRouter | `OPENROUTER_API_KEY` |

Variables can be exported or written in a `.env` file in the repository root, which git
ignores. Select the model with `--model`; it must support tool calling.

### Literature corpus

The papers are not redistributed. Each plugin lists the arXiv ids of its corpus in
`corpus/papers.txt`. To reproduce it, for example for `spinchain`:

```bash
dir=modular_MAS/spinchain/corpus
while read -r id; do
    curl -sfL -o "$dir/${id//\//_}.pdf" "https://arxiv.org/pdf/$id"
    sleep 3
done < "$dir/papers.txt"
```

The first campaign run with `--reuse-corpus` indexes the PDFs and later ones reuse the
index. Without `--reuse-corpus`, the Retrieve agent searches arXiv and downloads papers on
its own.

## Running a campaign

From the repository root:

```bash
python -m modular_MAS.run --problem turb --backend openrouter --model <vendor/model> --max-rounds 10
python -m modular_MAS.run --problem headon --backend vllm --model <model> --reuse-corpus
python -m modular_MAS.run --problem turb --resume output/turb_channel/campaign_<stamp>
python -m modular_MAS.run --help
```

A resumed campaign takes its hypotheses from the last checkpoint, but the backend, model
and budget from the command line: repeat the original flags.

Results are written to `output/`:

* `<problem>/campaign_<stamp>/round_NNN.json`: one checkpoint per round;
* `<problem>_result_<stamp>.txt`: the final report, with the champion and its gates.

### Describing a campaign in prose

Instead of flags, a campaign can be described in a Markdown file such as
[`CONFIGURATION.md`](modular_MAS/CONFIGURATION.md): problem, budget, seeds to drop or add,
literature, and notes for the agents' prompts. An init agent translates it into settings,
which are then validated by code. Requests that no setting can express are reported as
`UNMAPPED`. Flags on the command line take precedence over the file.

```bash
python -m modular_MAS.run --config modular_MAS/CONFIGURATION.md --backend ollama --init-only  # inspect the plan
python -m modular_MAS.run --config modular_MAS/CONFIGURATION.md --backend ollama              # run it
python -m modular_MAS.run --plan output/init_plan_<stamp>.json --backend ollama               # replay the plan
```

### On a SLURM cluster

`vllm.slurm` runs a whole campaign on one node with four GPUs: it serves Qwen3.8-27B with
vLLM inside a Singularity container, starts Ollama for the embeddings, and launches the
campaign. The one-time setup (account, container, model weights) is described in its
header.

```bash
sbatch vllm.slurm                                                                # CONFIGURATION.md
sbatch --export=ALL,CONFIG=,PROBLEM=turb,ORCH_ARGS="--max-rounds 10" vllm.slurm  # flags
```

The defaults target GPUs with 64 GB of memory. GPU counters, vLLM metrics and a log of
every LLM call are saved in `logs/`.

## Adding a problem

Implement the `Problem` class of [`core/problem.py`](modular_MAS/core/problem.py) and
register it in `PROBLEMS` in `run.py`. The engine does not change. A plugin provides:

* the format of a hypothesis and the edits allowed on it;
* a deterministic evaluator, with its gates and score;
* a numerical fingerprint that recognises equivalent hypotheses;
* the seeds, the prompts and the literature topics.

Most of the work goes into the evaluator: the search exploits every gap it finds there.
The modules of the three plugins verify their own claims when run as scripts, for example
`python -m modular_MAS.turb.channel`.

## License

The code is released under the [MIT License](LICENSE). It does not cover the DNS profiles in
`modular_MAS/turb/data/`, which are the work of M. Lee and R. D. Moser: see the
[`turb` README](modular_MAS/turb/README.md#references) for the source and the paper to cite.
