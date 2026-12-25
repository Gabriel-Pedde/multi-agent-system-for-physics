# Campaign configuration

Write in plain prose what you want; the init agent translates it into the
campaign settings and prints the resolved plan before anything runs (use
`--init-only` to check it without starting the campaign). Anything it cannot
map to a real setting is reported as UNMAPPED, never silently dropped.

## Problem
I want to work on the frontier campaign for integrable nearest-neighbour spin
chains (spinchain), not the d = 2 benchmark (spinchain_bench).

## Model
Run every agent on the vLLM backend with the model Qwen/Qwen3.8-27B, with
reasoning effort set to xhigh. Set the thinking budget to 16384 tokens per
call.

## Budget
Run 5 rounds. Leave the number of new hypotheses per round, the number of
hypotheses evolved per round, and every other budget setting (pool size,
evaluator calls) at its default.

Do not set a sampling seed.

## Seeds
Use the default seeds of the problem: keep all of its seed families, and add
no seeds of my own.

## Literature
Do not download any new papers from arXiv: reuse the literature corpus that is
already present for this problem. Retrieval from that existing corpus should
stay on, so the generation agent still sees the relevant passages.
