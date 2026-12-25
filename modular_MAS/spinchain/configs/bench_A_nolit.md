# spinchain_bench — configuration A

## Problem
I want to work on the d = 2 benchmark for integrable nearest-neighbour spin
chains (spinchain_bench), not the d = 3 frontier campaign (spinchain).

## Model
Run every agent on the vLLM backend with the model Qwen/Qwen3.8-27B, with
reasoning effort set to xhigh. Set the thinking budget to 16384 tokens per
call.

## Budget
Run 8 rounds. Leave the number of new hypotheses per round, the number of
hypotheses evolved per round, and every other budget setting (pool size,
evaluator calls) at its default.

Set the sampling seed to 101.

## Seeds
Use the default seeds of the problem: keep all of its seed families, and add
no seeds of my own.

## Literature
Do not use any literature at all: skip retrieval entirely, so no passage from
any corpus reaches any agent, and do not download any papers from arXiv.
