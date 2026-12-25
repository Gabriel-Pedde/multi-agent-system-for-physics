# spinchain_bench — configuration B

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
Do not download any new papers from arXiv: reuse the existing corpus. Use the
corpus directory modular_MAS/spinchain/corpus_methods instead of the
problem's own corpus. Keep retrieval from that corpus on, with a
notebook of 16 passages. Use exactly
this retrieval query (it seeds the notebook in the first round):
"integrable spin-1/2 nearest-neighbour chain two-site Hamiltonian 4x4 R-matrix Reshetikhin condition boost operator classification of regular solutions"
