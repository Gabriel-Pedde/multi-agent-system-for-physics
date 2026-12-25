#!/bin/bash
# Run a modular_MAS campaign on one 4-GPU SLURM node. A single allocation hosts
# everything: the vLLM server (in a Singularity container), Ollama (CPU only,
# RAG embeddings) and the campaign itself.
#
# BEFORE THE FIRST JOB, on a node with internet access (compute nodes are
# assumed offline):
#   1. fill in --account and --partition below; $SCRATCH must point to a large
#      filesystem visible from the compute nodes
#   2. python -m venv venv && venv/bin/pip install -r requirements.txt
#   3. singularity build $SCRATCH/vllm_qwen38_cu129.sif \
#          docker://vllm/vllm-openai:qwen38-cu129
#      (the image is large: if the build runs out of space or memory, set
#      SINGULARITY_TMPDIR and SINGULARITY_CACHEDIR to $SCRATCH and run it in a job)
#   4. hf download Qwen/Qwen3.8-27B --local-dir $SCRATCH/hf_cache
#   5. OLLAMA_MODELS=$SCRATCH/ollama/models ollama pull nomic-embed-text
#   6. download the literature corpus (see README.md, "Literature corpus")
#
# SUBMIT from the repository root:
#   sbatch vllm.slurm                                    # runs modular_MAS/CONFIGURATION.md
#   sbatch --export=ALL,CONFIG=,PROBLEM=turb,ORCH_ARGS="--max-rounds 10" vllm.slurm
#
#SBATCH --job-name=mas-vllm
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_GPU_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --mem-bind=local
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# ---- campaign (override any variable below via --export) ---------------------
# CONFIG: free-prose campaign description, translated by the init agent into the
# problem and its settings. Set it empty to use PROBLEM and ORCH_ARGS instead.
CONFIG="${CONFIG-modular_MAS/CONFIGURATION.md}"
PROBLEM="${PROBLEM:-headon}"                    # headon | turb | spinchain | spinchain_bench
ORCH_ARGS="${ORCH_ARGS:-}"                      # extra modular_MAS.run flags (they override CONFIG)
REASONING_EFFORT="${REASONING_EFFORT:-xhigh}"   # off | low | medium | xhigh
# Hard cap on reasoning tokens per call, enforced by vLLM's sampler. <= 0 means
# unlimited: a call can then spend its whole completion on reasoning and return
# no answer.
THINKING_BUDGET="${THINKING_BUDGET:-16384}"

# ---- model server ------------------------------------------------------------
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"              # HF repo id or local path
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$MODEL}"
VLLM_IMAGE="${VLLM_IMAGE:-$SCRATCH/vllm_qwen38_cu129.sif}"
TP="${TP:-4}"                                   # tensor-parallel size = number of GPUs
# Must cover the prompt plus the completion cap requested by core/llm.py, and
# match VLLM_MAX_LEN there. The model supports up to 262144.
MAX_LEN="${MAX_LEN:-131072}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"            # leaves headroom for CUDA-graph capture
QUANT="${QUANT:-}"                              # e.g. awq | gptq; empty = none
TOOL_CALL_PARSER="${TOOL_CALL_PARSER-qwen3_coder}"
# Without a reasoning parser the <think> block lands in the answer and
# THINKING_BUDGET is silently ignored.
REASONING_PARSER="${REASONING_PARSER-qwen3}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}" # 1 = do not load the vision tower
PORT="${PORT:-8000}"
SERVER_TIMEOUT="${SERVER_TIMEOUT:-1500}"        # seconds to wait for vLLM
OLLAMA_TIMEOUT="${OLLAMA_TIMEOUT:-60}"          # seconds to wait for Ollama

# ---- telemetry, written to logs/ (0 disables) --------------------------------
GPU_SAMPLE_SEC="${GPU_SAMPLE_SEC:-5}"           # nvidia-smi sampling period -> gpu-<job>.csv
METRICS_SAMPLE_SEC="${METRICS_SAMPLE_SEC:-10}"  # vLLM /metrics period -> vllm-metrics-<job>.prom
METRICS_KEEP="${METRICS_KEEP:-^vllm:}"          # metric families to keep (regex)
CALL_LOG="${CALL_LOG:-1}"                       # one JSON line per LLM call -> calls-<job>.jsonl

# ---- environment -------------------------------------------------------------
# The venv holds only the client (requirements.txt): vLLM, PyTorch and CUDA live
# in the container.
source venv/bin/activate

export HF_HOME="${HF_HOME:-$SCRATCH/hf_cache}"
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11438}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$SCRATCH/ollama/models}"
BASE="http://localhost:${PORT}/v1"
export VLLM_BASE_URL="$BASE"

log() { echo "[$(date +%T)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# argparse keeps the last occurrence of a flag, so these would be silently
# overridden by the variables above.
case " $ORCH_ARGS " in
    *" --reasoning-effort"*|*" --thinking-budget"*)
        die "set REASONING_EFFORT= / THINKING_BUDGET= instead of passing them in ORCH_ARGS" ;;
esac

# Offline, a repo id must be resolved to a local path. In order: a model
# downloaded directly into $HF_HOME (--local-dir), a local directory, the
# standard Hugging Face cache layout.
resolve_model() {
    local ref="$1" snapshots snap
    if [ -f "$HF_HOME/config.json" ] && [ -f "$HF_HOME/model.safetensors.index.json" ]; then
        echo "$HF_HOME"; return
    fi
    if [ -d "$ref" ]; then echo "$ref"; return; fi
    snapshots="$HF_HOME/hub/models--${ref//\//--}/snapshots"
    snap=$(ls -1 "$snapshots" 2>/dev/null | head -n 1 || true)
    if [ -n "$snap" ]; then echo "$snapshots/$snap"; return; fi
    return 1
}
MODEL_PATH="$(resolve_model "$MODEL")" \
    || die "model '$MODEL' not found in $HF_HOME; download it first (see the header)"
[ -f "$VLLM_IMAGE" ] || die "container image $VLLM_IMAGE not found; build it first (see the header)"

nvidia-smi -L
log "model=$MODEL path=$MODEL_PATH tp=$TP quant=${QUANT:-none}"

# ---- cleanup -----------------------------------------------------------------
OLLAMA_PID=""; SERVER_PID=""; GPU_PID=""; METRICS_PID=""
stop_all() {
    log "stopping servers"
    # The scraper is a subshell around `curl; sleep`: reap its children first.
    [ -n "$METRICS_PID" ] && pkill -P "$METRICS_PID" 2>/dev/null || true
    kill $GPU_PID $METRICS_PID $OLLAMA_PID $SERVER_PID 2>/dev/null || true
}
trap stop_all EXIT

# ---- 1. GPU sampler ----------------------------------------------------------
if [ "$GPU_SAMPLE_SEC" -gt 0 ]; then
    GPU_CSV="logs/gpu-${SLURM_JOB_ID}.csv"
    GPU_FIELDS=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu
    echo "$GPU_FIELDS" > "$GPU_CSV"
    nvidia-smi --query-gpu="$GPU_FIELDS" --format=csv,noheader,nounits \
        -l "$GPU_SAMPLE_SEC" >> "$GPU_CSV" 2>/dev/null &
    GPU_PID=$!
fi

# ---- 2. Ollama (embeddings only) ---------------------------------------------
# Kept off the GPUs that vLLM fills. CUDA_VISIBLE_DEVICES="" alone is not enough:
# Ollama also enumerates GPUs through Vulkan and the ROCm variables SLURM exports.
env -u ROCR_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL -u HIP_VISIBLE_DEVICES \
    CUDA_VISIBLE_DEVICES="" OLLAMA_VULKAN=0 \
    ollama serve > "logs/ollama-server-${SLURM_JOB_ID}.log" 2>&1 &
OLLAMA_PID=$!

ollama_up() { curl -sf "http://$OLLAMA_HOST/api/tags"; }
log "waiting for Ollama on $OLLAMA_HOST"
for ((i = 0; i < OLLAMA_TIMEOUT; i += 5)); do
    kill -0 "$OLLAMA_PID" 2>/dev/null || die "Ollama exited during startup, see logs/"
    ollama_up >/dev/null && break
    sleep 5
done
OLLAMA_TAGS="$(ollama_up)" || die "Ollama not ready within ${OLLAMA_TIMEOUT}s"
[[ "$OLLAMA_TAGS" == *nomic-embed-text* ]] \
    || die "nomic-embed-text not found in $OLLAMA_MODELS; pull it first (see the header)"

# ---- 3. vLLM server ----------------------------------------------------------
SERVE_ARGS=(--served-model-name "$SERVED_MODEL_NAME" --port "$PORT"
            --tensor-parallel-size "$TP" --max-model-len "$MAX_LEN"
            --gpu-memory-utilization "$GPU_MEM_UTIL")
[ -n "$QUANT" ] && SERVE_ARGS+=(--quantization "$QUANT")
[ -n "$TOOL_CALL_PARSER" ] && SERVE_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
[ -n "$REASONING_PARSER" ] && SERVE_ARGS+=(--reasoning-parser "$REASONING_PARSER")
[ "$LANGUAGE_MODEL_ONLY" = "1" ] && SERVE_ARGS+=(--language-model-only)

# --cleanenv keeps host libraries (LD_LIBRARY_PATH) out of the container; --nv
# binds the host NVIDIA driver into it.
singularity exec --nv --cleanenv \
    --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 \
    --env TRANSFORMERS_OFFLINE=1 --env VLLM_DO_NOT_TRACK=1 \
    --bind "$HF_HOME:$HF_HOME" --bind "$SCRATCH:$SCRATCH" \
    "$VLLM_IMAGE" vllm serve "$MODEL_PATH" "${SERVE_ARGS[@]}" \
    > "logs/vllm-server-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!

log "waiting for vLLM on $BASE"
for ((i = 0; i < SERVER_TIMEOUT; i += 10)); do
    kill -0 "$SERVER_PID" 2>/dev/null || die "vLLM exited during startup, see logs/"
    curl -sf "$BASE/models" >/dev/null && { log "server ready after ~${i}s"; break; }
    sleep 10
done
curl -sf "$BASE/models" >/dev/null || die "vLLM not ready within ${SERVER_TIMEOUT}s"

# ---- 4. vLLM metrics ---------------------------------------------------------
METRICS_FILE="logs/vllm-metrics-${SLURM_JOB_ID}.prom"
scrape_metrics() {
    printf '# scrape %s %s\n' "$(date +%s)" "$(date +%T)"
    curl -sf --max-time 5 "http://localhost:${PORT}/metrics" | grep -E "$METRICS_KEEP" || true
}
if [ "$METRICS_SAMPLE_SEC" -gt 0 ]; then
    ( while :; do scrape_metrics; sleep "$METRICS_SAMPLE_SEC"; done ) > "$METRICS_FILE" 2>/dev/null &
    METRICS_PID=$!
fi

# ---- 5. campaign -------------------------------------------------------------
[ "$CALL_LOG" = "1" ] && export MAS_CALL_LOG="$PWD/logs/calls-${SLURM_JOB_ID}.jsonl"

if [ -n "$CONFIG" ]; then
    RUN_ARGS=(--config "$CONFIG")
else
    RUN_ARGS=(--problem "$PROBLEM")
fi
RUN_ARGS+=(--backend vllm --model "$SERVED_MODEL_NAME" --reasoning-effort "$REASONING_EFFORT")
[ "$REASONING_EFFORT" != "off" ] && RUN_ARGS+=(--thinking-budget "$THINKING_BUDGET")

# --reuse-corpus: the node is offline, an arXiv download could only fail.
log "launching modular_MAS.run ${RUN_ARGS[*]} --reuse-corpus $ORCH_ARGS"
python -u -m modular_MAS.run "${RUN_ARGS[@]}" --reuse-corpus $ORCH_ARGS

# The counters are cumulative: a last scrape captures the campaign totals.
[ "$METRICS_SAMPLE_SEC" -gt 0 ] && scrape_metrics >> "$METRICS_FILE"
log "campaign finished"
