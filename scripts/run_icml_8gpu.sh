#!/usr/bin/env sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT_DIR=$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)

PHASE=${PHASE:-all}
GPU_IDS=${GPU_IDS:-0,1,2,3,4,5,6,7}
DATA_ROOT=${DATA_ROOT:-${ROOT_DIR}/data/pgwm}
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT_DIR}/runs/icml_2027}
TRAIN_ENTRY=${TRAIN_ENTRY:-${ROOT_DIR}/train.py}
PYTHON_BIN=${PYTHON_BIN:-python}
LIMIT=${LIMIT:-0}
LIST_ONLY=0
DRY_RUN=0
RESUME=1
OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
LOCK_RETRY_SECONDS=${LOCK_RETRY_SECONDS:-0.1}
MAX_RETRIES=${MAX_RETRIES:-2}
RETRY_BACKOFF_SECONDS=${RETRY_BACKOFF_SECONDS:-30}
TERMINATION_GRACE_STEPS=${TERMINATION_GRACE_STEPS:-10}
SMOKE_LIMIT_BATCHES=${SMOKE_LIMIT_BATCHES:-20}

BEST_LATENT_DIM=${BEST_LATENT_DIM:-64}
BEST_PAIR_LOSS_WEIGHT=${BEST_PAIR_LOSS_WEIGHT:-1.0}
BEST_INTERACTION_DIM=${BEST_INTERACTION_DIM:-32}
WORKER_PIDS=''
ACTIVE_TRAINING_PID=''

usage() {
  cat <<'EOF'
Usage: scripts/run_icml_8gpu.sh [options]

Schedule the complete single-node ICML experiment plan across available GPUs.

Options:
  --phase NAME         all, smoke, baselines, sweep, main, or ablations
  --gpus LIST          Comma-separated GPU ids, default: 0,1,2,3,4,5,6,7
  --data-root PATH     Training dataset root
  --output-root PATH   Logs, checkpoints, metrics, and state markers
  --train-entry PATH   Training entry point, default: TRAIN_ENTRY or ./train.py
  --limit N            Run or list at most N tasks, 0 means no limit
  --dry-run            Print commands without checking GPUs or running training
  --no-resume          Ignore existing .done markers and rerun selected tasks
  --list               List selected tasks without checking the environment
  --help               Show this help

Environment:
  TRAIN_ENTRY, DATA_ROOT, OUTPUT_ROOT, GPU_IDS, PYTHON_BIN, PHASE, LIMIT
  BEST_LATENT_DIM, BEST_PAIR_LOSS_WEIGHT, BEST_INTERACTION_DIM
  OMP_NUM_THREADS, LOCK_RETRY_SECONDS, MAX_RETRIES
  RETRY_BACKOFF_SECONDS, TERMINATION_GRACE_STEPS, SMOKE_LIMIT_BATCHES

Required training entry arguments:
  --experiment --model --variant --seed --data-root --output-dir
  --precision --latent-dim --pair-loss-weight --interaction-dim
  --max-epochs --data-fraction --batch-size-scale
  --gradient-accumulation-scale --eval-splits --save-best
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

is_nonnegative_integer() {
  case "$1" in
    ''|*[!0-9]*) return 1 ;;
    *) return 0 ;;
  esac
}

parse_args() {
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --phase)
        [ "$#" -ge 2 ] || die '--phase requires a value'
        PHASE=$2
        shift 2
        ;;
      --gpus)
        [ "$#" -ge 2 ] || die '--gpus requires a value'
        GPU_IDS=$2
        shift 2
        ;;
      --data-root)
        [ "$#" -ge 2 ] || die '--data-root requires a value'
        DATA_ROOT=$2
        shift 2
        ;;
      --output-root)
        [ "$#" -ge 2 ] || die '--output-root requires a value'
        OUTPUT_ROOT=$2
        shift 2
        ;;
      --train-entry)
        [ "$#" -ge 2 ] || die '--train-entry requires a value'
        TRAIN_ENTRY=$2
        shift 2
        ;;
      --limit)
        [ "$#" -ge 2 ] || die '--limit requires a value'
        LIMIT=$2
        shift 2
        ;;
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      --no-resume)
        RESUME=0
        shift
        ;;
      --list)
        LIST_ONLY=1
        shift
        ;;
      --help|-h)
        usage
        exit 0
        ;;
      *)
        die "unknown option: $1"
        ;;
    esac
  done

  case "${PHASE}" in
    all|smoke|baselines|sweep|main|ablations) ;;
    *) die "invalid phase: ${PHASE}" ;;
  esac

  is_nonnegative_integer "${LIMIT}" || die '--limit must be a non-negative integer'
  is_nonnegative_integer "${MAX_RETRIES}" || die 'MAX_RETRIES must be a non-negative integer'
  is_nonnegative_integer "${TERMINATION_GRACE_STEPS}" || die 'TERMINATION_GRACE_STEPS must be a non-negative integer'
  is_nonnegative_integer "${SMOKE_LIMIT_BATCHES}" || die 'SMOKE_LIMIT_BATCHES must be a non-negative integer'
}

want_phase() {
  [ "${PHASE}" = all ] || [ "${PHASE}" = "$1" ]
}

add_task() {
  task_phase=$1
  shift
  want_phase "${task_phase}" || return 0
  printf '%s' "${task_phase}"
  for task_field in "$@"; do
    printf '|%s' "${task_field}"
  done
  printf '\n'
}

build_tasks() {
  if want_phase smoke; then
    add_task smoke smoke_patchtst patchtst default 0 64 0.0 0 1 0.02
    add_task smoke smoke_timesnet timesnet default 0 64 0.0 0 1 0.02
    add_task smoke smoke_conditional_transformer conditional_transformer default 0 64 0.0 0 1 0.02
    add_task smoke smoke_blackbox_wm blackbox_wm default 0 64 0.0 0 1 0.02
    add_task smoke smoke_fiwm fiwm default 0 64 1.0 32 1 0.02
    add_task smoke smoke_no_image fiwm no_image 0 64 1.0 32 1 0.02
    add_task smoke smoke_explicit_context fiwm explicit_context 0 64 1.0 32 1 0.02
    add_task smoke smoke_shuffled_image fiwm shuffled_image 0 64 1.0 32 1 0.02
  fi

  if want_phase baselines; then
    for baseline_model in patchtst timesnet conditional_transformer blackbox_wm; do
      for baseline_seed in 0 1 2; do
        add_task baselines "${baseline_model}_seed${baseline_seed}" "${baseline_model}" default "${baseline_seed}" 64 0.0 0 100 1.0
      done
    done
  fi

  if want_phase sweep; then
    add_task sweep sweep_latent32 fiwm default 0 32 1.0 32 60 1.0
    add_task sweep sweep_latent64 fiwm default 0 64 1.0 32 60 1.0
    add_task sweep sweep_latent128 fiwm default 0 128 1.0 32 60 1.0
    add_task sweep sweep_pair025 fiwm default 0 64 0.25 32 60 1.0
    add_task sweep sweep_pair050 fiwm default 0 64 0.5 32 60 1.0
    add_task sweep sweep_pair100 fiwm default 0 64 1.0 32 60 1.0
    add_task sweep sweep_interaction16 fiwm default 0 64 1.0 16 60 1.0
    add_task sweep sweep_interaction32 fiwm default 0 64 1.0 32 60 1.0
    add_task sweep sweep_interaction64 fiwm default 0 64 1.0 64 60 1.0
  fi

  if want_phase main; then
    for main_seed in 0 1 2; do
      add_task main "fiwm_main_seed${main_seed}" fiwm default "${main_seed}" "${BEST_LATENT_DIM}" "${BEST_PAIR_LOSS_WEIGHT}" "${BEST_INTERACTION_DIM}" 120 1.0
    done
  fi

  if want_phase ablations; then
    for ablation_variant in shared_dynamics no_pair_loss no_interaction no_image shuffled_image explicit_context per_area_normalization; do
      for ablation_seed in 0 1 2; do
        pair_weight=${BEST_PAIR_LOSS_WEIGHT}
        interaction_dim=${BEST_INTERACTION_DIM}
        [ "${ablation_variant}" = no_pair_loss ] && pair_weight=0.0
        [ "${ablation_variant}" = no_interaction ] && interaction_dim=0
        add_task ablations "${ablation_variant}_seed${ablation_seed}" fiwm "${ablation_variant}" "${ablation_seed}" "${BEST_LATENT_DIM}" "${pair_weight}" "${interaction_dim}" 120 1.0
      done
    done
  fi
}

make_work_dir() {
  TMP_BASE=${TMPDIR:-/tmp}
  WORK_DIR=$(mktemp -d "${TMP_BASE%/}/pgwm_icml_runner.XXXXXX") || die 'cannot create temporary directory'
  TASK_FILE=${WORK_DIR}/tasks.txt
  trap cleanup_work_dir EXIT
  trap handle_runner_signal HUP INT TERM
}

cleanup_work_dir() {
  [ -z "${WORK_DIR:-}" ] || rm -rf "${WORK_DIR}"
}

handle_runner_signal() {
  trap - HUP INT TERM
  for signal_worker_pid in ${WORKER_PIDS}; do
    kill -TERM "${signal_worker_pid}" 2>/dev/null || true
  done

  signal_grace_steps=$((TERMINATION_GRACE_STEPS + 10))
  signal_step=0
  while [ "${signal_step}" -lt "${signal_grace_steps}" ]; do
    signal_workers_alive=0
    for signal_worker_pid in ${WORKER_PIDS}; do
      if kill -0 "${signal_worker_pid}" 2>/dev/null; then
        signal_workers_alive=1
      fi
    done
    [ "${signal_workers_alive}" -eq 0 ] && break
    sleep 0.1
    signal_step=$((signal_step + 1))
  done

  for signal_worker_pid in ${WORKER_PIDS}; do
    if kill -0 "${signal_worker_pid}" 2>/dev/null; then
      kill -KILL "${signal_worker_pid}" 2>/dev/null || true
    fi
  done
  for signal_worker_pid in ${WORKER_PIDS}; do
    wait "${signal_worker_pid}" 2>/dev/null || true
  done
  printf 'INTERRUPTED|workers_stopped|resume_safe\n' >&2
  exit 130
}

apply_limit() {
  [ "${LIMIT}" -gt 0 ] || return 0
  limited_file=${WORK_DIR}/tasks.limited.txt
  awk -v limit="${LIMIT}" 'NR <= limit' "${TASK_FILE}" >"${limited_file}"
  mv "${limited_file}" "${TASK_FILE}"
}

print_tasks() {
  while IFS= read -r task_record || [ -n "${task_record}" ]; do
    printf 'TASK|%s\n' "${task_record}"
  done <"${TASK_FILE}"
}

load_task_fields() {
  task_record=$1
  previous_ifs=$IFS
  IFS='|'
  set -- ${task_record}
  IFS=$previous_ifs

  TASK_PHASE=$1
  TASK_NAME=$2
  TASK_MODEL=$3
  TASK_VARIANT=$4
  TASK_SEED=$5
  TASK_LATENT_DIM=$6
  TASK_PAIR_WEIGHT=$7
  TASK_INTERACTION_DIM=$8
  TASK_EPOCHS=$9
  shift 9
  TASK_DATA_FRACTION=$1
  TASK_LIMIT_BATCHES=0
  [ "${TASK_PHASE}" = smoke ] && TASK_LIMIT_BATCHES=${SMOKE_LIMIT_BATCHES}
}

quote_arg() {
  escaped_arg=$(printf '%s' "$1" | sed "s/'/'\\\\''/g")
  printf "'%s'" "${escaped_arg}"
}

render_command() {
  render_gpu=$1
  render_record=$2
  load_task_fields "${render_record}"
  render_output_dir=${OUTPUT_ROOT%/}/${TASK_PHASE}/${TASK_NAME}

  printf 'CUDA_VISIBLE_DEVICES=%s ' "${render_gpu}"
  quote_arg "${PYTHON_BIN}"
  printf ' '
  quote_arg "${TRAIN_ENTRY}"
  for render_arg in \
    --experiment "${TASK_NAME}" \
    --model "${TASK_MODEL}" \
    --variant "${TASK_VARIANT}" \
    --seed "${TASK_SEED}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${render_output_dir}" \
    --precision bf16 \
    --latent-dim "${TASK_LATENT_DIM}" \
    --pair-loss-weight "${TASK_PAIR_WEIGHT}" \
    --interaction-dim "${TASK_INTERACTION_DIM}" \
    --max-epochs "${TASK_EPOCHS}" \
    --data-fraction "${TASK_DATA_FRACTION}" \
    --batch-size-scale 1.0 \
    --gradient-accumulation-scale 1 \
    --limit-batches "${TASK_LIMIT_BATCHES}" \
    --eval-splits id,cross_building,cross_weather,single_ood,two_factor,three_factor \
    --save-best; do
    printf ' '
    quote_arg "${render_arg}"
  done
}

gpu_at_index() {
  gpu_position=$1
  printf '%s\n' "${GPU_IDS}" | awk -F, -v position="${gpu_position}" '{ print $((position % NF) + 1) }'
}

dry_run_tasks() {
  dry_index=0
  while IFS= read -r dry_record || [ -n "${dry_record}" ]; do
    dry_gpu=$(gpu_at_index "${dry_index}")
    load_task_fields "${dry_record}"
    printf 'DRYRUN|%s|%s|' "${dry_gpu}" "${TASK_NAME}"
    render_command "${dry_gpu}" "${dry_record}"
    printf '\n'
    dry_index=$((dry_index + 1))
  done <"${TASK_FILE}"
}

validate_gpu_list() {
  [ -n "${GPU_IDS}" ] || die 'GPU list is empty'
  old_ifs=$IFS
  IFS=','
  set -- ${GPU_IDS}
  IFS=$old_ifs
  [ "$#" -gt 0 ] || die 'GPU list is empty'

  seen_gpus=''
  for requested_gpu in "$@"; do
    is_nonnegative_integer "${requested_gpu}" || die "invalid GPU id: ${requested_gpu}"
    case ",${seen_gpus}," in
      *,"${requested_gpu}",*) die "duplicate GPU id: ${requested_gpu}" ;;
    esac
    if [ -z "${seen_gpus}" ]; then
      seen_gpus=${requested_gpu}
    else
      seen_gpus=${seen_gpus},${requested_gpu}
    fi
  done
}

preflight() {
  [ -f "${TRAIN_ENTRY}" ] || die "training entry does not exist: ${TRAIN_ENTRY}"
  [ -d "${DATA_ROOT}" ] || die "data root does not exist: ${DATA_ROOT}"
  command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Python command not found: ${PYTHON_BIN}"
  command -v nvidia-smi >/dev/null 2>&1 || die 'nvidia-smi is not available'
  validate_gpu_list

  available_gpu_file=${WORK_DIR}/available_gpus.txt
  nvidia-smi --query-gpu=index --format=csv,noheader >"${available_gpu_file}" 2>/dev/null || die 'nvidia-smi failed while listing GPUs'

  old_ifs=$IFS
  IFS=','
  set -- ${GPU_IDS}
  IFS=$old_ifs
  for requested_gpu in "$@"; do
    grep -Fx -- "${requested_gpu}" "${available_gpu_file}" >/dev/null || die "requested GPU is not available: ${requested_gpu}"
  done

  case "${TRAIN_ENTRY}" in
    *.py)
      preflight_gpu=$1
      preflight_log=${WORK_DIR}/formal_preflight.log
      set +e
      env CUDA_VISIBLE_DEVICES=${preflight_gpu} OMP_NUM_THREADS=${OMP_NUM_THREADS} \
        "${PYTHON_BIN}" "${TRAIN_ENTRY}" \
        --experiment formal_preflight \
        --model fiwm \
        --variant default \
        --seed 0 \
        --data-root "${DATA_ROOT}" \
        --output-dir "${OUTPUT_ROOT%/}/.preflight" \
        --precision bf16 \
        --latent-dim "${BEST_LATENT_DIM}" \
        --pair-loss-weight "${BEST_PAIR_LOSS_WEIGHT}" \
        --interaction-dim "${BEST_INTERACTION_DIM}" \
        --max-epochs 1 \
        --data-fraction 0.02 \
        --batch-size-scale 1.0 \
        --gradient-accumulation-scale 1 \
        --eval-splits id,cross_building,cross_weather,single_ood,two_factor,three_factor \
        --validate-only >"${preflight_log}" 2>&1
      preflight_status=$?
      set -e
      if [ "${preflight_status}" -ne 0 ]; then
        cat "${preflight_log}" >&2
        die 'formal data, CUDA, or BF16 preflight failed'
      fi
      ;;
  esac
}

prepare_queue() {
  queue_source=$1
  QUEUE_FILE=${WORK_DIR}/queue.txt
  QUEUE_LOCK=${WORK_DIR}/queue.lock
  cp "${queue_source}" "${QUEUE_FILE}"
  mkdir -p "${OUTPUT_ROOT}"
}

claim_task() {
  while ! mkdir "${QUEUE_LOCK}" 2>/dev/null; do
    sleep "${LOCK_RETRY_SECONDS}"
  done

  if [ ! -s "${QUEUE_FILE}" ]; then
    rmdir "${QUEUE_LOCK}"
    return 1
  fi

  claimed_record=$(sed -n '1p' "${QUEUE_FILE}")
  remaining_queue=${WORK_DIR}/queue.$$.tmp
  sed '1d' "${QUEUE_FILE}" >"${remaining_queue}"
  mv "${remaining_queue}" "${QUEUE_FILE}"
  rmdir "${QUEUE_LOCK}"
  printf '%s\n' "${claimed_record}"
}

execute_training() {
  task_gpu=$1
  task_run_dir=$2
  task_batch_size_scale=$3
  task_gradient_accumulation_scale=$4
  task_correction_mode=$5

  exec env \
    CUDA_VISIBLE_DEVICES=${task_gpu} \
    OMP_NUM_THREADS=${OMP_NUM_THREADS} \
    PGWM_CORRECTION_MODE=${task_correction_mode} \
    PGWM_BATCH_SIZE_SCALE=${task_batch_size_scale} \
    PGWM_GRADIENT_ACCUMULATION_SCALE=${task_gradient_accumulation_scale} \
    PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} \
    TOKENIZERS_PARALLELISM=false \
    "${PYTHON_BIN}" "${TRAIN_ENTRY}" \
    --experiment "${TASK_NAME}" \
    --model "${TASK_MODEL}" \
    --variant "${TASK_VARIANT}" \
    --seed "${TASK_SEED}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${task_run_dir}" \
    --precision bf16 \
    --latent-dim "${TASK_LATENT_DIM}" \
    --pair-loss-weight "${TASK_PAIR_WEIGHT}" \
    --interaction-dim "${TASK_INTERACTION_DIM}" \
    --max-epochs "${TASK_EPOCHS}" \
    --data-fraction "${TASK_DATA_FRACTION}" \
    --batch-size-scale "${task_batch_size_scale}" \
    --gradient-accumulation-scale "${task_gradient_accumulation_scale}" \
    --limit-batches "${TASK_LIMIT_BATCHES}" \
    --eval-splits id,cross_building,cross_weather,single_ood,two_factor,three_factor \
    --save-best
}

classify_failure() {
  failure_log=$1

  if grep -Eiq 'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED' "${failure_log}"; then
    printf 'cuda_oom\n'
  elif grep -Eiq 'FileNotFoundError|No such file or directory|corrupt(ed)? (data|sample|file)|checksum mismatch|DatasetValidationError|dataset (is|has|requires)|manifest|stats.json|visual (feature|embedding)' "${failure_log}"; then
    printf 'data_error\n'
  elif grep -Eiq 'NCCL|connection reset|Socket Timeout|timed out' "${failure_log}"; then
    printf 'communication_error\n'
  elif grep -Eiq 'non-finite|NaN detected|Inf detected' "${failure_log}"; then
    printf 'numerical_error\n'
  else
    printf 'runtime_error\n'
  fi
}

is_retryable_failure() {
  case "$1" in
    data_error) return 1 ;;
    *) return 0 ;;
  esac
}

run_task() {
  task_gpu=$1
  task_record=$2
  load_task_fields "${task_record}"

  task_run_dir=${OUTPUT_ROOT%/}/${TASK_PHASE}/${TASK_NAME}
  task_done=${task_run_dir}/.done
  task_failed=${task_run_dir}/.failed
  task_log=${task_run_dir}/train.log
  task_command=${task_run_dir}/command.txt
  task_corrections=${task_run_dir}/corrections.log

  mkdir -p "${task_run_dir}"

  if [ "${RESUME}" -eq 1 ] && [ -f "${task_done}" ]; then
    printf 'SKIP|GPU%s|%s|already complete\n' "${task_gpu}" "${TASK_NAME}"
    return 0
  fi

  rm -f "${task_done}" "${task_failed}" "${task_corrections}"
  render_command "${task_gpu}" "${task_record}" >"${task_command}"

  printf 'START|GPU%s|%s|%s\n' "${task_gpu}" "${TASK_NAME}" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  printf 'task=%s\ngpu=%s\nstarted_at=%s\n' \
    "${TASK_NAME}" "${task_gpu}" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" >"${task_log}"

  task_attempt=1
  task_max_attempts=$((MAX_RETRIES + 1))
  task_batch_size_scale=1.0
  task_gradient_accumulation_scale=1
  task_correction_mode=none

  while [ "${task_attempt}" -le "${task_max_attempts}" ]; do
    task_attempt_log=${task_run_dir}/attempt_${task_attempt}.log
    : >"${task_attempt_log}"
    printf 'attempt=%s\nbatch_size_scale=%s\ngradient_accumulation_scale=%s\ncorrection_mode=%s\n' \
      "${task_attempt}" "${task_batch_size_scale}" "${task_gradient_accumulation_scale}" "${task_correction_mode}" >>"${task_log}"

    set +e
    execute_training \
      "${task_gpu}" \
      "${task_run_dir}" \
      "${task_batch_size_scale}" \
      "${task_gradient_accumulation_scale}" \
      "${task_correction_mode}" >>"${task_attempt_log}" 2>&1 &
    ACTIVE_TRAINING_PID=$!
    printf 'training_pid=%s\n' "${ACTIVE_TRAINING_PID}" >>"${task_log}"
    wait "${ACTIVE_TRAINING_PID}"
    task_status=$?
    ACTIVE_TRAINING_PID=''
    set -e
    cat "${task_attempt_log}" >>"${task_log}"

    if [ "${task_status}" -eq 0 ]; then
      printf 'completed_at=%s\nattempts=%s\n' \
        "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${task_attempt}" >>"${task_log}"
      : >"${task_done}"
      printf 'DONE|GPU%s|%s|attempts=%s\n' "${task_gpu}" "${TASK_NAME}" "${task_attempt}"
      return 0
    fi

    task_classification=$(classify_failure "${task_attempt_log}")
    printf 'attempt_failed_at=%s\nattempt_exit_code=%s\nattempt_classification=%s\n' \
      "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${task_status}" "${task_classification}" >>"${task_log}"

    if [ "${task_attempt}" -ge "${task_max_attempts}" ] || ! is_retryable_failure "${task_classification}"; then
      printf 'exit_code=%s\nattempts=%s\nclassification=%s\nfailed_at=%s\n' \
        "${task_status}" "${task_attempt}" "${task_classification}" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" >"${task_failed}"
      printf 'FAIL|GPU%s|%s|exit=%s|classification=%s|attempts=%s\n' \
        "${task_gpu}" "${TASK_NAME}" "${task_status}" "${task_classification}" "${task_attempt}" >&2
      return 0
    fi

    task_next_attempt=$((task_attempt + 1))
    task_correction_mode=${task_classification}
    if [ "${task_classification}" = cuda_oom ]; then
      task_batch_size_scale=$(awk -v scale="${task_batch_size_scale}" 'BEGIN { printf "%.6g", scale * 0.5 }')
      task_gradient_accumulation_scale=$((task_gradient_accumulation_scale * 2))
    fi

    printf 'failed_attempt=%s\nclassification=%s\nnext_attempt=%s\nbatch_size_scale=%s\ngradient_accumulation_scale=%s\n\n' \
      "${task_attempt}" "${task_classification}" "${task_next_attempt}" \
      "${task_batch_size_scale}" "${task_gradient_accumulation_scale}" >>"${task_corrections}"
    printf 'RETRY|GPU%s|%s|next_attempt=%s|classification=%s\n' \
      "${task_gpu}" "${TASK_NAME}" "${task_next_attempt}" "${task_classification}" >&2

    if [ "${RETRY_BACKOFF_SECONDS}" != 0 ]; then
      sleep "${RETRY_BACKOFF_SECONDS}"
    fi
    task_attempt=${task_next_attempt}
  done

  return 0
}

worker_loop() {
  worker_gpu=$1
  worker_initial_record=${2:-}
  trap - EXIT
  trap worker_stop HUP INT TERM

  if [ -n "${worker_initial_record}" ]; then
    run_task "${worker_gpu}" "${worker_initial_record}"
  fi

  while worker_record=$(claim_task); do
    [ -n "${worker_record}" ] || continue
    run_task "${worker_gpu}" "${worker_record}"
  done
}

worker_stop() {
  trap - HUP INT TERM
  if [ -n "${ACTIVE_TRAINING_PID}" ]; then
    printf 'WORKER_STOP|GPU%s|training_pid=%s\n' "${worker_gpu:-unknown}" "${ACTIVE_TRAINING_PID}" >&2
    kill -TERM "${ACTIVE_TRAINING_PID}" 2>/dev/null || true
    stop_step=0
    while kill -0 "${ACTIVE_TRAINING_PID}" 2>/dev/null && [ "${stop_step}" -lt "${TERMINATION_GRACE_STEPS}" ]; do
      sleep 0.1
      stop_step=$((stop_step + 1))
    done
    if kill -0 "${ACTIVE_TRAINING_PID}" 2>/dev/null; then
      printf 'WORKER_KILL|GPU%s|training_pid=%s\n' "${worker_gpu:-unknown}" "${ACTIVE_TRAINING_PID}" >&2
      kill -KILL "${ACTIVE_TRAINING_PID}" 2>/dev/null || true
    fi
    wait "${ACTIVE_TRAINING_PID}" 2>/dev/null || true
    ACTIVE_TRAINING_PID=''
  fi
  exit 130
}

count_selected_markers() {
  marker_name=$1
  marker_task_file=$2
  marker_count=0
  while IFS= read -r count_record || [ -n "${count_record}" ]; do
    load_task_fields "${count_record}"
    marker_path=${OUTPUT_ROOT%/}/${TASK_PHASE}/${TASK_NAME}/${marker_name}
    [ -f "${marker_path}" ] && marker_count=$((marker_count + 1))
  done <"${marker_task_file}"
  printf '%s\n' "${marker_count}"
}

run_scheduler() {
  scheduler_task_file=$1
  scheduler_stage=$2
  skipped_count=0
  if [ "${RESUME}" -eq 1 ]; then
    skipped_count=$(count_selected_markers .done "${scheduler_task_file}")
  fi
  prepare_queue "${scheduler_task_file}"

  old_ifs=$IFS
  IFS=','
  set -- ${GPU_IDS}
  IFS=$old_ifs

  WORKER_PIDS=''
  for scheduler_gpu in "$@"; do
    if scheduler_initial_record=$(claim_task); then
      worker_loop "${scheduler_gpu}" "${scheduler_initial_record}" &
    else
      break
    fi
    scheduler_pid=$!
    WORKER_PIDS="${WORKER_PIDS} ${scheduler_pid}"
  done

  for scheduler_pid in ${WORKER_PIDS}; do
    wait "${scheduler_pid}"
  done
  WORKER_PIDS=''

  total_count=$(wc -l <"${scheduler_task_file}" | tr -d ' ')
  success_count=$(count_selected_markers .done "${scheduler_task_file}")
  failure_count=$(count_selected_markers .failed "${scheduler_task_file}")
  unresolved_count=$((total_count - success_count - failure_count))

  printf 'SUMMARY|stage=%s|total=%s|success=%s|skipped=%s|failed=%s|unresolved=%s\n' \
    "${scheduler_stage}" "${total_count}" "${success_count}" "${skipped_count}" "${failure_count}" "${unresolved_count}"

  [ "${failure_count}" -eq 0 ] && [ "${unresolved_count}" -eq 0 ]
}

run_with_smoke_gate() {
  smoke_task_file=${WORK_DIR}/tasks.smoke.txt
  exploration_task_file=${WORK_DIR}/tasks.exploration.txt
  confirmation_task_file=${WORK_DIR}/tasks.confirmation.txt
  awk -F'|' '$1 == "smoke"' "${TASK_FILE}" >"${smoke_task_file}"
  awk -F'|' '$1 == "baselines" || $1 == "sweep"' "${TASK_FILE}" >"${exploration_task_file}"
  awk -F'|' '$1 == "main" || $1 == "ablations"' "${TASK_FILE}" >"${confirmation_task_file}"

  if [ -s "${smoke_task_file}" ]; then
    if ! run_scheduler "${smoke_task_file}" smoke; then
      printf 'CORRECTION|smoke_gate_failed|formal_tasks_not_started\n' >&2
      return 1
    fi
  fi

  if [ -s "${exploration_task_file}" ]; then
    if ! run_scheduler "${exploration_task_file}" exploration; then
      printf 'CORRECTION|exploration_failed|main_and_ablations_not_started\n' >&2
      return 1
    fi
  fi

  sweep_count=$(awk -F'|' '$1 == "sweep" { count += 1 } END { print count + 0 }' "${exploration_task_file}")
  case "${TRAIN_ENTRY}" in
    *.py)
      if [ "${sweep_count}" -eq 9 ]; then
        selected_line=$("${PYTHON_BIN}" "${ROOT_DIR}/scripts/select_best_hparams.py" \
          --output-root "${OUTPUT_ROOT}" --shell) || {
          printf 'CORRECTION|hyperparameter_selection_failed|main_and_ablations_not_started\n' >&2
          return 1
        }
        previous_ifs=$IFS
        IFS='|'
        set -- ${selected_line}
        IFS=$previous_ifs
        [ "$#" -eq 3 ] || die 'hyperparameter selector returned an invalid record'
        BEST_LATENT_DIM=$1
        BEST_PAIR_LOSS_WEIGHT=$2
        BEST_INTERACTION_DIM=$3
        printf 'SELECTED|latent_dim=%s|pair_loss_weight=%s|interaction_dim=%s\n' \
          "${BEST_LATENT_DIM}" "${BEST_PAIR_LOSS_WEIGHT}" "${BEST_INTERACTION_DIM}"

        updated_task_file=${WORK_DIR}/tasks.updated.txt
        updated_confirmation_file=${WORK_DIR}/tasks.confirmation.updated.txt
        build_tasks >"${updated_task_file}"
        awk -F'|' 'NR == FNR { wanted[$2] = 1; next } wanted[$2]' \
          "${confirmation_task_file}" "${updated_task_file}" >"${updated_confirmation_file}"
        confirmation_task_file=${updated_confirmation_file}
      fi
      ;;
  esac

  if [ -s "${confirmation_task_file}" ]; then
    run_scheduler "${confirmation_task_file}" confirmation
  fi
}

main() {
  parse_args "$@"
  make_work_dir
  build_tasks >"${TASK_FILE}"
  apply_limit

  if [ "${LIST_ONLY}" -eq 1 ]; then
    print_tasks
    exit 0
  fi

  if [ "${DRY_RUN}" -eq 1 ]; then
    validate_gpu_list
    dry_run_tasks
    exit 0
  fi

  preflight
  if [ "${PHASE}" = all ]; then
    run_with_smoke_gate
  else
    run_scheduler "${TASK_FILE}" "${PHASE}"
  fi
}

main "$@"
