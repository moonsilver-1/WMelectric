#!/usr/bin/env sh
set -eu

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUNNER="${ROOT_DIR}/scripts/run_icml_8gpu.sh"

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

assert_contains() {
  local haystack="$1"
  local needle="$2"
  printf '%s' "${haystack}" | grep -F -- "${needle}" >/dev/null || fail "missing text: ${needle}"
}

test_list() {
  [ -x "${RUNNER}" ] || fail "runner is missing or not executable: ${RUNNER}"

  local output
  output="$("${RUNNER}" --list --phase all)"

  local count
  count="$(printf '%s\n' "${output}" | grep -c '^TASK|')"
  [ "${count}" -eq 53 ] || fail "expected 53 tasks, got ${count}"

  assert_contains "${output}" 'TASK|smoke|'
  assert_contains "${output}" 'TASK|baselines|'
  assert_contains "${output}" 'TASK|sweep|'
  assert_contains "${output}" 'TASK|main|'
  assert_contains "${output}" 'TASK|ablations|'

  local help_output
  help_output="$("${RUNNER}" --help)"
  assert_contains "${help_output}" 'TRAIN_ENTRY'
  assert_contains "${help_output}" '--experiment'
  assert_contains "${help_output}" '--eval-splits'

  printf 'PASS: list\n'
}

test_preflight() {
  [ -x "${RUNNER}" ] || fail "runner is missing or not executable: ${RUNNER}"

  local dry_output
  dry_output="$("${RUNNER}" --dry-run --phase smoke --gpus 2,4 --limit 2)"
  local dry_count
  dry_count="$(printf '%s\n' "${dry_output}" | grep -c '^DRYRUN|')"
  [ "${dry_count}" -eq 2 ] || fail "expected 2 dry-run commands, got ${dry_count}"
  assert_contains "${dry_output}" 'DRYRUN|2|smoke_patchtst|'
  assert_contains "${dry_output}" 'DRYRUN|4|smoke_timesnet|'
  assert_contains "${dry_output}" 'CUDA_VISIBLE_DEVICES=2'
  assert_contains "${dry_output}" '--eval-splits'

  local temp_root
  temp_root="$(mktemp -d)"
  mkdir -p "${temp_root}/data"

  set +e
  local error_output
  error_output="$(PYTHON_BIN=sh "${RUNNER}" \
    --phase smoke \
    --gpus 0 \
    --limit 1 \
    --data-root "${temp_root}/data" \
    --output-root "${temp_root}/out" \
    --train-entry "${temp_root}/missing_train.py" 2>&1)"
  local status=$?
  set -e

  [ "${status}" -ne 0 ] || fail 'missing train entry should fail'
  assert_contains "${error_output}" 'training entry does not exist'

  mkdir -p "${temp_root}/bin"
  cat >"${temp_root}/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env sh
printf '0\n'
EOF
  chmod +x "${temp_root}/bin/nvidia-smi"
  cat >"${temp_root}/audit_train.py" <<'EOF'
#!/usr/bin/env sh
case " $* " in
  *' --validate-only '*)
    printf 'simulated incomplete formal dataset\n' >&2
    exit 9
    ;;
esac
exit 0
EOF
  chmod +x "${temp_root}/audit_train.py"

  set +e
  local audit_output
  audit_output="$(PATH="${temp_root}/bin:${PATH}" PYTHON_BIN=sh "${RUNNER}" \
    --phase smoke \
    --gpus 0 \
    --limit 1 \
    --data-root "${temp_root}/data" \
    --output-root "${temp_root}/out" \
    --train-entry "${temp_root}/audit_train.py" 2>&1)"
  local audit_status=$?
  set -e
  [ "${audit_status}" -ne 0 ] || fail 'failed formal data audit should stop the runner'
  assert_contains "${audit_output}" 'formal data, CUDA, or BF16 preflight failed'

  rm -rf "${temp_root}"

  printf 'PASS: preflight\n'
}

create_fake_runtime() {
  FAKE_ROOT=$1
  mkdir -p "${FAKE_ROOT}/bin" "${FAKE_ROOT}/data"

  cat >"${FAKE_ROOT}/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env sh
printf '0\n1\n2\n3\n4\n5\n6\n7\n'
EOF
  chmod +x "${FAKE_ROOT}/bin/nvidia-smi"

  cat >"${FAKE_ROOT}/fake_train.sh" <<'EOF'
#!/usr/bin/env sh
set -eu
experiment=''
output_dir=''
while [ "$#" -gt 0 ]; do
  case "$1" in
    --experiment) experiment=$2; shift 2 ;;
    --output-dir) output_dir=$2; shift 2 ;;
    --save-best) shift ;;
    *) shift ;;
  esac
done
mkdir -p "${output_dir}"
printf '%s|%s\n' "${CUDA_VISIBLE_DEVICES}" "${experiment}" >>"${CALL_LOG}"
[ -z "${PID_LOG:-}" ] || printf '%s\n' "$$" >>"${PID_LOG}"
printf 'fake training %s on GPU %s\n' "${experiment}" "${CUDA_VISIBLE_DEVICES}"
if [ "${FAIL_EXPERIMENT:-}" = "${experiment}" ]; then
  failure_count_file="${output_dir}/.fake_failure_count"
  failure_count=1
  if [ -f "${failure_count_file}" ]; then
    failure_count=$(( $(cat "${failure_count_file}") + 1 ))
  fi
  printf '%s\n' "${failure_count}" >"${failure_count_file}"
  if [ "${failure_count}" -eq 1 ] && [ -n "${FIRST_FAILURE_TEXT:-}" ]; then
    printf '%s\n' "${FIRST_FAILURE_TEXT}" >&2
  else
    printf '%s\n' "${FAILURE_TEXT:-simulated runtime failure}" >&2
  fi
  exit "${FAIL_EXIT_CODE:-7}"
fi
sleep "${FAKE_SLEEP_SECONDS:-0.1}"
EOF
  chmod +x "${FAKE_ROOT}/fake_train.sh"
}

test_scheduler() {
  [ -x "${RUNNER}" ] || fail "runner is missing or not executable: ${RUNNER}"

  local temp_root
  temp_root="$(mktemp -d)"
  create_fake_runtime "${temp_root}"
  : >"${temp_root}/calls.log"

  PATH="${temp_root}/bin:${PATH}" \
  CALL_LOG="${temp_root}/calls.log" \
  PYTHON_BIN=sh \
    "${RUNNER}" \
      --phase smoke \
      --gpus 2,4 \
      --limit 4 \
      --data-root "${temp_root}/data" \
      --output-root "${temp_root}/out" \
      --train-entry "${temp_root}/fake_train.sh"

  local call_count
  call_count="$(wc -l <"${temp_root}/calls.log" | tr -d ' ')"
  [ "${call_count}" -eq 4 ] || fail "expected 4 training calls, got ${call_count}"

  grep -q '^2|' "${temp_root}/calls.log" || fail 'GPU 2 was not used'
  grep -q '^4|' "${temp_root}/calls.log" || fail 'GPU 4 was not used'

  local done_count
  done_count="$(find "${temp_root}/out" -name .done -type f | wc -l | tr -d ' ')"
  [ "${done_count}" -eq 4 ] || fail "expected 4 .done markers, got ${done_count}"

  local log_count
  log_count="$(find "${temp_root}/out" -name train.log -type f | wc -l | tr -d ' ')"
  [ "${log_count}" -eq 4 ] || fail "expected 4 train logs, got ${log_count}"

  rm -rf "${temp_root}"
  printf 'PASS: scheduler\n'
}

test_recovery() {
  [ -x "${RUNNER}" ] || fail "runner is missing or not executable: ${RUNNER}"

  local temp_root
  temp_root="$(mktemp -d)"
  create_fake_runtime "${temp_root}"
  : >"${temp_root}/calls.log"

  PATH="${temp_root}/bin:${PATH}" \
  CALL_LOG="${temp_root}/calls.log" \
  PYTHON_BIN=sh \
  RETRY_BACKOFF_SECONDS=0 \
    "${RUNNER}" \
      --phase smoke \
      --gpus 0,1 \
      --limit 2 \
      --data-root "${temp_root}/data" \
      --output-root "${temp_root}/resume_out" \
      --train-entry "${temp_root}/fake_train.sh" >/dev/null

  PATH="${temp_root}/bin:${PATH}" \
  CALL_LOG="${temp_root}/calls.log" \
  PYTHON_BIN=sh \
  RETRY_BACKOFF_SECONDS=0 \
    "${RUNNER}" \
      --phase smoke \
      --gpus 0,1 \
      --limit 2 \
      --data-root "${temp_root}/data" \
      --output-root "${temp_root}/resume_out" \
      --train-entry "${temp_root}/fake_train.sh" >/dev/null

  local resume_call_count
  resume_call_count="$(wc -l <"${temp_root}/calls.log" | tr -d ' ')"
  [ "${resume_call_count}" -eq 2 ] || fail "resume should keep 2 calls, got ${resume_call_count}"

  PATH="${temp_root}/bin:${PATH}" \
  CALL_LOG="${temp_root}/calls.log" \
  PYTHON_BIN=sh \
  RETRY_BACKOFF_SECONDS=0 \
    "${RUNNER}" \
      --phase smoke \
      --gpus 0,1 \
      --limit 2 \
      --no-resume \
      --data-root "${temp_root}/data" \
      --output-root "${temp_root}/resume_out" \
      --train-entry "${temp_root}/fake_train.sh" >/dev/null

  local rerun_call_count
  rerun_call_count="$(wc -l <"${temp_root}/calls.log" | tr -d ' ')"
  [ "${rerun_call_count}" -eq 4 ] || fail "--no-resume should rerun both tasks, got ${rerun_call_count} calls"

  : >"${temp_root}/calls.log"
  set +e
  PATH="${temp_root}/bin:${PATH}" \
  CALL_LOG="${temp_root}/calls.log" \
  FAIL_EXPERIMENT=smoke_timesnet \
  FAILURE_TEXT='CUDA out of memory' \
  PYTHON_BIN=sh \
  MAX_RETRIES=1 \
  RETRY_BACKOFF_SECONDS=0 \
    "${RUNNER}" \
      --phase smoke \
      --gpus 0,1 \
      --limit 2 \
      --data-root "${temp_root}/data" \
      --output-root "${temp_root}/retry_out" \
      --train-entry "${temp_root}/fake_train.sh" >/dev/null 2>&1
  local retry_status=$?
  set -e

  [ "${retry_status}" -ne 0 ] || fail 'a task that exhausts retries should fail the run'
  local failed_calls
  failed_calls="$(grep -c '|smoke_timesnet$' "${temp_root}/calls.log")"
  [ "${failed_calls}" -eq 2 ] || fail "expected 2 attempts for OOM task, got ${failed_calls}"
  grep -q '^classification=cuda_oom$' "${temp_root}/retry_out/smoke/smoke_timesnet/.failed" || fail 'OOM classification is missing'
  grep -q '^batch_size_scale=0.5$' "${temp_root}/retry_out/smoke/smoke_timesnet/corrections.log" || fail 'OOM batch correction is missing'
  grep -q '^gradient_accumulation_scale=2$' "${temp_root}/retry_out/smoke/smoke_timesnet/corrections.log" || fail 'OOM accumulation correction is missing'
  [ -f "${temp_root}/retry_out/smoke/smoke_patchtst/.done" ] || fail 'healthy task should complete beside a failed task'

  : >"${temp_root}/calls.log"
  set +e
  PATH="${temp_root}/bin:${PATH}" \
  CALL_LOG="${temp_root}/calls.log" \
  FAIL_EXPERIMENT=smoke_patchtst \
  FIRST_FAILURE_TEXT='CUDA out of memory' \
  FAILURE_TEXT='FileNotFoundError: missing sample' \
  PYTHON_BIN=sh \
  MAX_RETRIES=2 \
  RETRY_BACKOFF_SECONDS=0 \
    "${RUNNER}" \
      --phase smoke \
      --gpus 0 \
      --limit 1 \
      --data-root "${temp_root}/data" \
      --output-root "${temp_root}/reclassify_out" \
      --train-entry "${temp_root}/fake_train.sh" >/dev/null 2>&1
  local reclassify_status=$?
  set -e

  [ "${reclassify_status}" -ne 0 ] || fail 'data error after OOM should fail the run'
  local reclassify_calls
  reclassify_calls="$(grep -c '|smoke_patchtst$' "${temp_root}/calls.log")"
  [ "${reclassify_calls}" -eq 2 ] || fail "data error should stop after 2 attempts, got ${reclassify_calls}"
  grep -q '^classification=data_error$' "${temp_root}/reclassify_out/smoke/smoke_patchtst/.failed" || fail 'latest attempt classification was polluted by old logs'

  : >"${temp_root}/calls.log"
  set +e
  PATH="${temp_root}/bin:${PATH}" \
  CALL_LOG="${temp_root}/calls.log" \
  FAIL_EXPERIMENT=smoke_patchtst \
  PYTHON_BIN=sh \
  MAX_RETRIES=0 \
  RETRY_BACKOFF_SECONDS=0 \
  FAKE_SLEEP_SECONDS=0 \
    "${RUNNER}" \
      --phase all \
      --gpus 0,1 \
      --data-root "${temp_root}/data" \
      --output-root "${temp_root}/gate_out" \
      --train-entry "${temp_root}/fake_train.sh" >/dev/null 2>&1
  local gate_status=$?
  set -e

  [ "${gate_status}" -ne 0 ] || fail 'failed smoke gate should fail the run'
  grep -q '|smoke_fiwm$' "${temp_root}/calls.log" || fail 'smoke stage did not finish collecting diagnostics'
  if grep -q '|patchtst_seed0$' "${temp_root}/calls.log"; then
    fail 'formal baselines started after a failed smoke gate'
  fi

  : >"${temp_root}/calls.log"
  : >"${temp_root}/pids.log"
  PATH="${temp_root}/bin:${PATH}" \
  CALL_LOG="${temp_root}/calls.log" \
  PID_LOG="${temp_root}/pids.log" \
  PYTHON_BIN=sh \
  FAKE_SLEEP_SECONDS=10 \
    "${RUNNER}" \
      --phase smoke \
      --gpus 0,1 \
      --limit 2 \
      --data-root "${temp_root}/data" \
      --output-root "${temp_root}/signal_out" \
      --train-entry "${temp_root}/fake_train.sh" >"${temp_root}/signal.log" 2>&1 &
  local runner_pid=$!

  local wait_round=0
  while [ "$(wc -l <"${temp_root}/pids.log" | tr -d ' ')" -lt 2 ] && [ "${wait_round}" -lt 50 ]; do
    sleep 0.1
    wait_round=$((wait_round + 1))
  done
  [ "$(wc -l <"${temp_root}/pids.log" | tr -d ' ')" -eq 2 ] || fail 'signal test did not start both training processes'

  kill -TERM "${runner_pid}"
  set +e
  wait "${runner_pid}"
  local signal_status=$?
  set -e
  [ "${signal_status}" -ne 0 ] || fail 'terminated runner should return non-zero'

  while IFS= read -r training_pid; do
    local stop_round=0
    while kill -0 "${training_pid}" 2>/dev/null && [ "${stop_round}" -lt 20 ]; do
      local process_state
      process_state="$(awk '{ print $3 }' "/proc/${training_pid}/stat" 2>/dev/null || printf 'gone')"
      [ "${process_state}" = Z ] && break
      sleep 0.1
      stop_round=$((stop_round + 1))
    done
    local final_state
    final_state="$(awk '{ print $3 }' "/proc/${training_pid}/stat" 2>/dev/null || printf 'gone')"
    if kill -0 "${training_pid}" 2>/dev/null && [ "${final_state}" != Z ]; then
      kill -KILL "${training_pid}" 2>/dev/null || true
      fail "training process survived runner termination: ${training_pid}"
    fi
  done <"${temp_root}/pids.log"

  rm -rf "${temp_root}"
  printf 'PASS: recovery\n'
}

case "${1:-all}" in
  list)
    test_list
    ;;
  preflight)
    test_preflight
    ;;
  scheduler)
    test_scheduler
    ;;
  recovery)
    test_recovery
    ;;
  all)
    test_list
    test_preflight
    test_scheduler
    test_recovery
    ;;
  *)
    fail "unknown test group: $1"
    ;;
esac
