#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="/scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN"
JOBS_CSV="125813,125814,125815,125816,125817"
JOBS=(125813 125814 125815 125816 125817)
LOG_FILE="${ROOT_DIR}/logs/p65_v1_2n1g_job_monitor_20260502_125813_125814_125815_125816_125817.log"
INTERVAL_SEC="${INTERVAL_SEC:-600}"
ONCE=0

if [[ "${1:-}" == "--once" ]]; then
  ONCE=1
fi

cd "${ROOT_DIR}" || exit 1
mkdir -p logs

snapshot() {
  {
    printf "\n===== %s =====\n" "$(date "+%Y-%m-%d %H:%M:%S %Z")"
    printf "[squeue]\n"
    squeue -j "${JOBS_CSV}" -o "%.18i %.9P %.30j %.8u %.2t %.10M %.10l %.6D %.30b %R" || true

    printf "[squeue --start]\n"
    squeue --start -j "${JOBS_CSV}" || true

    printf "[sacct]\n"
    sacct -j "${JOBS_CSV}" --format=JobID,JobName%32,State,Elapsed,Timelimit,ExitCode -P || true

    printf "[artifacts]\n"
    for id in "${JOBS[@]}"; do
      printf "job %s\n" "${id}"
      find logs -maxdepth 1 \( -name "*${id}*.out" -o -name "*${id}*.err" \) \
        -printf "  log %f %s bytes\n" | sort || true

      for dir in outputs/*"${id}"*; do
        [[ -d "${dir}" ]] || continue
        printf "  output %s\n" "${dir}"
        train_log="${dir}/train_log_p65_1p3b.jsonl"
        if [[ -f "${train_log}" ]]; then
          lines=$(wc -l < "${train_log}")
          printf "    train_log lines=%s\n" "${lines}"
          tail -n 3 "${train_log}" | sed "s/^/    tail /"
        else
          printf "    train_log missing\n"
        fi
        find "${dir}" -maxdepth 1 -name "nonfinite_grad*" \
          -printf "    NONFINITE %f %s bytes\n" | sort || true
        find "${dir}" -maxdepth 1 -type d -name "step_*" \
          -printf "    ckpt %f\n" | sort | tail -n 3 || true
      done
    done
  } >> "${LOG_FILE}" 2>&1
}

has_live_jobs() {
  local active
  local live
  active=$(squeue -h -j "${JOBS_CSV}" 2>/dev/null | wc -l | tr -d " ")
  live=$(
    sacct -X -n -P -j "${JOBS_CSV}" --format=State 2>/dev/null |
      grep -E "PENDING|RUNNING|COMPLETING|CONFIGURING|SUSPENDED|REQUEUED|RESIZING" |
      wc -l |
      tr -d " "
  )
  [[ "${active:-0}" != "0" || "${live:-0}" != "0" ]]
}

while true; do
  snapshot
  if [[ "${ONCE}" == "1" ]]; then
    exit 0
  fi
  if ! has_live_jobs; then
    printf "\n===== %s monitor complete =====\n" "$(date "+%Y-%m-%d %H:%M:%S %Z")" >> "${LOG_FILE}"
    exit 0
  fi
  sleep "${INTERVAL_SEC}"
done
