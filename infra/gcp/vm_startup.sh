#!/bin/bash
# Runs as root on the bake-off VM at boot (passed as the startup-script by bakeoff_vm.sh).
# Installs Ollama and the repo, runs `python -m evals.bakeoff`, copies results to Cloud Storage every
# two minutes, then deletes the VM so nothing keeps billing. Startup scripts rerun on every boot;
# finished models are skipped, so a rerun only does the missing work.
set -uo pipefail
export HOME=/root
LOG=/var/log/mote.log
exec > >(tee -a "$LOG") 2>&1

md() { curl -fs -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1"; }
RUN_NAME=$(md instance/attributes/mote-run-name)
BUCKET=$(md instance/attributes/mote-bucket)
REPO=$(md instance/attributes/mote-repo)
PLATFORM=$(md instance/attributes/mote-platform)
ONLY=$(md instance/attributes/mote-only || true)   # optional: space-separated model slugs
JOB=$(md instance/attributes/mote-job || echo bakeoff)  # bakeoff | teacher
LIMIT=$(md instance/attributes/mote-limit || echo 0)  # teacher: only the first N (pilot)
SFT_ARGS=$(md instance/attributes/mote-sft-args || true)  # sft: extra training.sft flags
NAME=$(md instance/name)
ZONE=$(md instance/zone | awk -F/ '{print $NF}')
DEST="gs://$BUCKET/$RUN_NAME"
OUT="/opt/mote_runs/$RUN_NAME"
RATE=$(md instance/attributes/mote-rate || echo 0.25)
STARTED=$(date +%s)
mkdir -p "$OUT"
md instance/attributes/mote-progress >/opt/progress.py || true

upload() {
  cp "$LOG" "$OUT/vm.log" 2>/dev/null
  # PROGRESS.txt: plain-text summary that opens in a phone browser (see infra/gcp/README.md).
  python3 /opt/progress.py "$OUT" "$LOG" "$STARTED" "$RATE" >/dev/null 2>&1
  gcloud storage rsync -r "$OUT" "$DEST" --quiet >/dev/null 2>&1
}

finish() {
  echo "=== finished: $1 ($(date -u +%FT%TZ))"
  upload
  # Delete this VM (boot disk included). If that is not allowed, power off: a stopped VM bills only its disk.
  gcloud compute instances delete "$NAME" --zone "$ZONE" --quiet || shutdown -h now
  exit 0
}

echo "=== mote bake-off VM start $(date -u +%FT%TZ) run=$RUN_NAME dest=$DEST"
# Copy the log (and any results) every 2 minutes from the start, so `status` shows setup progress too.
(while sleep 120; do upload; done) &

# Deep Learning VM images install the NVIDIA driver on first boot; wait for it (up to ~20 min).
for _ in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 20; done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || finish "no working GPU driver"

apt-get -qq install -y zstd >/dev/null 2>&1 || true
if [[ "$JOB" == sft ]]; then
  # Training runs on Hugging Face Transformers + PEFT; no Ollama needed.
  curl -LsSf https://astral.sh/uv/install.sh | sh || finish "uv install failed"
  export PATH="/root/.local/bin:$PATH"
  rm -rf /opt/mote && git clone -q --depth 1 "$REPO" /opt/mote || finish "git clone failed"
  cd /opt/mote || finish "no repo folder"
  git log --oneline -1
  uv sync --no-dev --group train -q || finish "uv sync failed"
  read -r -a EXTRA <<<"${SFT_ARGS:-}"
  echo "== job: sft ${SFT_ARGS:-}"
  uv run python -m training.sft --out "$OUT" "${EXTRA[@]}"
  finish "sft done (exit $?)"
fi
curl -fsSL https://ollama.com/install.sh | sh || finish "ollama install failed"
for _ in $(seq 1 60); do curl -fs http://127.0.0.1:11434/api/version && break; sleep 2; done
if [[ "$JOB" == teacher ]]; then
  # The teacher pass sends several requests at once; let the server answer them in parallel.
  mkdir -p /etc/systemd/system/ollama.service.d
  printf '[Service]\nEnvironment="OLLAMA_NUM_PARALLEL=4"\n' >/etc/systemd/system/ollama.service.d/parallel.conf
  systemctl daemon-reload && systemctl restart ollama && sleep 5
fi
if ! curl -fs http://127.0.0.1:11434/api/version >/dev/null; then
  (OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve >/var/log/ollama.log 2>&1 &)
  sleep 10
fi
echo

curl -LsSf https://astral.sh/uv/install.sh | sh || finish "uv install failed"
export PATH="/root/.local/bin:$PATH"
rm -rf /opt/mote
git clone -q --depth 1 "$REPO" /opt/mote || finish "git clone failed"
cd /opt/mote || finish "no repo folder"
git log --oneline -1
uv sync --no-dev -q || finish "uv sync failed"

# Resume: bring back models that finished before a preemption.
gcloud storage rsync -r "$DEST" "$OUT" --quiet >/dev/null 2>&1 || true

if [[ "$JOB" == teacher ]]; then
  echo "== job: teacher (limit ${LIMIT:-0})"
  uv run python -m data.teacher --scenarios data/build/scenarios_clean.jsonl.gz --out "$OUT" --limit "${LIMIT:-0}"
  finish "teacher done"
fi

ONLY_ARGS=()
if [[ -n "$ONLY" ]]; then read -r -a ONLY_ARGS <<<"$ONLY"; ONLY_ARGS=(--only "${ONLY_ARGS[@]}"); echo "== only: $ONLY"; fi
uv run python -m evals.bakeoff --out "$OUT" --platform "$PLATFORM" "${ONLY_ARGS[@]}"
finish "bake-off done"
