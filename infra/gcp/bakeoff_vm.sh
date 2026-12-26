#!/bin/bash
# Run the Mote bake-off on one GCP Spot GPU VM. Meant for Cloud Shell, which is already signed in,
# so no keys or tokens are created or copied anywhere.
#
#   bash infra/gcp/bakeoff_vm.sh check    # APIs, bucket, service account, GPU quota (no VM, ~no cost)
#   bash infra/gcp/bakeoff_vm.sh start    # create the Spot VM; it runs the suite and deletes itself
#   bash infra/gcp/bakeoff_vm.sh status   # is the VM alive + last lines of its log
#   bash infra/gcp/bakeoff_vm.sh follow   # live log, new lines every ~20 s (Ctrl+C stops watching, not the VM)
#   bash infra/gcp/bakeoff_vm.sh fetch    # copy results from Cloud Storage and download a zip
#   bash infra/gcp/bakeoff_vm.sh stop     # delete the VM now (results already copied are kept)
#
# Settings (override with env vars, e.g. GPU=l4 bash infra/gcp/bakeoff_vm.sh start):
#   PROJECT (llm-train-e2e)  REGION (us-central1)  GPU (t4 | l4)  RUN_NAME  MAX_RUN (4h)
#   ONLY ("" = all candidates; e.g. ONLY="lfm2.5-2.6b gemma4-e2b" runs just those two)
#   JOB (bakeoff | teacher: training-answer rewrite, see data/teacher.py | sft: LoRA training + before/after
#   exam, see training/sft.py)  LIMIT (teacher pilot: first N)  SFT_ARGS (extra training.sft flags)
# Cost guard: --max-run-duration deletes the VM after MAX_RUN even if something hangs.
set -euo pipefail

PROJECT=${PROJECT:-llm-train-e2e}
REGION=${REGION:-us-central1}
GPU=${GPU:-t4}
LAST_RUN_FILE="$HOME/.mote_last_run"
# start: new name from today's date; status/fetch: the last run started from this Cloud Shell.
if [[ -z "${RUN_NAME:-}" ]]; then
  if [[ "${1:-}" != start && -f "$LAST_RUN_FILE" ]]; then RUN_NAME=$(cat "$LAST_RUN_FILE")
  else RUN_NAME="${JOB:-bakeoff}_$(date -u +%F)_gce_$GPU"; fi
fi
MAX_RUN=${MAX_RUN:-4h}
BUCKET=${BUCKET:-$PROJECT-mote-runs}
REPO=${REPO:-https://github.com/muhammadtalhaishtiaq/mote}
VM=${VM:-mote-bakeoff}
SA_NAME=mote-runner
SA="$SA_NAME@$PROJECT.iam.gserviceaccount.com"
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE_FAMILIES=(common-cu129-ubuntu-2404-nvidia-580 common-cu129-ubuntu-2204-nvidia-580
  common-cu128-ubuntu-2204-nvidia-570)

case "$GPU" in
  # RATE: rough all-in USD/hour for the cost estimate (Spot GPU + VM + disk, prices checked 2026-12-05).
  t4) MACHINE=n1-standard-4; ACCEL_TYPE=nvidia-tesla-t4; QUOTA=NVIDIA_T4_GPUS; RATE=0.23
      ACCEL=(--accelerator="type=$ACCEL_TYPE,count=1") ;;
  l4) MACHINE=g2-standard-4; ACCEL_TYPE=nvidia-l4; QUOTA=NVIDIA_L4_GPUS; ACCEL=(); RATE=0.35 ;; # G2 includes its L4
  *) echo "GPU must be t4 or l4"; exit 1 ;;
esac

gcloud config set project "$PROJECT" >/dev/null 2>&1

quota() { # <describe-json on stdin> | quota METRIC  -> prints "used/limit"
  python3 -c 'import json, sys
qs = {x["metric"]: x for x in json.load(sys.stdin).get("quotas", [])}
q = qs.get(sys.argv[1])
print("%g/%g" % (q["usage"], q["limit"]) if q else "not-listed")' "$1"
}

phone_url() { echo "https://storage.cloud.google.com/$BUCKET/$RUN_NAME/PROGRESS.txt"; }

zone_of_vm() {
  gcloud compute instances list --filter="name=$VM" --format="value(zone.basename())" 2>/dev/null | head -1
}

cmd_check() {
  echo "== project $PROJECT, region $REGION, GPU $GPU"
  echo "== enabling APIs (compute, storage, iam); safe to repeat"
  gcloud services enable compute.googleapis.com storage.googleapis.com iam.googleapis.com

  echo "== results bucket gs://$BUCKET"
  gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1 ||
    gcloud storage buckets create "gs://$BUCKET" --location="$REGION" --uniform-bucket-level-access

  echo "== service account $SA (the VM's identity: write to this bucket, delete itself)"
  gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 ||
    gcloud iam service-accounts create "$SA_NAME" --display-name="Mote bake-off VM"
  gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
    --member="serviceAccount:$SA" --role=roles/storage.objectAdmin >/dev/null
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" \
    --role=roles/compute.instanceAdmin.v1 --condition=None >/dev/null

  echo "== GPU quota (used/limit); Spot VMs use the PREEMPTIBLE_ quota if it is above 0, else the normal one"
  local global regional
  global=$(gcloud compute project-info describe --format=json | quota GPUS_ALL_REGIONS)
  regional=$(gcloud compute regions describe "$REGION" --format=json)
  echo "  GPUS_ALL_REGIONS (global)          $global"
  echo "  $QUOTA ($REGION)            $(quota "$QUOTA" <<<"$regional")"
  echo "  PREEMPTIBLE_$QUOTA ($REGION) $(quota "PREEMPTIBLE_$QUOTA" <<<"$regional")"
  echo
  echo "Need: GPUS_ALL_REGIONS limit >= 1 AND ($QUOTA or PREEMPTIBLE_$QUOTA) limit >= 1."
  echo "If a limit is 0: console -> IAM & Admin -> Quotas & system limits -> filter by that name -> Edit -> 1."
}

cmd_start() {
  if [[ -n "$(zone_of_vm)" ]]; then echo "VM $VM already exists; use status/stop"; exit 1; fi
  local family="" f
  for f in "${IMAGE_FAMILIES[@]}"; do
    if gcloud compute images describe-from-family "$f" --project=deeplearning-platform-release \
      >/dev/null 2>&1; then family=$f; break; fi
  done
  [[ -n "$family" ]] || { echo "No known Deep Learning VM image family found; update IMAGE_FAMILIES"; exit 1; }
  echo "== image family $family, machine $MACHINE, run $RUN_NAME, auto-delete after $MAX_RUN"
  case "${JOB:-bakeoff}" in
    teacher) echo "== job: teacher, limit ${LIMIT:-0} (0 = all)" ;;
    sft) echo "== job: sft, args: ${SFT_ARGS:-defaults}" ;;
    *) echo "== models: ${ONLY:-all candidates}" ;;
  esac

  local zones z
  # Filter locally: gcloud's server-side name filter is changing behaviour and can silently match nothing.
  zones=$(gcloud compute accelerator-types list --format="value(name,zone.basename())" |
    awk -v t="$ACCEL_TYPE" -v r="$REGION-" '$1 == t && index($2, r) == 1 {print $2}' | sort -u)
  if [[ -z "$zones" ]]; then echo "No zone in $REGION offers $ACCEL_TYPE; try another REGION"; exit 1; fi
  echo "== zones with $ACCEL_TYPE in $REGION: $(echo "$zones" | tr '\n' ' ')"
  echo "$RUN_NAME" >"$LAST_RUN_FILE"
  for z in $zones; do
    echo "== trying zone $z"
    if gcloud compute instances create "$VM" --zone="$z" --machine-type="$MACHINE" "${ACCEL[@]}" \
      --provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration="$MAX_RUN" \
      --maintenance-policy=TERMINATE --image-family="$family" --image-project=deeplearning-platform-release \
      --boot-disk-size=100GB --service-account="$SA" --scopes=cloud-platform \
      --metadata="install-nvidia-driver=True,mote-run-name=$RUN_NAME,mote-bucket=$BUCKET,mote-repo=$REPO,mote-platform=gce-spot-$GPU,mote-rate=$RATE,mote-only=${ONLY:-},mote-job=${JOB:-bakeoff},mote-limit=${LIMIT:-0},mote-sft-args=${SFT_ARGS:-}" \
      --metadata-from-file="startup-script=$HERE/vm_startup.sh,mote-progress=$HERE/progress.py"; then
      echo
      echo "Started in $z. Driver install + downloads take ~10-15 min before the first model starts."
      echo "Check progress:  bash infra/gcp/bakeoff_vm.sh status   (or follow)"
      echo "On your phone (signed in to Google): $(phone_url)"
      return 0
    fi
  done
  echo "Every zone refused (see the errors above: capacity = no free Spot GPUs right now; quota = limits)."
  echo "Try again in a while, GPU=l4, or REGION=us-east1 / us-west1."
  exit 1
}

cmd_status() {
  local z
  z=$(zone_of_vm)
  if [[ -n "$z" ]]; then
    echo "VM $VM is $(gcloud compute instances describe "$VM" --zone="$z" --format='value(status)') in $z"
    gcloud compute instances describe "$VM" --zone="$z" --format='value(creationTimestamp)' |
      python3 -c 'import sys, datetime as d
t = d.datetime.fromisoformat(sys.stdin.read().strip())
h = (d.datetime.now(d.timezone.utc) - t).total_seconds() / 3600
print("  running %.2f h, estimated cost so far $%.2f at ~$%s/h (Billing shows real charges later)" % (h, h * float(sys.argv[1]), sys.argv[1]))' "$RATE" || true
  else
    echo "VM $VM does not exist (finished, deleted, or preempted)."
  fi
  echo "== last log lines (copied to the bucket every 2 min)"
  if ! gcloud storage cat "gs://$BUCKET/$RUN_NAME/vm.log" 2>/dev/null | grep -v '^\s*$' | tail -n 15; then
    if [[ -n "$z" ]]; then
      echo "  not in the bucket yet; live from the VM's console:"
      gcloud compute instances get-serial-port-output "$VM" --zone="$z" 2>/dev/null |
        grep 'startup-script' | tail -n 15 || echo "  no console output yet"
    else
      echo "  no log yet"
    fi
  fi
  echo "== phone view (opens if you are signed in to Google): $(phone_url)"
  echo "== finished models"
  gcloud storage ls "gs://$BUCKET/$RUN_NAME/*/summary.json" 2>/dev/null || echo "  none yet"
}

cmd_follow() {
  local z start=0 next out err
  z=$(zone_of_vm)
  [[ -n "$z" ]] || { echo "No VM named $VM (finished or deleted). Try: bash $0 status"; return 0; }
  err=$(mktemp)
  echo "Following $VM in $z. Ctrl+C stops watching; the VM keeps running."
  while gcloud compute instances describe "$VM" --zone="$z" >/dev/null 2>&1; do
    out=$(gcloud compute instances get-serial-port-output "$VM" --zone="$z" --start="$start" 2>"$err") || true
    printf '%s\n' "$out" | grep 'startup-script' | sed 's/.*startup-script: //' || true
    next=$(grep -o -- '--start=[0-9]*' "$err" | head -1 | cut -d= -f2 || true)
    [[ -n "$next" ]] && start=$next
    sleep 20
  done
  rm -f "$err"
  echo "VM is gone (finished, deleted, or preempted). Next: bash $0 status, then bash $0 fetch"
}

cmd_fetch() {
  rm -rf "${HOME:?}/${RUN_NAME:?}" && mkdir -p "$HOME/$RUN_NAME"
  gcloud storage rsync -r "gs://$BUCKET/$RUN_NAME" "$HOME/$RUN_NAME"
  (cd "$HOME" && rm -f "$RUN_NAME.zip" && zip -qr "$RUN_NAME.zip" "$RUN_NAME")
  echo "saved $HOME/$RUN_NAME.zip"
  if command -v cloudshell >/dev/null; then cloudshell download "$HOME/$RUN_NAME.zip"; fi
}

cmd_stop() {
  local z
  z=$(zone_of_vm)
  [[ -n "$z" ]] || { echo "no VM named $VM"; return 0; }
  gcloud compute instances delete "$VM" --zone="$z" --quiet
}

case "${1:-}" in
  check) cmd_check ;;
  start) cmd_start ;;
  status) cmd_status ;;
  follow) cmd_follow ;;
  fetch) cmd_fetch ;;
  stop) cmd_stop ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
