# Bake-off on a GCP Spot GPU VM

Same steps as the Kaggle and Colab notebooks (`python -m evals.bakeoff`), on one Spot VM with an NVIDIA T4 or L4.
Run the commands in **Cloud Shell** (console → the `>_` icon). Cloud Shell is already signed in, so no keys,
tokens or passwords are created, typed or copied anywhere.

```bash
git clone https://github.com/muhammadtalhaishtiaq/mote && cd mote
bash infra/gcp/bakeoff_vm.sh check     # once: APIs, results bucket, VM service account, GPU quota
bash infra/gcp/bakeoff_vm.sh start     # creates the VM; it runs everything and deletes itself
bash infra/gcp/bakeoff_vm.sh status    # any time: VM state, last log lines, finished models
bash infra/gcp/bakeoff_vm.sh follow    # live log; Ctrl+C stops watching, not the VM
bash infra/gcp/bakeoff_vm.sh fetch     # when done: zip of all results, downloaded to your computer
```

## Watching a run without a terminal (phone or any browser)

While signed in to the Google account that owns the project, open:

    https://storage.cloud.google.com/llm-train-e2e-mote-runs/<RUN_NAME>/PROGRESS.txt

It is rewritten every 2 minutes: each model's state (waiting / progress bar / done with scores), elapsed time, an
estimated cost so far, and the last log lines. `start` and `status` print the exact link. The bucket stays private:
the link only works for accounts with access. The Google Cloud mobile app also lists the VM (running or gone) and can
stop it.

## Cost: estimate now, real charges later

`status` prints an estimate (hours running × the rough hourly rate in the script). Actual charges appear in
console → Billing → Reports (filter by project, group by SKU) after Google's reporting delay, usually within a day.

## What it creates

| Resource | Why | Lasts |
|---|---|---|
| Bucket `gs://<project>-mote-runs` | Results, copied every 2 minutes, so a preempted VM loses at most 2 minutes of work | Until you delete it (a few MB) |
| Service account `mote-runner` | The VM's identity: may write to that bucket and delete VMs in the project (so it can delete itself) | Until you delete it |
| Spot VM `mote-bakeoff` | n1-standard-4 + T4 (or g2-standard-4 with L4), Deep Learning VM image, 100 GB disk | Deletes itself when done, or after `MAX_RUN` (default 4h) |

## Cost and safety

- Spot GPU prices are published on Google's Spot VM pricing page and can change daily. The VM and disk cost
  extra on top of the GPU. Google Cloud Free Tier credits do not apply to Spot VMs.
- `--max-run-duration` deletes the VM after `MAX_RUN` even if the run hangs, so the worst case is bounded.
- A **budget alert does not stop spending**; it only emails you. Set one anyway (Billing → Budgets & alerts).
- Spot VMs can be stopped by Google at any time. If that happens, run `start` again with the same run name
  (`RUN_NAME=<name> bash infra/gcp/bakeoff_vm.sh start`): finished models are copied back and skipped.

## GPU quota

`check` prints three numbers. A new project often has a global GPU limit of 0. You need
`GPUS_ALL_REGIONS` ≥ 1 and either `NVIDIA_T4_GPUS` or `PREEMPTIBLE_NVIDIA_T4_GPUS` ≥ 1 in the region
(L4: `NVIDIA_L4_GPUS`). To raise one: console → IAM & Admin → Quotas & system limits → filter by the name →
select it → Edit → 1 → submit. These are Compute Engine quotas, separate from Vertex AI quotas.

## Clean up

```bash
bash infra/gcp/bakeoff_vm.sh stop                                      # VM, if one is left
gcloud storage rm -r gs://llm-train-e2e-mote-runs                      # results bucket
gcloud iam service-accounts delete mote-runner@llm-train-e2e.iam.gserviceaccount.com
```

## Training job (step 4)

`JOB=sft` runs `python -m training.sft` on the VM instead of a bake-off (no Ollama; installs the `train` group).
Results (metrics.json, before/after exam answers, the LoRA adapter) sync to the bucket like a bake-off.

    GPU=l4 bash infra/gcp/bakeoff_vm.sh check
    GPU=l4 JOB=sft SFT_ARGS="--epochs 2 --eval-n 100" bash infra/gcp/bakeoff_vm.sh start

A Spot preemption restarts training from the beginning (no checkpoints are kept in v0.1).

