# Raw run archives

The archives exactly as downloaded from each run platform, kept so nothing is lost. Their verified, unpacked
contents are in the neighbouring result folders. `SHA256SUMS.txt` lists each archive's fingerprint
(`sha256sum -c SHA256SUMS.txt` checks them).

| Archive | Run | Unpacked in |
|---|---|---|
| `mote_bakeoff_2026-12-01_kaggle_smoke.zip` | Smoke run v0, Kaggle T4, 35 tasks | `../2026-12-01_smoke_v0` |
| `bakeoff_2026-12-05_colab_t4.zip` | Bake-off on suite v0.5, Google Colab T4 | `../2026-12-05_bakeoff_v0.5_colab` |
| `bakeoff_2026-12-05_gce_t4.zip` | Same bake-off, Google Compute Engine Spot T4 (answers identical to Colab) | `../2026-12-05_bakeoff_v0.5_gce` |
