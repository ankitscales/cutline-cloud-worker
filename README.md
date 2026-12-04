# Cutline Cloud Worker — Feasibility PoC

Zero-cost, zero-credit-card Proof of Concept running Cutline's existing SupoClips + Whisper `base` + `local_highlights.py` pipeline on a public GitHub Actions runner and storing the rendered MP4 as a GitHub Release asset (direct `.mp4`, HTTP Range streaming, no `.zip`, no auth required).

## Storage Comparison (No Credit Card)
- **GitHub Releases** (used here for direct MP4): $0/mo, no card, 2 GiB/file, raw `.mp4`, supports `206 Partial Content` Range seeking in `<video>`.
- **GitHub Actions Artifacts** (also uploaded for comparison): $0/mo on public repos, 1–90 day retention, but **always `.zip`** and **requires GitHub auth token** to download, so browsers cannot stream `<video>` directly from an artifact URL.

## Quick Test Steps
1. Create a new **public** GitHub repository (e.g. `cutline-cloud-worker`).
2. Push the contents of `cloud-worker-poc/` to `main`:
   ```bash
   cd cloud-worker-poc
   git init -b main
   git add .
   git commit -m "Cutline cloud worker PoC"
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
3. In GitHub → **Actions** → **Cutline Cloud PoC** → **Run workflow**, paste a short YouTube, Twitch VOD/clip, or Kick VOD/clip URL.
4. Once finished, copy the **Direct MP4 URL** from the workflow run summary and open `preview-poc.html` in your browser to verify streaming, seeking, and downloading.
