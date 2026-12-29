# Publishing

The code goes to GitHub, the 94 MB model to Hugging Face and the site to Cloudflare Pages. All three are free for public projects and need no payment card. No key is stored in this repository.

| | Published at |
|---|---|
| Site | https://gpt2-ticket-triage.pages.dev |
| Code | https://github.com/gursimran0880/ticket-triage |
| Model | https://huggingface.co/gursimran0805/ticket-triage-gpt2 |

The steps below start from nothing. Order matters: the site needs the model's final address, and Cloudflare builds from GitHub.

## 1. Model: Hugging Face

```
hf auth login                     # opens the browser to sign in
python scripts/prepare_upload.py --hf-user HF_USER --github-user GITHUB_USER
hf upload HF_USER/ticket-triage-gpt2 artifacts/huggingface .
```

Then set `url` in `web/src/model.json` to the uploaded version, using the commit ID rather than `main`:

```
https://huggingface.co/HF_USER/ticket-triage-gpt2/resolve/COMMIT_ID/classifier.onnx
```

With a fixed version, a later upload cannot break the site. The browser also refuses a file that does not match the `sha256` in `model.json`.

## 2. Code: GitHub

Create an empty public repository named `ticket-triage`, with no README, licence or ignore file. Then:

```
git remote add origin https://github.com/GITHUB_USER/ticket-triage.git
git push -u origin main
```

The tests start by themselves. Wait for both jobs to pass.

## 3. Site: Cloudflare Pages

In the dashboard, open **Workers & Pages**, choose **Create application**, follow the link to Pages at the bottom, and import the Git repository. Give Cloudflare access to this repository only.

| Setting | Value |
|---|---|
| Production branch | `main` |
| Framework preset | None |
| Build command | `npm run build` |
| Build output directory | `dist` |
| Root directory (under advanced) | `web` |
| Environment variables | none |

The Node version comes from `web/.node-version`, and `web/public/_headers` turns on multi-threading. Every later push to `main` publishes the site again.

## 4. Check the public site

- A first visit downloads the model and routes a typed message.
- A second visit starts without downloading.
- `crossOriginIsolated` is `true` in the browser console. If not, the headers are missing and the model runs on one thread, about three times slower.

## Limits on the free plans

Checked on 29 December 2026.

- **Cloudflare Pages:** 25 MiB per file, 20,000 files and 500 builds a month. The largest file here is 14.2 MiB.
- **Hugging Face:** 3,000 file requests per 5 minutes for each visitor's IP address. Public storage is free but "best effort", so a very popular site might need another host.
- **Cloudflare recommends Workers for new projects.** Pages still works and is what this project uses. The same `dist` folder and `_headers` file are supported there.
