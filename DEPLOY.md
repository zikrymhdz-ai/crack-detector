# Deploying CrackScan (capture → cloud → headset on any WiFi)

The system is split in two, on purpose:

| Piece | Runs on | Does |
|---|---|---|
| **Local** (`app.py` on your PC) | your PC | camera, live view, crack analysis, the capture button |
| **Cloud** (same `app.py`, deployed) | Render | stores captured pictures + marker positions, serves them to Unity |

The PC pushes each finished capture to the cloud (outbound only, so no port
forwarding, no VPN, no public IP). Unity only ever talks to the cloud URL, which
works from any WiFi.

---

## 1. Publish the weights (one time)

`crack_fine.pt` is ~95 MB and is not in git. It is published as a GitHub release
asset so the build can fetch it:

```
gh release create weights crack_fine.pt --title "Model weights" --notes "crack_fine.pt"
```

`download_model.py` downloads that asset during the build. To use a different
host, set `MODEL_URL`.

## 2. Deploy

1. Go to <https://dashboard.render.com> → **New** → **Blueprint**.
2. Pick `zikrymhdz-ai/crack-detector`. Render reads `render.yaml`.
3. Choose the **Starter** plan (2 GB RAM). The free 512 MB instance cannot hold
   torch plus the 95 MB model.
4. Apply. First build takes ~5–10 min (CPU torch wheels + weights download).
5. When it is live, note two things:
   - the URL, e.g. `https://crackscan-xxxx.onrender.com`
   - the generated **`CRACK_CLOUD_TOKEN`** (Environment tab → copy the value)

Check it answered:

```
curl https://<your-app>.onrender.com/api/mobile/health
```

## 3. Tell your PC where to send captures

Either set environment variables before starting the server:

```
set CRACK_CLOUD_URL=https://<your-app>.onrender.com
set CRACK_CLOUD_TOKEN=<the generated token>
```

or drop the URL in `cloud_url.txt` next to `app.py` (first line) and set only the
token. With nothing set, captures stay local and behaviour is unchanged.

Restart the local server so the settings load, then press capture in the live
view. Console should print:

```
[cloud] forwarded 1 capture(s) to https://<your-app>.onrender.com
```

## 4. Point Unity at the cloud

The scene field still holds the LAN address. Two ways:

- **Without rebuilding:** push a text file with one line, the cloud URL:

  ```
  adb push crackserver.txt /sdcard/Android/data/<your.package.name>/files/crackserver.txt
  ```

  `CrackPlacementTool.ReadServerUrlFile()` reads it at startup and overrides the
  scene field.

- **Or permanently:** set `CrackPlacementTool.serverUrl` in `Bilik.unity` to
  `https://<your-app>.onrender.com`. `https://` is accepted as-is and
  `CrackRealtimeClient` converts it to `wss://` for the WebSocket.

Delete `crackserver.txt` from the headset to fall back to the scene field.

## 5. Verify end to end

1. PC on home WiFi, headset on a phone hotspot (genuinely different networks).
2. Press capture in the live view on the PC.
3. Within the poll interval (4 s pending / 15 s placed) the marker should appear
   in Unity, photo included.
4. Check `curl https://<your-app>.onrender.com/api/cracks?status=placed` returns
   the record.

---

## What the cloud copy refuses to do

When `CRACKSCAN_CLOUD=1` it answers **503** on every camera/live route
(`/live`, `/video_feed`, `/live_stats`, `/live_contours`, `/vr_*`,
`/save_capture`, `/stop_camera`, `/analyze_live`, `/retrain`, `/feedback`).
Those need the camera, which lives on your PC.

`/delete_all`, `/delete_selected`, `/retrain` and `/feedback` survive but require
the token:

```
curl -X POST "https://<your-app>.onrender.com/delete_all?token=<CRACK_CLOUD_TOKEN>"
```

## Known limits

| Limit | Why | Fix if it matters |
|---|---|---|
| Markers are lost on redeploy/restart | Render's disk is ephemeral | add a Render disk and point `DB_PATH`/`uploads` at it |
| ~50 s cold start on the free plan | instance sleeps; torch + model reload | Starter plan does not sleep (already set) |
| 2–6 s per capture on CPU | no GPU in the cloud | fine for capture-then-inspect; do not stream frames to it |
| Upload is best-effort | 3 retries, then logged | a retry queue in `cloud_url.txt` era would make it durable |
| Live mode latency unchanged | it never leaves the PC | nothing to do |
