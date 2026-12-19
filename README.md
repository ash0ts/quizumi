# Quizumi

Watch a local video, switch between Japanese and English subtitles and save a short exchange to practice in **Nihongo Partner**. Playback and caption export work without an account. The default install leaves out the online quiz SDKs.

## From a video to a practice round

1. Install VLC, Python 3.11+ and uv. Run `uv run --frozen quizumi.py` and choose a video, then Japanese and English subtitles. Cancelling any picker exits.
2. Press **S** after a line. Save a new `.captions.json` file. Playback resumes if it was playing.
3. In Nihongo Partner, open **Captions**, choose the file and select which kana to hide. Type kana or romaji to restore the missing text. At the end, retry the lines you missed.

Use **P** to pause, **J** or **E** to toggle a subtitle track, the arrow keys to seek five seconds and **Q** to quit.

### Export without a player

With only two subtitle tracks you can skip VLC, FFmpeg and the desktop UI. This example selects seconds 2–14.

```sh
uv run --frozen python -m src.captions japanese.srt english.ass --at-ms 14000 --out scene.captions.json
```

Use UTF-8 SRT or ASS files up to 2 MiB each. Quizumi clips the preceding 12 seconds, ignores ASS comments, strips formatting and pairs each Japanese line with the English line that overlaps it most. It skips unmatched lines and refuses an empty result. Timing can pair the wrong speakers. Review the hints before practicing.

The `quizumi.captions.v1` file contains only a format tag and ordered cues with relative `startMs`, `endMs`, `ja` and `en`. It contains no media or source paths. Limits are 32 cues per track, 240 UTF-16 units per text field and 64 KiB per export. Existing files are never overwritten. Keep exported dialogue private unless you have permission to share it.

## Optional online quiz

**K** requests an online quiz. This experimental path requires FFmpeg, the legacy Google Generative AI SDK, Weave and a compatible model on your account. The SDK is deprecated. Set `GOOGLE_API_KEY`, `WANDB_API_KEY` and `QUIZUMI_MODEL` locally and start with `uv run --frozen --extra online quizumi.py`. Provider availability and model support are unverified.

Only approve a quiz for material you may share. Approval sends up to 12 seconds of video and audio, a frame and matching subtitles to Gemini and enables Weave tracing. The model proposes questions, choices and explanations. Quizumi checks each answer locally against the original key. A model can supply a wrong key or explanation.

Captures use a temporary directory. You can cancel during preparation. Each file gets up to 60 seconds of processing checks after upload. An upload already in progress may finish before cancellation takes effect. Quizumi requests deletion of each acknowledged upload after completion, failure or cancellation. An unacknowledged upload cannot be deleted by this client. A request does not guarantee erasure or remove traces.

## Verification and sharing

Run `uv run --frozen python -m unittest discover -s tests`. The suite uses offscreen Qt, generated subtitles, synthetic FFmpeg media, a VLC stand-in and simulated provider responses. The FFmpeg fixtures require ffprobe and libx264. The tests make no live provider calls. The default dependency list in `requirements.txt` is generated from `uv.lock`.

For a public example, run `pnpm build:sample` in Nihongo Partner and open `out/japanese/index.html`. That silent exercise uses original dialogue and the workbench grader. Keep private material, captures and traces out of public releases. Removing any old files from the working tree does not erase earlier commits.

See [LICENSE](LICENSE) for the project terms. These terms do not grant rights to video or subtitles you supply.
