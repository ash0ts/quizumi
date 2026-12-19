# Quizumi

Quizumi is an intelligent Japanese learning video player that combines video playback with interactive quizzes powered by Google's Gemini AI. It helps users learn Japanese through active engagement with anime, movies, or any Japanese video content.

## Features

- **Intelligent Video Player**
  - Support for both .srt and .ass subtitle formats
  - Toggle between Japanese and English subtitles
  - Frame capture and video segment analysis
  - Keyboard controls for easy navigation

- **AI-Powered Quizzes**
  - Dynamic question generation based on current video context
  - Multiple question types covering various JLPT levels
  - Adaptive difficulty based on user performance
  - Comprehensive feedback and explanations
  - Progress tracking and concept mastery analysis

## Text-only sample

The combined Quizumi and Nihongo Partner sample lives in Nihongo Partner so it can use its actual grading engine. Run `pnpm build:sample` there and open `out/japanese/index.html`. Switch the original dialogue between Japanese, English and off. The sample is silent and has no media, uploads, account or telemetry.

## Local player

Install VLC and FFmpeg. Run `uv sync --frozen` and `uv run quizumi.py`. Select your video, Japanese subtitles and English subtitles in that order. Cancelling any picker exits.

Playback needs no agent credentials. For optional online quizzes configure `GOOGLE_API_KEY` and `WANDB_API_KEY` locally. Only approve a quiz for material you can share. Approving sends up to the last 12 seconds of video and audio, one frame and the matching subtitles for analysis and enables tracing. Captures use a fresh temporary directory for each quiz.

You can cancel while media is being prepared. Each file gets up to 60 seconds of processing checks after upload. An upload already in progress may finish before cancellation takes effect. After a quiz ends, fails or is cancelled, Quizumi requests deletion of every upload the provider acknowledged. If the service never returns a file reference, Quizumi cannot request its deletion. A deletion request cannot guarantee erasure or remove traces.

Run `uv run --frozen python -m unittest discover -s tests` to exercise real offscreen Qt dialogs, generated FFmpeg fixtures, both subtitle parsers, declined consent, processing timeouts, partial upload cleanup, cancellation and the quiz session. These tests use a stand-in for the VLC control interface and never contact a provider. FFmpeg must include libx264. The real media player requires a local VLC installation.

The exported text exercise is the public sharing surface. Keep the desktop player, original clips and traced sessions private. Removing old files from the current Git index does not erase prior commits.

## Controls

- `p` - Play/pause video
- `j` - Toggle Japanese subtitles
- `e` - Toggle English subtitles
- `k` - Start quiz for current segment
- `←/→` - Seek backward/forward 5 seconds
- `q` - Quit player

## How It Works

1. **Video Processing**
   - The player captures media for a confirmed online quiz
   - Subtitles are synchronized and extracted for the current segment
   - Media is processed for AI analysis

2. **Quiz Generation**
   - The Gemini AI analyzes video context, subtitles, and frames
   - Questions are generated based on JLPT levels and learning concepts
   - Adaptive difficulty adjusts to user performance

3. **Learning Analysis**
   - Performance tracking across multiple concepts
   - Difficulty adjustment based on success rate
   - Targeted feedback for improvement

## Requirements

- Python 3.11+
- VLC Media Player
- FFmpeg
- Google Gemini API key
- PyQt5
- Additional dependencies listed in requirements.txt

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.