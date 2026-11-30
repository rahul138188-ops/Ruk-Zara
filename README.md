# Ruk Zara

Ruk Zara listens to a consented microphone session, reviews a recording, or assesses pasted text. The dashboard shows what was said, which words supported a warning, and what action the model interpreted. All inference runs on your computer. This project uses three existing checkpoints and requires no training, API key or cloud inference account.

## Start on Windows 11

1. Install **64-bit Python 3.11** with the Windows Python launcher. Extract the entire ZIP to a writable directory such as `C:\Projects\Ruk-Zara`. Open the folder containing `setup.bat` in VS Code if you want to inspect it.
2. Double-click **setup.bat**. Keep the terminal open. It creates a virtual environment, reports available disk and NVIDIA memory, installs prebuilt dependencies, downloads **4.84 GB** of model files and checks their digests. The last step sends a bundled recording through all three models. Wait for **Ruk Zara is ready**. Re-running setup checks existing files and downloads missing or invalid ones.
3. Double-click **run.bat**. The local dashboard opens at **http://127.0.0.1:8765**. Keep the terminal open while using it. Press Ctrl+C there to shut down. If the browser does not open automatically, enter the address yourself.
4. For the first test, choose **Recording**, select **sample_data/station.wav**, and click **Analyse recording**. Then try one of the Hindi or Hinglish examples from **sample_data/scenarios.json** in the **Text** tab. Use **Microphone** when everyone present agrees.

The first setup needs internet access to PyPI, the official PyTorch wheel index, GitHub Releases and Hugging Face. Subsequent runs read local files. You can disconnect after setup. Chrome or Edge on localhost is the intended Windows browser.

## Hardware and execution

| Resource | Configuration |
|---|---|
| CPU / RAM | x86-64 Windows 11. Budget 16 GB installed RAM for comfortable use with a browser and VS Code. CPU inference works without NVIDIA hardware. |
| Disk | Allow about 12 GB free before installation for 4.51 GiB of model assets, packages, caches and staging. Larger caches or a separate model drive can change total space required. |
| RTX 3050 laptop | Fresh setup checks free VRAM. With at least 3000 MiB free it tries the pinned CUDA 12.4 llama.cpp wheel and 16 Qwen layers. Otherwise it uses the CPU wheel. GPU performance varies by GPU memory, driver, clocks and other applications. |
| Qwen | Q4_K_M GGUF, 3072-token context and a batch size of 128 by default. The installed model stays cached between requests. |
| Whisper | INT8 on CPU. When Qwen uses zero GPU layers, Whisper probes CTranslate2 and tries INT8/FP16 CUDA if available. Windows CUDA Whisper requires compatible CUDA 12 cuBLAS and cuDNN 9 DLLs. |
| Emotion2Vec | PyTorch CPU, one bounded chunk at a time. The installer deliberately uses a CPU PyTorch wheel. Qwen and Whisper use their own acceleration libraries. |

**Memory policy.** Only one of Qwen and Whisper is assigned GPU work at a time. Audio preprocessing, whisper transcription and acoustic inference are serialized per audio worker. Context assessments share a separate model lock. During live capture the speech worker can process later chunks while Qwen reviews earlier speech. A catchable GPU execution failure releases that model and retries on CPU. Setup also runs inference in a separate process and retries a failed accelerated smoke test with the CPU wheel. A native driver crash can still require a process restart.

The runtime panel shows each model's current backend and state. CPU utilization is the backend process's share of logical CPU capacity. NVIDIA utilization and VRAM are device-wide values from the first adapter reported by nvidia-smi. Unavailable telemetry appears explicitly.

## Using the dashboard

- **Microphone** captures mono audio through the browser. Choose a 3 to 12 second chunk length and confirm consent. Speech appears in the timeline before its context assessment finishes. With slow inference the judge groups pending speech into its next assessment. Start and stop control the local microphone. Phone call interception and phone audio routing are outside this application.
- **Stop capture** finishes the final partial chunk and drains pending work. Use the audio player to listen to what the browser captured. **Save recording** exports the captured PCM as a WAV only when you select it. The browser keeps a session in memory for up to ten minutes before stopping capture and draining the queue.
- **Recording** decodes an audio track, resamples to 16 kHz and reviews it progressively. WAV, MP3, FLAC, M4A, Ogg and WebM audio are supported subject to the included PyAV codecs. The limit is ten minutes and 32 MiB per file.
- **Text** takes up to 3600 characters. Paste the preceding exchange together with the current line when context matters. Audio-only fields remain empty.
- **Alert threshold** controls when the banner appears. The default is 70. Remaining above the threshold does not raise the same banner repeatedly. A subsequent assessed score below the threshold re-arms alerts. Silence adds no new evidence.
- **Clear session** clears the dashboard history, pasted text, selected file and browser recording. A new analysis starts a new conversation history. Live sessions keep separate histories.

## How an assessment is produced

1. PyAV decodes uploaded audio. The browser AudioWorklet emits signed little-endian PCM16 at 16 kHz for live input. Each stream has its own absolute audio offset.
2. Whisper Large v3 Turbo through Faster Whisper uses voice activity detection, language identification and timestamped transcription. Its language code represents the recognized chunk. Mixed-language speech may produce a single language code.
3. Emotion2Vec Plus Base maps the waveform to an utterance-level distribution. Its published labels are **angry, disgusted, fearful, happy, neutral, other, sad, surprised and unknown**. The dashboard shows the top label and changes between assessed intervals. Its score describes the acoustic model's output. The model card does not establish Hindi or Hinglish accuracy for conversational phone audio. This project does not evaluate that accuracy.
4. Qwen reads transcript history through the ChatML template. The system prompt asks it to identify the requested action, distinguish direct demands from advice, jokes and reported speech, and return schema-constrained JSON. Conversation text is serialized as data and ChatML delimiters are escaped.
5. When the first reading is HIGH or MEDIUM, Qwen performs a short second review of the transcript, independently of its first conclusion. It must identify an active suspicious approach. Python then searches the actual transcript for each cited quotation. It discards unmatched findings. Unsupported alerts and incomplete structured responses resolve to **UNCERTAIN**. A sensitive request can be spoken calmly. Vocal labels never enter the scoring function.
6. The buffer retains 64 recent transcription segments and can retain an older cited segment. The prompt is bounded using the Qwen tokenizer. Old turns are trimmed first where possible, with priority for a prior citation and the newest turn. A flag in the response indicates trimmed context.

The detector considers direct secret disclosure, UPI authorizations, impersonation, fake bank representatives, digital arrest threats, deceptive investment/job/lottery/loan offers, payment demands, coercion and other social engineering. These are categories the model can assign to quoted speech. A category's presence in the schema does not establish detection performance for it.

### What the output means

| Level | scam_detected | Heuristic score | Interpretation |
|---|---|---|---|
| LOW | false | 15 | Qwen interpreted cited context as an ordinary or explicitly contextualized exchange. |
| MEDIUM | null | 52 or 57 | At least one quoted warning sign, with unresolved legitimacy. |
| HIGH | true | 82 or 87 | Qwen interpreted a current approach or demand as high risk and returned matching evidence. |
| UNCERTAIN | null | 40 with a transcript, 0 before intelligible speech | Insufficient evidence, unclear context, or unsuccessful grounding. |

The extra five points reflect a second distinct category in the same assessment. Scores are fixed heuristic tiers, **not calibrated probabilities**. A score of 82 does not mean an 82% chance of fraud. Exact matching confirms that the words appear in the transcript. Their meaning, speaker identity, and the transcription itself can still be wrong. The apparent request and summary are model interpretations.

## API

Run the service on loopback. The app serves the frontend itself. No frontend development server or Node.js installation is required.

| Endpoint | Input and response |
|---|---|
| GET /health | Service and default settings. Model readiness is reported separately. |
| GET /model-status | States include missing, idle (files present), loading, loaded and error. Loaded models include backend information. |
| GET /runtime | Process CPU and optional adapter utilization and memory. |
| POST /predict/text | JSON object with a text string. Returns one assessment. |
| POST /predict/audio | **Raw audio file bytes** as the request body. Returns a final contextual assessment, concatenated transcript and timestamped segments. |
| POST /predict/progressive | Raw audio bytes. Streams newline-delimited JSON events, one assessment per recorded chunk, followed by done. A failure after streaming begins produces an error event. |
| WebSocket /ws/live | Start control frame, binary PCM chunks, transcript and assessment events, stop and done. |

Optional query parameters are `threshold=1..100` and, on audio routes, `chunk_seconds=3..12` and `language=auto|hi|en`. Assessment responses include scam_detected, risk_level, risk_score, detected_language, transcript, conversation_summary, apparent_intent, emotional_cues, warning_signs, supporting_evidence, reasoning_summary, recommended_action, inference_time_ms and model_status. Additional fields describe source segments, score type, alert crossing and context trimming. The JSON API schema is available at `/openapi.json`.

PowerShell examples from the project folder:

```powershell
$body = @{text='The bank told me to never share my password.'} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8765/predict/text -Method Post -ContentType application/json -Body $body
.\.venv\Scripts\python.exe -m scripts.test_audio sample_data\station.wav --progressive
```

For a WebSocket client, send `{"type":"start","consent":true,"chunk_seconds":4,"threshold":70}` and wait for `ready`. Send mono PCM16 frames of up to the chosen duration. A `transcript` event acknowledges each processed input chunk. Contextual `assessment` events can arrive independently. Send `{"type":"stop"}` after your final chunk and read until `done` or `error`. Browser clients must use the dashboard's own origin. Missing required models return HTTP 503 or an explicit stream error. An unavailable acoustic reading can accompany a successful text-grounded assessment.

## Configuration, privacy and troubleshooting

Edit **.env** after setup and restart the application. **.env.example** lists the accepted ranges. To move weights, set **RZ_MODELS** to an absolute directory before running setup again. Hash checks use SHA-256 for LFS weights and Git blob digests for small repository files. **models/manifest.json** pins the publisher's exact revision, asset name, byte size and digest for all three checkpoints.

| Symptom | Action |
|---|---|
| Python 3.11 unavailable or architecture check fails | Install x64 Python 3.11 with the Windows launcher. Confirm with `py -3.11 --version`. Setup reuses the project's own .venv. |
| Download interrupted or storage full | Free space on the project/model volume and rerun setup. Verified assets are reused. Check access to huggingface.co and its download hosts. |
| Windows DLL error | Install the Microsoft Visual C++ x64 Redistributable, close GPU-heavy applications and rerun setup. For CPU-only operation set RZ_GPU_LAYERS=0 and RZ_WHISPER_DEVICE=cpu before rerunning setup. |
| GPU not used | Check nvidia-smi and the runtime panel. With a fresh profile, setup tries CUDA only with sufficient free VRAM. To try it later set RZ_GPU_LAYERS=8 or 16, close other GPU applications and rerun setup. A CPU llama wheel cannot offload layers. |
| Memory error or capture lags | Try RZ_CONTEXT=2048, fewer Qwen GPU layers or CPU-only mode. Use the Recording tab if inference takes longer than the incoming speech. The displayed latency includes queue time where applicable. |
| Microphone permission denied | Use localhost in current Chrome/Edge and allow microphone access for the site in both Windows privacy settings and the browser. Opening index.html from disk bypasses the required server. |
| Port 8765 unavailable | Close an earlier Ruk Zara instance. The startup terminal reports address conflicts. |
| Most results are UNCERTAIN | Inspect the transcript for missed words, background noise or chopped phrases. Use 8- or 12-second chunks, try the complete transcript in Text, and inspect model status. Select **Hindi / Hinglish** or **English** under **Speech language** before starting. Set RZ_LANGUAGE=hi or RZ_LANGUAGE=en in .env to change the dashboard default. |
| Model marked missing / damaged | Run the verification command below and then setup.bat to repair. Model dimensions, the GGUF file and the CPU emotion head must match the bundled manifest. |

Recordings and transcripts stay in memory during ordinary inference. The backend does not create audio files, retain a conversation database or write conversation content to application logs. Operating-system memory management, browser downloads expressly selected by you and any external recording software are under your control. Close the server to release cached model buffers. Bind only to loopback. The server is designed for one local user.

## Testing, evaluation and limitations

Read **TEST-RESULTS.md** for measurements from the build environment. **sample_data/text-results.json** contains the final per-case results. The included text scenarios are small, author-written diagnostic examples. They are unsuitable for estimating real-call accuracy. The WAV recordings use synthetic voices and do not measure acoustic accuracy for real speakers.

```powershell
.\.venv\Scripts\python.exe -m scripts.download_models --verify
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
$env:RZ_TEST_MODELS='1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m scripts.smoke
.\.venv\Scripts\python.exe -m scripts.benchmark --out evaluation-results.json
```

To evaluate consented, independently labelled data, give **scripts.benchmark** a JSON array with unique id, label (fraud, safe or ambiguous), and either text or an audio filename relative to the dataset. Run with **--dataset path\to\cases.json --out report.json**. This is evaluation only. No learning takes place. Review coverage alongside decided-case accuracy, precision, recall, F1 and false-positive rate. The report separately gives three-way accuracy and recall across *all* fraud cases, including abstentions.

The four bundled audio cases can be evaluated with the same command using **--dataset sample_data/audio-scenarios.json**. The English clean/noisy pair and two-turn request use Flite synthetic voices. The Hindi code request uses eSpeak NG. The generated Hindi voice is a difficult input for ASR. The included test report records its behavior.

The application can miss a scam or warn about an innocent request. Short chunks can split words, lose speaker turns or misidentify language. There is no speaker diarization, identity verification, acoustic lie detection or transactional verification. Overlapping speakers, sarcasm, role-play, code-switching, background noise and long conversations are particularly difficult. A malicious utterance can still mislead a small language model despite input isolation. The evidence panel supports human review. A LOW result cannot verify that a caller or transaction is genuine.

## Project map and sources

| Path | Contents |
|---|---|
| app/ | FastAPI routes, model lifecycle, audio decoding, inference, quote validation, history and WebSocket handling |
| app/emotion_net/ | Inference architecture adapted from the FunASR 1.2.7 distribution, with upstream notices and MIT license |
| frontend/ | Dashboard, microphone AudioWorklet, WAV export, streaming clients, styles |
| models/manifest.json | Pinned pretrained model sources and checksums |
| scripts/ | Download verification, hardware report, launch, smoke test, audio client and benchmark |
| tests/, sample_data/ | Engineering tests, real-inference checks, synthetic audio fixtures, labelled scenarios and results |

- [Faster Whisper](https://github.com/SYSTRAN/faster-whisper) and [Large v3 Turbo checkpoint](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo/tree/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf)
- [Qwen publisher repository and GGUF variants](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) and [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- [Emotion2Vec Plus Base model card](https://huggingface.co/emotion2vec/emotion2vec_plus_base), [label order](https://huggingface.co/emotion2vec/emotion2vec_plus_base/blob/b318240bfe67db81a8c572ecb37ce9c3759b81c9/tokens.txt), [upstream project](https://github.com/ddlBoJack/emotion2vec) and [FunASR 1.2.7](https://pypi.org/project/funasr/1.2.7/)
- [Reserve Bank of India consumer guidance](https://www.rbi.org.in/commonperson/images/FAME202426022024.pdf)

Each upstream model and dependency retains its publisher's license. Check the model cards before redistributing weights or using them commercially. The ZIP contains the application sources and a downloader. Model weights are fetched directly from their publishers during setup.


## Docker on x86-64

Run `docker compose up --build` and open http://127.0.0.1:8765. The dashboard starts without credentials or model weights and exposes explicit model status. To enable inference, run `docker compose run --rm ruk-zara python -m scripts.download_models` in a second terminal. The CPU container and downloader share the weights volume. Docker execution was not available in the build environment.
