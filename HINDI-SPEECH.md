# Hindi and Hinglish speech update

Select **Hindi / Hinglish** under **Speech language** before starting the microphone or uploading a recording. This tells the recognizer to start from Hindi while transcribing, including any English words it recognizes. Use **Auto** for varied or unknown languages. The original app used 4-second blocks. The new default is 8 seconds. Choose 12 seconds if the app splits a sentence or a key term, or a shorter setting if waiting for the next transcript is more disruptive.

Once you stop the microphone, play the recording under the controls. If playback is clear and the words are wrong in the timeline, focus on the language or chunk setting. If playback itself is unclear, check the selected Windows input, microphone distance and background noise.

This version uses the pinned Whisper Large v3 Turbo checkpoint through Faster Whisper, with INT8 inference on CPU and INT8/FP16 where Whisper CUDA is available. The checkpoint is about 1.62 GB, and all three checkpoints combined are about 4.84 GB. The new model uses more memory and processing time than the Small checkpoint. The local app uses a separate recognizer from ChatGPT voice, and its transcription is delivered in chunks.

To upgrade, extract the ZIP to a new folder and run setup. If keeping an existing installation, stop its server before replacing the project files, rerun setup to fetch the new Whisper checkpoint, and change an existing `RZ_CHUNK_SECONDS=4` to 8 if you want the new default. Start the app and reload the dashboard. The installer still expects 64-bit Python 3.11 on Windows.

## Speech and score checks

On Linux CPU using the bundled synthetic fixture, the update recognized the English station sentence verbatim. The old model with automatic language detection rendered the Hindi OTP clip as unintelligible Roman text. The updated Hindi setting produced “मेंग से बोल रहाफू पोल परता ओी पी बताये”. More of the Hindi phrase was recognizable, but important words were still wrong, including the rendering of OTP. Auto still misidentified that clip. This test does not measure recognition on real microphones, accents, or all languages. Auto supports multilingual recognition subject to the checkpoint's capabilities.

The dashboard always shows a numeric 0–100 heuristic. It starts at 0, uses 40 for speech awaiting judgment or an inconclusive result, and displays evidence-based tiers when the assessment supports them. Silence after an assessment keeps its score. The uncertainty score alone cannot raise an alert. The earlier benchmark files use the original speech model and score presentation.

The updated English audio-to-score HTTP test returned **15 / LOW** and preserved every word. It took 63 seconds on the first CPU request while another test was running. All 19 automated tests passed with real checkpoint testing enabled, including silence followed by speech over WebSocket and progressive noisy-audio upload. Chromium verified the initial numeric meter, language selection, chunk controls and reset. Performance on Windows and on a physical microphone remains unverified.
