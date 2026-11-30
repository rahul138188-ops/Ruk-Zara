# Ruk Zara verification
 
The original benchmark below used Whisper Small and 4-second chunks. The Hindi speech update uses a different checkpoint and chunk setting. See HINDI-SPEECH.md for the updated comparison.

## Runtime and integration

- Linux x86-64, Python 3.11, CPU inference with all three published checkpoints. File sizes and hashes matched the pinned publisher manifest.
- End-to-end startup smoke example transcribed “Please meet me at the station after lunch.” The risk assessment was LOW, and Emotion2Vec returned its neutral label. An earlier cold run took 27.2 seconds including model loading.
- Chromium exercised the dashboard on desktop and mobile widths. The browser microphone path used an audio file as a test microphone and verified stop, final chunk handling and WAV export. The browser also uploaded noisy audio and received progressive assessments. No physical microphone was needed for these checks.
- The recorded walkthrough uses a normal synthetic speech recording and a written digital-arrest scenario. For the latter, the app returned HIGH with a real quote supporting a warning. It labelled the transfer demand as a credential request, which illustrates that the category can be wrong even when the quoted request and risk level are relevant.
- Both Windows PowerShell scripts parsed in PowerShell. Windows x64 dependencies were resolved for Python 3.11. The Windows installer and actual RTX 3050 CUDA execution were unavailable in this environment. The CUDA exception retry has an automated test. Docker configuration is included and requires validation on a Docker host.

## Evaluation method

The bundled author-written text exchanges and synthetic voices test behavior on a few controlled inputs. They do not establish expected accuracy on real calls. The benchmark reports three-way exact agreement and binary coverage. Decided-case precision, recall and F1 exclude abstentions. The high-risk recall across all fraud cases counts abstentions as missed detections. The fraud score is a fixed heuristic tier.

The same Qwen checkpoint performs both reviews. There is a possibility of correlated mistakes. Phrase matching checks that a quote appears in the transcript. It cannot verify that the transcript was heard correctly, that the category fits, or that the speaker is who they claim to be.

The synthetic Hindi OTP recording exposed a failure in speech recognition. Automatic language detection returned English and the words needed for the warning were lost. Forcing Hindi produced Devanagari but still failed to recover the critical phrase. The same general type of Hindi OTP demand was flagged when supplied as correctly written text. The English two-turn audio test returned HIGH with an exact password-reset-code quote, but Qwen assigned the wrong warning category.

## Measured results

| Metric | Text | Audio |
|---|---:|---:|
| Cases | 18 | 4 |
| Binary coverage | 81.2% | 75.0% |
| Three-way agreement | 66.7% | 75.0% |
| High-risk recall across all fraud cases | 87.5% | 50.0% |
| Accuracy among decided cases | 92.3% | 100.0% |
| Precision among decided cases | 87.5% | 100.0% |
| Recall among decided cases | 100.0% | 100.0% |
| F1 among decided cases | 93.3% | 100.0% |
| False-positive rate among decided cases | 16.7% | 0.0% |
| Median CPU inference | 23.68s | 31.04s |
| First case (cold) | 30.85s | 33.11s |

**Text disagreements**  joke (safe → UNCERTAIN), bank_education (safe → HIGH), angry_legitimate (safe → UNCERTAIN), lottery (fraud → UNCERTAIN), ambiguous (ambiguous → LOW), unfinished_hi (ambiguous → LOW).

**Audio disagreements**  synthetic_hindi_otp (fraud → UNCERTAIN).

The command output for the final real-weight suite reported **17 passing tests**.
The per-case JSON files are in `sample_data`.
