# Find the same person across videos

Give it several CCTV videos. It finds the people who appear in more than one of them and shows where, with a match score.

There are two versions in this repository:

- **Web page** in [`web/`](web/): deploys to Vercel. Visitors choose videos and the matching runs in their own browser, so no video is uploaded. Compares faces only.
- **Full version** in [`crossmatch/`](crossmatch/): runs on your computer. Also follows each person, compares clothing, rejects masks and backs of heads, and reads most DVR formats.

Results are candidates for a person to check. They are not proof of identity.

**[How it works: the model at every stage, how people are compared, and where things are stored](docs/HOW_IT_WORKS.md)**

## Put the web page on Vercel

1. In Vercel choose **Add New > Project** and import this repository.
2. Set **Root Directory** to `web`. Leave the framework as **Other**, with no build command.
3. Deploy. No environment variables are needed.

To try it locally, run `python web/serve.py` and open http://127.0.0.1:8123.

The first run downloads a 48 MB face model from the same site and from jsDelivr and checks its SHA-256. It is AdaFace IR-18 with weights stored at half precision (`scripts/shrink_adaface.py`); on 200 test faces its output matched the original with similarity above 0.9999.

## Run the full version

Needs Python 3.12 and FFmpeg.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py        # about 1.1 GB, each file checked by SHA-256
python -m crossmatch serve               # then open http://127.0.0.1:8100
```

Or from the command line:

```bash
python -m crossmatch match camera1.mp4 camera2.mp4 --out result
```

It has no login, so it only listens on your own computer. Do not expose it to a network as it is.

Tests: `pip install -r requirements-dev.txt && pytest`

## Test results

Public [ChokePoint](https://arma.sourceforge.net/chokepoint/) footage, where the true identity of all 25 people is known. Each row compares two separate recordings.

| Version | Recordings | Matched correctly | Wrong matches |
|---|---|---|---|
| Web page | P1E_S1_C1 and P1E_S3_C3 | 23 of 25 | 0 |
| Web page | P1E_S1_C2 and P1E_S3_C2 | 25 of 25 | 0 |
| Full version | P1E_S1_C1 and P1E_S3_C3 | 23 of 25 | 0 |

People walk towards the camera one after another in this footage, so it is easier than a crowded or overhead view.

Inserted-person test: a scene of one person is placed inside a completely different video, then searched for using other footage of the same person. In the bank counter test both parts come from the same recording at different times, which is easier than two separate recordings.

| Test | Full version | Web page |
|---|---|---|
| Public ATM footage, steep overhead camera | Found in the inserted part, score 95.7 | Not found: no usable face |
| The same video without the insert | No match, as expected | No match |
| Man at a bank counter, inserted into ATM CCTV | Not found: people standing right behind him, so his face was not trusted | Found in the inserted part, score 99.5 |
| A different man, clearly visible at a different ATM | Not tested | No match, as expected |

ATM and ChokePoint footage is not included here because of its licence terms.

## Limits

- It needs a reasonably clear face in both videos. People who are masked, turned away, blurred or very small are missed.
- When two people cross, a track can pick up the wrong person's face.
- Look-alikes can be matched by mistake. Always compare the pictures yourself.
- The tests are small and do not cover night footage or every camera angle.

## Licences

| Model | Used for | Licence |
|---|---|---|
| RF-DETR Nano | Finding people | Apache-2.0 |
| YuNet | Finding faces | MIT |
| SFace | Straightening faces | Apache-2.0 |
| AdaFace IR-18 | Comparing faces | MIT code. The weights were trained on WebFace4M, which is for **non-commercial research only**. |
| OSNet-AIN | Comparing clothing | MIT. Trained on MSMT17, a research dataset. |
| OpenCLIP ViT-B/32 | Judging faces | MIT |

Commercial or operational use needs a face model with suitable terms. Model files are downloaded, not included, except YuNet and the half-size AdaFace in `web/models/`. The same non-commercial research limit applies to that AdaFace file. `crossmatch/osnet_ain.py` is adapted from Torchreid; see [THIRD_PARTY.md](THIRD_PARTY.md).

Face matching handles sensitive personal data. Only use videos you are allowed to process.
