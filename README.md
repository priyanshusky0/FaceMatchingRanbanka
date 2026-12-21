# Find the same person across videos

Give it several CCTV videos. It finds the people who appear in more than one of them and shows where, with a match score and, on the web page, the clearest view of each person.

**Try it: https://facematchingranbanka-web.vercel.app** (works best in Chrome on a computer; choose two or more MP4 videos)

There are two versions in this repository:

- **Web page** in [`web/`](web/): deploys to Vercel. Visitors choose videos and the matching runs in their own browser, so no video is uploaded. Compares faces only.
- **Full version** in [`crossmatch/`](crossmatch/): runs on your computer. Also follows each person, compares clothing, rejects masks and backs of heads, and reads many DVR formats.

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

### ChokePoint: 25 people whose true identity is known

Public [ChokePoint](https://arma.sourceforge.net/chokepoint/) footage shows 25 people walking through a doorway, filmed by three cameras. The web page's matching code was run on two separate walks (P1E_S1 and P1E_S3). Each cell is the number of people matched correctly, out of 25:

| | Walk 2, camera 1 | Walk 2, camera 2 | Walk 2, camera 3 |
|---|---|---|---|
| **Walk 1, camera 1** | 21 | 25 | 23 |
| **Walk 1, camera 2** | 21 | 25 | 23 |
| **Walk 1, camera 3** | 1 | 2 | 3 |

- **Wrong matches: 0** in all nine comparisons.
- **When a clear face was found in both videos, 144 of 146 were matched.** Counting everyone, it was 144 of 225.
- **Main weakness: side views.** In walk 1, camera 3 sees people mostly side-on. A clear face was found for only 3 of 25 people, so the rest could not be matched.
- **Videos with nobody in common:** 900 random trials, each with 12 people in one video and the other 13 in the second, gave 0 matches. These trials reuse the same 25 people.
- **Closest wrong pair:** two different people scored 75. A match needs 85.

The full version was tested on one pair (walk 1 camera 1, walk 2 camera 3): 23 of 25 matched, 0 wrong.

This is a small test in good indoor light, with one person at a time. Some of these recordings were also used to set the rule that joins one person's appearances, so it is not fully independent. Expect lower results on real ATM cameras.

### A person inserted into a different video

A scene of one person is placed inside a completely different video, then searched for using other footage of the same person. In the bank counter test both parts come from the same recording at different times, which is easier than two separate recordings.

| Test | Full version | Web page |
|---|---|---|
| Public ATM footage, steep overhead camera | Found in the inserted part, score 95.7 | Not found: no usable face |
| The same video without the insert | No match, as expected | No match |
| Man at a bank counter, inserted into ATM CCTV | Not found: people standing right behind him, so his face was not trusted | Found in the inserted part, score 99.5 |
| A different man, clearly visible at a different ATM | Not tested | No match, as expected |

ATM and ChokePoint footage is not included here because of its licence terms.

## Limits

- It needs a reasonably clear face in both videos. People who are masked, side-on, turned away, blurred or very small are missed.
- When two people cross, a track can pick up the wrong person's face.
- One person can still be listed as two when their views differ a lot, for example facing the camera and looking down.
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
