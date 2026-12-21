# How it works

Input: two or more videos. Output: groups of people who appear in more than one of them, with the video, the time and a score.

## Model used at every stage (full version)

| # | Stage | Model or method | What it produces | Code |
|---|---|---|---|---|
| 1 | Read the video | FFmpeg (no model) | A constant-frame-rate H.264 copy. Also handles many DVR formats. | `crossmatch/ingest.py` |
| 2 | Find people | **RF-DETR Nano**, 5 frames per second, confidence 0.45 or more | A box around each person | `detect.py` |
| 3 | Follow each person | **ByteTrack** (algorithm) | One track per person | `analyse.py` |
| 4 | Repair tracks | **OSNet-AIN** vectors with fixed rules | Cuts a track where it jumps to another person, joins pieces of one person | `split.py`, `stitch.py` |
| 5 | Ignore posters | Pixel change over time (no model) | Drops "people" who never move | `static_bg.py` |
| 6 | Find faces | **YuNet** | Face box and 5 points (eyes, nose, mouth corners) | `faces.py` |
| 7 | Straighten the face | OpenCV alignment (uses the SFace file, not its recognition) | A 112 x 112 face image | `faces.py` |
| 8 | Judge the face | Geometry and sharpness, and **OpenCLIP ViT-B/32** for mask, helmet, cap, sunglasses, back of head | High, Medium or Low. Low faces are not used. | `quality.py`, `flags.py` |
| 9 | Describe the face | **AdaFace IR-18** | 512 numbers per face | `embed.py` |
| 10 | Describe the clothing and body | **OSNet-AIN x1.0** | 512 numbers per person | `embed.py` |
| 11 | Compare across videos | Fixed rule (no model) | Groups and scores | `match.py` |

## How people are compared

1. **One description per person.** The five best High or Medium faces are averaged, better faces counting more. Up to six body crops are averaged for clothing.
2. **Similarity.** Two descriptions are compared with cosine similarity: 1 means the same direction, 0 means unrelated.
3. **Score from 0 to 100.** `score = 100 / (1 + exp(-(cosine - ref) / scale))`

   | | ref | scale |
   |---|---|---|
   | Face | 0.356 | 0.097 |
   | Body | 0.765 | 0.088 |

   `ref` is the similarity that only about 5% of different-person pairs reached on real ATM footage. It gives a score of 50.
4. **Combined score** = 0.75 x face + 0.25 x body.
5. **Link two people** from different videos only if all of these hold:
   - face score is 85 or more (cosine about 0.52)
   - combined score is 75 or more
   - each is the other's best match between those two videos
6. **Build groups.** Strongest links first. Someone joins a group only if their face score is 80 or more against every member from another video. If A matches B and B matches C, but A does not match C, they are not all grouped.
7. **No usable face?** The pair can be listed under "Similar clothing only". It is never grouped.

All these numbers are in `config.yaml`.

The score measures similarity. It is **not** the probability that two people are the same.

## Joining one person's appearances (web page)

Someone who faces the camera and later looks down can seem like two people, because the averaged faces differ. Two appearances in the same video are joined if they are never on screen together and either:

- their averaged faces score 80 or more, or
- their three best frame pairs have an average similarity of 0.42 or more, and their clothing colour is close (15 or less in Lab a and b).

Among 900 pairs of different people in ChokePoint footage, the single best frame pair never went above 0.40. That is a small test, so look-alikes in similar clothes can still be joined by mistake. Groups across videos follow the rule above, with two additions on the web page:

- The frame and clothing test can also confirm that someone belongs in a group. It cannot create a match between videos by itself.
- An appearance left on its own is added to a group if it scores 85 or more against one member and is never on screen at the same time as that group's person.

The "clearest view" is the frame with the best mix of sharpness, face angle, face size, detection confidence and light.

## Where things are stored

| What | Full version | Web page (`web/`) |
|---|---|---|
| Uploaded videos | `data/runs/<run id>/uploads/`, deleted when processing ends | Not uploaded. Read from the visitor's own disk. |
| Playable copies | `data/runs/<run id>/videos/` | Not stored |
| One picture per person | `data/runs/<run id>/people/` | Browser memory |
| Result (groups, times, scores) | `data/runs/<run id>/run.json` | Browser memory |
| Face and body vectors | Memory only, gone when the run ends | Browser memory, gone when the tab closes |
| Models | `models/` | The 48 MB AdaFace file is kept in the browser cache |

There is no database server and no login, and nothing goes to a cloud service. "Delete these videos and faces" removes the whole run folder. The command line writes the same files into the folder given with `--out`.

## Web page or full version?

Vercel cannot run the full version: its models are about 1.1 GB and its upload limit is far smaller than a video. So the web page does the work in the visitor's browser instead.

| | Web page | Full version |
|---|---|---|
| Runs on | The visitor's browser | Your computer or a server |
| Face finder, face model, match thresholds | Same | Same |
| Joining a group | Also allows the two cases described above | Face score of 80 or more against every member from another video |
| Follows people | By face, plus clothing colour to join one person's appearances in a video | Yes, by body |
| Uses clothing in the match score | No | Yes |
| Rejects masks and backs of heads | Only by face confidence, angle and sharpness | Yes, with OpenCLIP |
| Frames per second | 3 (fewer for videos over 10 minutes) | 5 |
| Steep overhead cameras | Usually finds no clear face | Works when the face is visible for a moment |
| DVR formats | Only what the browser plays | Most formats FFmpeg reads |

