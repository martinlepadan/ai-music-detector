# AI music detector

![CI](https://github.com/martinlepadan/ai-music-detector/actions/workflows/ci.yml/badge.svg)

I wanted to understand how Deezer's AI-music detectors work, so I tried to rebuild them from scratch: the 2024 CNN, the
2025 linear model on the "fakeprint", and the 2026 detector that is supposed to survive speed changes. After that I
want to see how far they hold up.

<p align="center"><img src="figures/speed_sweep.gif" alt="Suno v5 fakeprint under a speed sweep, on a linear and a log axis" width="720"></p>

The peaks Suno v5 leaves every 200 Hz (heights from the mean fakeprint of the test tracks) while
the speed goes from 0.7x to 1.4x. We can see that the gap between the two thick lines widen on a linear axis while it stays constant on a log axis.
So a model with one weight per frequency loses the peaks but on a log axis all the peaks slide together and the
gap stays the same, so sliding them back is enough.

> [!NOTE]
> The next part is still in progress: other manipulations than speed, tracks where only the voice is AI, and an
> attacker who knows how the detector works coming soon I hope.

![Mechanism of the fakeprint and of the speed-invariant detector](figures/fakeprint_mechanism.png)

The figure shows how the fakeprint detectors work. The decoder of a music generator leaves small peaks at regular
intervals in the spectrum, every 200 Hz for Suno v5, and human music doesn't have them (top figure). Speed the song up by 1.2x and the peaks now land
every 240 Hz, so a model with one weight per frequency looks in the wrong place (middle). On a log-frequency axis the
stretch turns into a shift of 505 bins, and after sliding the curve back the correlation goes from 0.08 to 0.96
(bottom).

## What I found

- The 2026 detector reproduces well. My retrained version and the authors' weights end up within 0.01 AUC of each
  other, and of the paper (Suno v5, trained and tested with speed changes: .997 mine, .996 theirs, .997 in the paper).
- The 2025 linear model doesn't handle speed changes, even more than in the paper: AUC .45 to .59 for me,
  .75 to .89 reported. The 2026 detector stays between .86 and .995.
- Pitch shift is still a problem for the 2026 detector. The AUC is fine (.86 to .95), but at a threshold of 0.5 the F1
  drops to .50 to .81.
- My first CNN was mostly detecting MP3 encoding. Once I MP3-encoded the human tracks, it called 75 to 92 % of them AI.
- On Suno, the old CNN handles pitch shift better than both fakeprint detectors (F1 .88
  and .97). On Udio it doesn't (.66).

## Three generations of detectors

| Year | Detector | Reference |
|---|---|---|
| 2024 | CNN on amplitude spectrograms | Afchar et al., *AI-Generated Music Detection and its Challenges*, ICASSP 2025 ([arXiv:2405.04181](https://arxiv.org/abs/2405.04181)) |
| 2025 | Linear model on the "fakeprint" (spectral peaks left by transposed convolutions) | Afchar et al., *A Fourier Explanation of AI-music Artifacts*, ISMIR 2025 ([arXiv:2506.19108](https://arxiv.org/abs/2506.19108)) |
| 2026 | Speed-invariant detector: log-frequency axis, cross-correlation, max | Dugelay et al., *Improved Robustness in AI-Generated Music Detection*, ISMIR 2026 ([arXiv:2607.27454](https://arxiv.org/abs/2607.27454)), code [thomas0barand/robust-deepfake-detector](https://github.com/thomas0barand/robust-deepfake-detector) |

```mermaid
flowchart LR
    audio[audio] --> spec["spectrum in dB,<br>averaged over the track"]
    spec --> hull["minus the lower hull"] --> fp[fakeprint]
    fp --> lin["2025: one weight<br>per frequency"] --> p["P(AI)"]
    fp --> log["2026: log-frequency axis"] --> xcorr["cross-correlation<br>with the weights"] --> max[max] --> p
    audio --> mel[spectrogram] --> cnn["2024: CNN"] --> p
```

The 2024 CNN looks at a spectrogram and learns whatever separates the two classes, including things it shouldn't,
like the codec ([more below](#the-cnn-that-detected-mp3)).

The 2025 model is much simpler. Average the spectrum over the track, remove the slope of the music, keep what
sticks out. That's the fakeprint, and a logistic regression on it is enough. You can read the weights and see the
peaks. But each weight belongs to one frequency, so if the peaks move, it's lost.

The 2026 detector puts the fakeprint on a log-frequency axis, slides the weights along it and keeps the best match.
A speed change is just a shift there, so it doesn't matter by construction. Pitch shift moves the peaks without
changing the tempo, so it isn't covered.

## How I worked

### Data

- Human music: FMA small, 8,000 excerpts of 30 s in 8 genres, split by artist.
- AI music: SONICS for Suno v3.5 and Udio (16 kHz MP3), split by prompt, and a Hugging Face dataset for Suno v5,
  split by prompt tags because Suno renders each prompt twice.
- 80 / 10 / 10 splits, made once and never touched again.
- The fakeprint detectors train on the authors' fakeprints so I can compare with their tables. The CNN trains on my
  audio, with AI and human clips through the same MP3 encoder (see [the MP3 problem](#the-cnn-that-detected-mp3)).

### How it's evaluated

- No test track, artist or prompt is seen in training.
- Speed change and pitch shift: one factor per track, drawn in [0.7, 1.4] with a fixed seed, the same for every
  detector.
- F1 and precision at 0.5 on P(AI), with bootstrap 95 % intervals over tracks.
- When I say a model learned something, I try to check it: change that thing in the input and see if the score
  follows. That's what `scripts/controls/` is for.

### Working with Claude

I also used this project to try a different way of learning. Claude was my mentor: it wrote me lessons, starting
from "what is sound?" up to how an encoder-decoder works, gave me hints when I was stuck and reviewed my code. It
also did the plumbing work: CI, dowloading/caching data or tests. The core is mine: the
fakeprints, the detectors and the training. So most of my time went into understanding and coding the models.

## Results

### Reproducing the paper

The 2026 detector matches the paper. The linear model doesn't. Trained on clean audio and
tested on sped-up tracks, mine is at chance (.45 to .59) where the paper still has .75 to .89, although the F1 is near
zero for both of us. Trained with speed changes, it's still below the paper, especially on Udio (.677 / .506 against
.918 / .842). It doesn't even fit its own training data well (AUC .78 to .91), so it's underfitting, and I don't
know why yet.

Under pitch shift my F1 can be higher or lower than the paper's (Suno v5: .618 against .279). I don't think it
means much, the F1 at 0.5 is very unstable there (see the next section).

The main rows, AUC / F1 on the authors' test fakeprints. "Attack" means a speed change in [0.7, 1.4].

| Model | Train -> test | | Suno v3.5 | Suno v5 | Udio v120 |
|---|---|---|---|---|---|
| Robust 2026 | clean -> clean | paper | .999 / .995 | 1.000 / .998 | .996 / .990 |
| | | mine | 1.000 / .995 | 1.000 / .995 | .997 / .977 |
| | attack -> attack | paper | .999 / .983 | .997 / .986 | .964 / .855 |
| | | mine | .998 / .984 | .997 / .984 | .969 / .905 |
| | attack -> pitch shift | paper | .920 / .439 | .963 / .279 | .811 / .707 |
| | | mine | .855 / .502 | .952 / .618 | .891 / .805 |
| Linear 2025 | clean → attack | paper | .893 / .004 | .745 / .008 | .864 / .021 |
| | | mine | .591 / .004 | .548 / .004 | .448 / .025 |
| | attack -> attack | paper | .910 / .782 | .817 / .675 | .918 / .842 |
| | | mine | .866 / .696 | .715 / .643 | .677 / .506 |

<details>
<summary>Full table, with the authors' weights run through my code</summary>

AUC / F1 on the authors' test fakeprints. "Paper" is Tables 2 and 3 of Dugelay et al., "mine" is my retrained
version, "authors' weights" is their checkpoint run through my code. "Attack" means a speed change in [0.7, 1.4].

| Train | Test | Model | Suno v3.5 | Suno v5 | Udio v120 |
|---|---|---|---|---|---|
| Clean | Clean | Linear 2025, paper | **1.000** / **.998** | **1.000** / **.998** | **1.000** / **.997** |
|  |  | Linear 2025, mine | **1.000** / .997 | **1.000** / **.998** | **1.000** / .993 |
|  |  | Robust 2026, paper | .999 / .995 | **1.000** / **.998** | .996 / .990 |
|  |  | Robust 2026, mine | **1.000** / .995 | **1.000** / .995 | .997 / .977 |
|  |  | Robust 2026, authors' weights | .999 / .989 | .999 / .989 | .998 / .980 |
| Clean | Attack | Linear 2025, paper | .893 / .004 | .745 / .008 | .864 / .021 |
|  |  | Linear 2025, mine | .591 / .004 | .548 / .004 | .448 / .025 |
|  |  | Robust 2026, paper | .977 / .754 | .986 / .732 | **.932** / .574 |
|  |  | Robust 2026, mine | **.986** / **.922** | **.995** / **.935** | .858 / .742 |
|  |  | Robust 2026, authors' weights | .969 / .894 | .976 / .894 | .862 / **.747** |
| Attack | Attack | Linear 2025, paper | .910 / .782 | .817 / .675 | .918 / .842 |
|  |  | Linear 2025, mine | .866 / .696 | .715 / .643 | .677 / .506 |
|  |  | Robust 2026, paper | **.999** / .983 | **.997** / **.986** | .964 / .855 |
|  |  | Robust 2026, mine | .998 / .984 | **.997** / .984 | .969 / .905 |
|  |  | Robust 2026, authors' weights | .997 / **.985** | .996 / .980 | **.972** / **.915** |
| Attack | Pitch shift | Linear 2025, paper | .794 / **.732** | .771 / .720 | .768 / .720 |
|  |  | Linear 2025, mine | .855 / .681 | .657 / .478 | .684 / .550 |
|  |  | Robust 2026, paper | **.920** / .439 | **.963** / .279 | .811 / .707 |
|  |  | Robust 2026, mine | .855 / .502 | .952 / .618 | .891 / **.805** |
|  |  | Robust 2026, authors' weights | .838 / .574 | .940 / **.810** | **.894** / .803 |

Intervals are in `results/evaluate_fakeprints.txt`.

</details>

<p align="center"><img src="figures/f1_by_factor_suno_v5.png" alt="F1 by speed factor on Suno v5" width="560"></p>

The robust detector holds from about 0.65x to 1.5x, a bit beyond what it saw in training (grey band), and then
collapses past 1.8x. I haven't looked into why. The linear model stays between .53 and .86.

### Pitch shift

![Scores of the robust detector, clean and pitch shifted](figures/scores_pitch.png)

Pitch shift pulls the AI scores down, often under 0.5, but mostly not as
low as the humans. AI tracks are still ranked above human ones, which is
why the AUC doesn't move much, but a lot of them end up under the threshold and the F1 goes down. Recalibrating the threshold on pitch-shifted tracks would probably get some of it back. I want to check next if
someone can push the scores all the way down.

### On my own audio

On audio the models never saw, turned into fakeprints by my code, I get the same picture as on the authors'
fakeprints, and my weights and theirs agree within the intervals. The CNN holds pitch shift on Suno (F1 .88 and .97)
but not on Udio (.66). The linear model trained with speed changes is below chance on clean Udio (AUC .46), here as
on the authors' fakeprints, so the problem comes from that model.

The test set is the AI test tracks of each source and as many FMA test tracks. Speed and pitch use the same factor
per track, drawn in [0.7, 1.4]. Suno v5 only has 30 AI test tracks, hence the wide intervals.

![AUC on my own test audio](figures/audio_results_auc.png)

<details>
<summary>F1, and the table of AUC / F1</summary>

![F1 on my own test audio](figures/audio_results_f1.png)

| Detector | Suno v3.5 clean | speed | pitch | Udio clean | speed | pitch | Suno v5 clean | speed | pitch |
|---|---|---|---|---|---|---|---|---|---|
| Linear 2025, trained clean | **1.000** / **1.000** | .712 / .000 | .644 / .000 | .999 / .984 | .551 / .000 | .513 / .000 | **1.000** / **1.000** | .661 / .000 | .640 / .000 |
| Linear 2025, trained with speed | .877 / .745 | .841 / .682 | .686 / .642 | .464 / .054 | .623 / .422 | .595 / .517 | .907 / .875 | .816 / .774 | .724 / .500 |
| Robust 2026, trained clean | **1.000** / .995 | .994 / .912 | .781 / .309 | .996 / .984 | .899 / .744 | .799 / .552 | **1.000** / **1.000** | **1.000** / .929 | .950 / .500 |
| Robust 2026, trained with speed | .999 / .990 | **.999** / **.986** | .900 / .514 | .989 / .958 | .987 / .952 | .948 / .871 | **1.000** / **1.000** | **1.000** / **.983** | .957 / .537 |
| Robust 2026, authors' weights, clean | **1.000** / **1.000** | .977 / .894 | .741 / .323 | .996 / .989 | .898 / .748 | .792 / .574 | **1.000** / **1.000** | .974 / .846 | .861 / .500 |
| Robust 2026, authors' weights, attack | **1.000** / .990 | **.999** / **.986** | .893 / .566 | .990 / .964 | .989 / **.958** | **.952** / **.877** | **1.000** / **1.000** | **1.000** / **.983** | .933 / .750 |
| CNN 2024 | **1.000** / **1.000** | .998 / .975 | **.994** / **.883** | **1.000** / **.995** | **.998** / .952 | .941 / .662 | .991 / .951 | .981 / .951 | **.982** / **.966** |

Intervals are in `results/evaluate_audio.txt`.

</details>

### The CNN that detected MP3

My first CNN had perfect scores, which looked too good. The AI tracks from SONICS are MP3 files,
and my FMA tracks went in as they were, so I tried MP3-encoding the human tracks: 75 to 92 % of them became "AI", so it
had learned the codec. I fixed it by passing both classes through the same MP3 encoder before training. The new
CNN still calls 15.6 % of raw FMA tracks Udio, so the encoding still has some effect.

Share of human FMA test tracks flagged as AI (P > 0.5) by the CNN, depending on how the human audio was encoded.
The AI side is always the SONICS MP3.

| Human audio | Suno v3.5, first CNN | Suno v3.5, same encoder | Udio, first CNN | Udio, same encoder |
|---|---|---|---|---|
| FMA files as they are | 1.9 % | 6.7 % | 0.0 % | 15.6 % |
| MP3 32 kbit/s | 75.0 % | | 91.7 % | |
| MP3 40 kbit/s | 73.1 % | 4.8 % | 75.0 % | 2.1 % |
| MP3 32 then 32 kbit/s | | 0.0 % | | 1.0 % |
| MP3 40 then 40 kbit/s | | 3.8 % | | 1.0 % |

"First CNN" was trained on FMA files as they are against SONICS MP3, "same encoder" on clips where both classes went
through my MP3 encoder (`scripts/cache_clips.py`). The second one is the CNN everywhere else in this README. I didn't
keep the first one, its numbers come from a run of `scripts/controls/control_shortcuts.py` on 2026-11-24. The robust
fakeprint detectors (mine and the authors') flag 0 to 6 % of humans under all these encodings
(`results/control_authors_codec.txt`).

## Run it yourself

Requirements: [uv](https://docs.astral.sh/uv/), the `rubberband` command line tool (pitch shift), an NVIDIA GPU
to train the CNN (8 GB is enough). Everything else runs on CPU.

```bash
uv sync
uv run pytest
```

Data (about 25 GB, written to `data/`, never versioned):

```bash
uv run python -m ai_music_detector.data.authors   # authors' fakeprints and checkpoints
uv run python -m ai_music_detector.data.fma       # FMA small, human music
uv run python -m ai_music_detector.data.sonics    # SONICS: Suno v3.5 and Udio
uv run python -m ai_music_detector.data.suno_hf   # Suno v5 and v5.5
```

Train and evaluate, for `source` in `suno_v3_5`, `udio_v120`, `suno_v5`. Each evaluation prints the lines saved
in `results/`.

```bash
uv run python scripts/train_linear.py source [noattack|attack]
uv run python scripts/train_robust.py source [noattack|attack]
uv run python scripts/evaluate_fakeprints.py

uv run python scripts/cache_clips.py
uv run python scripts/train_cnn.py source
uv run python scripts/evaluate_audio.py
```

Figures, written to `figures/`:

```bash
uv run python scripts/figure_mechanism.py
uv run python scripts/figure_speed_animation.py
uv run python scripts/figure_speed.py
uv run python scripts/figure_scores_pitch.py
uv run python scripts/figure_audio_results.py [AUC|F1]
```

Controls, in `scripts/controls/`:

| Script | Question |
|---|---|
| `compare_fakeprints.py` | Are my fakeprints, computed from audio, close to the ones published by the authors? |
| `control_speed.py` | Does the robust detector recover the speed factor it was given? |
| `control_shortcuts.py` | Does the CNN react to level or MP3 encoding instead of the generator? |
| `control_authors_codec.py` | Do the fingerprint detectors react to MP3 encoding? |

## Data and licences

| Data | Licence | Use here |
|---|---|---|
| Authors' fakeprints and checkpoints | CC BY-NC 4.0 | reproduction, baseline |
| [FMA](https://github.com/mdeff/fma) small | Creative Commons, per track | human music |
| [SONICS](https://huggingface.co/datasets/awsaf49/sonics) | CC BY-NC 4.0 | Suno v3.5, Udio |
| [Kukedlc/suno-ai-music-dataset](https://huggingface.co/datasets/Kukedlc/suno-ai-music-dataset) | CC BY 4.0 | Suno v5, v5.5 |
