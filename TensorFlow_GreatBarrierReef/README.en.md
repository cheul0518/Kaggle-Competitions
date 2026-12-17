# Finding coral-eating starfish with AI

[한국어](README.md)

I led a team of four in an international competition to find coral-eating starfish in underwater video with AI. It was my first Kaggle competition, and we won a **silver medal**, placing 79th of 2,025 teams.

## At a glance

| Question | Answer |
|---|---|
| Which competition? | [TensorFlow - Help Protect the Great Barrier Reef](https://www.kaggle.com/competitions/tensorflow-great-barrier-reef), held on the data science site Kaggle from November 2021 to February 2022 |
| Who ran it? | Sponsored by Google's TensorFlow team, working with CSIRO, Australia's national science agency |
| What did we build? | An AI model that draws a box around each starfish in an underwater image |
| What was hard? | Finding small starfish in wide underwater scenes without missing any |
| How did we approach it? | Balanced image size against model size on limited GPU memory, then tuned the cut-off |
| Result | 0.683 out of 1, silver medal |
| Where can I check? | Team Reef Finder on the [leaderboard](https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/leaderboard) |

## 1. The problem

Australia's Great Barrier Reef is the largest coral reef in the world. It is under threat, partly because there are too many crown-of-thorns starfish, which eat coral.

Traditionally, a diver towed behind a boat surveys the reef by eye. It is hard to cover a large area often and in detail this way. The goal of the competition was to have AI find the starfish in underwater video instead.

## 2. How it was scored

The AI can make two kinds of mistakes: **missing** a starfish, or **reporting one that is not there**. This competition penalized misses more heavily (the F2 score), because a few false alarms are better for the reef than missed starfish.

## 3. The approach

We took YOLOv5, a publicly available AI model that finds objects in images, and retrained it on the competition data (fine-tuning).

### Key condition: balancing image size against model size

The starfish appear very small in 1280×720 underwater frames, so the most important fine-tuning condition was the size of the images fed to the model (input resolution).

The catch is that GPU memory grows quickly as images get larger. On a Google Colab P100 (16 GB), even YOLOv5s6, the smallest model I tried, used up to about 15.4 GB when trained at size 3840 with four images per batch. On the same hardware, **a larger model** and **a larger image** had to be traded off against each other, and finding that balance was the core of the experiments.

### How the work progressed

I studied the competition forum and public notebooks, including a post by a member of the first-place team, [Yolov5 (higher resolution) is all you need](https://www.kaggle.com/competitions/tensorflow-great-barrier-reef/discussion/300638), which argued that larger images help find small objects. Its comments also discussed running the model on larger images than it was trained on.

Building on this, the team made 72 submissions in total, varying model size (s6, m6, l6, x6), training and inference image size (1280–3840, with inference up to 6400), epochs and batch size, and the cut-off (0.15–0.5). Dates are in Korean time.

| When (2022) | What we did | Result |
|---|---|---|
| Jan 31 – Feb 6 | Fixed errors in the submission code and got the first scores | Interim scores of 0.214–0.601 |
| Feb 7 – 9 | Ran the model on images enlarged up to 6400 | Interim score reached 0.665, but results were uneven |
| Feb 9 – 11 | Settled on 3584 and compared different cut-offs | **Produced the submission that scored 0.683** |
| Feb 11 – 12 | Compared against small models at 1280 | Lower, with interim scores of 0.337–0.451 |
| Feb 12 – 15 | Tried larger models (m6, l6, x6) at 2560 and 3840 | m6 at 3840 reached final scores of 0.671–0.673 |

Besides the submission scores, I built an [evaluation notebook](notebooks/02_evaluation.ipynb) that calculates how the F2 score changes with the cut-off on held-out data split by video sequence (10-fold GroupKFold). However, this held-out data may have included training images, so its scores came out implausibly high (F2 0.97), and the final cut-off was chosen from the submission scores.

### Model size × image size

These scores come from our team's submission history. Each cell is `final score / interim score`, and the columns are the **inference** image sizes read from the submission names. The memory limit above applies to **training**; the training size of each submission was not recorded.

| Model | 1280 | 2240–2560 | 3200 | 3584 | 3840 |
|---|---|---|---|---|---|
| Small (s6) | 0.36–0.47 / 0.34–0.45 | 0.520 / 0.453 (2240) | 0.656 / 0.575 | **0.683 / 0.650**\* | – |
| Medium (m6) | – | 0.590–0.623 / 0.48–0.52 (2560) | – | – | 0.671–0.673 / 0.572–0.579 |
| Large (l6) | 0.472 / 0.373 | 0.611–0.619 / 0.49–0.56 (2560) | – | – | – |
| Extra large (x6) | – | 0.563 / 0.485 (2560) | – | – | – |

\* There were several 3584 submissions (final scores 0.639–0.683); the table shows the best. The model behind 0.683 was probably YOLOv5s6, but the submission notebook no longer exists, so this is unconfirmed.

Two trends stand out.

1. **With the same model, larger images scored higher.** Raising the small model's (s6) image size from 1280 → 2240 → 3200 → 3584 steadily raised the final score from 0.47 → 0.52 → 0.66 → 0.68.
2. **Enlarging the model helped less than enlarging the image.** At 2560, m6, l6 and x6 scored 0.56–0.62, and the largest, x6, scored lowest. There is no s6 result at 2560 for a direct comparison, but the best score came from a submission at 3584 with what was probably s6.

Within these submission records, image size mattered more than model size, and with limited GPU memory **a small model with large images** gave the best result. Other settings such as epochs also changed between submissions, so the result cannot be credited to image size alone.

Larger was not always better. Submissions that ran the model on images enlarged to 6400 were uneven, from 0.241 to 0.656.

**A lower cut-off scored higher.** The AI reports how likely it is that something is a starfish, and marks it only if that number is above a chosen cut-off. With the same model, lowering the cut-off from 0.5 to 0.4 to 0.3 raised the final score from 0.618 to 0.635 to 0.644. This fits a scoring rule that penalizes misses more. The final model, however, scored the same at 0.35 and 0.45.

## 4. The final choice

During the competition, teams see only an interim score based on part of the test images. The final ranking uses the remaining 75% or so, so choosing by the interim score alone can backfire.

We entered four final candidates with different sizes and settings.

| Final candidate | Interim score | Final score |
|---|---|---|
| Image size 3584 | 0.650 | **0.683** |
| Image size 3840, medium model | 0.579 | 0.671 |
| Image size 3200, small model | 0.575 | 0.656 |
| Image size 6400 | 0.665 | 0.656 |

The 6400 candidate had the best interim score, but 3584 had the best final score. We moved from 342nd in the interim ranking to 79th in the final one.

## 5. My role

- I posted on the competition forum to find teammates, and took part as team leader.
- I made 55 of the team's 72 submissions, including all four final candidates.
- Ten of my 55 submissions failed with errors or a timeout, most of them early on.

This was a shared result with three teammates. I could not find a record of exactly who did what.

## 6. Notebooks

This is code I used in Google Colab during the competition. Both notebooks open directly on GitHub.

| Notebook | What it does |
|---|---|
| [01_training.ipynb](notebooks/01_training.ipynb) | Prepares the images and trains the AI model |
| [02_evaluation.ipynb](notebooks/02_evaluation.ipynb) | Counts missed starfish and false alarms, then scores each cut-off (the held-out data may include training images) |

The training notebook works like this:

- It keeps only about three images without starfish from each video sequence, so training focuses on images that contain them.
- It splits 4,973 images into 4,406 for training and 567 for checking.
- It flips and combines images to show the model more variety.

## Notes

- The notebooks are working copies, not the training record of the final model. The saved training run was stopped by hand partway through. I could not find the notebooks used for the submissions.
- Outputs with competition images or account details were removed. Some functions come from other participants' public code, credited at the top of each notebook.
- Model types and image sizes are read from the names we gave our submissions. Some submissions changed several settings at once, so a score difference cannot be credited to one cause alone.

<details>
<summary><b>Technical details for specialists</b></summary>

- **Task:** single-class object detection, with frames served in order through a time-series API
- **Metric:** mean F2 over IoU thresholds from 0.3 to 0.8 in steps of 0.05
- **Models:** YOLOv5 P6 family (s6, m6, l6, x6)

| Submission name | Private | Public |
|---|---|---|
| `f2sub6_3584_035_05` (final score) | 0.683 | 0.650 |
| `m6_3840_adam_NoAug_C035_I05` | 0.671 | 0.579 |
| `s6_3200_k7_c031_i05` | 0.656 | 0.575 |
| `Submission_6400` Version 2 | 0.656 | 0.665 |

The submission behind the final score used an inference size of 3584, a confidence threshold of 0.35 and an NMS IoU threshold of 0.5. The model appears to be YOLOv5s6, but the submission notebook no longer exists, so this is unconfirmed.

In the names, `c` appears to be the confidence threshold, `i` the NMS IoU threshold, and `Aug` test-time augmentation. The cut-off comparison uses the private scores of `best_3584_05_05`, `best_3584_04_05` and `best_3584_03_05`.

</details>

## Resources

- About the competition data: [The CSIRO Crown-of-Thorn Starfish Detection Dataset](https://arxiv.org/abs/2111.14311)
- AI model: [YOLOv5](https://github.com/ultralytics/yolov5)
- Borrowed functions: [bbox](https://github.com/awsaf49/bbox) (Awsaf, [MIT license](notebooks/LICENSE-bbox.txt))
