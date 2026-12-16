# Finding key structures in human tissue images with AI

[한국어](README.md)

I entered an international competition on my own. The task was to show an AI microscope images of organs and have it color in the structures that matter. The entry won a **Scientific Prize** ($10,000) and a **silver medal** (35th of 1,174 teams).

## At a glance

| Question | Answer |
|---|---|
| Which competition? | [HuBMAP + HPA - Hacking the Human Body](https://www.kaggle.com/competitions/hubmap-organ-segmentation), held on the data science site Kaggle from June to September 2022 |
| What did I build? | An AI model that takes an organ image and marks where the key structures are |
| What was hard? | The images used to train the AI and the images used to score it were made in different ways |
| How did I solve it? | I altered the training images to look like the test images and trained on both versions |
| What was the result? | 0.806, where 1 means a perfect match with the experts' answer. First place scored 0.835 |
| Where can I check? | Seungcheul Kim on the [organizers' winners page](https://humanatlas.io/kaggle-two) |

## 1. The problem

Organs contain small structures that repeat many times and do the same job. A kidney, for example, has a great many glomeruli, tiny filters that clean the blood. These structures are called **functional tissue units** (FTUs).

Researchers are recording their size and position to build a map of the human body. Marking them by hand takes a long time, so the competition asked for an AI that could do it. The organs were kidney, large intestine, lung, prostate and spleen.

## 2. What made it hard

All 351 training images came from one organization, HPA. The images that decided the final ranking all came from another, HuBMAP. The two differ in stain color, magnification and the thickness of the tissue slice.

It was like studying from one textbook and being tested on another. A model could do well in practice and still lose many points on the real test. One participant went from about 0.7 to 0.43.

## 3. How I solved it

| Step | What I did | Why |
|---|---|---|
| 1 | Copied the 351 training images and changed their color, size and apparent thickness to resemble the test images, then trained on all 702 | So the model could handle images made in an unfamiliar way |
| 2 | Compared models that take in a wide view of the image (transformers) with models that look at small areas at a time (CNNs) and chose transformers. Basic versions averaged about 0.65 and 0.55 | I judged that seeing the wider surroundings helps find the structures |
| 3 | Trained separate copies of the same kind of model for each organ, each with its own cut-off for answering "yes" | The structures look different and are not equally easy to find |
| 4 | Matched the color of HuBMAP images to one reference image before scoring | To reduce mistakes caused by color differences |
| 5 | Averaged the answers of several models | To reduce the effect of any one model's mistakes |

According to the report, step 1 greatly narrowed the gap between practice and test scores.

The score measures how much the area colored by the AI overlaps the experts' answer. A perfect match is 1 and no overlap is 0.

## 4. Why it won the Scientific Prize

The Scientific Prize is separate from the ranking. Ten judges graded reports from six teams and chose two whose work helped explain the data and methods.

The [paper](https://www.nature.com/articles/s41467-023-40291-0) on the competition (*Nature Communications*, 2023) describes one of the winning reports in two ways: it compared two kinds of AI model, and it showed why matching the image colors matters. The paper gives no name, but the description matches this report.

The report also asked:

- **Can we trust this score alone?** I argued that this way of scoring can push a model to answer "yes" when it is unsure, and suggested looking at other measures too.
- **Does the area covered by the structures differ by sex or age?** In the report's calculation it was larger in women for kidney, large intestine and spleen, with no pattern by age. The sample was small and the calculation did not correct for how many images each organ had, so this is not a general fact.

## 5. Questions asked and answered

I took problems to the competition forum and also answered other participants' questions.

| Topic | Summary |
|---|---|
| [Why did larger images lower my score?](https://www.kaggle.com/competitions/hubmap-organ-segmentation/discussion/351954) (asked) | The score dropped, most of all on HuBMAP images. In [another thread](https://www.kaggle.com/competitions/hubmap-organ-segmentation/discussion/332941) I noted a small gain on HPA images |
| [Why does merging three saved versions of one model break the result?](https://www.kaggle.com/competitions/hubmap-organ-segmentation/discussion/332941) (asked) | Merging two scored 0.78 and merging three scored 0.077. It worked later, and the final entry used this method |
| [Why 0.7 in practice but 0.43 on the test?](https://www.kaggle.com/competitions/hubmap-organ-segmentation/discussion/353260) (answered) | I explained that the images come from different sources and suggested closing that gap first |
| [Comparing scores by organ](https://www.kaggle.com/competitions/hubmap-organ-segmentation/discussion/354598) (proposed) | I posted my own scores first. Lung seemed to account for most of the difference among the top 100 |

## 6. What I would change

- Identify the organ first, then look for the structures
- Make proper use of several graphics cards to train faster
- Record experiments with a dedicated tool from the start

## What is in this folder

| Location | Contents |
|---|---|
| `notebooks/01_presentation.ipynb` | The report that won the Scientific Prize |
| `notebooks/02_inference.ipynb` | The code submitted to the competition |

Tissue images and outputs are removed from `notebooks/`. The originals with figures are on Kaggle: [report](https://www.kaggle.com/code/cheulkay/hubmap-hpa-presentation) and [code](https://www.kaggle.com/code/cheulkay/hubmap-inference). The competition data and trained models are not included, so the code does not run from this folder alone.

<details>
<summary><b>Technical details</b></summary>

- **Model:** CoaT encoder with one added serial block and one added parallel block, 3x3 convolution decoder, auxiliary decoder
- **Training (per the report):** 1024 x 1024 input, binary cross-entropy with auxiliary losses, AdamW, warm-up then decay
- **Augmentation:** crop, flip, rotation, hue/saturation/value, brightness
- **Inference:** SWA within each fold, fold ensemble, flip TTA, stain normalization (Vahadane, HuBMAP images only), luminosity standardization

| Organ | Inference input size | Threshold (HuBMAP) | Contribution to final score |
|---|---|---|---|
| Kidney | 1024 | 0.45 | 0.16734 |
| Large intestine | 1536 | 0.30 | 0.08930 |
| Lung | 1024 | 0.10 | 0.18821 |
| Prostate | 1024 | 0.25 | 0.17763 |
| Spleen | 768 | 0.35 | 0.18324 |
| **Total** | | | **0.80583** |

The score is mean Dice on the private test set. Each contribution is that organ's share of the total, not its own Dice score. Values are copied from the report, and the rows add up to about 0.0001 less than the total. The team count of 1,174 is from my Kaggle profile; the paper says 1,175.

</details>

## Credits

- The CoaT model: [Co-Scale Conv-Attentional Image Transformers](https://arxiv.org/abs/2104.06399)
- Kaggle participant [hengck23](https://www.kaggle.com/competitions/hubmap-organ-segmentation/discussion/332941), who shared experiments and advice in the forum

The report notebook is released on Kaggle under Apache 2.0.
