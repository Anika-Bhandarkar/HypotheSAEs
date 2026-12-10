# RSNA pneumonia: embedding model results

Generated from `rsna_embedding_probe.csv` (`scripts/probe_rsna_embeddings.py`) and `rsna_zeroshot_annotation.csv` (`scripts/zeroshot_rsna_annotation.py`).

- SigLIP = `google/siglip-so400m-patch14-384`; MedSigLIP = `google/medsiglip-448`.
- All AUROCs are on the RSNA val split, with 95% CIs in brackets.

## Linear probe

Logistic regression on image embeddings. Motivating question: do MedSigLIP embeddings more cleanly separate pneumonia-positive scans from pneumonia-negative scans? 
*Train patients: stratified sample of 2,000 from the full train split (Not Normal dropped for pneumonia vs Normal). Val: the full val split.*

| Task | n train | n val | Val pneumonia rate | View position only (AP=1) | SigLIP | MedSigLIP | Difference (MedSigLIP - SigLIP) |
|---|---|---|---|---|---|---|---|
| Pneumonia vs Normal | 1114 | 1114 | 40.5% | 0.799 [0.775, 0.823] | 0.971 [0.960, 0.980] | 0.974 [0.963, 0.984] | +0.003 [-0.006, +0.012] |
| Pneumonia vs all others | 2000 | 2000 | 22.6% | 0.712 [0.689, 0.734] | 0.865 [0.847, 0.883] | 0.881 [0.864, 0.897] | +0.016 [+0.006, +0.026] |

## Zero-shot text-image similarity

Motivating question: does MedSigLIP do a better job of validating hypotheses containing heavy medical jargon? 
Each image is scored by cosine similarity between its embedding and a text phrase's embedding (no training). Location pairs score `image_embedding · right phrase embedding − image_embedding · left phrase)`.

### Mean AUROC per test

Mean over the phrases in each test. MedSigLIP generally performed better, except for the view test. 

| Test | n val | SigLIP | MedSigLIP | Difference |
|---|---|---|---|---|
| finding | 2000 | 0.581 [0.562, 0.600] | 0.687 [0.665, 0.709] | +0.106 [+0.079, +0.130] |
| finding_vs_normal | 1114 | 0.582 [0.563, 0.603] | 0.805 [0.786, 0.824] | +0.223 [+0.197, +0.247] |
| view | 2000 | 0.819 [0.803, 0.835] | 0.593 [0.573, 0.613] | -0.226 [-0.252, -0.199] |
| location | 210 | 0.463 [0.405, 0.522] | 0.911 [0.876, 0.946] | +0.448 [+0.384, +0.515] |
| bilateral | 451 | 0.643 [0.595, 0.689] | 0.633 [0.583, 0.678] | -0.011 [-0.068, +0.042] |
| negation | 2000 | 0.506 [0.485, 0.525] | 0.826 [0.807, 0.846] | +0.320 [+0.298, +0.347] |
| wording | 2000 | 0.613 [0.592, 0.633] | 0.593 [0.567, 0.620] | -0.020 [-0.051, +0.010] |

### Per phrase breakdown

- **F1**: val F1 at the similarity threshold that maximizes F1 on a 2,000-patient train sample.
- **Own yes-rate**: share of val images where the model's own sigmoid probability is above 0.5 (location pairs: share called "right").
- Goal: for whatever model is used to automatically evaluate hypotheses on the dataset, what threshold is needed? E.g., MedSigLIP never says "yes" on the finding task, so a threshold of 0.5 would not work for separating positives and negatives. 

#### finding

Positive: `label == 1` (pneumonia), all val patients. n val = 2000, positive rate = 22.6%.

| Phrase | SigLIP AUROC | MedSigLIP AUROC | SigLIP F1 | MedSigLIP F1 | SigLIP own yes-rate | MedSigLIP own yes-rate |
|---|---|---|---|---|---|---|
| lung opacity | 0.424 [0.393, 0.453] | 0.579 [0.549, 0.610] | 0.369 | 0.371 | 78.8% | 0.0% |
| pneumonia | 0.593 [0.563, 0.623] | 0.651 [0.623, 0.677] | 0.381 | 0.417 | 0.7% | 0.0% |
| airspace consolidation | 0.725 [0.702, 0.751] | 0.830 [0.812, 0.849] | 0.478 | 0.568 | 0.0% | 0.0% |

#### finding_vs_normal

Positive: `label == 1`, val patients with class Not Normal dropped. n val = 1114, positive rate = 40.5%.

| Phrase | SigLIP AUROC | MedSigLIP AUROC | SigLIP F1 | MedSigLIP F1 | SigLIP own yes-rate | MedSigLIP own yes-rate |
|---|---|---|---|---|---|---|
| lung opacity | 0.346 [0.315, 0.382] | 0.669 [0.638, 0.702] | 0.578 | 0.589 | 82.9% | 0.0% |
| pneumonia | 0.584 [0.550, 0.616] | 0.779 [0.752, 0.806] | 0.581 | 0.667 | 0.4% | 0.0% |
| airspace consolidation | 0.817 [0.792, 0.843] | 0.968 [0.957, 0.976] | 0.707 | 0.891 | 0.0% | 0.0% |

#### view

Positive: `view_position == AP`, all val patients. n val = 2000, positive rate = 45.5%.

| Phrase | SigLIP AUROC | MedSigLIP AUROC | SigLIP F1 | MedSigLIP F1 | SigLIP own yes-rate | MedSigLIP own yes-rate |
|---|---|---|---|---|---|---|
| portable AP chest radiograph | 0.724 [0.699, 0.748] | 0.794 [0.774, 0.812] | 0.653 | 0.717 | 98.8% | 0.0% |
| anteroposterior chest x-ray taken at the bedside | 0.915 [0.902, 0.927] | 0.393 [0.367, 0.418] | 0.829 | 0.625 | 95.1% | 0.0% |

#### location

Positive: opacity in the patient's right lung, among pneumonia patients with opacity on one side only. n val = 210, positive rate = 59.5%.

| Phrase | SigLIP AUROC | MedSigLIP AUROC | SigLIP F1 | MedSigLIP F1 | SigLIP own yes-rate | MedSigLIP own yes-rate |
|---|---|---|---|---|---|---|
| opacity in the right lung vs opacity in the left lung | 0.547 [0.459, 0.627] | 0.912 [0.876, 0.946] | 0.723 | 0.863 | 0.0% | 65.7% |
| right lower lobe consolidation vs left lower lobe consolidation | 0.395 [0.322, 0.475] | 0.913 [0.877, 0.947] | 0.741 | 0.862 | 89.5% | 65.2% |
| right-sided pneumonia vs left-sided pneumonia | 0.447 [0.372, 0.530] | 0.909 [0.872, 0.946] | 0.735 | 0.860 | 67.1% | 64.3% |

#### bilateral

Positive: opacity boxes on both sides, among pneumonia patients. n val = 451, positive rate = 53.4%.

| Phrase | SigLIP AUROC | MedSigLIP AUROC | SigLIP F1 | MedSigLIP F1 | SigLIP own yes-rate | MedSigLIP own yes-rate |
|---|---|---|---|---|---|---|
| bilateral opacities | 0.685 [0.635, 0.731] | 0.731 [0.679, 0.778] | 0.707 | 0.722 | 77.2% | 0.0% |
| opacities in both lungs | 0.611 [0.562, 0.661] | 0.623 [0.569, 0.672] | 0.696 | 0.700 | 61.9% | 0.0% |
| bilateral pneumonia | 0.634 [0.576, 0.684] | 0.544 [0.489, 0.595] | 0.697 | 0.697 | 92.5% | 0.0% |

#### negation

Positive: `label == 0` (no pneumonia), all val patients. n val = 2000, positive rate = 77.4%.

| Phrase | SigLIP AUROC | MedSigLIP AUROC | SigLIP F1 | MedSigLIP F1 | SigLIP own yes-rate | MedSigLIP own yes-rate |
|---|---|---|---|---|---|---|
| no lung opacity | 0.519 [0.488, 0.549] | 0.811 [0.791, 0.833] | 0.872 | 0.872 | 92.7% | 0.0% |
| clear lungs | 0.738 [0.713, 0.764] | 0.824 [0.805, 0.844] | 0.872 | 0.879 | 0.0% | 0.0% |
| no evidence of pneumonia | 0.260 [0.231, 0.285] | 0.842 [0.824, 0.862] | 0.873 | 0.888 | 83.0% | 0.0% |

#### wording

Positive: `label == 1` (pneumonia), all val patients. n val = 2000, positive rate = 22.6%.

| Phrase | SigLIP AUROC | MedSigLIP AUROC | SigLIP F1 | MedSigLIP F1 | SigLIP own yes-rate | MedSigLIP own yes-rate |
|---|---|---|---|---|---|---|
| patchy airspace consolidation | 0.756 [0.731, 0.780] | 0.670 [0.640, 0.696] | 0.496 | 0.430 | 60.6% | 0.0% |
| focal consolidation | 0.459 [0.430, 0.490] | 0.636 [0.610, 0.664] | 0.367 | 0.404 | 0.3% | 0.0% |
| cloudy white patches in the lungs | 0.602 [0.572, 0.632] | 0.528 [0.499, 0.558] | 0.377 | 0.368 | 6.5% | 0.0% |
| hazy areas in the lungs | 0.635 [0.606, 0.664] | 0.539 [0.508, 0.569] | 0.397 | 0.368 | 32.7% | 0.0% |
