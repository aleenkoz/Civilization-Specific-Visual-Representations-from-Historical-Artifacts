# Learning Civilization-Specific Visual Representations from Historical Artifacts

Can modern deep networks tell which civilization a historical artifact comes from, using only its image? This project builds a labelled dataset of non-figurative artifacts from The Metropolitan Museum of Art's Open Access collection and compares pretrained architectures on classifying them into six civilizations.

> **Status:** course project. ResNet-50 and ConvNeXt-Tiny are implemented. 

## Contents

- [Task and classes](#task-and-classes)
- [Results so far](#results-so-far)
- [Repository layout](#repository-layout)
- [How to run](#how-to-run)
- [Pipeline](#pipeline)
- [Data source, licence and citation](#data-source-licence-and-citation)
- [Known limitations](#known-limitations)
- [Authors and acknowledgments](#authors-and-acknowledgments)

## Task and classes

Single-label image classification into six classes: **Chinese, Egyptian, Greek, Islamic, Japanese, Roman**.

Persian was part of the original proposal but is not included. Under our labelling rules, no public-domain Persian objects were assigned to it.

Only non-figurative object types are kept (ceramics, tiles, textiles, metalwork, glass, lacquer, calligraphy and manuscripts, architectural elements). This is a scope decision of the authors. It isolates form, material and ornament, and it means the classes are not representative of each civilization's art as a whole.

## Results so far

Test set: 1,140 images, single run (seed 42). Weighted cross-entropy with label smoothing, best epoch chosen on the validation set, test set used once.

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| ResNet-50 | 0.768 | 0.765 |
| ConvNeXt-Tiny | 0.798 | 0.794 |

Most common confusions (both models): Japanese predicted as Chinese, Chinese as Japanese, and Egyptian as Roman or Islamic. Greek is the easiest class (F1 about 0.92). 

## Repository layout

```
.
├── met_artifacts.ipynb    # full pipeline: acquisition → preprocessing → training → evaluation
├── README.md
└── [data/ , results/ ...] # prepared and saved during the pipline run.
```

Images are **not** stored in this repository. The manifest (object IDs, labels, splits) is enough to rebuild them. 

## How to run

The notebook is written for **Google Colab with a GPU** (we used an L4; a T4 also works).

1. **Open the notebook in Colab** and set the runtime to GPU (*Runtime → Change runtime type*).
2. **Run the data acqusition section once** it'll save the amount of images you choose to import in Drive for future use (Our results were based on 8394 images) 
3. **Run section 2's install cell once.** It installs `rembg[gpu]`, `onnxruntime-gpu` and `ImageHash`. When it says to, use *Runtime → Restart session*, then continue from the next cell. Do not re-run the install cell in the same session; it breaks `onnxruntime`.
4. **Get the data**, either:
   - **Rebuild from scratch** with the acquisition section (about 30 minutes at a polite rate; see [Pipeline](#pipeline)) if you must, or
   - **Use the Drive folder** `artifact_project`: add it as a shortcut in *My Drive*, then run the loading cells, which copy the images to Colab's local disk.
5. **Run the remaining sections in order:** preprocessing, split, ResNet-50, ConvNeXt, comparison.

Main libraries: `pandas`, `requests`, `tqdm`, `Pillow`, `scikit-learn`, `matplotlib`, `imagehash`, `rembg`, `onnxruntime-gpu`, `torch`, `torchvision`.

## Pipeline

1. **Metadata.** Download `MetObjects.csv` from the Met's public GitHub repository and keep only objects flagged as public domain.
2. **Labels.** A civilization is assigned from the Met's own catalogue fields (`Department`, `Culture`, `Country`):
   - Egyptian and Islamic: the *Egyptian Art* and *Islamic Art* departments.
   - Greek and Roman: the *Greek and Roman Art* department, split by `Culture`.
   - Chinese and Japanese: the *Asian Art* department, split by `Culture` or `Country`.
3. **Non-figurative filter.** Keep objects whose classification or name matches an inclusion list of object types. Drop those with figural words in their name or title (e.g. figure, statue, bust, relief, painting) or with Met subject tags for people or animals. The filter works on catalogue metadata, not on image content.
4. **Sampling and download.** Up to 1,400 objects per class were sampled at random (seed 42). Each image comes from the Met Collection API (`primaryImageSmall`), is converted to RGB JPEG and resized to at most 512 px on the longer side. Requests are rate-limited, retried with backoff, and logged so the download can resume.
5. **Cleaning.** Remove broken images, images with a shorter side under 150 px, and duplicates (perceptual hash).
6. **Background removal.** `rembg` (`isnet-general-use`) cuts out the object, which is placed on a uniform grey square. This reduces the chance that a model learns each department's photo background. It fails on some images; failures are dropped.
7. **Split.** Stratified 70/15/15, grouped by accession lot (e.g. `1972.118.53` → `1972.118`) so near-identical objects acquired together stay in the same split. Large lots are cut into chunks of at most 25. Seed 42.
8. **Training.** Two phases per model: (1) train only a new classification head for 5 epochs; (2) fine-tune the whole network for up to 15 epochs with a cosine schedule and early stopping. Optimizer AdamW; input size 224×224; mild augmentation (random crop, small rotation, flip, light brightness and contrast).

**Final dataset: 7,596 images**

| Class | Images |
|---|---|
| Chinese | 1,276 |
| Egyptian | 1,328 |
| Greek | 1,341 |
| Islamic | 1,259 |
| Japanese | 1,054 |
| Roman | 1,338 |

Split sizes: 5,314 train, 1,142 validation, 1,140 test.

## Data source, licence and citation

Data: The Metropolitan Museum of Art, [Open Access collection](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access). Public-domain object images and the metadata CSV are released under **CC0**. Accessed [22-11-2026].

- Only objects the Met flags as public domain are used. Images are downloaded through the Met Collection API; keeping request rates low.
- Using the Met's data does not imply endorsement by the Museum.
- Pretrained weights come from `torchvision` (ImageNet) and `rembg`. 


We thank The Metropolitan Museum of Art for making its collection openly available.