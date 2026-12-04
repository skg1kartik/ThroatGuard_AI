# Dataset documentation

Record the exact dataset release, DOI/commit, license/access terms, retrieval date, file checksums, number of files, image dimensions, labels, patient counts (only when explicitly supported), and preprocessing steps for each dataset.

## Laryngeal dataset
Official sources: https://github.com/Hafizrna/laryngeal-dataset and https://zenodo.org/records/1003200. The Zenodo record describes 1,320 patches, 33 source patients, four classes (He, Hbv, Le, IPCL), 100 × 100 patches, and three cross-validation fold folders. Verify the downloaded archive and folder layout before training. Do not assume the fold name identifies a patient or that the folds can be replaced with a random image split.

## Annotated Oral Cavity Images
Official record: https://zenodo.org/records/10664056. Check the current access status, license, permitted uses, and any restriction on modification or redistribution. If approval is required, obtain it from the owners. Do not bypass restricted access.

## Multi-OSCC
Official repository: https://github.com/guanjinquan/OSCC-PathologyImageDataset. Zenodo record: https://zenodo.org/records/16842637. Inspect the actual archive, task annotations, patient IDs, split files, and label definitions before setting the CSV adapter. Never assume column names or class semantics without checking the downloaded release.

## OCELOT
Official record: https://zenodo.org/records/8417503. Use only for compatible cell/tissue detection or segmentation experiments; do not silently convert annotations into cancer classification labels.
