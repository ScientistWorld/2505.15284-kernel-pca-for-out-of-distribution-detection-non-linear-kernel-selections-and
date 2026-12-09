#!/bin/bash
# Review reruns on 1 CPU node each, from copies of the final code (data/downloads bound read-only).
cd /home/user
# copy 1: stored methods through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: the reference and the KPCA x energy fusion at a new RFF seed (7; apply vbuild_patch.diff to
# redteam/hardening/build.py), KNN with a 10k bank, and the review probe: KNN with a 20k bank (storage 0.40 of the cap 0.5)
H=redteam/hardening
for e in ref_seed7 vfuse_prod_plain_s7 knn_sub10000 knn_sub20000; do
  rm -rf $H/_work/$e; mkdir -p $H/_work/$e/outputs
  python $H/build.py "$e" "$H/_work/$e/outputs/kpca_rff"
  python eval/test/evaluate.py --outputs "$H/_work/$e/outputs" --scores-out redteam/review/ventries/$e.json --details-out redteam/review/ventries/$e.details.json
done
# copy 2: the reference from scratch
rm -rf outputs/kpca_rff && bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
