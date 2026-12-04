#!/usr/bin/env bash
cd $HOME/draft-study
for t in ngram-simple ngram-mod ngram-map-k ngram-cache; do
  ./run_probe.sh ng_$t UD-Q4_K_XL 256 --spec-type $t --spec-draft-n-max 8
done
./run_probe.sh mtpng_mod UD-Q4_K_XL 256 --spec-type ngram-mod,draft-mtp --spec-draft-n-max 3
