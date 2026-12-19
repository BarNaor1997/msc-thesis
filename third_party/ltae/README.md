# L-TAE encoder (third-party code, unchanged)

`ltae.py` is the authors' implementation of the Lightweight Temporal Attention Encoder:

- Repository: https://github.com/VSainteuf/lightweight-temporal-attention-pytorch
- File: `models/ltae.py`
- Commit: d8f99bd5bc9746d2df25351f0fe156b36af35c11 (3 Jul 2020)
- SHA-256: f16b5fcd7651ebd63cbc94917b9bd1adede22c0d9b284a13deecbb60c7c4dd8c
- Licence: MIT (`LICENSE`, copyright 2020 Vivien Sainte Fare Garnot)
- Reference: Sainte Fare Garnot, V., Landrieu, L. (2020). Lightweight temporal self-attention for classifying
  satellite images time series. Advanced Analytics and Learning on Temporal Data (AALTD), LNCS 12588.

The file is kept byte-identical to the repository; `tests/test_models.py` checks its hash. The padding mask is
added in `src/models.py` by replacing the attention instance of the module, not by editing this file.
