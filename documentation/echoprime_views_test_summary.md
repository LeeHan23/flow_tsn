# EchoPrime view check of the MIMIC test set (2026-10-26)

`echoprime_view_check.py` (copied from `~/Desktop/projects/echoprime_viewcheck/classify_clips.py`): EchoPrime v1.0.0 `view_classifier.pt`, first frame, `crop_and_scale` to 224, EchoPrime mean/std, **no** `mask_outside_ultrasound` (it turns these GE A4C frames into Doppler/SSN predictions). Per-clip output: `echoprime_views_test.csv`.

- The original A4C selection (file-name suffix, apparently an A4C probability x1000 from an "EchoNet" classifier) is **not** reproduced by EchoPrime: Pearson r = 0.10 between suffix and EchoPrime p(A4C) on 60 random clips.
- EchoPrime calls 400/459 test clips A4C (MI 344/392 = 0.88; Normal 56/67 = 0.84). The rest: Apical_Doppler 23, A5C 26, A2C 4, A3C 2, SSN 1.
- Flow TSN test AUROC, all clips vs EchoPrime-A4C clips only (n=400): seed 42 0.8761 -> 0.8731; seed 123 0.8710 -> 0.8621; seed 2026 0.8581 -> 0.8445 (mean 0.8684 -> 0.8599). On the 59 non-A4C clips: 0.9034 / 0.9242 / 0.9394.
