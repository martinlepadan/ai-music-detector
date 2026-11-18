# AI music detector

Reproduire les détecteurs de musique générée par IA de Deezer (un CNN sur mel-spectrogrammes et un critère par pics de Fourier),
puis tester leur tenue sur de vrais morceaux IA et voir jusqu'où on peut les tromper.

Premiers résultats:
suno_v3_5  linear             AUC 1.000 [1.000, 1.000]  F1 0.997 [0.995, 0.999]  Prec. 1.000 [1.000, 1.000]
suno_v3_5  robust             AUC 1.000 [1.000, 1.000]  F1 0.995 [0.992, 0.998]  Prec. 0.997 [0.993, 1.000]
suno_v3_5  robust (authors)   AUC 0.999 [0.999, 1.000]  F1 0.989 [0.985, 0.994]  Prec. 0.992 [0.986, 0.997]
udio_v120  linear             AUC 1.000 [0.999, 1.000]  F1 0.993 [0.990, 0.997]  Prec. 0.995 [0.990, 0.999]
udio_v120  robust             AUC 0.997 [0.995, 0.998]  F1 0.977 [0.970, 0.983]  Prec. 0.981 [0.972, 0.989]
udio_v120  robust (authors)   AUC 0.998 [0.997, 0.999]  F1 0.980 [0.974, 0.986]  Prec. 0.983 [0.974, 0.991]
suno_v5    linear             AUC 1.000 [1.000, 1.000]  F1 0.998 [0.996, 0.999]  Prec. 1.000 [1.000, 1.000]
suno_v5    robust             AUC 1.000 [1.000, 1.000]  F1 0.995 [0.992, 0.998]  Prec. 0.998 [0.995, 1.000]
suno_v5    robust (authors)   AUC 0.999 [0.997, 1.000]  F1 0.989 [0.985, 0.993]  Prec. 1.000 [1.000, 1.000]
Projet en cours.
