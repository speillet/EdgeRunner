---
type: Experiment
title: "Pilote SAM-Road++ sur Carhaix : optimiseur et apports de SAM-Road++"
description: "Seize essais de 1 024 pas sur RTX A2000 : l'optimiseur de l'article laisse quatre graphes vides sur cinq, et les apports de SAM-Road++ ne gagnent rien à ce budget."
tags: [samroadpp, pilote, carhaix, optimisation, budget]
generated: {by: anthropic/claude-code, at: "2026-12-21T14:04:19+01:00"}
sources:
  - id: measurements
    title: "metrics.json des seize essais, avec les réglages de chaque variante"
    resource: ../references/pilote-samroadpp.json
  - id: code
    title: "Code d'entraînement et d'évaluation (commit fcea26a)"
    resource: https://github.com/speillet/EdgeRunner/commit/fcea26ab2714ff910da0b3111f57d90c4c08e19a
x-ar-trials: 16
x-ar-commit: fcea26ab2714ff910da0b3111f57d90c4c08e19a
---

# Protocole

Même découpage que le [pilote SAM-Road](pilote-carhaix.md) : quatre secteurs en entraînement
(folds 1 à 4), et les seize patches de Carhaix en validation (fold 0). Les patches mesurent
256 px à 0,8 m/px. Chaque essai fait 1 024 pas en batch 1 et en BF16 sur une RTX A2000, puis
`edgerunner.validate` le score. Quatre variantes croisent l'optimiseur et les deux apports de
SAM-Road++ : le déplacement des nœuds et la ligne prolongée. [^measurements] [^code]

- **Optimiseur de l'article** : celui de `configs/train.yaml` jusqu'au 2026-12-21. Adam à LR constant
  (1e-3, et 1e-4 pour l'encodeur), sans montée ni weight decay.
- **Montée + cosinus** : l'optimiseur du pilote SAM-Road. AdamW avec un weight decay de 0,05,
  une montée linéaire sur 3 % des pas, puis un cosinus jusqu'à 1 % du LR.

# Résultats

| Variante | Graines | Graph F1 à 5 m, par graine (42 à 46) | Moyenne | Graphes vides |
| --- | ---: | --- | ---: | ---: |
| SAM-Road++, optimiseur de l'article | 5 | 0 / 0,362 / 0 / 0 / 0 | 0,072 | 4 |
| SAM-Road++, montée + cosinus | 5 | 0,761 / 0,726 / 0 / 0 / 0,528 | 0,403 | 2 |
| Sans les apports, montée + cosinus | 5 | 0,122 / 0,610 / 0,419 / 0,548 / 0,590 | 0,458 | 0 |
| Sans les apports, optimiseur de l'article | 1 | 0 | 0 | 1 |

Sur les sept graphes vides, cinq ont une AP route entre 0,10 et 0,15 : leur masque de route n'a
pas appris. Les deux autres atteignent 0,28 et 0,29, mais leur graphe reste vide au seuil de
0,5. Les neuf essais qui produisent un graphe ont une AP route de 0,29 à 0,51. [^measurements]

# Lecture

- Avec l'optimiseur de l'article, quatre essais sur cinq ne produisent aucun graphe en 1 024 pas.
  La montée et le cosinus en laissent deux sur cinq.
  [Optimiseur et budget court](../findings/optimiseur-budget-court.md)
- À ce budget, les apports de SAM-Road++ ne font pas mieux que leur absence : 0,403 contre
  0,458 en moyenne, et deux graphes vides contre aucun. L'écart reste dans la dispersion entre
  graines. [Apports de SAM-Road++](../techniques/apports-samroadpp.md)
- Ces scores ne se comparent qu'à titre indicatif avec le pilote SAM-Road (0,493 en moyenne à
  1 024 pas). Les labels d'éval ont changé depuis, le 2026-12-17 (#26), et le modèle diffère.
- Tout reste à confirmer sur les A40 du cluster : batch de 12 au lieu de 1, patches de
  1 024 px à 0,4 m, folds officiels.

[^measurements]: [Mesures et réglages des seize essais](../references/pilote-samroadpp.json)
[^code]: [Code d'entraînement et d'évaluation](https://github.com/speillet/EdgeRunner/commit/fcea26ab2714ff910da0b3111f57d90c4c08e19a)
