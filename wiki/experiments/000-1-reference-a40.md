---
type: Experiment
title: "Référence SAM-Road++ sur les A40 : bruit entre graines à 20 000 pas"
description: "Config de référence sur le fold 0 : graph F1 moyen de 0,8148 et écart-type de 0,0012 sur cinq graines."
tags: [samroadpp, reference, bruit, a40]
generated: {by: anthropic/claude-code, at: "2026-12-23T10:36:26+01:00"}
sources:
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: m11230
    title: "metrics.json du job 11230"
    resource: ../references/11230.json
  - id: m11209
    title: "metrics.json du job 11209"
    resource: ../references/11209.json
  - id: m11210
    title: "metrics.json du job 11210"
    resource: ../references/11210.json
  - id: m11211
    title: "metrics.json du job 11211"
    resource: ../references/11211.json
x-ar-trials: 5
x-ar-commit: 0bc9936807ed7bddd16b1a6fe5fea4d7152d16b0
---

# Protocole

`configs/train.yaml` du commit `0bc9936`, sans changement : AdamW (weight decay 0,05), montée sur 3 %
des pas puis cosinus jusqu'à 1 % du LR, 20 000 pas. Patches de 1 024 px à 0,4 m, folds 1 à 4 en
entraînement, fold 0 en validation (1 000 patches), 1 nœud × 3 A40. Seule la graine varie.

# Résultats

| Graine | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| 43 | 11230 | 0,8151 | 0,9168 | 0,7337 | 0,6815 |
| 44 | 11209 | 0,8137 | 0,9241 | 0,7269 | 0,6788 |
| 45 | 11210 | 0,8158 | 0,9194 | 0,7331 | 0,6812 |
| 46 | 11211 | 0,8134 | 0,9239 | 0,7264 | 0,6798 |

Moyenne 0,8148, écart-type 0,0012. [^m11207] [^m11230] [^m11209] [^m11210] [^m11211]

La graine 43 a demandé deux jobs : 11208 a perdu un GPU (`GPU is lost`, nœud DEL2212S026, état
`FAILED`), une panne du cluster, et 11230 l'a relancée avec la même config.

# Lecture

- Aucun échec d'apprentissage : l'AP route est loin au-dessus de 0,15 sur les cinq graines.
- Le bruit vaut pour 20 000 pas. Celui d'un budget court reste à mesurer.
- La précision dépasse nettement le rappel : les routes manquées coûtent plus que les fausses.

[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^m11230]: [metrics.json du job 11230](../references/11230.json)
[^m11209]: [metrics.json du job 11209](../references/11209.json)
[^m11210]: [metrics.json du job 11210](../references/11210.json)
[^m11211]: [metrics.json du job 11211](../references/11211.json)
