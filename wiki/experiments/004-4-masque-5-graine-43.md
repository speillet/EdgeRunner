---
type: Experiment
title: "Vague 004, essai 4 : perte des masques × 5, graine 43"
description: "La perte des masques × 5 gagne 0,0295 à la graine 43 : le gain de la vague 003 est confirmé."
tags: [perte, masque, confirmation, vague-004]
generated: {by: anthropic/claude-code, at: "2026-12-28T15:36:27+01:00"}
sources:
  - id: m11852
    title: "metrics.json du job 11852"
    resource: ../references/11852.json
  - id: m11230
    title: "metrics.json du job 11230"
    resource: ../references/11230.json
  - id: m11672
    title: "metrics.json du job 11672"
    resource: ../references/11672.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: d11230
    title: "diagnose.json du job 11230"
    resource: ../references/diagnostic-11230.json
  - id: d11852
    title: "diagnose.json du job 11852"
    resource: ../references/diagnostic-11852.json
x-ar-trials: 1
x-ar-job: "11852"
x-ar-commit: 49e2ce5357bc27083f721542cedcfb809d00fbf9
---

# Changement

`model.MASK_LOSS_WEIGHT` à 5, comme l'[essai 6 de la vague 003](003-6-masque-5.md), mais à la graine 43.

20 000 pas, branche `feat/pertes-masques`, archive `$DS/trials/ar-004-ombres/004-4-masque5`. Le témoin est la référence
à la même graine (job 11230). Empreinte de la config : `379a6ac6a47bf8e3f771f77accbabc337e93f5a51aa60cde7d258f1a8558ba91`.

# Résultat

| Essai | Job | Graine | Graph F1 à 5 m | Précision | Rappel | AP route | F1 topologie |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Témoin | 11230 | 43 | 0,8151 | 0,9168 | 0,7337 | 0,6815 | 0,9544 |
| Perte masque × 5 | 11852 | 43 | 0,8446 | 0,9323 | 0,7720 | 0,7261 | 0,9709 |
| Témoin | 11207 | 42 | 0,8159 | 0,9242 | 0,7303 | 0,6816 | 0,9490 |
| Perte masque × 5 | 11672 | 42 | 0,8440 | 0,9346 | 0,7694 | 0,7241 | 0,9525 |

Écart au témoin : +0,0295 à la graine 43, contre +0,0281 à la graine 42, pour un seuil de bruit de 0,0035.
[^m11852] [^m11230] [^m11672] [^m11207]

# Lecture

- Gain confirmé selon la règle de `program.md` : même signe et au-delà du seuil aux deux graines.
- Précision, rappel et AP route montent ensemble aux deux graines.
- L'effet se répète à peu de chose près : les deux essais donnent 0,8440 et 0,8446.

Diagnostic à la même graine : [^d11230] [^d11852]

| Précision du masque au rappel de | 0,5 | 0,6 | 0,7 | 0,8 |
| --- | ---: | ---: | ---: | ---: |
| Témoin (11230) | 0,782 | 0,705 | 0,598 | 0,452 |
| Perte masque × 5 (11852) | 0,823 | 0,760 | 0,672 | 0,538 |

| Part retrouvée | Témoin (11230) | Perte masque × 5 (11852) |
| --- | ---: | ---: |
| Route à 1 chaussée | 89,0 % | 91,0 % |
| Chemin | 31,3 % | 40,2 % |
| Route empierrée | 62,7 % | 68,7 % |
| Type autoroutier | 90,2 % | 89,1 % |
| Niveau de gris 40-60 | 40,7 % | 48,0 % |
| Niveau de gris 130-256 | 88,7 % | 89,6 % |

[Poids de la perte des masques](../techniques/poids-masques.md),
[La perte des masques est sous-pondérée](../findings/perte-masques.md)

[^m11852]: [metrics.json du job 11852](../references/11852.json)
[^m11230]: [metrics.json du job 11230](../references/11230.json)
[^m11672]: [metrics.json du job 11672](../references/11672.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^d11230]: [diagnose.json du job 11230](../references/diagnostic-11230.json)
[^d11852]: [diagnose.json du job 11852](../references/diagnostic-11852.json)
