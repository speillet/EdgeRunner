---
type: Experiment
title: "Vague 003, essai 6 : perte des masques × 5"
description: "Perte des masques multipliée par 5. Précision, rappel et AP route montent ensemble."
tags: [perte, masque, vague-003]
generated: {by: anthropic/claude-code, at: "2026-12-28T15:36:27+01:00"}
sources:
  - id: m11672
    title: "metrics.json du job 11672"
    resource: ../references/11672.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
x-ar-trials: 1
x-ar-job: "11672"
x-ar-commit: 7cd244b72bcfd7595ee6f3e2fd0c05360ea3f89d
---

# Changement

`model.MASK_LOSS_WEIGHT` passe de 1 à 5. La perte de topologie garde son poids.

Le job 11670, même archive, a été annulé après une panne de GPU sur DEL2212S026, avant tout score.

Graine 42, 20 000 pas, branche `feat/pertes-masques`, archive `$DS/trials/ar-003-masques/003-6-masque5`. Aux valeurs
par défaut, le commit ne change pas l'entraînement depuis celui du témoin : 11207 sert donc aussi à cette vague.
Empreinte de la config : `deacd6ea0991efa42c5ce1ba753ca27684d513e5146295ecacd08c01d684ef34`.

# Résultat

| Essai | Job | Graph F1 à 5 m | Précision | Rappel | AP route |
| --- | --- | ---: | ---: | ---: | ---: |
| Témoin | 11207 | 0,8159 | 0,9242 | 0,7303 | 0,6816 |
| Perte masque × 5 | 11672 | 0,8440 | 0,9346 | 0,7694 | 0,7241 |

Écart au témoin : +0,0281, pour un seuil de bruit de 0,0035. [^m11672] [^m11207]

# Lecture

- Précision, rappel et AP route montent ensemble : le masque est meilleur, le point de fonctionnement n'a pas
  seulement bougé.
- La topologie ne perd rien : son F1 passe de 0,9490 à 0,9525, alors que son poids relatif est divisé par 5.
- Explication probable, non vérifiée : la topologie, presque résolue, dominait le gradient de l'encodeur partagé.
- Confirmé à la [graine 43](004-4-masque-5-graine-43.md). Reste à encadrer par un poids de 20 (vague 004).

[La perte des masques est sous-pondérée](../findings/perte-masques.md), [Poids de la perte des masques](../techniques/poids-masques.md)

[^m11672]: [metrics.json du job 11672](../references/11672.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
