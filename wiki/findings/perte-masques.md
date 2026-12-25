---
type: Finding
title: "La perte des masques est sous-pondérée dans la référence"
description: "Dice des routes ou perte des masques × 5 : quatre essais sur quatre gagnent 0,025 à 0,039 de graph F1, à une seule graine."
tags: [perte, masque, rappel]
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: m11665
    title: "metrics.json du job 11665"
    resource: ../references/11665.json
  - id: m11672
    title: "metrics.json du job 11672"
    resource: ../references/11672.json
  - id: d11207
    title: "diagnose.json du job 11207"
    resource: ../references/diagnostic-11207.json
  - id: d11665
    title: "diagnose.json du job 11665"
    resource: ../references/diagnostic-11665.json
  - id: d11672
    title: "diagnose.json du job 11672"
    resource: ../references/diagnostic-11672.json
x-ar-trials: 4
x-ar-confidence: low
---

# Constat

Renforcer l'apprentissage du masque de route, par sa forme (Dice) ou par son poids (× 5), gagne +0,0385 et
+0,0281 de graph F1, pour un seuil de bruit de 0,0035. [^m11207] [^m11665] [^m11672]

Le masque est vraiment meilleur, pas seulement plus permissif : voici sa précision à rappel égal.
[^d11207] [^d11665] [^d11672]

| Rappel des pixels de route | 0,5 | 0,6 | 0,7 | 0,8 |
| --- | ---: | ---: | ---: | ---: |
| Témoin (11207) | 0,784 | 0,708 | 0,600 | 0,454 |
| Dice des routes (11665) | 0,812 | 0,761 | 0,684 | 0,543 |
| Perte masque × 5 (11672) | 0,823 | 0,760 | 0,672 | 0,539 |

Le gain va là où la référence échouait, sur les chemins et dans les zones sombres :

| Part retrouvée | Témoin | Dice | Masque × 5 |
| --- | ---: | ---: | ---: |
| Route à 1 chaussée | 88,9 % | 93,1 % | 90,9 % |
| Chemin | 31,5 % | 46,1 % | 39,4 % |
| Route empierrée | 61,3 % | 74,6 % | 68,0 % |
| Type autoroutier | 85,2 % | 72,7 % | 87,5 % |
| Niveau de gris 40-60 | 39,5 % | 53,9 % | 47,1 % |
| Niveau de gris 130-256 | 88,5 % | 91,5 % | 89,5 % |

# Base

- [Vague 003, essai 1](../experiments/003-1-dice.md) : Dice.
- [Vague 003, essai 3](../experiments/003-3-dice-encodeur.md) : Dice, malgré un LR d'encodeur défavorable.
- [Vague 003, essai 5](../experiments/003-5-dice-carrefours.md) : Dice et carrefours.
- [Vague 003, essai 6](../experiments/003-6-masque-5.md) : perte des masques × 5.
- Graine 42 seulement, 20 000 pas, fold 0.

# Portée

- À confirmer à la graine 43, contre le job 11230 (vague 004).
- Les deux pertes donnent des masques proches. Rien ne dit encore que leurs gains s'ajoutent (essai prévu).
- Dice perd des arêtes sur les autoroutes.
- L'AP route ne sert pas à juger une perte qui rend les probabilités presque binaires. Lire
  `road_precision_at_recall` de `edgerunner.diagnose`, qui ne règle aucun seuil.

[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^m11665]: [metrics.json du job 11665](../references/11665.json)
[^m11672]: [metrics.json du job 11672](../references/11672.json)
[^d11207]: [diagnose.json du job 11207](../references/diagnostic-11207.json)
[^d11665]: [diagnose.json du job 11665](../references/diagnostic-11665.json)
[^d11672]: [diagnose.json du job 11672](../references/diagnostic-11672.json)
