---
type: Experiment
title: Pilote SAM-Road sur Carhaix
description: Effet du budget d'entraînement et dispersion entre graines sur un sous-ensemble IGN local.
tags: [sam-road, ign, carhaix, pilote]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: measurements
    title: Résultats et empreintes des essais IGN
    resource: ../references/pilote-carhaix.json
  - id: protocol
    title: Protocole du pilote
    resource: https://github.com/speillet/EdgeRunner/blob/48b36bf1b9d2c105a3d24624e8a259b5c40175b7/ROADMAP.md#pilote-local-du-2026-12-15
  - id: commit
    title: Code d'entraînement de référence
    resource: https://github.com/speillet/EdgeRunner/commit/d4818541f24b42554f2616be404354020b8a0c96
x-ar-trials: 7
---

# Protocole

Quatre secteurs IGN servent à l'entraînement. La validation utilise les seize
patches du secteur de Carhaix, avec le même index et la même sélection à chaque
essai. Les patches mesurent 256 px à 0,8 m/px. L'entraînement tourne sur RTX A2000
avec un batch de 1 et une précision BF16. [^protocol] [^measurements]

# Résultats

| Pas | Variante | Graines | Graph F1 à 5 m |
| ---: | --- | --- | --- |
| 256 | Témoin | 42, 43, 44 | 0 sur les trois graines |
| 256 | Couleur et miroir désactivés | 42 | 0 |
| 1 024 | Témoin | 42, 43, 44 | 0,564 / 0,545 / 0,369 |

Les résultats à 1 024 pas utilisent le dernier checkpoint. Les empreintes de
configuration et des patches sont conservées avec les mesures. [^measurements]

- [Variabilité et choix du budget local](../findings/budget-local.md)
- [Augmentation de couleur et miroir](../techniques/couleur-miroir.md)

[^measurements]: [Mesures du pilote](../references/pilote-carhaix.json)
[^protocol]: [Feuille de route au moment du pilote](https://github.com/speillet/EdgeRunner/blob/48b36bf1b9d2c105a3d24624e8a259b5c40175b7/ROADMAP.md#pilote-local-du-2026-12-15)
