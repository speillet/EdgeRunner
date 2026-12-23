---
type: Experiment
title: Pilote SAM-Road sur Carhaix
description: Effet du budget d'entraînement et dispersion entre graines sur un sous-ensemble IGN local.
tags: [sam-road, ign, carhaix, pilote]
generated: {by: anthropic/claude-code, at: "2026-12-22T10:21:10+01:00"}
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
  - id: labels
    title: "Correction des labels du 2026-12-17 (PR #25 et #26)"
    resource: https://github.com/speillet/EdgeRunner/pull/26
x-ar-trials: 7
---

# Protocole

Quatre secteurs IGN servent à l'entraînement. La validation utilise les seize
patches du secteur de Carhaix, avec le même index et la même sélection à chaque
essai. Les patches mesurent 256 px à 0,8 m/px. L'entraînement tourne sur RTX A2000
avec un batch de 1 et une précision BF16. [^protocol] [^measurements]

Le pilote précède la correction des labels du 2026-12-17 (PR #25 et #26) : ses scores ne se
comparent plus à ceux mesurés depuis, dont ceux du
[pilote SAM-Road++](pilote-samroadpp.md). [^labels]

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
[^labels]: [Correction des labels du 2026-12-17](https://github.com/speillet/EdgeRunner/pull/26)
[^protocol]: [Feuille de route au moment du pilote](https://github.com/speillet/EdgeRunner/blob/48b36bf1b9d2c105a3d24624e8a259b5c40175b7/ROADMAP.md#pilote-local-du-2026-12-15)
