---
type: Finding
title: Budget et variabilité sur le pilote IGN
description: Les graphes du pilote deviennent mesurables à 1 024 pas avec une dispersion entre graines.
tags: [budget, bruit, pilote]
generated: {by: anthropic/claude-code, at: "2026-12-22T10:21:10+01:00"}
sources:
  - id: measurements
    title: Mesures du pilote de Carhaix
    resource: ../references/pilote-carhaix.json
  - id: labels
    title: "Correction des labels du 2026-12-17 (PR #25 et #26)"
    resource: https://github.com/speillet/EdgeRunner/pull/26
x-ar-trials: 7
x-ar-confidence: low
---

# Résultat

À 256 pas, les quatre runs produisent des graphes vides au seuil de 0,5. À 1 024 pas,
le graph F1 moyen des trois témoins est de 0,493 et son écart-type de 0,108. Les
scores s'étendent de 0,369 à 0,564 sur les mêmes patches. [^measurements]

# Portée

La dispersion mesure la variabilité du témoin SAM-Road sur Carhaix. Le nombre de
pas et le seuil de bruit de la boucle restent à mesurer sur les folds officiels avec
SAM-Road++. [Pilote de Carhaix](../experiments/pilote-carhaix.md)

Ces mesures précèdent la correction des labels du 2026-12-17 : points du graphe tournés
comme les images à l'entraînement (PR #25), labels d'éval sans décalage d'un demi-pixel
(PR #26). Elles ne se comparent plus aux scores mesurés depuis, et leur écart-type ne sert
pas de seuil de bruit. [^labels]

[^measurements]: [Mesures et configuration du pilote](../references/pilote-carhaix.json)
[^labels]: [Correction des labels du 2026-12-17](https://github.com/speillet/EdgeRunner/pull/26)
