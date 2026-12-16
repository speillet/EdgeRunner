---
type: Finding
title: Budget et variabilité sur le pilote IGN
description: Les graphes du pilote deviennent mesurables à 1 024 pas avec une dispersion entre graines.
tags: [budget, bruit, pilote]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: measurements
    title: Mesures du pilote de Carhaix
    resource: ../references/pilote-carhaix.json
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

[^measurements]: [Mesures et configuration du pilote](../references/pilote-carhaix.json)
