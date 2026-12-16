---
type: Source
title: SAM-Road++
description: Rééchantillonnage guidé par les sommets et enrichissement des caractéristiques des segments.
tags: [sam-road, topologie, occlusions]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: paper
    title: Towards Satellite Image Road Graph Extraction, a Global-Scale Dataset and a Novel Method
    resource: https://arxiv.org/abs/2411.16733v1
  - id: upstream
    title: Dépôt SAM-Road++
    resource: https://github.com/earth-insights/samroadplus
---

# Méthode

Le rééchantillonnage guidé par les sommets rapproche les points utilisés pendant
l'entraînement de ceux obtenus à l'inférence. La stratégie `extended-line` échantillonne
les caractéristiques le long du segment candidat et de ses prolongements pour aider
à déduire une connexion sous occlusion. Le papier présente aussi Global-Scale, un jeu
de graphes routiers sur des images satellite. [^paper]

# Usage dans EdgeRunner

SAM-Road++ est le modèle cible. La vérification du 16 décembre 2026 retrouve le dépôt
amont sans licence déclarée. L'audit consigne les écarts entre le papier et le code
ainsi que les prérequis d'intégration. [^upstream]

[^paper]: [Article de Yin et al.](https://arxiv.org/abs/2411.16733v1)
[^upstream]: [Dépôt public des auteurs](https://github.com/earth-insights/samroadplus)
