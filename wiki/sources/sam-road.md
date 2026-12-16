---
type: Source
title: SAM-Road
description: Séparation de la géométrie des routes et de la prédiction de leurs connexions.
tags: [sam-road, topologie, graphe]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: paper
    title: Segment Anything Model for Road Network Graph Extraction
    resource: https://arxiv.org/abs/2403.16051
  - id: upstream
    title: Code SAM-Road
    resource: https://github.com/htcr/sam_road
---

# Méthode

SAM-Road adapte l'encodeur d'image de SAM pour prédire deux cartes de probabilités,
une pour les routes et une pour les carrefours. Une suppression non maximale
sélectionne les sommets candidats. Un transformeur de topologie estime ensuite les connexions à
partir des caractéristiques de l'image. Le papier fusionne les cartes de fenêtres
chevauchantes pour couvrir une région. [^paper]

# Usage dans EdgeRunner

Le pilote reprend cet enchaînement. Il construit les cibles de segmentation et les
paires de sommets à partir de la BD TOPO. [Pilote de Carhaix](../experiments/pilote-carhaix.md)

[^paper]: [Article de Hetang et al.](https://arxiv.org/abs/2403.16051)
