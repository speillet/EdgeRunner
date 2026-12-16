---
type: Source
title: Sat2Graph
description: Encodage dense de graphes routiers et évaluation de leur connectivité.
tags: [graphe, topo, apls]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: paper
    title: Sat2Graph Road Graph Extraction through Graph-Tensor Encoding
    resource: https://arxiv.org/abs/2007.09547v1
  - id: upstream
    title: Implémentation de Sat2Graph
    resource: https://github.com/songtaohe/Sat2Graph
---

# Méthode

Sat2Graph encode les sommets et leurs connexions dans un tenseur dense. Un modèle
supervisé prédit ce tenseur depuis l'image. La représentation prend en charge les
routes à plusieurs niveaux, dont les passages supérieurs. Les expériences utilisent
TOPO et APLS pour évaluer la structure du graphe. [^paper]

# Usage dans EdgeRunner

TOPO et APLS restent au programme pour l'évaluation de la connectivité. Le pilote
utilise la proximité des axes prédits et BD TOPO avec une tolérance de 5 m.
[Protocole du pilote](../experiments/pilote-carhaix.md)

[^paper]: [Article de He et al.](https://arxiv.org/abs/2007.09547v1)
