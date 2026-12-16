---
type: Source
title: LineGraph2Road
description: Raisonnement sur les arêtes candidates pour reconstruire les connexions routières ambiguës.
tags: [graphe, connectivite, ponts]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: paper
    title: LineGraph2Road Structural Graph Reasoning on Line Graphs for Road Network Extraction
    resource: https://arxiv.org/abs/2602.23290v3
---

# Méthode

Le préprint construit un graphe parcimonieux à partir de points détectés. Il transforme
ses arêtes candidates en sommets d'un graphe ligne, sur lequel un transformeur prédit
les connexions. Les expériences ciblent en particulier les coupures sous occlusion
et les faux raccourcis aux passages supérieurs. [^paper]

# Usage dans EdgeRunner

Ce travail fournit une piste pour l'évaluation des erreurs de connectivité aux ponts
et pour une future comparaison sur TOPO et APLS. [Sat2Graph](sat2graph.md)

[^paper]: [Préprint de Wei et al., version 3](https://arxiv.org/abs/2602.23290v3)
