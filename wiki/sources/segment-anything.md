---
type: Source
title: Segment Anything
description: Modèle de segmentation promptable dont l'encodeur d'image est repris par SAM-Road.
tags: [sam, segmentation, encodeur]
generated: {by: openai/codex, at: "2026-12-16T00:28:05+01:00"}
sources:
  - id: paper
    title: Segment Anything
    resource: https://arxiv.org/abs/2304.02643
  - id: upstream
    title: Implémentation de Segment Anything
    resource: https://github.com/facebookresearch/segment-anything
---

# Méthode

SAM sépare l'encodage de l'image, l'encodage des prompts et le décodage des masques.
L'encodage de l'image peut être calculé une fois puis réutilisé pour plusieurs prompts.
Le papier évalue le transfert de la segmentation à de nouvelles distributions
d'images et à de nouvelles tâches. [^paper]

# Usage dans EdgeRunner

Le checkpoint ViT-B initialise l'encodeur de SAM-Road. Les têtes utilisées pour
la segmentation des routes et la connectivité sont décrites dans la fiche
[SAM-Road](sam-road.md).

[^paper]: [Article de Kirillov et al.](https://arxiv.org/abs/2304.02643)
