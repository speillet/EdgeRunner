---
type: Technique
title: "Optimiseur avec montée et cosinus"
description: "AdamW avec weight decay, montée linéaire du LR puis cosinus, à la place de l'Adam à LR constant de l'article."
tags: [optimisation, samroadpp]
generated: {by: anthropic/claude-code, at: "2026-12-21T14:04:19+01:00"}
sources:
  - id: measurements
    title: "metrics.json des seize essais du pilote SAM-Road++"
    resource: ../references/pilote-samroadpp.json
x-ar-trials: 10
x-ar-confidence: medium
---

# Principe

`optim.weight_decay=0.05`, `optim.warmup_frac=0.03` et `optim.min_lr_factor=0.01` : AdamW
sans decay sur les biais, les normes et les embeddings de position, avec une montée linéaire sur
3 % des pas, puis un cosinus jusqu'à 1 % du LR de chaque groupe. C'était la recette du pilote
SAM-Road, et celle de `configs/train.yaml` depuis le 2026-12-21. L'article utilise Adam à LR
constant, sans montée ni decay.

# Essais

- [Pilote SAM-Road++ sur Carhaix](../experiments/pilote-samroadpp.md) : avec SAM-Road++, 0,403
  de graph F1 moyen contre 0,072 avec l'optimiseur de l'article, sur cinq graines ; deux
  graphes vides contre quatre.
- [Vague 001, essai 1](../experiments/001-1-lr-constant.md) : LR constant sur les A40, à 20 000 pas, en cours.
- [Vague 001, essai 2](../experiments/001-2-adam-sans-decay.md) : planning conservé, sans weight decay, en cours.

# Effet mesuré

À 1 024 pas en batch 1, la montée et le cosinus font produire un graphe à trois graines sur cinq,
contre une sur cinq sans eux. Sans les apports de SAM-Road++, les cinq graines produisent un
graphe (0,458 en moyenne). [Optimiseur et budget court](../findings/optimiseur-budget-court.md)
[^measurements]

# À tester ensuite

Vérifier en phase 1, au budget court du cluster (batch de 12), que la montée et le cosinus
restent meilleurs que l'optimiseur de l'article. Essayer aussi une montée plus longue (5 à 10 % des pas).

[^measurements]: [Mesures et réglages des seize essais](../references/pilote-samroadpp.json)
