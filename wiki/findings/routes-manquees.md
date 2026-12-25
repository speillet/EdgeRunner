---
type: Finding
title: "Les routes manquées sont surtout des chemins que le masque ne voit pas"
description: "Sur la référence 11207, le masque explique 85 % des longueurs manquées ; chemins et routes empierrées en font 72 %."
tags: [diagnostic, rappel, masque, chemins, samroadpp, a40]
generated: {by: anthropic/claude-code, at: "2026-12-25T02:35:03+01:00"}
sources:
  - id: diagnostic
    title: "diagnose.json du job 11207 (edgerunner.diagnose)"
    resource: ../references/diagnostic-11207.json
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
x-ar-trials: 1
x-ar-confidence: low
---

# Constat

La référence a une précision de 0,924 mais un rappel de 0,730. [^m11207] `edgerunner.diagnose` donne la cause de
chaque longueur de BD TOPO manquée, sur les 1 000 patches du score. [^diagnostic]

| Cause | Part du réseau | Part des manques |
| --- | ---: | ---: |
| Masque : aucune probabilité de route au-dessus de 0,5 à moins de 5 m | 23,0 % | 85 % |
| Arête : masque et nœud présents, liaison absente | 3,8 % | 14 % |
| Nœud : masque présent, aucun nœud proche | 0,2 % | < 1 % |

| Nature BD TOPO | Part du réseau | Retrouvé | Masque | Arête |
| --- | ---: | ---: | ---: | ---: |
| Route à 1 chaussée | 62 % | 88,9 % | 7,4 % | 3,6 % |
| Chemin | 20 % | 31,5 % | 66,2 % | 2,1 % |
| Route empierrée | 14 % | 61,3 % | 34,4 % | 4,2 % |
| Type autoroutier | 1,7 % | 85,2 % | 0,3 % | 14,4 % |
| Route à 2 chaussées | 1,2 % | 77,0 % | 4,4 % | 18,2 % |

- Chemins et routes empierrées : un tiers du réseau, 72 % des longueurs manquées.
- Zones sombres (niveau de gris de 40 à 80) : 39 à 49 % de routes retrouvées, contre 89 % au-dessus de 130.
- Pixels manqués par le masque : 39 % ont une probabilité sous 0,05, et 21 % entre 0,3 et 0,5. J'en
  déduisais au plus 5 points de rappel à gagner par la perte : la vague 003 le contredit, Dice en gagne 7. Une
  probabilité proche de 0 ne prouve donc pas que la route est invisible.
  [La perte des masques est sous-pondérée](perte-masques.md)

# Base

[Référence sur les A40](../experiments/000-1-reference-a40.md), graine 42, 20 000 pas. Le rappel du diagnostic
(0,7303) est celui du score officiel.

# Portée

- Une seule graine. Le diagnostic décrit, il ne règle aucun seuil.
- La luminosité et la nature sont liées : les chemins passent sans doute plus souvent en forêt. Le diagnostic ne
  dit pas laquelle des deux gêne le modèle.
- Une partie des chemins est peut-être invisible sous les arbres, ou absente du terrain : le rappel a alors un
  plafond, qui reste à mesurer sur un échantillon regardé à l'œil.

[^diagnostic]: [diagnose.json du job 11207](../references/diagnostic-11207.json)
[^m11207]: [metrics.json du job 11207](../references/11207.json)
