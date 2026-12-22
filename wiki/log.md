# Journal

## 2026-12-21

- Premier job SAM-Road++ sur le cluster (debug 11163, PR #48) : 0,83 s par pas en DDP sur 3 A40,
  pic GPU de 34,9 Gio sur 48.
- Copie de la BD TOPO corrigée (PR #48) : seules les régions bretagne et annot_depts sont copiées. Les runs
  SAM-Road 7109, 7110, 9227 et 9281 avaient perdu environ 1 100 tronçons par fold : leurs scores ne servent
  pas de référence.
- Index de référence figé dans configs/index.sha256 (PR #32) : metrics.json dit si un essai a été évalué
  sur cet index.
- `configs/train.yaml` passe à la montée et au cosinus (AdamW, weight decay 0,05), à la place de l'Adam
  à LR constant de l'article ; la phase 1 vérifiera ce choix sur les A40.
- Pilote SAM-Road++ sur Carhaix, seize essais de 1 024 pas sur RTX A2000 : l'optimiseur de l'article laisse quatre
  graphes vides sur cinq, la montée et le cosinus deux. Les apports de SAM-Road++ ne gagnent rien à ce budget
  (0,403 contre 0,458). Décision : comparer les deux optimiseurs en phase 1 avant de fixer la config de référence.

## 2026-12-17

- Labels corrigés (PR #25 et #26) : points du graphe tournés comme les images à l'entraînement, labels
  d'éval sans décalage d'un demi-pixel. Les scores mesurés avant, dont ceux du pilote SAM-Road, ne se
  comparent plus aux suivants.
- Autres correctifs du protocole (PR #27 à #31) : erreurs claires pour un patch plus grand que les
  fenêtres d'éval et pour une dalle qui n'est pas à 0,2 m, millésimes d'une dalle dans le même fold,
  empreinte de la BD TOPO dans metrics.json, uv.lock et sbatch/requirements.txt figés.

## 2026-12-16

- Ajout de six fiches de lecture sur la segmentation et la reconstruction des réseaux routiers.
- Conservation des mesures du pilote de Carhaix et des réglages de l'ablation couleur et miroir.
