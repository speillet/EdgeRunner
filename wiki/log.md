# Journal

## 2026-12-24

- Vague 004 préparée, pas encore lancée. Raison : les routes manquées sont surtout dans les zones sombres. Deux
  augmentations sur les images d'entraînement, seules puis ensemble : des ombres simulées (`augment.shadow_p`, des
  taches à bord doux, qui n'imitent pas la forme des ombres d'arbres) et un assombrissement plus fort (luminosité,
  contraste, gamma). S'y ajoutent les ombres avec la meilleure perte de la vague 003, et la confirmation de cette
  perte à la graine 43.
- Diagnostic de la référence 11207 : [les routes manquées sont surtout des chemins que le masque ne voit
  pas](findings/routes-manquees.md).
- Vague 003 lancée, six essais de 20 000 pas à la graine 42, au commit 7cd244b, contre le témoin 11207. Raison : la
  topologie est presque juste (F1 de 0,949) mais le masque de route n'a que 0,546 de rappel, et sa perte pèse 3 à
  4 fois moins que celle de la topologie. Dice des routes (11665), LR de l'encodeur × 3 (11666), les deux (11667),
  carrefours × 4 (11668), Dice et carrefours (11669), perte masque × 5 (11672). Ce dernier dira si un gain de Dice
  vient de sa forme ou de son poids. Le job 11670, même essai que 11672, est tombé sur un GPU en panne
  (DEL2212S026, comme 11208). Scores à relever. Un gain ne comptera que si l'AP route monte aussi : relever les
  probabilités sans mieux classer les pixels revient à baisser le seuil, ce que le protocole exclut.

## 2026-12-23

- Vague 002 relevée, contre le témoin 11207 (0,8159), seuil de 0,0035. [Montée seule](experiments/002-1-montee-seule.md)
  (job 11292) : 0,7854, soit −0,0305. [Cosinus seul](experiments/002-2-cosinus-seul.md) (job 11293) : 0,8116, soit
  −0,0043. [Le cosinus porte l'essentiel du gain](findings/cosinus-20000-pas.md). Décision : garder les deux, ne
  rien fusionner.
- Vague 001 relevée, contre le témoin 11207 (0,8159). [LR constant](experiments/001-1-lr-constant.md) :
  0,7665, soit −0,0494. [Adam sans weight decay](experiments/001-2-adam-sans-decay.md) : 0,8170, soit +0,0011,
  sous le bruit. Décision : garder la montée et le cosinus, ne rien fusionner.
- [Référence sur les A40](experiments/000-1-reference-a40.md) complétée par la graine 43 (job 11230) : moyenne
  de 0,8148, écart-type de 0,0012 sur cinq graines.

## 2026-12-22

- Vague 001 lancée, deux essais de 20 000 pas à la graine 42, un changement chacun :
  [LR constant](experiments/001-1-lr-constant.md) (scheduler, job 11233) et
  [Adam sans weight decay](experiments/001-2-adam-sans-decay.md) (optimiseur, job 11234). Témoin : job 11207,
  même commit et même graine. Scores à relever.
- [Référence sur les A40](experiments/000-1-reference-a40.md) à 20 000 pas : graph F1 moyen de 0,8147,
  écart-type de 0,0013 sur quatre graines. La graine 43 a échoué sur une panne de GPU et est relancée.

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
