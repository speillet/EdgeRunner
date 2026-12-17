---
name: autoresearch
description: Déroule une vague d'essais de recherche autonome sur Slurm pour améliorer le graph F1 de SAM-Road++ sur le fold 0, en s'appuyant sur le wiki. À utiliser quand on demande de lancer ou de continuer la boucle autoresearch.
---

# Une vague autoresearch

La boucle modifie la zone modifiable (modèle, pertes, `data/augment.py`, config
d'entraînement), jamais les chemins de `frozen.txt`. Une vague compte K essais en parallèle sur
Slurm, dont un témoin : la base sans changement. Un essai ne compte que s'il dépasse le témoin de
plus que le seuil de bruit.

`program.md`, à la racine du dépôt, fixe la direction de recherche et les valeurs de la vague
(gabarit : `program.template.md` dans ce dossier). S'il manque, ou s'il ne donne pas encore le
graph F1 de référence et le seuil de bruit (phase 1 de la ROADMAP), s'arrêter et le dire.

## Déroulé

0. Reprise : si `python sbatch/trial_results.py pending` liste des jobs, ne rien proposer de
   nouveau. Reprendre à l'étape 5 avec ces jobs.
1. Lire `program.md`, puis le wiki (skill wiki-okf, « Lire avant de proposer »). Noter `<base>`,
   le commit de tête de la branche de recherche, et `<NNN>`, le numéro de la vague.
2. Proposer K − 1 hypothèses distinctes, une phrase chacune, dans la direction de `program.md`.
   Écarter une technique en `status: deprecated` sans raison nouvelle. Le K-ième essai est le
   témoin.
3. Préparer chaque hypothèse k dans un worktree, pour que le checkout de référence reste sur
   `<base>` :

   ```bash
   git worktree add ../ar-<NNN>-<k> -b ar/<NNN>-<k> <base>
   ```

   Y appliquer le changement. Garder dans `configs/train.yaml` le `steps` et le `seed` de
   `program.md`, les mêmes pour toute la vague. Vérifier que le code se charge
   (`python -c "import edgerunner.models.samroadpp"`, et `just unit` si uv est installé), puis
   commiter. Si `sbatch/check_frozen.sh <commit> <base>` échoue, abandonner l'hypothèse et le
   noter.
4. Soumettre chaque essai, témoin compris, et l'enregistrer aussitôt (skill slurm-trial), sans
   dépasser le plafond de jobs simultanés de `program.md`.
5. Attendre la vague par un seul appel à `sbatch/wait_wave.sh`, puis lancer
   `trial_results.py collect` (skill slurm-trial).
6. Lire les graph F1 dans `results.tsv` seulement : `collect` les a vérifiés contre le commit,
   la config et le nombre de pas.
7. Contrôler le témoin. S'il s'écarte du graph F1 de référence de plus que le seuil de bruit, la
   vague est invalide : ne rien fusionner, le noter dans `wiki/log.md`, s'arrêter.
8. Sinon, fusionner dans la branche de recherche le meilleur essai s'il dépasse le témoin de
   plus que le seuil de bruit :

   ```bash
   sbatch/check_frozen.sh <commit> <base> && git merge --ff-only ar/<NNN>-<k>
   ```

   Les autres essais au-dessus du témoin deviennent des candidats à retester sur la nouvelle
   base.
9. Mettre à jour le wiki (skill wiki-okf, « Écrire après une vague »), puis commiter
   `results.tsv` et `wiki/` sur la branche de recherche. Supprimer les worktrees
   (`git worktree remove ../ar-<NNN>-<k>`) et garder les branches `ar/*`.

## Règles

- Un graph F1 se lit dans `results.tsv`, nulle part ailleurs. Ne jamais relancer un essai pour
  en améliorer le score.
- Les folds `test` et `ext_test` ne servent jamais dans la boucle.
- Un essai échoué reste dans `results.tsv` avec son état (tableau des échecs de slurm-trial).
- Ne rien pousser ni fusionner dans `main` : la branche de recherche attend la relecture
  humaine.
