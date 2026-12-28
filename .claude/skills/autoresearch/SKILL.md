---
name: autoresearch
description: Déroule une vague d'essais de recherche autonome sur Slurm pour améliorer le graph F1 de SAM-Road++ sur le fold 0, en s'appuyant sur le wiki. À utiliser quand on demande de lancer ou de continuer la boucle autoresearch.
---

# Une vague autoresearch

La boucle modifie la zone modifiable (modèle, pertes, `data/augment.py`, config
d'entraînement), jamais les chemins de `frozen.txt`. Une vague compte K essais en parallèle sur
Slurm, dont un témoin : la base sans changement. Un essai ne compte que s'il dépasse le témoin de
plus que le seuil de bruit, et il n'est fusionné qu'une fois ce gain confirmé à une deuxième
graine (`program.md`, « Confirmer un gain »).

`program.md`, à la racine du dépôt, fixe la direction de recherche et les valeurs de la vague
(gabarit : `program.template.md` dans ce dossier). S'il manque, ou s'il ne donne pas encore le
graph F1 de référence et le seuil de bruit (phase 1 de la ROADMAP), s'arrêter et le dire.

## Déroulé

0. Reprise : si `python sbatch/trial_results.py pending` liste des jobs, ne rien proposer de
   nouveau. Reprendre à l'étape 5 avec ces jobs.
1. Lire `program.md`, puis le wiki (skill wiki-okf, « Lire avant de proposer »), dont les
   candidats à confirmer de `wiki/log.md`. Noter `<base>`, le commit de tête de la branche de
   recherche, et `<NNN>`, le numéro de la vague.
2. Composer la vague. Le K-ième essai est toujours le témoin.
   - **Confirmation**, s'il reste des candidats : un candidat est un essai d'une vague
     précédente qui a dépassé son témoin de plus que le seuil, à la graine commune, et dont la
     confirmation n'a pas encore eu lieu. La vague relance les K − 1 meilleurs, et eux seuls, à
     la graine de confirmation de `program.md` (43), avec un témoin à la même graine. Un
     candidat se confirme sur le code où il a été mesuré : si
     `git diff ar/<PPP>-<j>~1 <base> -- src configs third_party` n'est pas vide (`~1` : la base
     de sa vague), le code entraîné a changé depuis, et le candidat redevient une hypothèse à
     proposer sur la nouvelle base.
   - **Hypothèses**, sinon : K − 1 hypothèses distinctes, une phrase chacune, dans la direction
     de `program.md`, à la graine commune. Écarter une technique en `status: deprecated` sans
     raison nouvelle.
3. Préparer chaque hypothèse k dans un worktree de `.worktrees/`, pour que le checkout de
   référence reste sur `<base>` (les règles d'autorisation du projet couvrent ce dossier) :

   ```bash
   git worktree add .worktrees/ar-<NNN>-<k> -b ar/<NNN>-<k> <base>
   ```

   Y appliquer le changement avec les outils d'édition. Garder dans `configs/train.yaml` le
   `steps` et le `seed` de `program.md`, les mêmes pour toute la vague. Pour une confirmation,
   le worktree d'un candidat part de sa branche (`-b ar/<NNN>-<k> ar/<PPP>-<j>` au lieu de
   `<base>`), celui du témoin de `<base>`, et le seul changement est `seed: 43`. Vérifier la
   syntaxe sans exécuter le code de l'essai, qui ne tourne que dans son job, puis commiter :

   ```bash
   python -m compileall -q .worktrees/ar-<NNN>-<k>/src
   git -C .worktrees/ar-<NNN>-<k> add -A
   git -C .worktrees/ar-<NNN>-<k> commit -m "<hypothèse en une phrase>"
   ```

   Si `sbatch/check_frozen.sh <commit> <base>` ou
   `python sbatch/check_protocol.py config .worktrees/ar-<NNN>-<k>/configs/train.yaml` échoue,
   abandonner l'hypothèse et le noter.
4. Soumettre chaque essai, témoin compris, et l'enregistrer aussitôt (skill slurm-trial), sans
   dépasser le plafond de jobs simultanés de `program.md`.
5. Attendre la vague, puis lancer `trial_results.py collect` (skill slurm-trial, « Attendre et
   relever »). Une vague dure plus longtemps qu'une attente : si `wait_wave.sh` rend le code
   124, elle tourne encore. En interactif, relancer l'attente. Sous
   `sbatch/autoresearch_loop.sh`, terminer l'appel : le suivant reprendra à l'étape 0.
6. Lire les graph F1 dans `results.tsv` seulement : `collect` les a vérifiés contre le commit,
   la config et le nombre de pas.
7. Contrôler le témoin. S'il s'écarte du graph F1 de référence de plus que le seuil de bruit, la
   vague est invalide : ne rien fusionner, le noter dans `wiki/log.md`, s'arrêter.
8. Sinon, décider, sans jamais fusionner un essai mesuré sur une seule graine :
   - vague d'hypothèses : un essai qui dépasse le témoin de plus que le seuil devient un
     candidat. Ne rien fusionner ; l'écrire dans la lecture de sa page d'expérience et dans la
     ligne de journal de la vague (« candidat, à confirmer à la graine 43 ») ;
   - vague de confirmation : un candidat est confirmé si son écart au témoin de la graine 43 est
     de même signe et dépasse aussi le seuil. Fusionner dans la branche de recherche la branche
     d'origine (graine commune) du candidat confirmé dont l'écart moyen aux deux graines est le
     plus grand :

     ```bash
     sbatch/check_frozen.sh <commit> <base> && git merge --no-ff --no-edit ar/<PPP>-<j>
     ```

     `<commit>` est le commit de `ar/<PPP>-<j>`. La branche de recherche a reçu au moins le
     commit de la vague `<PPP>` depuis : la fusion crée un commit de fusion, sans conflit,
     puisque ni `src`, ni `configs`, ni `third_party` n'ont changé (étape 2). Les autres
     candidats confirmés redeviennent des hypothèses à retester sur la nouvelle base ; un
     candidat non confirmé est écarté, et sa page d'expérience le dit.
9. Mettre à jour le wiki (skill wiki-okf, « Écrire après une vague »), puis commiter
   `results.tsv` et `wiki/` sur la branche de recherche (`git add results.tsv wiki`,
   `git commit -m "vague <NNN>"`). Supprimer les worktrees
   (`git worktree remove .worktrees/ar-<NNN>-<k>`) et garder les branches `ar/*`.

## Règles

- Un graph F1 se lit dans `results.tsv`, nulle part ailleurs. Ne jamais relancer un essai pour
  en améliorer le score : seule la confirmation d'un candidat le relance, une fois, à la
  graine 43.
- Les folds `test` et `ext_test` ne servent jamais dans la boucle.
- Un essai échoué reste dans `results.tsv` avec son état (tableau des échecs de slurm-trial).
- Ne rien pousser ni fusionner dans `main` : la branche de recherche attend la relecture
  humaine.
- Session sans personne au clavier (`sbatch/autoresearch_loop.sh`) : ne poser aucune question.
  Une commande refusée faute de règle d'autorisation est une limite, pas un obstacle à
  contourner par une autre commande : le noter dans `wiki/log.md` et s'arrêter.
