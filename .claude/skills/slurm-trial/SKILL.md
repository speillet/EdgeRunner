---
name: slurm-trial
description: Soumet des essais EdgeRunner sur Slurm (un commit et sa config d'entraînement par job), attend la vague, relève les scores vérifiés dans results.tsv et classe les échecs. À utiliser depuis la skill autoresearch, ou pour lancer, reprendre ou relever des essais à la main.
---

# Essais sur Slurm

Un essai est un commit et sa config d'entraînement, le `configs/train.yaml` de ce commit. Le job
`sbatch/trial.slurm` déballe leur archive dans `$DS/runs/<job_id>/trial`, entraîne `steps` pas
sur 1 nœud × 3 A40, puis score le fold 0 dans `$DS/runs/<job_id>/metrics.json`. Seul
`trial_results.py` lit ce score, après en avoir vérifié la provenance.

Avant la première soumission d'une session, depuis le checkout de référence dans /home :

- `git status` est propre et le checkout est sur la base de la vague : `submit.sh` copie cet
  arbre comme infrastructure des jobs ;
- les sous-modules sont initialisés (`just submodules`) ;
- `DS` et `CONDA_ENV` sont ceux de `sbatch/common.sh` ou de `.env` ;
- Claude Code a été lancé avec l'env conda `$CONDA_ENV` activé. `python` est alors le Python 3.12
  de l'env, nécessaire à `trial_snapshot.py`. Les règles d'autorisation de
  `.claude/settings.json` portent sur `python sbatch/…` : écrire les commandes sous cette forme ;
- `WAIT_WAVE_TIMEOUT_SECONDS` vaut 540 au plus. Une commande de Claude Code s'arrête au bout de
  10 min, en arrière-plan comme au premier plan dans une session `claude -p`.
  `sbatch/autoresearch_loop.sh` le fixe ; en interactif, l'exporter avant de lancer `claude`.

## Soumettre un essai

1. Protocole, puis archive. `check_protocol.py` refuse une config qui change une clé de protocole
   (`program.md`, « Pistes exclues ») ; le job la refuserait aussi, mais après l'attente et la
   copie des données. L'archive refuse un commit qui touche aux chemins figés, et le dossier ne
   doit pas exister :

   ```bash
   python sbatch/check_protocol.py config .worktrees/ar-<NNN>-<k>/configs/train.yaml
   python sbatch/trial_snapshot.py prepare <base> <commit> .worktrees/ar-<NNN>-<k>/configs/train.yaml $DS/trials/<NNN>-<k>-<slug>
   ```

   `<base>` est le commit de référence de la vague, `.worktrees/ar-<NNN>-<k>` le worktree propre
   de l'essai. Pour le témoin, `<commit>` est `<base>` et la config `configs/train.yaml`, celle
   de la base ; dans une vague de confirmation, le témoin a son worktree, dont le commit ne
   change que `seed` (skill autoresearch, étape 3).

   `<slug>` nomme ce que l'essai change et donne son nom au job : `007-2-cldice` à la graine 42
   devient `42-cldice`. `squeue` n'affiche que 8 caractères : choisir un slug court, sans accent,
   distinct des autres essais de la vague dès ses 5 premiers caractères (`temoin` pour le témoin).
2. Soumission :

   ```bash
   bash sbatch/submit.sh trial $DS/trials/<NNN>-<k>-<slug>
   ```

   Relever `<id>` dans « Submitted batch job <id> ». La limite est de 6 h ; pour un budget plus
   long, préfixer la commande de `SBATCH_TIMELIMIT=HH:MM:SS`, en interactif seulement : une
   règle d'autorisation ne couvre pas forcément ce préfixe. N'ajouter aucun `key=value` après
   l'archive : les réglages d'un essai vivent dans sa config, dont l'empreinte est vérifiée.
3. Enregistrement, aussitôt :

   ```bash
   python sbatch/trial_results.py record <id> $DS/trials/<NNN>-<k>-<slug>/manifest.json <steps>
   ```

   `<steps>` est la clé `steps` de la config de l'essai.

## Attendre et relever

```bash
python sbatch/trial_results.py pending
sbatch/wait_wave.sh <id> <id> ... > .waves/<NNN>.tsv
python sbatch/trial_results.py collect .waves/<NNN>.tsv $DS/runs
```

- Le TSV de la vague va dans `.waves/`, ignoré par git, que `sbatch/autoresearch_loop.sh` crée
  (à la main : `mkdir -p .waves`). Pas sur le store : en mode `dontAsk`, une redirection hors du
  checkout est une écriture de fichier, refusée faute de règle `Edit`.
- Attendre avec `wait_wave.sh` seul, jamais de `squeue` en boucle.
- Code 124 : la vague tourne encore au bout de `WAIT_WAVE_TIMEOUT_SECONDS` (une vague dure
  environ une heure), et le TSV est vide : ne pas collecter. En interactif, relancer
  `wait_wave.sh` sur les jobs de `pending`. Sous `sbatch/autoresearch_loop.sh`, terminer
  l'appel : le suivant reprendra l'attente.
- Code 2 : comptabilité Slurm indisponible, réessayer plus tard.
- `collect` écrit l'état final et le graph F1 dans `results.tsv`. Il refuse un `metrics.json` dont
  le commit, l'empreinte de config, le nombre de pas ou le protocole ne correspond pas. Ne
  jamais saisir ni corriger un score à la main.
- Dans une session neuve, `python sbatch/trial_results.py pending` liste les jobs sans état final :
  reprendre à l'attente.

## Classer les échecs

Un échec n'est pas un graph F1 nul : `results.tsv` garde l'état Slurm et `NA`. Le journal du
job est `logs/trial_<id>.out` dans le checkout de référence.

| État | Cause probable | Suite |
| --- | --- | --- |
| `FAILED`, avec des lignes `protocol:` dans le journal | l'essai sort du protocole : une clé de sa config, ou les patches de son score, alors renommé `metrics.rejected.json` | pas un résultat : ne pas resoumettre, ne pas lire ce score, noter l'hypothèse comme hors protocole |
| `FAILED` | erreur de l'essai ou de l'infrastructure | lire le journal : une erreur du code de l'essai est un résultat ; une erreur d'infrastructure se corrige, puis l'archive se resoumet |
| `OUT_OF_MEMORY` | la variante dépasse la mémoire | résultat de l'essai, à noter dans le wiki s'il apprend quelque chose |
| `TIMEOUT` | le job a épuisé ses 3 remises en file, ou le score final a dépassé la limite (un job trop long se remet seul en file et reprend de son checkpoint) | lire le journal ; resoumettre avec `SBATCH_TIMELIMIT` si le nombre de pas le justifie |
| `CANCELLED`, `PREEMPTED`, `NODE_FAIL` | le cluster | resoumettre la même archive : nouveau job, nouvel enregistrement |

Annuler un job : `scancel <id>`, puis le relever comme les autres (état `CANCELLED`).
