# EdgeRunner

Suivre la [feuille de route](ROADMAP.md) pour les essais sur BD ORTHO et BD TOPO. Le modèle
SAM-Road de référence est sur la branche `SAM-Road`. Les prérequis d'intégration de SAM-Road++
sont consignés dans [l'audit](docs/audit_phase1.md).

Les variantes peuvent modifier le modèle, les pertes, `data/augment.py` et la configuration
d'entraînement. Les labels, la constitution des folds, `configs/data.yaml` et le calcul des scores
font partie du protocole fixe décrit par `frozen.txt`. Exécuter
`sbatch/check_frozen.sh <essai> <base>` depuis le checkout de référence avant de comparer un essai.
`python sbatch/check_protocol.py config <config>` contrôle de même les clés de protocole de sa
configuration, que le job d'essai vérifie aussi.

Comparer les variantes sur un même nombre de pas et les mêmes patches du fold 0, au graph F1 à
5 m produit par `edgerunner.evaluate`. Réserver les folds `test` et `ext_test` au bilan final.
Utiliser `just test` pour vérifier les changements et `just smoke` pour contrôler un jeu de données.
