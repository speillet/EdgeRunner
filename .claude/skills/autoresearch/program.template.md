# Programme de recherche

Gabarit : copier ce fichier en `program.md` à la racine du dépôt, puis le compléter. La skill
autoresearch le lit au début de chaque vague et s'arrête tant qu'une valeur de la phase 1 manque.

## Direction

<Axes à explorer en priorité, pistes exclues, idées à retester.>

## Vague

| Clé | Valeur |
| --- | --- |
| Branche de recherche | `research` |
| Essais par vague (K, témoin compris) | 4 |
| Budget : `steps` de chaque config | <phase 1> |
| Graine commune : `seed` de chaque config | 42 |
| Graph F1 de référence du témoin | <phase 1> |
| Seuil de bruit (graph F1) | <phase 1 : écart-type entre graines du témoin> |
| Matériel | 1 nœud × 3 A40 par essai |

## Plafonds

| Clé | Valeur |
| --- | --- |
| Jobs simultanés | 3 |
| Heures GPU par nuit | <à fixer> |
| Vagues par session | <à fixer> |
