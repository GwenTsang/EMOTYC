# EMOTYC — Évaluation et Analyse d'Erreurs du modèle

Pipeline d'évaluation, d'analyse d'erreurs et de vérification de cohérence du modèle [EMOTYC](https://huggingface.co/TextToKids/CamemBERT-base-EmoTextToKids) sur le corpus [CyberAgression-Large](https://github.com/aollagnier/CyberAgression-Large), un corpus demessages de cyberharcèlement en français rédigés par des jeunes entre 11 et 18 ans.1. Imports et packaging cassés

     C’est le problème numéro 1. Depuis la racine, des commandes naturelles comme python inference/predict_xlsx.py --help échouent à cause de
     from EMOTYC.common.common dans inference/predict_xlsx.py:12.
     Il faut choisir une convention unique :
      - soit un vrai package EMOTYC lancé depuis le parent avec python -m EMOTYC...,
      - soit des modules lançables depuis la racine sans dépendre du nom du dossier parent,
      - idéalement avec un pyproject.toml.

  2. Migration Git non finalisée

     Git voit l’ancien code comme supprimé (emotyc_eval/, Scripts_experiments/) et le nouveau comme non suivi (eval/, experiments/, inference/).
     Tant que ce n’est pas stabilisé, on ne sait pas si la nouvelle structure est volontaire, complète, ou temporaire.
     À faire : valider la nouvelle arborescence, ajouter les nouveaux fichiers, supprimer proprement les anciens, ou restaurer ce qui manque.

  3. Conventions d’import contradictoires

     Certains fichiers mélangent imports package-level et imports locaux. Exemple : inference/pipeline.py:23 importe EMOTYC.inference..., puis
     inference/pipeline.py:32 importe eval.sanity_check.
     Ça rend les scripts dépendants du répertoire de lancement et du PYTHONPATH.

  4. Documentation obsolète

     Documentation/eval_migration.md:8 parle encore du package emotyc_eval/, qui a été supprimé dans l’état courant. Le README est maintenant
     quasi vide.
     Tant que la doc ne reflète pas les commandes réelles, le dépôt n’est pas utilisable par quelqu’un d’autre.

  5. Scripts expérimentaux qui exécutent du travail à l’import

     experiments/distribution_analysis.py:56 lit directement des fichiers au niveau global. Même --help peut échouer si les fichiers attendus
     n’existent pas.
     Il faut déplacer ça dans un main() avec argparse.

  Ordre recommandé : d’abord packaging/imports, ensuite migration Git, ensuite doc, puis nettoyage des scripts expérimentaux. Sans les deux
  premiers, le reste reste fragile.