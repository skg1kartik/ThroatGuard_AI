THROATGUARD AI — WEB APP UPGRADE
=================================

This patch updates ONLY the `app/` directory. It does not contain or overwrite:
- trained checkpoints
- raw datasets
- training splits
- evaluation CSVs or prediction files
- model source code

WHAT CHANGED
------------
1. Added a Research Results page to the navigation.
2. The Research Results page reads the original evaluation tables from:
   results/metrics/laryngeal_test_model_comparison.csv
   results/metrics/laryngeal_val_model_comparison.csv
   results/metrics/laryngeal_best_validated.json
3. It reads the separate three-fold follow-up results from:
   results/laryngeal_cv/combined/cross_validation_mean_std.csv
   results/laryngeal_cv/combined/all_fold_results.csv
   results/laryngeal_cv/combined/protocol.json
4. It plots fold-wise CV metrics and fold-by-fold results.
5. It displays actual saved original evaluation confusion matrices, ROC/PR curves
   and calibration diagrams when those files exist under results/.
6. Home page shows experiment summary KPIs.
7. About page now reflects the laryngeal dataset and the project's actual
   limitations, including prior FOLD 3 exposure before the follow-up CV.
8. Image analysis defaults to the laryngeal domain.
9. PowerShell workflow commands use the active Python interpreter rather than
   assuming a `.venv` directory.

INSTALL
-------
1. Copy this ZIP into the project root:
   D:\ThroatGuard_AI_All_Three_Datasets_Updated\ThroatGuard_Training
2. In PowerShell, from that project root, run:
   Expand-Archive -Path .\ThroatGuard_AI_Webpage_Upgrade.zip -DestinationPath . -Force
3. Keep your existing `(venv)` active and launch:
   python -m streamlit run app\app.py
4. Open the Local URL printed by Streamlit, usually:
   http://localhost:8501

IMPORTANT
---------
- The patch assumes the project uses the uploaded source layout:
  app/app.py, app/tg_ui/, src/, configs/, scripts/, results/.
- It expects your original evaluation CSVs and CV CSVs to remain in the paths above.
- The original evaluation and three-fold CV are shown separately. The follow-up CV
  page explicitly discloses that the original FOLD 3 test results were previously
  inspected.
- ROC/PR curves and confusion matrices are displayed only if the original
  evaluation script has saved the corresponding PNG files. No curve data is
  fabricated from AUC summary values.
- The app is a research prototype, not a clinical diagnostic system.

VALIDATION
----------
All modified Python files passed Python syntax compilation in the build step.
The app was not launched against the user's local Windows checkpoints in this
environment; run it locally and share any traceback if a runtime adjustment is
needed.
