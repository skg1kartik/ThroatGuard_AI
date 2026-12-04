ThroatGuard AI — Laryngeal-only webpage update

This update hides the Oral cavity and Histopathology pipeline options throughout the Streamlit interface. The webpage exposes only the Laryngeal pipeline, dataset and evaluation views.

It changes only the app/ presentation files. It does not delete or modify configs, datasets, checkpoints, model source code, training scripts, or existing results.

Install from the project root in PowerShell:
  Copy-Item .\app .\app_backup_laryngeal_only -Recurse
  Expand-Archive -Path .\ThroatGuard_Laryngeal_Only_UI.zip -DestinationPath . -Force

Run:
  .\venv\Scripts\python.exe -m streamlit run app\app.py

The app remains a research prototype and not a clinical diagnostic system.
