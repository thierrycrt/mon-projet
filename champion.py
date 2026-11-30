# Exercice 4 (J8) : marquer le champion dans MLflow (description + tag), puis lire le commit à taguer
import mlflow

ARGUMENT = ("The 'baseLine mean3' baseline is the champion: MAE 9 kg, max error 37 kg"
            ", versus MAE 11 kg, worst error 68 kg for the best 'ridge feat mean' model "
            "and MAE 20 kg max error 173 kg for the worst 'tree deph3' model.")

runs = mlflow.search_runs(experiment_names=["J8 - benchmark"],
                          filter_string="tags.mlflow.runName = 'baseline mean3'",
                          order_by=["start_time DESC"])               # le plus récent si vous avez relancé
run = runs.iloc[0]

client = mlflow.MlflowClient()
client.set_tag(run.run_id, "mlflow.note.content", ARGUMENT)           # la « Description » du run dans mlflow ui
client.set_tag(run.run_id, "git_tag", "v0.1")                         # le pont vers le tag Git

print(f"Run champion : {run.run_id[:8]} · commit du benchmark : {run['params.git_commit']}")