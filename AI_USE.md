# AI-Use Statement

InternLM2.5-7B-chat and Gemma-2-27B-it are the models this project evaluates, not tools used to produce the work.

## Milestones 1 & 2
ChatGPT was used to brainstorm project rescoping ideas after assignment from Lee Language Lab project leads. Our team revised the M2 proposal ourselves.

Claude was used to help with dependency conflicts when trying to reproduce the LLMs results, using the error tracebacks and used package versions. We confirmed by using transformers 4.51.3 and sentencepiece 0.2.1 to work because the LLMs code fail on newer versions.

## Milestones 3 - 5
ChatGPT was used to suggest possible causes of the suspiciously high classical baseline scores compared to LLMs. One suggestion was the possibility of data artifacts, which helped guide our investigation where we found that the question at the end of each story leaked the answer. We addressed it with the question-ablation experiments in Milestones 4 and 5.

Claude was used to suggest the code structure of `run_question_ablation`, using our `run_baselines` function, which was written in the previous milestone, as the template. We wrote and reviewed the code and outputs.

Claude was used to suggest the code structure and template of `cluster_bootstrap_check.py` for the M5 robustness requirement. We wrote the code and reviewed its output in `cluster_bootstrap_check.csv`.

ChatGPT was used to suggest the figures style and code structure of `plot_style.py`. We wrote the code and verified the look ourselves.

Claude was used to organize our model runs and settings into an Experiment Log table for the report. We verified every row ourselves.

## Milestone 6

Claude was used to suggest the structure for the code that checks the regenerated results against the committed ones in `reproduce.py` (which runs our existing scripts in order). We reviewed and wrote the script ourselves. We also checked that every checked result file is reproduced exactly.
