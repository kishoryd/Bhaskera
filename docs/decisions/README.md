# Decision notes

One short note for each choice that shapes the code: what was chosen, why, and what it costs.

| Note | In one line |
|---|---|
| [1. Slurm and Ray](0001-slurm-and-ray.md) | Slurm gives the nodes, and Ray runs inside each job |
| [2. Cluster profiles](0002-cluster-profiles.md) | Facts about a cluster stay out of the code |
| [3. Check before the queue](0003-check-before-the-queue.md) | Find mistakes on the login node, and faulty nodes before training |
| [4. Restart after a node fault](0004-restart-after-a-node-fault.md) | Submit the job again without the faulty node |
| [5. Frozen weights stay in place](0005-frozen-weights-stay-in-place.md) | Prefer DDP and pipeline to FSDP for LoRA |
| [6. Checkpoints and adapters](0006-checkpoints-and-adapters.md) | Sharded files to continue a run, standard files to use the result |
| [7. MLflow in files](0007-mlflow-in-files.md) | No database for runs |
| [8. The dashboard](0008-dashboard.md) | One plain page that starts jobs through `submit.sh` |
| [9. Sharing models](0009-sharing-models.md) | One gateway with API keys in front of vLLM |
| [10. Dated releases](0010-dated-releases.md) | The version stays 1.0.0, and only tested builds are installed |

Notes 1 to 9 were written in December 2026, for choices that were already in the code.

## Add a note

Write one when a pull request makes a choice that is hard to undo, or that someone will question later. Copy an existing
note, give it the next number and add it to the table. Keep it under a page.

When a choice changes, write a new note and add a line at the top of the old one that points to it. Don't rewrite or
delete the old note.
