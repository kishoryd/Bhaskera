# Security

ExaAI runs on shared clusters, where other people log in to the same machines.

## What is kept private

- The dashboard, MLflow, the Ray Dashboard, Prometheus, Grafana and the chat server listen only on `127.0.0.1`.
  You reach them through your own SSH tunnel.
- The dashboard and the chat server accept connections only from the user who started them.
- The Start and Cancel buttons send a form, never a command. Cancel works only on your own ExaAI jobs.
- Job logs on the dashboard are only those of your own jobs.

## What it assumes

- The nodes of a job are not shared with other users.
- Recipes and cluster profiles are your own files.

## Things to know

- `model.trust_remote_code: true` runs the model's own Python code with your rights. Use it only for models you trust.
- Checkpoints, logs and MLflow runs use your normal file permissions. Keep sensitive data in a folder only you can read.
- Exported adapters and models are not signed.

## Reporting a problem

Open a private security advisory on GitHub (Security tab). Please do not post details in a public issue until a fix is
out.
