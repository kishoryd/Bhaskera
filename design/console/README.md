# New console design (v1.0.1 preview)

This is a proposed new look for the ExaAI dashboard. It's here for the team to try out before anything changes in the real dashboard. Nothing on this branch is installed on the cluster.

The page is a mock-up. All the jobs, numbers and logs are invented, and only the Jobs page is built. The other menu items are placeholders.

## Open it

On PARAM Rudra a copy is in `~/exaai-console-preview` for the `dlapp` and `cdacapp01` accounts. `HOW-TO-OPEN.txt` there gives the one ssh command that serves it and opens a tunnel to it.

On your own machine:

Open `index.html` in Chrome, Edge or Firefox on a desktop or laptop. It needs no server and no internet access, because the fonts are in the `fonts` folder.

If you're working on the cluster, copy the folder to your machine first:

```
scp -r -P 4422 <user>@<login-node>:<path-to-repo>/design/console ./exaai-console
```

The page is built for desktop screens, 1024 px wide or more.

## Things to try

- Click a job row to open its details. Switch jobs with the arrow keys or with `j` and `k`, and close the panel with `Esc`.
- Open a job of each kind and see whether the details panel shows what you'd want: fine-tuning, continued pretraining, distillation, data cleaning, evaluation, endpoint and agent evaluation.
- Use the status tabs, the search box, the Kind filter and the column sorting.
- Tick a few rows to see the bar for acting on several jobs at once.
- Open the New job menu. Check whether every job type you expect is there, and whether the grouping makes sense.
- Expand and collapse the groups in the left menu.
- Switch between light and dark with the moon/sun button.
- Press `/` to jump to the search box.

## What we'd like to hear

- Anything that's hard to find, or that takes more clicks than it should.
- Information you'd look for on a job that's missing, or something shown that you'd never use.
- Wording that isn't clear.
- Whether the menu has room for what's planned next: continued pretraining, distillation, data cleaning and agents.

Send your notes to the ExaAI team, or open an issue that links to this branch.

## What's in the folder

- `index.html`: the page.
- `logo/mark.svg` and `logo/mark-dark.svg`: the new logo mark, for light and dark backgrounds.
- `fonts/`: IBM Plex Sans and IBM Plex Mono, under the SIL Open Font License (`fonts/OFL.txt`).
