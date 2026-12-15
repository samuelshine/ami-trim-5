# ETE Part 2: Delivery robot in a cold-storage digital twin

- `2547149_ETE2_AMI.ipynb` - the notebook, with Q2 (i) to (iv), and `2547149_ETE2_AMI.pdf`, its PDF export.
  - The twin is a custom Gymnasium environment, `WarehouseTwin`: +1 at the door, -1 in a drain hole, -0.01 per move, 100-move limit, and an `update(layout, time)` method for the 10:00 change.
  - The design was compared over 10 seeds against Gymnasium's real `FrozenLake-v1` on the same map. FrozenLake and the twin with FrozenLake's rewards learn identical Q-tables. Median runs to 100% test success were 950 for FrozenLake (1 seed never got there), 325 with the hole penalty, and 165 with the hole penalty plus the move cost.
  - Q2 (i) shows all 2,000 trial runs: outcome per block of 100, return per run, Q-value heatmaps at six points in training, update size, and a step-size sweep (0.1, 0.5, 0.8, 1.0).
  - Q2 (i): tabular Q-learning reaches 100% of 100 greedy tests at run 200, on the 14-move shortest route.
  - Q2 (ii): the 09:00 robot scores 0% on the 10:00 twin (all 100 runs time out at the old door). Over 10 seeds, adapting from the old Q-table needs a mean of 54.7 runs to reach 100%, against 31.5 from scratch. With exploration starting at 0.1, adapting needs 23.6. The new route is Right x7.
  - Q2 (iii): an operator assistant on `gemma4:e4b` through Ollama, offline. Python builds the twin state and withholds the route when data is over 5 minutes old. The prompt and all four answers are printed.
  - Q2 (iv): staleness is enforced in code. With the gate off, `qwen2.5:0.5b` called the 10:09 twin "safe to send".
- `twin_assistant.py` - the assistant module. The notebook writes it with `%%writefile`, and the UI imports it.
- `operator_ui/` - a Flask page for the assistant on port 5078. See its README for how to run it and the screenshots.
- `outputs/` - the learned routes, plus every prompt and answer as JSON.
- A full run takes about 3.5 minutes with Ollama running.
