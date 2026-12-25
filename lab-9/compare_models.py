"""Does a bigger local model grade viva answers better?

One fixed question from Lab 7 (cells 19-20), three hand-written answers of
known quality, every installed chat model, three repeats each.
A good examiner should score strong > vague > off-topic, every time.
"""

import csv
import statistics as st
import time

import matplotlib.pyplot as plt

import examiner as ex

QUESTION = "Why does AlexNet put less of the dog heatmap inside the dog box than VGG-16?"
ANSWERS = {
    "strong": ("AlexNet's dog box share is 0.507 for bull mastiff against VGG-16's 0.631. "
               "Its last conv map is only 13x13 and it is an older, shallower, less accurate model, "
               "so the heatmap is coarser and spills outside the box."),
    "vague": "AlexNet is a worse model so its heatmap is not as good.",
    "off_topic": "Grad-CAM uses the gradients of the class score to weight feature maps.",
}
REPEATS = 3

_, sections = ex.parse_notebook(open("../lab-7/Grad_CAM_VGG16_AlexNet.ipynb", "rb").read())
section = next(s for s in sections if s.first_cell == 19)
models = [m["name"] for m in ex.list_chat_models()]

rows = []
for model in models:
    t0 = time.perf_counter()
    ex.client.generate(model=model, prompt="ok", options={"num_predict": 1})   # load into RAM
    load = time.perf_counter() - t0
    for kind, answer in ANSWERS.items():
        for rep in range(REPEATS):
            try:
                g = ex.grade(model, section, QUESTION, answer)
                rows.append({"model": model, "answer": kind, "repeat": rep,
                             "score": g["score"], "seconds": g["seconds"], "load_s": round(load, 1)})
            except RuntimeError as e:          # bad JSON twice: record it, don't hide it
                rows.append({"model": model, "answer": kind, "repeat": rep,
                             "score": "", "seconds": "", "load_s": round(load, 1)})
                print("FAILED", e)
            print(rows[-1])
    ex.client.generate(model=model, prompt="", keep_alive=0)   # free RAM for the next model

with open("outputs/model_comparison.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)

# ---------------------------------------------------------------- summary
print(f"\n{'model':<18}{'strong':>8}{'vague':>8}{'off':>8}{'order ok':>10}{'sec/grade':>11}{'load s':>8}")
summary = {}
for model in models:
    r = [x for x in rows if x["model"] == model and x["score"] != ""]
    mean = {k: st.mean([x["score"] for x in r if x["answer"] == k] or [float("nan")]) for k in ANSWERS}
    ok = sum(1 for rep in range(REPEATS)
             if all(any(x["answer"] == k and x["repeat"] == rep for x in r) for k in ANSWERS)
             and [x["score"] for x in r if x["repeat"] == rep and x["answer"] == "strong"][0]
             > [x["score"] for x in r if x["repeat"] == rep and x["answer"] == "vague"][0]
             > [x["score"] for x in r if x["repeat"] == rep and x["answer"] == "off_topic"][0])
    secs = st.mean([x["seconds"] for x in r])
    summary[model] = (mean, ok, secs)
    print(f"{model:<18}{mean['strong']:>8.1f}{mean['vague']:>8.1f}{mean['off_topic']:>8.1f}"
          f"{f'{ok}/{REPEATS}':>10}{secs:>11.1f}{r[0]['load_s']:>8.1f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2.2, 1]})
colors = {"strong": "#1F3A8A", "vague": "#8C9BBF", "off_topic": "#B3121F"}
w = 0.26
for i, k in enumerate(ANSWERS):
    a1.bar([j + (i - 1) * w for j in range(len(models))],
           [summary[m][0][k] for m in models], w, label=k.replace("_", "-"), color=colors[k])
a1.set_xticks(range(len(models)), models, rotation=15)
a1.set_ylabel("mean score / 10 (3 repeats)"); a1.set_ylim(0, 10.5)
a1.set_title("Scores given to three answers of known quality"); a1.legend(frameon=False)
a2.barh(models, [summary[m][2] for m in models], color="#39404D")
a2.set_xlabel("seconds per grade (model already loaded)"); a2.set_title("Grading time")
a2.invert_yaxis()
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("outputs/model_comparison.png", dpi=160)
print("saved outputs/model_comparison.csv and .png")
