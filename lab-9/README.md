---
title: "Lab 9: Viva Examiner, an offline chatbot on Ollama"
---

# The idea

- Upload a lab notebook and a local model asks you viva questions about it.
- You type each answer, and the model marks it out of ten.
- Every mark cites the notebook cells it was checked against.
- After six questions, a marks sheet names the section to revise first.
- A second mode answers free questions about the notebook, like a normal chatbot.

# Why it has to be offline

- Lab notebooks and practice answers are your own unsubmitted work.
- Ollama runs the model on this laptop, so no text leaves the machine.
- It also works in a hall or hostel with no internet.

# How it works

- The browser talks to a Flask server on `127.0.0.1:5077`.
- Flask talks to Ollama on `127.0.0.1:11434` through the `ollama` Python package.
- `nbformat` splits the notebook into sections, one per markdown heading.
- Each section keeps markdown, code and text outputs, capped at 2,500 characters.
- Images are dropped, and each cell output is cut to 600 characters.
- One question uses one section, so a long notebook never overflows the model.
- The context window is set to 8,192 tokens, because Ollama truncates silently otherwise.
- Questions come from six evenly spaced sections, so late cells get asked too.
- Questions stream to the page token by token as newline-delimited JSON.
- Grades use Ollama's structured output, a JSON schema the model must fill.
- The schema makes the model write its own answer before it gives a score.
- Free questions pick the three sections sharing the most words with the query.

# Setup and run

- Install the packages with `pip install -r requirements.txt`.
- Start Ollama with `ollama serve`, then run `python app.py`.
- Open `http://127.0.0.1:5077` and choose a model and a notebook.
- Add `?seed=7` to the address to get the same questions every time.
- `python compare_models.py` reruns the model comparison on every installed chat model.
- `python take_screenshots.py` drives the app in Chrome and saves every screenshot.

# Demo

- The demo examines my own Lab 7 Grad-CAM notebook with `gemma4:e4b`.
- I wrote the answers myself from the notebook's printed outputs.
- One answer is vague on purpose, and one question is skipped.
- `gemma4:e4b` thinks silently first, then sends each question in one burst.
- So the streaming screenshot uses `qwen2.5:14b`, which writes token by token.

![Six models are installed; the embedding model is not a chat model.](screenshots/01_ollama_list.png)

![Only chat models appear in the picker; `nomic-embed-text` is filtered out.](screenshots/02_empty_model_list.png)

![`qwen2.5:14b` caught mid-question, with the timer still running.](screenshots/04_question_streaming.png)

![Lab 7 splits into 8 sections, and the rail lists the six picked.](screenshots/03_notebook_uploaded.png)

![A precise answer about the 0.631 dog-box score gets 8 out of 10.](screenshots/05_good_answer_graded.png)

![The vague answer "To get a baseline value" gets 3 out of 10.](screenshots/06_weak_answer_graded.png)

![The marks sheet averages 6.2 and sends me back to cells 16-17.](screenshots/09_marks_sheet.png)

![Ask mode answers a free question in 8.5 s and cites cells 10-11.](screenshots/07_ask_the_notebook.png)

![`ollama ps` shows the model held in GPU memory with an 8,192-token context.](screenshots/01b_ollama_ps.png)

![The browser only contacted 127.0.0.1:5077, and Flask only 127.0.0.1:11434.](screenshots/10_network_local_only.png)

# Small model against a better one

- Both screenshots show the same first answer, graded by two different models.
- `gemma4:e4b` gave it 8 and named the missing citation.
- `qwen2.5:0.5b` gave the correct answer 0 and called it "blank".
- The 0.5b model also asked a question about "training", which Lab 7 never does.

![gemma4:e4b marks the first answer.](screenshots/08_big_model_q1.png)

![qwen2.5:0.5b marks the same answer 0 out of 10.](screenshots/08_small_model_q1.png)

# Which model grades best

- I fixed one Lab 7 question and wrote three answers of known quality.
- The answers were strong, vague and off-topic, each graded three times by every model.
- A good grader should score strong above vague above off-topic every time.
- `qwen2.5:0.5b` averaged 3.3, 5.3 and 4.7, so its ranking was backwards.
- `gemma3:1b` scored 6.5, 3.0 and 3.0, and once returned broken JSON twice.
- `mistral-nemo:12b` scored 6.0, 6.0 and 6.7, ranking the off-topic answer highest.
- `qwen2.5:14b` scored 8.0, 5.0 and 5.0, so it could not separate vague from off-topic.
- `gemma4:e4b` scored 10.0, 3.0 and 1.0, the only clean ranking.
- Its one miss was a 3-3 tie between vague and off-topic in one repeat.
- It was also the slowest, at 26 seconds per grade against 0.8 for 0.5b.
- Size did not predict grading quality: the 12B and 14B models did worse.

![Mean scores and grading time for every installed chat model.](outputs/model_comparison.png)

# Problems found while building it

- The first grader gave 8 out of 10 to an answer about the wrong question.
- Asking for a reference answer first filled every field, but qwen2.5:14b stayed lenient.
- Switching the examiner to `gemma4:e4b` fixed the ranking, as the comparison shows.
- Early questions asked for the PyTorch version, which no examiner would ask.
- The prompt now bans setup trivia and prefers "why" questions.
- Small models can loop on JSON whitespace; one request hung over two minutes.
- Grades are now capped at 2,048 tokens, with a 180-second timeout.
- `gemma4:e4b` spent about 670 hidden "thinking" tokens on one grade.
- A 500-token cap therefore broke its grades, so the cap was raised.
- A CSS `display` rule overrode the `hidden` attribute, showing answer boxes too early.

# Limits

- Repeating the same six answers moved four marks by 2 to 4 points.
- Marks are a practice signal, not a fair grade to report.
- Keyword retrieval in Ask mode misses questions phrased with different words.
- The comparison used one question, so it ranks models only roughly.
- Sessions live in memory and vanish when the server restarts.

# Viva questions to expect

- Why split the notebook instead of sending the whole file?
- What does `num_ctx` control, and what happens if it is too small?
- How does structured output force valid JSON from a language model?
- Why does the reference answer come before the score in the schema?
- Why are questions sampled at 0.7 and grades at 0.2?
- What does `Q4_K_M` in `ollama show` mean for memory and quality?
- Why is the thinking model slower but more reliable?
- How do you know nothing left the laptop?
- How would `nomic-embed-text` improve the Ask mode retrieval?

# Files

- `app.py` holds the Flask routes for models, upload, question, grade, ask and summary.
- `examiner.py` holds notebook parsing, prompts, the grade schema and Ollama calls.
- `templates/` and `static/` hold the answer-booklet interface in plain HTML, CSS and JavaScript.
- `compare_models.py` writes `outputs/model_comparison.csv` and the chart.
- `take_screenshots.py` and `demo_answers.json` produce every image in `screenshots/`.
