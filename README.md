# ami-trim-5

Lab submissions for the MCA trimester 5 course at Christ University.

## Lab 1: Q-learning with an epsilon-greedy policy

- `Q_Learning_Epsilon_Greedy.ipynb` - the lab notebook. Trains a tabular Q-learning agent on Gymnasium's `Taxi-v4` (500 discrete states, 6 discrete actions, deterministic transitions, non-continuous) across five training budgets (500, 1000, 2000, 5000, 10000 episodes), with an epsilon-greedy policy that starts fully exploratory and decays toward a small exploration floor. Records per-episode reward, plots cumulative reward and a 100-episode moving average, tests each learned policy for 100 greedy episodes, and visualises the environment and the extracted policy.
- `Q_Learning_Epsilon_Greedy.pdf` - a rendered PDF export of the executed notebook.

## Lab 2: CNN feature extraction and LeNet-5 classification (`lab-2/`)

- `CNN_Latent_Features.ipynb` - the lab notebook, in TensorFlow/Keras.
  - Part A1: a PneumoniaMNIST chest X-ray and a BreastMNIST breast ultrasound (both grayscale) go through the same small CNN. Conv1 holds 8 hand-written kernels from [setosa.io/ev/image-kernels](https://setosa.io/ev/image-kernels/) (blur, sharpen, emboss, outline, four Sobels). Conv2 and Conv3 are built-in `Conv2D` layers with 16 and 32 filters, and a Dense layer gives a 64-D latent vector. The two modalities are then compared filter by filter and by latent-vector similarity.
  - Part A2: an RGB cat photo (`skimage.data.chelsea`) goes through 8 hand-written filters (Sobel edges, Gabor textures, blob shapes) and through pretrained VGG16, whose global-average-pooled output is a 512-D latent vector.
  - Part B: LeNet-5 on MNIST (padded to 32x32, 55k/5k/10k train/val/test). Seven hyperparameters are swept one at a time from a baseline, each with 3 seeds and 10 epochs: learning rate, batch size, activation, pooling, optimizer, dropout, and learned vs user-defined (frozen) C1 filters. The best model scores 98.99% on the test set, and its 84-D F6 latent is compared with raw pixels.
  - Overfitting check: 5-fold CV on the training set, keeping the setting within 1 point of the best CV accuracy that has the smallest train-CV gap. This cuts the forest's gap from 3.7 to 2.4 points and the text model's from 8.3 to 5.2 points.
  - Complexity element: convolution, ReLU and max pooling are written by hand in NumPy and checked against TensorFlow's built-ins at every step, including VGG16's first-layer weights and the trained LeNet-5's C1.
  - Shows every filter, the feature maps after each conv and pool layer, all three architectures, the flattened features, the latent vectors, and a side-by-side view of edge, texture, shape, part and semantic features.
- `CNN_Latent_Features.pdf` - a PDF export of the executed notebook.
- `Pixel to Latent Representation.ipynb` - the base code the lab builds on.
- `outputs/` - the three latent vectors (X-ray, ultrasound, cat) as CSV.
- The PneumoniaMNIST (214 MB) and BreastMNIST (31 MB) files are not in the repo, and the notebook downloads them into `lab-2/data/` on first run (MNIST comes through Keras). A full run takes about 20 minutes, most of it the LeNet-5 sweep.

## Lab 3: Text to a flattened latent vector (`lab-3/`)

- `Text_Latent_Representation.ipynb` - the lab notebook, in TensorFlow/Keras.
  - Part A covers the 8 tasks on five customer reviews: cleaning, a 16-word vocabulary (18 IDs with `<PAD>` = 0 and `<OOV>` = 1), token sequences, post-padding to 7, an 18 x 8 embedding trained on sentiment, the 5 x 7 x 8 embedding tensor, one 56-D flattened vector per review, and 2-D PCA of the words and the reviews.
  - Every stage is written by hand and checked against the Keras built-in (`TextVectorization`, `pad_sequences`, `Embedding`, `Flatten`), and each step ends with an `assert`.
  - Part B (self-learning): the findings re-checked over 5 seeds, Flatten vs average pooling (average pooling puts 99.9% of the learned change on one axis), a NumPy skip-gram word2vec with gradient checking (it puts "love" next to "dislike" with no labels), and unseen reviews with out-of-vocabulary words and negation.
  - Ends with a checklist that maps each task to the expected output it verified.
- `Text_Latent_Representation.pdf` - a PDF export of the executed notebook.
- `outputs/flattened_vectors.csv` - the five 56-D flattened review vectors.

## Lab 4: Character-level language model with an RNN (`lab-4/`)

- `Char_RNN_Language_Model.ipynb` - the lab notebook, in TensorFlow/Keras.
  - Trains on the first 79 of Shakespeare's Sonnets (`data/shakespeare_sonnets.txt`, 48.8 KB, Project Gutenberg #1041), lower-cased to a 36-character vocabulary.
  - Covers the 7 tasks: load the text, char-to-index and index-to-char maps, 40-character one-hot windows that predict the 41st (step 1, last 10% held out by position), `SimpleRNN(256, return_sequences=True)` -> `SimpleRNN(256)` -> softmax, training with early stopping, a temperature-sampling generator, and generation at four temperatures.
  - The generated text is checked against the training text with four numbers: real-word rate, character-distribution gap (Jensen-Shannon), mean line length, and the longest run copied from training. The same checks are run on an untrained model and on real held-out text for comparison.
  - Validation loss is 1.797 (perplexity 6.0, against 20.0 for a frequency-only guess), and at T = 0.5, 77% of generated words are real while no more than about 15 characters are copied in a row.
  - Part B (self-learning, 3 seeds each): step 3 vs step 1 windows (2.152 vs 1.776) and SimpleRNN vs LSTM (1.776 vs 1.669).
- `Char_RNN_Language_Model.pdf` - a PDF export of the executed notebook.
- `outputs/generated_samples.txt` - the generated samples at each temperature.
- A full run takes about 20 minutes on CPU, mostly Part B.

## Lab 5: Sparse autoencoder on CIFAR-10 (`lab-5/`)

- `Sparse_Autoencoder_CIFAR10.ipynb` - the lab notebook, in PyTorch.
  - Adapts `SparseAutoencoder` from [IParraMartin/Sparse-Autoencoder `sae.py`](https://github.com/IParraMartin/Sparse-Autoencoder/blob/main/sae.py): Sigmoid encoder, Tanh decoder, MSE + lambda x KL(rho || rho_hat) sparsity penalty with rho = 0.05.
  - CIFAR-10 images are normalised to [-1, 1] to match the Tanh output (the MNIST normalisation in `sae.py` gives [-0.42, 2.82]) and flattened to 3072 values. The model is 3072 -> 1024 -> 3072 with 6.3M parameters.
  - Trained for 20 epochs (batch 128, Adam 1e-3, gradient clipping 1.0). Test MSE is 0.0107 (25.7 dB PSNR) against 0.2471 for predicting the mean image.
  - Sparsity sweep (lambda 0 to 1e-2, 3 seeds each): test MSE rises from 0.0079 to 0.0245 while mean activation falls from 0.458 to 0.054, and the decoder weights change from noise to smooth scene templates.
  - Part B (self-learning): a VAE (z = 128) vs a plain autoencoder with the same layers. The VAE reconstructs worse (MSE 0.0402 vs 0.0231) but can generate new images from N(0, I) and interpolates smoothly.
- `Sparse_Autoencoder_CIFAR10.pdf` - a PDF export of the executed notebook.
- `outputs/sparsity_sweep.csv` - every sweep run (lambda, seed, MSE, sparsity measures).
- CIFAR-10 (170 MB) is not in the repo; torchvision downloads it into `lab-5/data/` on first run. A full run takes about 17 minutes on CPU.

## Lab 6A: Explaining predictions with LIME (`lab-6-a/`)

- `LIME_Explanations.ipynb` - the lab notebook, with LIME on three data types.
  - Part A (tabular): Breast Cancer Wisconsin, Random Forest (200 trees, depth 3, min leaf 3). Accuracy 95.6%, malignant precision 95.1%, recall 92.9%. `LimeTabularExplainer` explains one malignant test case; the top features are worst area, worst perimeter and worst radius, and worst concave points opposes.
  - Part B (text): IMDb reviews from `keras.datasets`, TF-IDF (1-2 grams) + Logistic Regression (C = 1), 89.9% test accuracy. `LimeTextExplainer` picks out "hilarious" and "true"; removing them drops P(positive) from 0.848 to 0.787, against 0.841 when two random words are removed.
  - Part C (image): pretrained MobileNetV2 on one image (TensorFlow's yellow Labrador example photo), top-1 Labrador_retriever at 0.53. `LimeImageExplainer` with quickshift superpixels: the head and body support the class, the grass and legs oppose it. Masking the top 3 LIME superpixels drops the probability to 0.01, against 0.44 for 3 random ones.
  - Overfitting check: 5-fold CV on the training set, keeping the setting within 1 point of the best CV accuracy that has the smallest train-CV gap. This cuts the forest's gap from 3.7 to 2.4 points and the text model's from 8.3 to 5.2 points.
  - Complexity element: careful data processing. Train-only outlier clipping and a stratified split (A), HTML/symbol cleaning, duplicate removal and train/test leak removal (B), centre-crop and anti-aliased resize (C).
  - Image part follows the [Packt Chapter 05 LIME image notebook](https://github.com/PacktPublishing/Applied-Machine-Learning-Explainability-Techniques/blob/main/Chapter05/LIME_with_image_data.ipynb).
- `LIME_Explanations.pdf` - a PDF export of the executed notebook.
- `outputs/` - the tabular top-5 features and the image masking results as CSV.
- A full run takes about 3 minutes on CPU, mostly the text cross-validation; IMDb, the dog image and the MobileNetV2 weights download through Keras on first run.

## Lab 6B: Explaining a breast cancer classifier with SHAP (`lab-6-b/`)

- `SHAP_Explanations.ipynb` - the lab notebook, using SHAP 0.54 and XGBoost.
  - Same data, split and preprocessing as Lab 6A (Breast Cancer Wisconsin, 455/114 stratified, train-only 1-99% clipping). Labels are flipped so 1 = malignant and every SHAP value pushes towards malignant.
  - Logistic regression, random forest and XGBoost are tuned with repeated 5-fold CV (5 x 3) and the Lab 6A overfitting rule. CV accuracy is 97.8%, 95.5% and 96.8%. XGBoost (depth 3) is explained with `TreeExplainer`; logistic regression stays as a baseline and scores higher on the test set (97.4% vs 95.6%).
  - `TreeExplainer` uses interventional SHAP on the raw log-odds with all 455 training rows as background. Passing the data directly is silently cut to 100 rows, so the notebook uses `shap.maskers.Independent(..., max_samples=455)`. Base value plus SHAP values matches the model's log-odds to 1.75e-06.
  - Local: waterfall plots for test row 21 (the same tumour Lab 6A's LIME explained; both methods put worst perimeter/area/radius for malignant and worst concave points 0.082 against) and for row 35, a cancer missed at P = 0.488.
  - Global: beeswarm, mean |SHAP| bar plot (Spearman 0.906 with XGBoost gain importance) and a bar plot by predicted class.
  - Complexity element, four checks on the explanations: logistic regression SHAP computed by hand (coefficient x distance from the mean) matches the library exactly; a clustered bar plot (`shap.utils.hclust`) for the 25 feature pairs with |r| > 0.9; removing row 21's top 5 SHAP features drops P(malignant) from 0.882 to 0.293, against 0.835 for 5 random ones; retraining on the top 5 SHAP features keeps 96.3% CV, against 93.0% for random 5 and 90.3% for the bottom 5.
- `SHAP_Explanations.pdf` - a PDF export of the executed notebook.
- `outputs/` - global SHAP importance with gain ranks, and the local removal results, as CSV.
- A full run takes under a minute on CPU.

## Lab 7: Grad-CAM on pretrained CNNs (`lab-7/`)

- `Grad_CAM_VGG16_AlexNet.ipynb` - the lab notebook, in PyTorch.
  - One image, `data/both.png` from [jacobgil/pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) (a bulldog above a tabby). VGG-16 predicts bull mastiff at 0.491; the best cat class, tiger cat, gets 0.004.
  - Grad-CAM is written from scratch with a forward hook and a tensor gradient hook on the last conv ReLU (512 x 14 x 14). It matches the `pytorch-grad-cam` library with correlation 1.000000 (max difference 2.4e-07).
  - Hand-drawn dog and cat boxes turn each heatmap into a share of its mass. A uniform map gives 0.214 (dog) and 0.370 (cat); the bull mastiff map puts 0.631 on the dog.
  - Experiment 1 (class): targeting tiger cat moves the map onto the cat, with the cat-box share going from 0.149 to 0.620.
  - Experiment 2 (model): AlexNet predicts Rhodesian ridgeback. For the same two classes its maps land on the same animals (correlation about 0.58 with VGG-16), but its tiger cat map leaks onto the dog.
  - Experiment 3 (layer): conv2_2, conv3_3, conv4_3 and conv5_3 give dog-box shares of 0.192, 0.182, 0.300 and 0.631; only conv5_3 separates dog from cat (correlation -0.348).
- `Grad_CAM_VGG16_AlexNet.pdf` - a PDF export of the executed notebook.
- `outputs/` - the overlay figures for the predicted class and each experiment.
- A full run takes under a minute on CPU; the VGG-16 (528 MB) and AlexNet (233 MB) weights download through torchvision on first run.

## Lab 8: Transfer learning with MobileNetV2 (`lab-8/`)

- `Transfer_Learning_MobileNetV2.ipynb` - the lab notebook, in TensorFlow/Keras.
  - Dataset: PyTorch's Hymenoptera (ants vs bees). The given train/val folders are pooled, one placeholder file (`imageNotFound.gif`) is dropped, leaving 397 images (193 ants, 204 bees), then re-split 70:15:15 with stratification (277/60/60).
  - Images are resized to 96 x 96 and scaled to [-1, 1] with `mobilenet_v2.preprocess_input`. MobileNetV2 (ImageNet, `include_top=False`) is frozen, followed by GAP and `Dense(2, softmax)` with sparse categorical cross-entropy: 2,562 trainable out of 2,260,546 parameters.
  - Adam (lr 0.001), 5 epochs, 2.8 s: train 95.0%, validation 93.3%, test accuracy 95.0% (macro precision 0.953, recall 0.952, F1 0.950). All 3 test errors are bees called ants. Five test images are shown with actual class, prediction and confidence.
  - Complexity 1 (3 seeds): ImageNet weights give 95.0% test accuracy; random frozen weights give 51.7%, the bee share, because the random body shrinks its features to about 1e-12.
  - Complexity 2 (3 seeds): after head training, the last 0/10/30/60/100/154 layers are fine-tuned at lr 0.0001 with BatchNorm frozen. Test accuracy goes 95.6, 95.6, 93.3, 92.2, 90.6, 87.2% while trainable parameters rise to 2.19M and time doubles, so more unfrozen layers did not help.
  - Complexity 3 (3 seeds, 10 epochs): heads from GAP > 2 up to GAP > 1024 > 512 > 256 > 2 all land between 93.3% and 96.1% test accuracy; the deepest head ends with validation loss 0.26 against 0.14 for one hidden layer, and dropout 0.5 does not fix it.
  - Ends with a 14-item checklist that asserts every task against the real results.
- `Transfer_Learning_MobileNetV2.pdf` - a PDF export of the executed notebook.
- `outputs/` - the figures and the full MobileNetV2 layer summary.
- The dataset (about 92 MB with the zip) is not in the repo; the notebook downloads it into `lab-8/data/` on first run. A full run takes about 3 minutes on CPU.

## Lab 9: Viva Examiner, an offline chatbot on Ollama (`lab-9/`)

- `app.py` and `examiner.py` - a Flask chatbot that runs on local Ollama models only. Upload a lab notebook (`.ipynb`); it is split into sections of at most 2,500 characters, the model asks one viva question per section, and each typed answer is graded out of 10 through a JSON-schema structured output that cites the cells it was checked against. An "Ask the notebook" mode answers free questions using keyword retrieval over the sections. The model is switchable among every installed chat model.
- `templates/`, `static/` - the answer-booklet interface (plain HTML, CSS and JavaScript, streamed tokens, no CDN).
- `compare_models.py` - five local models grade one fixed Lab 7 question's strong, vague and off-topic answers 3 times each. Only `gemma4:e4b` ranks them cleanly (10.0 / 3.0 / 1.0) at 26 s per grade; `qwen2.5:14b` cannot separate vague from off-topic (5.0 / 5.0), and `mistral-nemo:12b` scores the off-topic answer highest.
- `take_screenshots.py` + `demo_answers.json` - drive the real app in Chrome with Playwright and save every screenshot; the run asserts the browser only contacted `127.0.0.1:5077`.
- `README.md` / `Viva_Examiner_Report.pdf` - the short report: idea, design, demo screenshots, model comparison, problems fixed, limits and likely viva questions.

## ETE Part 1: Fashion-MNIST returns router (`ete-1/`)

- `2547149_ETE1_AMI.ipynb` - the ETE notebook, in TensorFlow/Keras.
  - A Keras CNN is trained on the first 2,000 training images of the six apparel classes. It reaches 86.93% apparel test accuracy (5216 / 6000). T-shirt/top and Shirt are the most confused pair, with 225 errors.
  - Out-of-distribution routing uses the Mahalanobis distance on the 128-D embedding, with the threshold set at the 95th percentile of held-out apparel scores. It catches 72.3% of footwear and bags (2891 / 4000) while wrongly sending 5.9% of apparel (356 / 6000) to the manual-check bin. Max-softmax catches only 20.5% of the same items.
  - t-SNE and PCA of the embedding for the 6,000 apparel test images put the 151 shirts routed as T-shirts inside the T-shirt cluster. Only 65.5% of a shirt's 10 nearest neighbours are other shirts.
  - Grad-CAM and LIME are run on two misrouted shirts. Both point at the short sleeves, and 94.0% of misrouted shirts are short-sleeved against 48.7% of correctly routed ones.
  - A deletion test checks the explanations: LIME passes it and Grad-CAM fails it.
- `2547149_ETE1_AMI.pdf` - a PDF export of the executed notebook.
- `requirements.txt` - the packages for this notebook.
- A full run takes about 1.5 minutes on CPU.

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt           # Lab 1
pip install -r lab-2/requirements.txt     # Lab 2
pip install -r lab-3/requirements.txt     # Lab 3
pip install -r lab-4/requirements.txt     # Lab 4
pip install -r lab-5/requirements.txt     # Lab 5
pip install -r lab-6-a/requirements.txt   # Lab 6A
pip install -r lab-7/requirements.txt     # Lab 7
pip install -r lab-8/requirements.txt     # Lab 8
pip install -r lab-9/requirements.txt     # Lab 9
pip install -r ete-1/requirements.txt     # ETE Part 1
jupyter notebook
cd lab-9 && python app.py                 # Lab 9: needs `ollama serve`, then open 127.0.0.1:5077
```
