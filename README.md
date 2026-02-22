# Lab 2: Neural Networks for Image Regression

---

## What you do in Lab 2

During Lab 2 you will:
- Work with color (RGB) face images from the **UTKFace** dataset.
- Implement 5 functions (they are automatically graded):
  - `prepare_data(images)` — normalize and flatten RGB images
  - `train_sklearn_mlp(X_train, y_train, X_test, y_test)` — build and train an sklearn MLP for age regression
  - `create_model()` — build a PyTorch MLP with `nn.Sequential`
  - `train_model(model, train_loader, test_loader, num_epochs, lr)` — implement a full PyTorch training loop
  - `create_model_with_dropout(dropout_rate)` — add Dropout regularization to the model
- Observe **overfitting** in practice and reduce it with **Dropout**.
- Compare sklearn and PyTorch neural networks.

**More detailed instructions are provided inside the notebook.**

---

## Important rules

Follow these rules strictly:

- **Do not add any files to the repo**, only modify `lab.ipynb` (GitHub Classroom will automatically grade only this file and send an alert if other files were changed).
- **Do not change the name of the notebook**.
- **Do not change the structure of the notebook** (e.g., move cells, add new ones, delete existing ones) — it may break the autograder. Only modify the content of the cells that are already there and where it is clearly stated (like `YOUR CODE HERE`).
- **Document all the sources** used during work in `sources.txt`.
- **Follow the AI Tools usage policy**.

---

## Lab Workflow (simplified)

**This is a simplified** step-by-step workflow. **For the complete guide** refer to [**Lab Workflow Guide for Students**](https://teaching.kse.org.ua/pluginfile.php/135768/mod_resource/content/1/Lab%20Workflow%20Guide%20for%20Students.pdf) on Moodle.

### 1. Make sure you have git installed locally

```bash
git status
```

If an error occurs, download Git and GitHub CLI:
- **Git**: [Download here](https://git-scm.com/downloads)
- **GitHub CLI** (recommended): [Download here](https://cli.github.com/)

### 2. Authorize GitHub (Command Line)

```bash
gh auth login
```

**Follow the prompts:**
1. **What account do you want to log into?** → `GitHub.com`
2. **Preferred protocol?** → `HTTPS`
3. **Authenticate Git with your GitHub credentials?** → `Yes`
4. **How would you like to authenticate?** → `Login with a web browser`

**Verify:**
```bash
gh auth status
```

### 3. Clone Your Repository

```bash
cd ~/Desktop  # or any folder you prefer
git clone https://github.com/kse-intro-to-ai-2026-spring/lab2-yourname.git
cd lab2-yourname
```

### 4. Enable GPU in Google Colab

> ⚠️ This lab trains neural networks. **Always enable GPU before running!**

1. Go to [colab.research.google.com](https://colab.research.google.com/)
2. Click **File → Upload notebook** → select `lab.ipynb`
3. Go to **Runtime → Change runtime type → T4 GPU → Save**

### 5. Create `sources.txt` locally

```
AI Chat: link_to_your_ai_chat
Web sources:
1. link_to_source_1
2. link_to_source_2
```

### 6. Work on the Lab

Fill in the code cells where it says `# YOUR CODE HERE`. Run all cells to verify your output matches the **Expected results** blocks.

Use only **allowed prompt templates** for AI assistance:

**Prompt 1 — Understanding library components**
> I am working with the [Library Name] library. Can you explain the internal logic and the main parameters of the [Function or Class Name]? Specifically, I want to understand what it does under the hood and what kind of data it expects as input and provides as the output. Do not write any code examples or pieces of solution.

**Prompt 2 — Requesting abstracted examples**
> Can you provide a simple, abstracted code example of how to use [Function/Method Name]? Please use a dummy dataset like a small NumPy array or a basic list that is unrelated to Lab Topic, e.g., Iris dataset or Titanic data. I need to see the basic syntax for implementing this.

**Prompt 3 — Algorithmic logic explanation**
> I need to implement the [Algorithm Name]. Without providing any Python code, can you explain the step-by-step logic of how this algorithm processes data? Please use a first-principles approach to explain the mathematical or logical sequence.

**Prompt 4 — Debugging via traceback analysis**
> I am getting an error in my code. I will provide the traceback error message below. Please analyze this error and explain where it is coming from and why it might be happening in the context of my logic. Important: Do not provide the corrected code — just help me understand the cause of the error so I can fix it myself.

### 7. Save the results

Make sure all cells run correctly (**Runtime → Restart session and run all**), then:
- **File → Download → Download .ipynb**
- Save it back into your local cloned folder (overwrite `lab.ipynb`)

### 8. Commit and push

```bash
git add lab.ipynb
git commit -m "Complete Lab 2"
git push origin main
```

### 9. Check your grade

1. Go to your repository on **GitHub.com**
2. Click the **"Actions"** tab
3. Click the latest workflow run
4. Green check = passed · Red X = failed

### 10. Submit `sources.txt` on Moodle

Upload `sources.txt` as file submission to the Lab 2 assignment on Moodle.

---

**Good luck with your lab!**
