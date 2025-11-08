# News-to-Art Generator: Reddit Emotions to Abstract Art

This project takes **news posts from Reddit** (or dummy data) → detects **emotions** using a fine-tuned **GoEmotions** model → and maps them to **AI-generated abstract art**.

It’s a creative fusion of **NLP + generative art**, letting you visualize the emotional pulse of news stories.

---

## 1. Environment Setup (with `uv`)

### Step 1: Initialize project
```bash
uv init
```

### Step 2: Sync dependencies
```bash
uv sync
```

### Step 3: Activate environment
```bash
source .venv/bin/activate
```

This installs all dependencies defined in your `pyproject.toml` or `requirements.txt`.

---

## 2. Testing the Emotion Classifier

To verify that the **emotion detector** is working properly with dummy data:

```bash
python -c "from models.emotion_detector import test_emotion_detection; test_emotion_detection()"
```

This command will:
- Load the pretrained emotion classifier  
- Run predictions on internal dummy examples  
- Print sample emotion outputs for inspection  

---

## 3. (Optional) Fine-tuning on GoEmotions

If you want to fine-tune the emotion model on the **GoEmotions dataset**, run:

```bash
python -c "from models.fine_tune import run_training; run_training(num_train_epochs=3)"
```

You can tweak hyperparameters such as epochs, batch size, or learning rate inside `models/fine_tune.py`.

---

## 4. Adding or Modifying Reddit Data

The dummy Reddit-style dataset is defined in:

```
modules/data_collector.py
```

To modify or expand the dummy dataset:
- Edit the function `fetch_reddit_dummy()`
- Each post should include:
  - `id`
  - `subreddit`
  - `title`
  - `selftext`

To generate dummy data for local development:

```bash
python -c "from modules.data_collector import fetch_reddit_dummy; fetch_reddit_dummy(limit=50)"
```

This will save the generated posts to:
```
data/raw_reddit_data.json
```

If you want **real Reddit data**, you can configure and use PRAW by editing:
```python
fetch_reddit_with_praw(client_id="YOUR_ID", client_secret="YOUR_SECRET", user_agent="YOUR_APP")
```
Make sure to install `praw` if you choose this route.

---

## 5. Running the Full Generation Pipeline

Once your dataset and models are ready, generate art from the emotion predictions:

```bash
python main.py
```

This will:
1. Collect (or load) Reddit-style posts  
2. Detect emotions for each post  
3. Map emotions to art embeddings  
4. Generate and save the abstract art images  

---

## 6. Running the Streamlit Frontend

To visualize and explore the project interactively:

```bash
streamlit run frontend/app.py
```

Once launched, open your browser to:
```
http://localhost:8501
```

You’ll be able to:
- View Reddit posts  
- See detected emotions  
- Preview generated abstract art  
- Optionally trigger regeneration or refresh  

---


## 8. Command Summary

| Purpose | Command |
|----------|----------|
| Initialize project | `uv init` |
| Sync dependencies | `uv sync` |
| Test emotion detector | `python -c "from models.emotion_detector import test_emotion_detection; test_emotion_detection()"` |
| Fine-tune model | `python -c "from models.fine_tune import run_training; run_training(num_train_epochs=3)"` |
| Generate dummy Reddit data | `python -c "from modules.data_collector import fetch_reddit_dummy; fetch_reddit_dummy(limit=50)"` |
| Run art generation pipeline | `python main.py` |
| Launch Streamlit frontend | `streamlit run frontend/app.py` |

---

## 9. Development Notes

- All modules use a modular and testable structure.  
- Logging is handled by `utils/logger.py`.  
- The project supports 28-class **GoEmotions taxonomy**.  
- Dummy data ensures full offline functionality.  

---

## 10. Future Enhancements

-  Integrate real Reddit API with OAuth2  
-  Add a diffusion-based art generator  
-  Include emotion heatmaps and embeddings visualization  
-  Deploy frontend via Streamlit Cloud or Hugging Face Spaces  

---

