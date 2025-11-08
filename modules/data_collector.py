# modules/data_collector.py
import json
import os
from utils.logger import setup_logger
import pandas as pd

logger = setup_logger(__name__)

def save_raw_posts(posts, path="data/raw_reddit_data.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(posts, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(posts)} posts to {path}")

def fetch_reddit_dummy(limit=50, subreddit="worldnews"):
    """
    Dummy fallback collector (for local dev without API keys).
    Produces realistic, emotion-rich synthetic Reddit-style posts across 28 GoEmotion classes.
    """
    posts = [
        {"id": "admiration_1", "subreddit": "inspiringnews", "title": "The young scientist received global admiration for her groundbreaking climate research.", "selftext": "Her innovative approach to carbon capture technology has inspired environmentalists around the world."},
        {"id": "amusement_1", "subreddit": "funny", "title": "This dog hilariously interrupted a live weather report by stealing the reporter’s mic.", "selftext": "Viewers were left laughing as the anchor tried to chase down the playful pup."},
        {"id": "anger_1", "subreddit": "worldnews", "title": "Citizens express anger over government corruption scandal.", "selftext": "Protesters filled the capital demanding justice and accountability from the administration."},
        {"id": "annoyance_1", "subreddit": "technology", "title": "Users show annoyance after new phone update breaks key features.", "selftext": "Thousands reported battery drain and app crashes after the overnight patch."},
        {"id": "approval_1", "subreddit": "goodnews", "title": "Public approval rises for new renewable energy policies.", "selftext": "Experts say this marks a positive step toward sustainable development goals."},
        {"id": "caring_1", "subreddit": "upliftingnews", "title": "Community shows caring spirit helping flood victims rebuild homes.", "selftext": "Volunteers have raised funds and provided shelter for dozens of displaced families."},
        {"id": "confusion_1", "subreddit": "askreddit", "title": "People express confusion over sudden changes in social media algorithms.", "selftext": "Creators are struggling to understand why their engagement has dropped dramatically overnight."},
        {"id": "curiosity_1", "subreddit": "science", "title": "Astronomers spark curiosity after detecting a mysterious radio signal from deep space.", "selftext": "Researchers are unsure whether it’s a natural phenomenon or something entirely new."},
        {"id": "desire_1", "subreddit": "relationships", "title": "He expressed a deep desire to reconnect with his childhood friends after years apart.", "selftext": "The emotional reunion brought tears and laughter to everyone involved."},
        {"id": "disappointment_1", "subreddit": "movies", "title": "Fans express disappointment after the long-awaited sequel fails to impress.", "selftext": "Critics say the film lacked the emotional depth of the original classic."},
        {"id": "disapproval_1", "subreddit": "politics", "title": "Environmental groups voice disapproval over rollback of clean water protections.", "selftext": "Activists warn this could have devastating effects on local ecosystems."},
        {"id": "disgust_1", "subreddit": "worldnews", "title": "People express disgust after footage emerges of factory dumping waste into a river.", "selftext": "Authorities have launched an investigation following public outrage."},
        {"id": "embarrassment_1", "subreddit": "funny", "title": "Mayor faces embarrassment after microphone caught him singing off-key before the speech.", "selftext": "The clip went viral, leaving citizens amused and slightly secondhand embarrassed."},
        {"id": "excitement_1", "subreddit": "sports", "title": "Fans erupt in excitement as the underdog team wins the championship!", "selftext": "Celebrations broke out across the city as history was made on the field."},
        {"id": "fear_1", "subreddit": "news", "title": "Residents express fear after reports of rising wildfires in nearby forests.", "selftext": "Emergency services have urged people to stay alert and prepare for evacuation."},
        {"id": "gratitude_1", "subreddit": "thankful", "title": "A family expresses deep gratitude after firefighters rescued their dog from a burning home.", "selftext": "They plan to host a thank-you dinner for the brave rescue team."},
        {"id": "grief_1", "subreddit": "support", "title": "Community mourns with grief after tragic school bus accident claims young lives.", "selftext": "Vigils were held across the city to honor the victims."},
        {"id": "joy_1", "subreddit": "goodnews", "title": "Couple welcomes their first child after years of waiting, sharing pure joy online.", "selftext": "Friends and family flooded their page with messages of love and happiness."},
        {"id": "love_1", "subreddit": "relationships", "title": "Heartwarming love story: couple reunites after decades apart thanks to social media.", "selftext": "Their reunion video melted hearts around the internet."},
        {"id": "nervousness_1", "subreddit": "education", "title": "Students share nervousness before national exams amid increased academic pressure.", "selftext": "Teachers encourage them to focus on preparation rather than stress."},
        {"id": "optimism_1", "subreddit": "business", "title": "Investors express optimism as the economy shows signs of recovery.", "selftext": "Markets rallied for a fifth consecutive day following positive growth reports."},
        {"id": "pride_1", "subreddit": "worldnews", "title": "National pride soars as local athlete wins Olympic gold.", "selftext": "The victory speech highlighted years of dedication and perseverance."},
        {"id": "realization_1", "subreddit": "selfimprovement", "title": "Many share realization that mental health deserves as much focus as physical fitness.", "selftext": "Experts call it a long-overdue shift in public awareness."},
        {"id": "relief_1", "subreddit": "worldnews", "title": "Citizens feel relief as peace talks end long-standing border conflict.", "selftext": "Both nations have agreed to de-escalate and reopen trade routes."},
        {"id": "remorse_1", "subreddit": "relationships", "title": "He expressed remorse for hurting his closest friend and vowed to make amends.", "selftext": "The heartfelt apology moved readers across social platforms."},
        {"id": "sadness_1", "subreddit": "news", "title": "Fans express sadness after beloved actor passes away at 47.", "selftext": "Tributes from colleagues and fans continue to pour in worldwide."},
        {"id": "surprise_1", "subreddit": "entertainment", "title": "Audiences react with surprise as unexpected plot twist shocks everyone.", "selftext": "The movie’s ending has sparked intense online discussions."},
        {"id": "neutral_1", "subreddit": "worldnews", "title": "Government announces new infrastructure projects for the upcoming fiscal year.", "selftext": "Officials expect the plan to generate employment and boost the economy."}
    ]

    # Repeat or trim list to match the requested limit
    posts = (posts * (limit // len(posts) + 1))[:limit]

    save_raw_posts(posts)
    return pd.DataFrame(posts)

# If you want to use PRAW, create a function like below and uncomment PRAW imports
def fetch_reddit_with_praw(limit=50, subreddit="worldnews", client_id=None, client_secret=None, user_agent="news_to_art"):
    try:
        import praw
    except Exception as e:
        logger.error("praw is not installed. Use dummy collector or install praw.")
        raise e
    reddit = praw.Reddit(client_id=client_id, client_secret=client_secret, user_agent=user_agent)
    posts = []
    for post in reddit.subreddit(subreddit).hot(limit=limit):
        posts.append({
            "id": post.id,
            "subreddit": subreddit,
            "title": post.title,
            "selftext": post.selftext
        })
    save_raw_posts(posts)
    return pd.DataFrame(posts)
