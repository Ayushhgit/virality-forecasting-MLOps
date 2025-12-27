"""
Data Ingestion Page - Stream simulation and synthetic data generation.

Uses:
- ingestion/stream_simulator.py
- ingestion/collectors/synthetic_stream.py
- ingestion/schemas/event_schema.py
- scripts/collect_twitter_data.py (reference)
- scripts/process_data.py (reference)
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Import ingestion modules
from ingestion.stream_simulator import StreamSimulator, StreamMessage
from ingestion.collectors.synthetic_stream import SyntheticStreamGenerator
from ingestion.schemas.event_schema import (
    ContentEvent, EngagementEvent, EventType, Platform,
    EngagementType, UserProfile, EventBatch
)


def render():
    """Render the data ingestion page."""
    st.title("📡 Data Ingestion")
    st.markdown("### Stream simulation, synthetic data generation, and data processing")

    tabs = st.tabs([
        "🌊 Stream Simulator",
        "🎲 Synthetic Data",
        "📋 Event Schemas",
        "🔄 Data Processing"
    ])

    with tabs[0]:
        render_stream_tab()

    with tabs[1]:
        render_synthetic_tab()

    with tabs[2]:
        render_schemas_tab()

    with tabs[3]:
        render_processing_tab()


def render_stream_tab():
    """Render stream simulator interface."""
    st.markdown("## 🌊 Stream Simulator")
    st.markdown("""
    Simulate Kafka-like streaming semantics for testing the data pipeline.
    Create topics, produce messages, and consume events.
    """)

    # Initialize simulator
    if 'stream_simulator' not in st.session_state:
        st.session_state.stream_simulator = StreamSimulator(
            num_partitions=3,
            max_queue_size=1000
        )

    simulator = st.session_state.stream_simulator

    # Topic management
    st.markdown("### 📦 Topic Management")

    col1, col2, col3 = st.columns(3)

    with col1:
        topic_name = st.text_input("Topic Name", "content-events")
    with col2:
        num_partitions = st.number_input("Partitions", 1, 10, 3)
    with col3:
        if st.button("➕ Create Topic"):
            simulator.create_topic(topic_name, num_partitions)
            st.success(f"✅ Created topic: {topic_name}")

    # Display topics
    st.markdown("**Active Topics:**")
    topics = list(simulator._topics.keys()) if hasattr(simulator, '_topics') else []
    if topics:
        for t in topics:
            st.markdown(f"- `{t}` ({len(simulator._topics[t])} partitions)")
    else:
        st.info("No topics created yet.")

    st.markdown("---")

    # Produce messages
    st.markdown("### 📤 Produce Messages")

    col1, col2 = st.columns(2)

    with col1:
        produce_topic = st.selectbox(
            "Target Topic",
            topics if topics else ["content-events"]
        )
        num_messages = st.number_input("Number of Messages", 1, 100, 10)

    with col2:
        message_type = st.selectbox(
            "Message Type",
            ["Content Event", "Engagement Event", "Custom"]
        )

    if st.button("📤 Produce"):
        for i in range(num_messages):
            if message_type == "Content Event":
                event = {
                    "event_type": "content_created",
                    "content_id": f"content_{np.random.randint(10000, 99999)}",
                    "author_id": f"user_{np.random.randint(1000, 9999)}",
                    "text": f"Sample content #{i+1}",
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
            elif message_type == "Engagement Event":
                event = {
                    "event_type": "engagement",
                    "content_id": f"content_{np.random.randint(10000, 99999)}",
                    "user_id": f"user_{np.random.randint(1000, 9999)}",
                    "engagement_type": np.random.choice(["like", "share", "comment"]),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
            else:
                event = {"message": f"Custom message #{i+1}"}

            try:
                simulator.produce(
                    topic=produce_topic,
                    value=json.dumps(event),
                    key=event.get("content_id", str(i))
                )
            except Exception as e:
                # Topic might not exist
                simulator.create_topic(produce_topic, num_partitions)
                simulator.produce(
                    topic=produce_topic,
                    value=json.dumps(event),
                    key=event.get("content_id", str(i))
                )

        st.success(f"✅ Produced {num_messages} messages to {produce_topic}")

    st.markdown("---")

    # Consume messages
    st.markdown("### 📥 Consume Messages")

    col1, col2 = st.columns(2)

    with col1:
        consume_topic = st.selectbox(
            "Source Topic",
            topics if topics else ["content-events"],
            key="consume_topic"
        )
    with col2:
        consumer_group = st.text_input("Consumer Group", "dashboard-consumer")

    if st.button("📥 Consume"):
        messages = simulator.consume(
            topic=consume_topic,
            consumer_group=consumer_group,
            max_messages=10,
            timeout_ms=100
        )

        if messages:
            st.markdown(f"**Received {len(messages)} messages:**")
            for msg in messages[:5]:  # Show first 5
                with st.expander(f"Message from partition {msg.partition}, offset {msg.offset}"):
                    try:
                        value = json.loads(msg.value) if isinstance(msg.value, str) else msg.value
                        st.json(value)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        st.text(str(msg.value))
        else:
            st.info("No messages available.")


def render_synthetic_tab():
    """Render synthetic data generation interface."""
    st.markdown("## 🎲 Synthetic Data Generation")
    st.markdown("""
    Generate realistic synthetic social media events for testing and development.
    """)

    # Generator configuration
    st.markdown("### ⚙️ Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        num_users = st.number_input("User Pool Size", 10, 1000, 100)
        events_per_second = st.number_input("Events/Second", 1, 100, 10)
    with col2:
        viral_probability = st.slider("Viral Probability", 0.0, 0.2, 0.02)
        seed = st.number_input("Random Seed", 0, 9999, 42)
    with col3:
        platform = st.selectbox("Platform", ["twitter", "reddit", "synthetic"])

    # Initialize generator
    generator = SyntheticStreamGenerator(
        num_users=num_users,
        events_per_second=events_per_second,
        viral_probability=viral_probability,
        seed=seed
    )

    st.markdown("---")

    # Generate events
    st.markdown("### 🎲 Generate Events")

    num_events = st.slider("Number of Events", 10, 500, 50)

    if st.button("🎲 Generate Content Events"):
        events = generator.generate_batch(num_events)

        # Convert to display format
        event_data = []
        for event in events:
            event_data.append({
                "Content ID": event.content_id[:12] + "...",
                "Author": event.author.user_id[:10] + "..." if event.author else "N/A",
                "Text": event.text[:50] + "..." if len(event.text) > 50 else event.text,
                "Has Media": "✅" if event.has_media else "❌",
                "Hashtags": len(event.hashtags),
                "Created": event.created_at.strftime("%H:%M:%S")
            })

        st.markdown(f"**Generated {len(events)} events:**")
        st.dataframe(pd.DataFrame(event_data), use_container_width=True)

        # Store for later use
        st.session_state.generated_events = events

        # Statistics
        st.markdown("### 📊 Generation Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            media_pct = sum(1 for e in events if e.has_media) / len(events) * 100
            st.metric("Has Media", f"{media_pct:.1f}%")
        with col2:
            avg_hashtags = np.mean([len(e.hashtags) for e in events])
            st.metric("Avg Hashtags", f"{avg_hashtags:.1f}")
        with col3:
            avg_length = np.mean([len(e.text) for e in events])
            st.metric("Avg Text Length", f"{avg_length:.0f}")
        with col4:
            unique_authors = len(set(e.author.user_id for e in events if e.author))
            st.metric("Unique Authors", unique_authors)

    # Generate cascade
    st.markdown("---")
    st.markdown("### 🔥 Generate Viral Cascade")

    col1, col2 = st.columns(2)

    with col1:
        cascade_size = st.slider("Cascade Size", 10, 200, 50)
    with col2:
        cascade_duration = st.slider("Duration (hours)", 1, 48, 6)

    if st.button("🔥 Generate Cascade"):
        # Generate a viral cascade
        content_id = f"viral_{np.random.randint(10000, 99999)}"
        cascade = generator.generate_cascade(
            content_id=content_id,
            initial_engagement=cascade_size,
            cascade_duration_hours=cascade_duration
        )

        st.success(f"✅ Generated cascade with {len(cascade)} engagement events")

        # Visualize cascade
        engagement_over_time = pd.DataFrame([
            {"Time": e.timestamp, "Type": e.engagement_type.value}
            for e in cascade
        ])

        if not engagement_over_time.empty:
            engagement_over_time["Count"] = 1
            engagement_over_time = engagement_over_time.set_index("Time").resample("10min").count()

            fig = px.area(
                engagement_over_time,
                y="Count",
                title="Engagement Cascade Over Time",
                labels={"Count": "Engagements", "Time": "Time"}
            )
            fig.update_layout(template="plotly_white", height=350)
            st.plotly_chart(fig, use_container_width=True)


def render_schemas_tab():
    """Render event schema documentation."""
    st.markdown("## 📋 Event Schemas")
    st.markdown("""
    Canonical event schemas for the virality forecasting system.
    """)

    # ContentEvent schema
    st.markdown("### 📝 ContentEvent")

    with st.expander("Schema Definition", expanded=True):
        st.code("""
@dataclass
class ContentEvent:
    content_id: str          # Unique content identifier
    platform: Platform       # TWITTER, REDDIT, SYNTHETIC
    event_type: EventType    # CONTENT_CREATED, etc.
    created_at: datetime     # When content was created
    author: UserProfile      # Author information
    text: str                # Content text
    has_media: bool          # Contains media
    media_type: Optional[str]
    hashtags: list[str]
    mentions: list[str]
    url: Optional[str]
    language: str
    metadata: dict
        """, language="python")

    # Sample ContentEvent
    st.markdown("**Sample Event:**")
    sample_content = {
        "content_id": "content_123456",
        "platform": "twitter",
        "event_type": "content_created",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "author": {
            "user_id": "user_hash_abc123",
            "follower_count": 50000,
            "following_count": 500,
            "is_verified": True,
            "account_age_days": 1825
        },
        "text": "Breaking news about AI! #AI #MachineLearning",
        "has_media": True,
        "media_type": "image",
        "hashtags": ["AI", "MachineLearning"],
        "mentions": []
    }
    st.json(sample_content)

    # EngagementEvent schema
    st.markdown("### ❤️ EngagementEvent")

    with st.expander("Schema Definition"):
        st.code("""
@dataclass
class EngagementEvent:
    event_id: str            # Unique event identifier
    content_id: str          # Content being engaged with
    user_id: str             # User performing engagement (hashed)
    engagement_type: EngagementType  # LIKE, SHARE, COMMENT, etc.
    timestamp: datetime      # When engagement occurred
    platform: Platform
    metadata: dict
        """, language="python")

    # Engagement types
    st.markdown("**Engagement Types:**")
    engagement_types = [e.value for e in EngagementType]
    st.markdown(", ".join([f"`{e}`" for e in engagement_types]))

    # Platform types
    st.markdown("### 🌐 Platform Types")
    platforms = [p.value for p in Platform]
    st.markdown(", ".join([f"`{p}`" for p in platforms]))

    # UserProfile
    st.markdown("### 👤 UserProfile")

    with st.expander("Schema Definition"):
        st.code("""
@dataclass
class UserProfile:
    user_id: str             # Hashed user ID (privacy)
    follower_count: int
    following_count: int
    is_verified: bool
    account_age_days: int
    platform: Platform
    metadata: dict
        """, language="python")


def render_processing_tab():
    """Render data processing interface."""
    st.markdown("## 🔄 Data Processing")
    st.markdown("""
    Transform raw event data into ML-ready features.
    """)

    # Feature extraction demo
    st.markdown("### 🔧 Feature Extraction")

    st.markdown("""
    The data processor extracts 20 features from raw content:

    **Content Features:**
    - `text_length`, `has_media`, `num_hashtags`, `num_mentions`, `num_urls`

    **Author Features:**
    - `log_followers`, `log_following`, `follower_following_ratio`
    - `log_author_tweets`, `is_verified`, `account_age_days`

    **Temporal Features:**
    - `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`

    **Text Features:**
    - `text_has_question`, `text_has_exclamation`, `text_has_numbers`
    - `avg_word_length`, `num_words`
    """)

    # Interactive feature extraction
    st.markdown("### 🧪 Try Feature Extraction")

    col1, col2 = st.columns(2)

    with col1:
        text = st.text_area("Content Text", "Check out this amazing AI tool! 🚀 #AI #Tech")
        followers = st.number_input("Followers", 0, 10000000, 50000)
        following = st.number_input("Following", 0, 100000, 500)

    with col2:
        has_media = st.checkbox("Has Media", True)
        is_verified = st.checkbox("Is Verified", True)
        account_age = st.number_input("Account Age (days)", 1, 5000, 1000)

    if st.button("🔧 Extract Features"):
        import re

        # Extract features (simplified version)
        hour = datetime.now().hour
        day = datetime.now().weekday()
        words = text.split()

        features = {
            "text_length": len(text),
            "has_media": 1 if has_media else 0,
            "num_hashtags": len(re.findall(r'#\w+', text)),
            "num_mentions": len(re.findall(r'@\w+', text)),
            "num_urls": len(re.findall(r'https?://\S+', text)),
            "log_followers": np.log1p(followers),
            "log_following": np.log1p(following),
            "follower_following_ratio": min(followers / max(following, 1), 100),
            "log_author_tweets": np.log1p(account_age),
            "is_verified": 1 if is_verified else 0,
            "account_age_days": account_age,
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "day_of_week": day,
            "is_weekend": 1 if day >= 5 else 0,
            "text_has_question": 1 if '?' in text else 0,
            "text_has_exclamation": 1 if '!' in text else 0,
            "text_has_numbers": 1 if any(c.isdigit() for c in text) else 0,
            "avg_word_length": sum(len(w) for w in words) / len(words) if words else 0,
            "num_words": len(words)
        }

        # Display features
        st.markdown("### 📊 Extracted Features")

        df = pd.DataFrame(list(features.items()), columns=["Feature", "Value"])
        st.dataframe(df, use_container_width=True)

        # Feature visualization
        st.markdown("### 📈 Feature Values")

        fig = px.bar(
            df,
            x="Feature",
            y="Value",
            color="Value",
            color_continuous_scale="Viridis",
            title="Feature Values"
        )
        fig.update_layout(
            template="plotly_white",
            height=400,
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig, use_container_width=True)

    # Processing commands
    st.markdown("---")
    st.markdown("### 🖥️ CLI Commands")

    st.code("""
# Collect Twitter data
python scripts/collect_twitter_data.py --query "AI" --max-tweets 1000

# Process raw data to features
python scripts/process_data.py --input data/tweets.csv --output data/training_data.csv

# Load Kaggle datasets
python scripts/load_kaggle_data.py --dataset twitter-sentiment
    """, language="bash")
